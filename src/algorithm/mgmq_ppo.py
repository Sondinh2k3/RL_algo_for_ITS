"""
Custom PPO Policy and Algorithm for MGMQ with Diagnostic Extensions.

This module provides:
1. Per-minibatch Advantage Normalization (Step 1 fix)
2. clip_fraction tracking (Step 0 requirement)
3. Advantage statistics logging
4. Optional PopArt-style value normalization

These extensions solve the "KL coefficient explosion" problem where:
- Raw advantages have high variance → large policy updates → high KL
- RLlib's adaptive KL penalty increases kl_coeff to suppress updates
- But this suppresses ALL policy updates → flat reward

Fix: Normalizing advantages per minibatch (mean=0, std=1) ensures:
- Policy gradients have consistent scale regardless of reward magnitude
- clip_fraction stays in healthy range (0.05-0.15)
- kl_coeff stays near initial value
"""

import logging
import time
from typing import Dict, List, Type, Union

import numpy as np
import ray
from ray.rllib.algorithms.ppo import PPO, PPOConfig
from ray.rllib.algorithms.ppo.ppo_torch_policy import PPOTorchPolicy
from ray.rllib.evaluation.postprocessing import (
    Postprocessing,
    compute_advantages,
    compute_bootstrap_value,
)
from ray.rllib.models.action_dist import ActionDistribution
from ray.rllib.models.modelv2 import ModelV2
from ray.rllib.policy.sample_batch import SampleBatch
from ray.rllib.utils.annotations import override
from ray.rllib.utils.framework import try_import_torch
from ray.rllib.utils.numpy import convert_to_numpy
from ray.rllib.utils.torch_utils import (
    apply_grad_clipping,
    explained_variance,
    sequence_mask,
    warn_if_infinite_kl_divergence,
)
from ray.rllib.utils.typing import TensorType

torch, nn = try_import_torch()

# ---------------------------------------------------------------------------
# Gradient cosine-similarity diagnostic
# ---------------------------------------------------------------------------

def _compute_grad_cosine_sim(
    policy_loss: "torch.Tensor",
    vf_loss: "torch.Tensor",
    encoder_params: "List[torch.nn.Parameter]",
) -> float:
    """Compute cosine similarity between policy and value gradients on shared encoder.

    Uses ``torch.autograd.grad`` with ``retain_graph=True`` so the
    graph remains available for the subsequent ``total_loss.backward()``.

    Returns:
        Cosine similarity in [-1, 1].
        * +1  → gradients fully aligned (cooperative)
        *  0  → orthogonal (no conflict, no help)
        * -1  → directly opposing (maximum conflict)
        Returns 0.0 on any error (e.g. no grad-requiring params).
    """
    try:
        # Filter to params that actually require grad and are leaves
        params = [p for p in encoder_params if p.requires_grad]
        if not params:
            return 0.0

        # ∇_encoder(policy_loss)
        policy_grads = torch.autograd.grad(
            policy_loss, params, retain_graph=True, allow_unused=True
        )
        # ∇_encoder(vf_loss)
        value_grads = torch.autograd.grad(
            vf_loss, params, retain_graph=True, allow_unused=True
        )

        # Flatten into single vectors
        pg_flat = torch.cat([
            g.reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1)
            for g, p in zip(policy_grads, params)
        ])
        vg_flat = torch.cat([
            g.reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1)
            for g, p in zip(value_grads, params)
        ])

        pg_norm = pg_flat.norm()
        vg_norm = vg_flat.norm()

        if pg_norm < 1e-12 or vg_norm < 1e-12:
            return 0.0

        cos_sim = float(torch.dot(pg_flat, vg_flat) / (pg_norm * vg_norm))
        return cos_sim
    except Exception:
        return 0.0

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Heterogeneous cycles: SMDP discount + per-trajectory sample weights
# ---------------------------------------------------------------------------

CYCLE_WEIGHT = "cycle_weight"
CYCLE_GROUP = "cycle_group"


def _extract_cycle_time(sample_batch: SampleBatch, default=None):
    """First ``info["cycle_time"]`` in the trajectory (``default`` if absent, e.g. dummy batch)."""
    infos = sample_batch.get(SampleBatch.INFOS)
    if infos is None:
        return default
    for info in infos:
        if isinstance(info, dict) and info.get("cycle_time") is not None:
            try:
                return float(info["cycle_time"])
            except (TypeError, ValueError):
                continue
    return default


def _extract_info_int(sample_batch: SampleBatch, key: str, default: int = 0) -> int:
    """First integer ``info[key]`` in the trajectory (``default`` if absent)."""
    infos = sample_batch.get(SampleBatch.INFOS)
    if infos is None:
        return default
    for info in infos:
        if isinstance(info, dict) and info.get(key) is not None:
            try:
                return int(info[key])
            except (TypeError, ValueError):
                continue
    return default


def _cycle_group(cycle, edges) -> int:
    """Bucket index of ``cycle`` for ascending ``edges`` (``None`` cycle → 0)."""
    if cycle is None:
        return 0
    return int(sum(1 for e in (edges or []) if cycle >= e))


def _compute_gae_with(policy, sample_batch: SampleBatch, gamma: float, lam: float) -> SampleBatch:
    """``compute_gae_for_sample_batch`` (Ray 2.40-2.44) with explicit gamma / lambda.

    Same steps as RLlib: bootstrap the last value (0 when terminated), then
    ``compute_advantages``; only the two discount parameters differ.
    """
    sample_batch = compute_bootstrap_value(sample_batch, policy)

    vf_preds = np.array(sample_batch[SampleBatch.VF_PREDS])
    rewards = np.array(sample_batch[SampleBatch.REWARDS])
    # We need to squeeze out the time dimension if there is one
    if len(vf_preds.shape) == 2:
        assert vf_preds.shape == rewards.shape
        vf_preds = np.squeeze(vf_preds, axis=1)
        rewards = np.squeeze(rewards, axis=1)
        squeezed = True
    else:
        squeezed = False

    batch = compute_advantages(
        rollout=sample_batch,
        last_r=sample_batch[SampleBatch.VALUES_BOOTSTRAPPED][-1],
        gamma=gamma,
        lambda_=lam,
        use_gae=policy.config["use_gae"],
        use_critic=policy.config.get("use_critic", True),
        vf_preds=vf_preds,
        rewards=rewards,
    )

    if squeezed:
        batch[Postprocessing.ADVANTAGES] = np.expand_dims(
            batch[Postprocessing.ADVANTAGES], axis=1
        )
    return batch


class MGMQPPOTorchPolicy(PPOTorchPolicy):
    """
    Extended PPO Torch Policy with:
    1. Per-minibatch advantage normalization
    2. clip_fraction tracking
    3. Advantage statistics logging
    4. KL coefficient floor to prevent trust-region collapse
    
    This fixes the KL coefficient explosion problem in MGMQ training.
    """

    @override(PPOTorchPolicy)
    def update_kl(self, sampled_kl):
        """Adaptive KL update with floor to prevent kl_coeff from decaying to zero.
        
        RLlib's default update_kl halves kl_coeff when sampled_kl < 0.5 * kl_target,
        with NO lower bound. This causes kl_coeff → 0, effectively disabling the 
        trust-region constraint, leading to policy drift → value explosion → collapse.
        
        Fix: Enforce a minimum floor (default 0.01) so the KL penalty never vanishes.
        """
        # Read floor from config, default to 0.01
        kl_coeff_floor = self.config.get("kl_coeff_floor", 0.01)
        
        # Standard RLlib adaptive KL logic
        if sampled_kl > 2.0 * self.kl_target:
            self.kl_coeff *= 1.5
        elif sampled_kl < 0.5 * self.kl_target:
            self.kl_coeff *= 0.5
        
        # CRITICAL: Enforce floor — never let kl_coeff decay to zero
        if self.kl_coeff < kl_coeff_floor:
            self.kl_coeff = kl_coeff_floor
            logger.debug(
                f"KL coeff hit floor ({kl_coeff_floor}), "
                f"sampled_kl={sampled_kl:.4f}, kl_target={self.kl_target}"
            )
        
        return self.kl_coeff

    @override(PPOTorchPolicy)
    def postprocess_trajectory(self, sample_batch, other_agent_batches=None, episode=None):
        """GAE with an SMDP discount γ_i = γ^(C_i / C_ref) for this agent's cycle.

        A trajectory belongs to one agent in one episode, so C_i (and hence
        γ_i, λ_i and the loss weight w_i = C_i / C_ref) is constant on it.
        ``cycle_weight`` / ``cycle_group`` columns are always added (also to
        the dummy batch) so RLlib keeps them in ``train_batch``.
        """
        with torch.no_grad():
            cfg = self.config
            c_ref = float(cfg.get("cycle_reference") or 0) or None
            c = _extract_cycle_time(sample_batch, default=c_ref)
            ratio = (c / c_ref) if (c and c_ref) else 1.0
            gamma = cfg["gamma"] ** ratio if cfg.get("smdp_discount") else cfg["gamma"]
            lam = cfg["lambda"] ** ratio if cfg.get("smdp_scale_lambda") else cfg["lambda"]
            batch = _compute_gae_with(self, sample_batch, gamma, lam)
            n = batch.count
            w = ratio if cfg.get("time_weighted_loss") else 1.0
            batch[CYCLE_WEIGHT] = np.full(n, w, dtype=np.float32)
            # Group used by group_adv_norm: cycle bucket, or the scenario group
            # (demand level / regime_actual) when multi-scenario training sets
            # scenario_group_key: level | regime.
            if cfg.get("scenario_group_key") in ("level", "regime"):
                group = _extract_info_int(sample_batch, "scenario_group", 0)
            else:
                group = _cycle_group(c, cfg.get("cycle_group_edges"))
            batch[CYCLE_GROUP] = np.full(n, group, dtype=np.int64)
            return batch

    @override(PPOTorchPolicy)
    def loss(
        self,
        model: ModelV2,
        dist_class: Type[ActionDistribution],
        train_batch: SampleBatch,
    ) -> Union[TensorType, List[TensorType]]:
        """
        Compute PPO loss with per-minibatch advantage normalization.
        
        Changes from standard PPO:
        1. Normalize advantages to mean=0, std=1 per minibatch
        2. Track and store clip_fraction
        3. Log advantage statistics
        """
        logits, state = model(train_batch)
        curr_action_dist = dist_class(logits, model)

        # RNN case: Mask away 0-padded chunks at end of time axis.
        if state:
            B = len(train_batch[SampleBatch.SEQ_LENS])
            max_seq_len = logits.shape[0] // B
            mask = sequence_mask(
                train_batch[SampleBatch.SEQ_LENS],
                max_seq_len,
                time_major=model.is_time_major(),
            )
            mask = torch.reshape(mask, [-1])
            num_valid = torch.sum(mask)

            def reduce_mean_valid(t):
                return torch.sum(t[mask]) / num_valid
        else:
            mask = None
            reduce_mean_valid = torch.mean

        # Time-weighted loss: a 60 s agent emits 2.5× the samples of a 150 s
        # agent, so weight each sample by C_i / C_ref (mean 1 per minibatch).
        w = (
            train_batch[CYCLE_WEIGHT]
            if (self.config.get("time_weighted_loss") and CYCLE_WEIGHT in train_batch)
            else None
        )
        if w is not None:
            w = w.float()
            w = w / (w.mean() + 1e-8)

            def wmean(t):
                if mask is not None:
                    ww = w * mask
                    return torch.sum(t * ww) / (torch.sum(ww) + 1e-8)
                return torch.sum(t * w) / (torch.sum(w) + 1e-8)
        else:
            wmean = reduce_mean_valid

        prev_action_dist = dist_class(
            train_batch[SampleBatch.ACTION_DIST_INPUTS], model
        )

        logp_ratio = torch.exp(
            curr_action_dist.logp(train_batch[SampleBatch.ACTIONS])
            - train_batch[SampleBatch.ACTION_LOGP]
        )

        # KL divergence
        if self.config["kl_coeff"] > 0.0:
            action_kl = prev_action_dist.kl(curr_action_dist)
            mean_kl_loss = reduce_mean_valid(action_kl)
            warn_if_infinite_kl_divergence(self, mean_kl_loss)
        else:
            mean_kl_loss = torch.tensor(0.0, device=logp_ratio.device)

        curr_entropy = curr_action_dist.entropy()
        mean_entropy = reduce_mean_valid(curr_entropy)

        # ============================================================
        # STEP 1 FIX: Per-minibatch Advantage Normalization
        # ============================================================
        raw_advantages = train_batch[Postprocessing.ADVANTAGES]
        
        # Log raw advantage statistics BEFORE normalization
        with torch.no_grad():
            adv_std_raw = torch.std(raw_advantages).item()
            adv_max_abs_raw = torch.max(torch.abs(raw_advantages)).item()
            adv_mean_raw = torch.mean(raw_advantages).item()
        
        # Normalize advantages: mean=0, std=1
        # This ensures consistent gradient scale regardless of reward magnitude
        adv_mean = torch.mean(raw_advantages)
        adv_std = torch.std(raw_advantages)
        # Avoid division by zero
        normalized_advantages = (raw_advantages - adv_mean) / (adv_std + 1e-8)

        # P2 (optional): normalise within each cycle group; groups with fewer
        # than 8 samples keep the minibatch statistics.
        if self.config.get("group_adv_norm") and CYCLE_GROUP in train_batch:
            groups = train_batch[CYCLE_GROUP]
            for g in torch.unique(groups):
                sel = groups == g
                if int(sel.sum()) >= 8:
                    a = raw_advantages[sel]
                    normalized_advantages[sel] = (a - a.mean()) / (a.std() + 1e-8)
        
        # Use NORMALIZED advantages for surrogate loss
        surrogate_loss = torch.min(
            normalized_advantages * logp_ratio,
            normalized_advantages
            * torch.clamp(
                logp_ratio,
                1 - self.config["clip_param"],
                1 + self.config["clip_param"],
            ),
        )

        # ============================================================
        # STEP 0: Track clip_fraction
        # ============================================================
        with torch.no_grad():
            clip_param = self.config["clip_param"]
            clipped = (logp_ratio < (1 - clip_param)) | (logp_ratio > (1 + clip_param))
            if mask is not None:
                clip_fraction = torch.sum(clipped.float() * mask) / num_valid
            else:
                clip_fraction = torch.mean(clipped.float())

        # Symmetric Δvalue clipping (OpenAI-style PPO value loss).
        #
        # The previous implementation clamped the per-sample squared error,
        # which zeroes the gradient on any sample whose error exceeds
        # √vf_clip_param — silently killing critic learning whenever the
        # reward scale changes. Clipping the *value update* instead bounds
        # the policy-step impact without depending on reward magnitude:
        #
        #   v_pred_clipped = v_old + clip(V - v_old, ±vf_clip_param)
        #   vf_loss        = max((V - target)², (v_pred_clipped - target)²)
        if self.config["use_critic"]:
            value_fn_out = model.value_function()
            value_targets = train_batch[Postprocessing.VALUE_TARGETS]
            vf_clip = self.config["vf_clip_param"]

            v_old = train_batch[SampleBatch.VF_PREDS]
            v_pred_clipped = v_old + torch.clamp(
                value_fn_out - v_old, -vf_clip, vf_clip
            )
            vf_loss_unclipped = torch.pow(value_fn_out - value_targets, 2.0)
            vf_loss_clipped_pred = torch.pow(v_pred_clipped - value_targets, 2.0)
            vf_loss = torch.max(vf_loss_unclipped, vf_loss_clipped_pred)
            mean_vf_loss = wmean(vf_loss)
        else:
            value_fn_out = torch.tensor(0.0).to(surrogate_loss.device)
            mean_vf_loss = torch.tensor(0.0).to(surrogate_loss.device)

        total_loss = (
            wmean(-surrogate_loss - self.entropy_coeff * curr_entropy)
            + self.config["vf_loss_coeff"] * mean_vf_loss
        )

        # Add KL penalty
        if self.config["kl_coeff"] > 0.0:
            total_loss += self.kl_coeff * mean_kl_loss

        # === GRADIENT COSINE SIMILARITY: policy vs value on shared encoder ===
        # Measure whether policy and value gradients cooperate or conflict
        # on the shared encoder parameters.  Computed every minibatch, but
        # averaged per iteration via tower_stats → stats_fn.
        with torch.no_grad():
            _grad_cos_sim = torch.tensor(0.0)
        try:
            encoder_params = list(model.mgmq_encoder.parameters())
            # policy_loss and vf_loss must both flow through encoder
            _grad_cos_sim = torch.tensor(
                _compute_grad_cosine_sim(
                    policy_loss=reduce_mean_valid(-surrogate_loss),
                    vf_loss=mean_vf_loss,
                    encoder_params=encoder_params,
                )
            )
        except Exception:
            pass  # Model may not have mgmq_encoder (e.g. in tests)

        # Store stats in model tower
        model.tower_stats["total_loss"] = total_loss
        model.tower_stats["mean_policy_loss"] = reduce_mean_valid(-surrogate_loss)
        model.tower_stats["mean_vf_loss"] = mean_vf_loss
        model.tower_stats["vf_explained_var"] = explained_variance(
            train_batch[Postprocessing.VALUE_TARGETS], value_fn_out
        )
        model.tower_stats["mean_entropy"] = mean_entropy
        model.tower_stats["mean_kl_loss"] = mean_kl_loss
        
        # Store EXTRA diagnostic stats
        model.tower_stats["clip_fraction"] = clip_fraction
        model.tower_stats["adv_std_raw"] = torch.tensor(adv_std_raw)
        model.tower_stats["adv_max_abs_raw"] = torch.tensor(adv_max_abs_raw)
        model.tower_stats["adv_mean_raw"] = torch.tensor(adv_mean_raw)
        model.tower_stats["logp_ratio_mean"] = reduce_mean_valid(logp_ratio)
        model.tower_stats["logp_ratio_max"] = torch.max(logp_ratio)
        model.tower_stats["grad_cosine_policy_value"] = _grad_cos_sim
        with torch.no_grad():
            if CYCLE_WEIGHT in train_batch:
                cw = train_batch[CYCLE_WEIGHT].float()
                model.tower_stats["cycle_weight_mean"] = cw.mean()
                model.tower_stats["cycle_weight_std"] = cw.std() if cw.numel() > 1 else torch.tensor(0.0)
            else:
                model.tower_stats["cycle_weight_mean"] = torch.tensor(1.0)
                model.tower_stats["cycle_weight_std"] = torch.tensor(0.0)

        return total_loss

    @override(PPOTorchPolicy)
    def extra_grad_process(self, local_optimizer, loss):
        return apply_grad_clipping(self, local_optimizer, loss)

    @override(PPOTorchPolicy)
    def stats_fn(self, train_batch: SampleBatch) -> Dict[str, TensorType]:
        """Extended stats function with diagnostic metrics."""
        base_stats = {
            "cur_kl_coeff": self.kl_coeff,
            "cur_lr": self.cur_lr,
            "total_loss": torch.mean(
                torch.stack(self.get_tower_stats("total_loss"))
            ),
            "policy_loss": torch.mean(
                torch.stack(self.get_tower_stats("mean_policy_loss"))
            ),
            "vf_loss": torch.mean(
                torch.stack(self.get_tower_stats("mean_vf_loss"))
            ),
            "vf_explained_var": torch.mean(
                torch.stack(self.get_tower_stats("vf_explained_var"))
            ),
            "kl": torch.mean(
                torch.stack(self.get_tower_stats("mean_kl_loss"))
            ),
            "entropy": torch.mean(
                torch.stack(self.get_tower_stats("mean_entropy"))
            ),
            "entropy_coeff": self.entropy_coeff,
        }
        
        # Add diagnostic stats
        try:
            base_stats["clip_fraction"] = torch.mean(
                torch.stack(self.get_tower_stats("clip_fraction"))
            )
            base_stats["adv_std_raw"] = torch.mean(
                torch.stack(self.get_tower_stats("adv_std_raw"))
            )
            base_stats["adv_max_abs_raw"] = torch.mean(
                torch.stack(self.get_tower_stats("adv_max_abs_raw"))
            )
            base_stats["adv_mean_raw"] = torch.mean(
                torch.stack(self.get_tower_stats("adv_mean_raw"))
            )
            base_stats["logp_ratio_mean"] = torch.mean(
                torch.stack(self.get_tower_stats("logp_ratio_mean"))
            )
            base_stats["logp_ratio_max"] = torch.max(
                torch.stack(self.get_tower_stats("logp_ratio_max"))
            )
            base_stats["grad_cosine_policy_value"] = torch.mean(
                torch.stack(self.get_tower_stats("grad_cosine_policy_value"))
            )
            base_stats["cycle_weight_mean"] = torch.mean(
                torch.stack(self.get_tower_stats("cycle_weight_mean"))
            )
            base_stats["cycle_weight_std"] = torch.mean(
                torch.stack(self.get_tower_stats("cycle_weight_std"))
            )
        except Exception:
            pass  # Diagnostic stats may not be available in all cases
        
        return convert_to_numpy(base_stats)


class MGMQPPOConfig(PPOConfig):
    """Extended PPO config that uses MGMQPPOTorchPolicy."""

    def get_default_policy_class(self, config):
        if config.get("framework") == "torch":
            return MGMQPPOTorchPolicy
        else:
            raise ValueError("Only torch framework is supported for MGMQ-PPO")


class MGMQPPO(PPO):
    """
    Custom PPO algorithm for MGMQ with:
    - Per-minibatch advantage normalization
    - Extended diagnostic logging
    """

    @classmethod
    def get_default_config(cls):
        return MGMQPPOConfig()

    @classmethod
    def get_default_policy_class(cls, config):
        if config.get("framework") == "torch":
            return MGMQPPOTorchPolicy
        else:
            raise ValueError("Only torch framework is supported for MGMQ-PPO")

    def save_checkpoint(self, checkpoint_dir: str):
        t0 = time.perf_counter()
        result = super().save_checkpoint(checkpoint_dir)
        dt = time.perf_counter() - t0
        it = int(getattr(self, "iteration", 0) or 0)
        self._last_checkpoint_time_s = float(dt)
        self._last_checkpoint_iter = it
        try:
            import json
            from pathlib import Path
            meta_path = Path(checkpoint_dir) / "checkpoint_meta.json"
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump({"training_iteration": it, "saved_at": time.time()}, f)
        except Exception:
            pass
        print(f"  💾 [timing] checkpoint (iter {it}): {dt:.2f}s")
        return result
