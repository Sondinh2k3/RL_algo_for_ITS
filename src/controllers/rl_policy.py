"""AI controller: the trained MGMQ-PPO policy (deterministic, ``explore=False``).

Only the policy is restored (``Policy.from_checkpoint``): no Ray cluster or
env-runners are started, so loading takes a few seconds and little memory.

The observation pipeline must match training, so the observation / action
settings of the checkpoint's ``mgmq_training_config.json`` are exposed as
``env_overrides`` (the inference script applies them to every controller so all
of them run on the same environment).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

from .base import Controller

# Environment keys that define the observation / action interface of a checkpoint.
POLICY_ENV_KEYS = (
    "action_mode",
    "green_time_step",
    "use_neighbor_obs",
    "max_neighbors",
    "window_size",
    "use_phase_standardizer",
    "compat_legacy",
    "green_time_norm",
    "aggregation",
    "init_green",
    "max_green",
    "min_green",
    "yellow_time",
    "per_ts_constraints",
)

_MODELS_REGISTERED = False


def register_custom_models() -> None:
    """Register the custom models / action distributions used in training (once)."""
    global _MODELS_REGISTERED
    if _MODELS_REGISTERED:
        return
    from ray.rllib.models import ModelCatalog

    from src.models.masked_dirichlet import register_masked_dirichlet
    from src.models.masked_multi_categorical import register_masked_multi_categorical
    from src.models.mgmq_model import LocalMGMQTorchModel, MGMQTorchModel
    from src.models.mlp_model import MLPTorchModel

    ModelCatalog.register_custom_model("mgmq_model", MGMQTorchModel)
    ModelCatalog.register_custom_model("local_mgmq_model", LocalMGMQTorchModel)
    ModelCatalog.register_custom_model("mlp_model", MLPTorchModel)
    register_masked_multi_categorical()
    register_masked_dirichlet()
    _MODELS_REGISTERED = True


def resolve_policy_dir(checkpoint: str, policy_id: str = "default_policy") -> Path:
    """Accept an algorithm checkpoint (``checkpoint_00000N``) or a policy directory."""
    path = Path(checkpoint).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    candidate = path / "policies" / policy_id
    if candidate.is_dir():
        return candidate
    if (path / "policy_state.pkl").exists():
        return path
    raise FileNotFoundError(f"no policy '{policy_id}' under {path}")


class RLPolicyController(Controller):
    name = "ai"

    def __init__(self, checkpoint: str, policy_id: str = "default_policy") -> None:
        super().__init__()
        from ray.rllib.policy.policy import Policy

        from src.config import load_training_config
        from src.evaluation.scenario_eval import make_policy_act_fn

        register_custom_models()
        self.checkpoint = str(Path(checkpoint).expanduser().resolve())
        policy_dir = resolve_policy_dir(self.checkpoint, policy_id)
        self.policy = Policy.from_checkpoint(str(policy_dir))
        self._act = make_policy_act_fn(self.policy)
        self.training_config: Optional[Dict[str, Any]] = load_training_config(self.checkpoint)

    @property
    def env_overrides(self) -> Dict[str, Any]:
        stored = (self.training_config or {}).get("env_config") or {}
        return {k: stored[k] for k in POLICY_ENV_KEYS if k in stored}

    def __call__(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        return self._act(obs)

    def describe(self) -> Dict[str, Any]:
        return {
            "controller": self.name,
            "checkpoint": os.path.relpath(self.checkpoint) if self.checkpoint else None,
            "experiment": (self.training_config or {}).get("experiment_name"),
        }
