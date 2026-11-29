"""Running statistics for observation and reward normalization.

This module provides utilities for online normalization of observations and rewards
using running mean and standard deviation estimates.
"""

import numpy as np
from typing import Tuple, Optional


class RunningMeanStd:
    """Tracks the running mean and standard deviation of a data stream.
    
    Uses Welford's online algorithm for numerical stability.
    Reference: https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Welford's_online_algorithm
    
    This is commonly used in RL for:
    - Observation normalization: Normalize observations to have mean=0, std=1
    - Reward normalization: Normalize rewards for more stable value function learning
    
    Example:
        >>> rms = RunningMeanStd(shape=(4,))
        >>> for obs in observations:
        ...     rms.update(obs)
        ...     normalized_obs = (obs - rms.mean) / np.sqrt(rms.var + 1e-8)
    """
    
    def __init__(self, shape: Tuple[int, ...] = (), epsilon: float = 1e-4):
        """Initialize running statistics.
        
        Args:
            shape: Shape of the data (e.g., () for scalar, (4,) for 4D vector)
            epsilon: Small constant for numerical stability in variance
        """
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon  # Small value to avoid division by zero
        self._epsilon = epsilon
    
    def update(self, x: np.ndarray) -> None:
        """Update running statistics with new data.
        
        Uses Welford's online algorithm for numerical stability.
        
        Args:
            x: New data point(s). Can be a single sample or a batch.
               For batch, assumes first dimension is batch dimension.
        """
        x = np.asarray(x, dtype=np.float64)
        
        # Skip update if input contains NaN or Inf
        if np.any(np.isnan(x)) or np.any(np.isinf(x)):
            return
        
        # Handle batch updates
        if x.shape == self.mean.shape:
            # Single sample
            batch_mean = x
            batch_var = np.zeros_like(self.var)
            batch_count = 1
        else:
            # Batch of samples - compute batch statistics
            # Skip if batch is too small or has no variance
            if len(x) < 2:
                batch_mean = np.mean(x, axis=0) if len(x) > 0 else self.mean
                batch_var = np.zeros_like(self.var)
                batch_count = len(x)
            else:
                batch_mean = np.mean(x, axis=0)
                batch_var = np.var(x, axis=0)
                batch_count = x.shape[0]
        
        self._update_from_moments(batch_mean, batch_var, batch_count)
    
    def _update_from_moments(
        self, 
        batch_mean: np.ndarray, 
        batch_var: np.ndarray, 
        batch_count: int
    ) -> None:
        """Update statistics from batch moments using parallel algorithm.
        
        Reference: Chan et al. (1979) - Updating Formulae and a Pairwise Algorithm
        for Computing Sample Variances
        """
        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        
        # Update mean
        new_mean = self.mean + delta * batch_count / total_count
        
        # Update variance using parallel algorithm
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / total_count
        new_var = m2 / total_count
        
        self.mean = new_mean
        self.var = new_var
        self.count = total_count
    
    def normalize(self, x: np.ndarray, clip: Optional[float] = None) -> np.ndarray:
        """Normalize data using current running statistics.
        
        Args:
            x: Data to normalize
            clip: If provided, clip normalized values to [-clip, clip]
            
        Returns:
            Normalized data with approximately mean=0, std=1
        """
        x = np.asarray(x, dtype=np.float32)
        normalized = (x - self.mean.astype(np.float32)) / np.sqrt(self.var.astype(np.float32) + 1e-8)
        
        if clip is not None:
            normalized = np.clip(normalized, -clip, clip)
        
        return normalized
    
    def denormalize(self, x: np.ndarray) -> np.ndarray:
        """Denormalize data back to original scale.
        
        Args:
            x: Normalized data
            
        Returns:
            Data in original scale
        """
        x = np.asarray(x, dtype=np.float32)
        return x * np.sqrt(self.var.astype(np.float32) + 1e-8) + self.mean.astype(np.float32)
    
    def reset(self) -> None:
        """Reset statistics to initial state."""
        self.mean = np.zeros_like(self.mean)
        self.var = np.ones_like(self.var)
        self.count = self._epsilon
    
    def get_state(self) -> dict:
        """Get current state for JSON serialization.
        
        Returns:
            Dictionary containing mean, var, and count as JSON-serializable types
        """
        # Convert to JSON-serializable types
        if isinstance(self.mean, np.ndarray):
            if self.mean.shape == ():
                mean_val = float(self.mean)
            else:
                mean_val = self.mean.tolist()
        else:
            mean_val = float(self.mean)
        
        if isinstance(self.var, np.ndarray):
            if self.var.shape == ():
                var_val = float(self.var)
            else:
                var_val = self.var.tolist()
        else:
            var_val = float(self.var)
        
        return {
            "mean": mean_val,
            "var": var_val,
            "count": float(self.count)
        }
    
    def set_state(self, state: dict) -> None:
        """Restore state from serialized data.
        
        Args:
            state: Dictionary from get_state()
        """
        self.mean = np.array(state["mean"], dtype=np.float64)
        self.var = np.array(state["var"], dtype=np.float64)
        self.count = float(state["count"])


class RewardNormalizer:
    """Specialized normalizer for rewards with additional features.
    
    Features:
    - Running return normalization (optional)
    - Per-agent normalization support
    - Reward clipping
    
    This follows the approach used in OpenAI baselines and Stable-Baselines3.
    """
    
    def __init__(
        self, 
        gamma: float = 0.99,
        epsilon: float = 1e-8,
        clip: Optional[float] = 10.0,
        per_agent: bool = False,
        num_agents: int = 1
    ):
        """Initialize reward normalizer.
        
        Args:
            gamma: Discount factor for return normalization
            epsilon: Small constant for numerical stability
            clip: Clip normalized rewards to [-clip, clip]. None to disable.
            per_agent: If True, maintain separate statistics per agent
            num_agents: Number of agents (only used if per_agent=True)
        """
        self.gamma = gamma
        self.epsilon = epsilon
        self.clip = clip
        self.per_agent = per_agent
        
        if per_agent:
            self.rms = {i: RunningMeanStd(shape=()) for i in range(num_agents)}
            self.returns = {i: 0.0 for i in range(num_agents)}
        else:
            self.rms = RunningMeanStd(shape=())
            self.returns = 0.0
    
    def normalize(self, rewards: dict, dones: Optional[dict] = None) -> dict:
        """Normalize rewards using running statistics.
        
        Args:
            rewards: Dictionary mapping agent_id -> reward
            dones: Optional dictionary mapping agent_id -> done flag
            
        Returns:
            Dictionary of normalized rewards
        """
        normalized = {}
        
        if self.per_agent:
            for agent_id, reward in rewards.items():
                idx = list(rewards.keys()).index(agent_id)
                if idx in self.rms:
                    rms = self.rms[idx]
                else:
                    rms = self.rms[0]  # Fallback
                
                # Update statistics
                rms.update(np.array([reward]))
                
                # Normalize
                norm_reward = reward / np.sqrt(rms.var + self.epsilon)
                
                if self.clip is not None:
                    norm_reward = np.clip(norm_reward, -self.clip, self.clip)
                
                normalized[agent_id] = float(norm_reward)
        else:
            # Collect all rewards for batch update
            reward_values = np.array(list(rewards.values()), dtype=np.float64)
            
            # Update running statistics with batch
            self.rms.update(reward_values)
            
            # Normalize each reward using shared statistics
            for agent_id, reward in rewards.items():
                norm_reward = (reward - self.rms.mean) / np.sqrt(self.rms.var + self.epsilon)
                
                if self.clip is not None:
                    norm_reward = np.clip(norm_reward, -self.clip, self.clip)
                
                normalized[agent_id] = float(norm_reward)
        
        return normalized
    
    def reset(self) -> None:
        """Reset normalizer state."""
        if self.per_agent:
            for rms in self.rms.values():
                rms.reset()
            self.returns = {i: 0.0 for i in self.returns.keys()}
        else:
            self.rms.reset()
            self.returns = 0.0


class ReturnNormalizer:
    """Scale-only return-based reward normalizer (SB3 / OpenAI baselines style).

    Maintains a running estimate of the standard deviation of the *discounted
    return* and divides each reward by it:

        R_t = γ · R_{t-1} + r_t                       # per-agent return
        rms.update(R_t)                                # online RMS on returns
        r_normalized = r_t / sqrt(var(R) + ε)          # SCALE only — no shift

    Two design choices that make this network-agnostic:

    1. **Scale only, never shift.** Subtracting a mean from the reward is a
       constant offset on V(s); it cancels out of advantages (A = Q − V), so
       it has no effect on the policy gradient — but it inflates the value
       target scale and confuses the critic when policy quality changes.
       SB3 / Tianshou / CleanRL all do scale-only.

    2. **Normalize by std of the return, not the reward.** The critic predicts
       a return-shaped quantity, so this is what should have a controlled
       scale. Reward-stream variance is much smaller than return variance and
       under-normalizes the critic target.

    There is no warmup parameter and no freezing: the running estimate is
    update-only, and because we never subtract a (drifting) mean, it stays
    stable as the policy improves on any network size.
    """

    def __init__(
        self,
        gamma: float,
        epsilon: float = 1e-8,
        clip: Optional[float] = 10.0,
    ):
        if not 0.0 < gamma < 1.0:
            raise ValueError(f"gamma must be in (0, 1), got {gamma}")
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.clip = clip
        self.rms = RunningMeanStd(shape=())
        # Optional per-cycle-group return RMS (group 0 aliases ``self.rms``).
        self.rms_by_group: dict = {0: self.rms}
        # Per-agent discounted-return accumulator.
        self._returns: dict = {}

    def _rms_for(self, group) -> RunningMeanStd:
        if group is None:
            return self.rms
        group = int(group)
        if group not in self.rms_by_group:
            self.rms_by_group[group] = RunningMeanStd(shape=())
        return self.rms_by_group[group]

    def normalize(
        self,
        rewards: dict,
        dones: Optional[dict] = None,
        gammas: Optional[dict] = None,
        groups: Optional[dict] = None,
    ) -> dict:
        """Normalize a multi-agent reward dict in-place over one env step.

        Args:
            rewards: ``{agent_id: float}``
            dones:   optional ``{agent_id: bool}``; on done, the agent's
                     return accumulator is reset *after* the step's update
                     (SB3 convention).
            gammas:  optional ``{agent_id: γ_i}`` (SMDP discount per agent);
                     agents missing from it use ``self.gamma``.
            groups:  optional ``{agent_id: int}`` cycle group; each group keeps
                     its own return RMS. ``None`` → one shared RMS (legacy).
        """
        # 1) Advance per-agent returns and gather them for a single batch RMS update.
        return_batch: dict = {}
        per_agent_returns = {}
        for agent_id, reward in rewards.items():
            gamma = gammas.get(agent_id, self.gamma) if gammas else self.gamma
            r_acc = self._returns.get(agent_id, 0.0)
            r_acc = gamma * r_acc + float(reward)
            per_agent_returns[agent_id] = r_acc
            group = groups.get(agent_id) if groups else None
            return_batch.setdefault(group, []).append(r_acc)

        for group, batch in return_batch.items():
            self._rms_for(group).update(np.asarray(batch, dtype=np.float64))

        # 2) Scale rewards by sqrt(var(returns)). No mean subtraction.
        normalized: dict = {}
        for agent_id, reward in rewards.items():
            rms = self._rms_for(groups.get(agent_id) if groups else None)
            std = float(np.sqrt(rms.var + self.epsilon))
            scaled = float(reward) / std
            if self.clip is not None:
                scaled = float(np.clip(scaled, -self.clip, self.clip))
            normalized[agent_id] = scaled

        # 3) Persist accumulators; reset for agents whose episode ended.
        for agent_id, r_acc in per_agent_returns.items():
            done = bool(dones.get(agent_id, False)) if dones else False
            self._returns[agent_id] = 0.0 if done else r_acc

        return normalized

    def reset_returns(self) -> None:
        """Clear per-agent return accumulators (call on env reset)."""
        self._returns.clear()

    def get_state(self) -> dict:
        state = {
            "rms": self.rms.get_state(),
            "returns": dict(self._returns),
            "gamma": self.gamma,
            "clip": self.clip,
        }
        extra = {str(g): r.get_state() for g, r in self.rms_by_group.items() if g != 0}
        if extra:
            state["rms_by_group"] = extra
        return state

    def set_state(self, state: dict) -> None:
        if "rms" in state:
            self.rms.set_state(state["rms"])
        else:
            # Backwards-compat: a bare RunningMeanStd state dict.
            self.rms.set_state(state)
        # Old states only carry "rms": it becomes the default group 0.
        self.rms_by_group = {0: self.rms}
        for g, rms_state in (state.get("rms_by_group") or {}).items():
            self._rms_for(int(g)).set_state(rms_state)
        self._returns = dict(state.get("returns", {}))
