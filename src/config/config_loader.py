"""
Configuration Loader for MGMQ-PPO.

This module provides utilities to load and merge configuration from YAML files.
Supports loading model_config.yml and simulation.yml files.

Author: Son Dinh
Date: 2025
"""

import yaml
import json
from pathlib import Path
from typing import Dict, Any, List, Optional

from src.environment.drl_algo.cycle_schedule import (
    normalize_cycle_config,
    validate_cycle_config,
)


def load_yaml_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from a YAML file.
    
    Args:
        config_path: Path to the YAML configuration file
        
    Returns:
        Dictionary containing the configuration
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def get_config_dir() -> Path:
    """Get the config directory path."""
    return Path(__file__).parent


def load_model_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load model configuration from model_config.yml.
    
    Args:
        config_path: Optional custom path. Default: src/config/model_config.yml
        
    Returns:
        Model configuration dictionary
    """
    if config_path is None:
        config_path = get_config_dir() / "model_config.yml"
    return load_yaml_config(str(config_path))


def load_simulation_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load simulation configuration from simulation.yml.
    
    Args:
        config_path: Optional custom path. Default: src/config/simulation.yml
        
    Returns:
        Simulation configuration dictionary
    """
    if config_path is None:
        config_path = get_config_dir() / "simulation.yml"
    return load_yaml_config(str(config_path))


def get_mgmq_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract MGMQ model configuration from loaded config.
    
    Args:
        config: Full configuration dictionary from model_config.yml
        
    Returns:
        MGMQ model configuration dictionary ready for model initialization
    """
    mgmq = config.get("mgmq", {})
    
    return {
        "gat_hidden_dim": mgmq.get("gat", {}).get("hidden_dim", 64),
        "gat_output_dim": mgmq.get("gat", {}).get("output_dim", 32),
        "gat_num_heads": mgmq.get("gat", {}).get("num_heads", 4),
        "graphsage_hidden_dim": mgmq.get("graphsage", {}).get("hidden_dim", 64),
        "gru_hidden_dim": mgmq.get("gru", {}).get("hidden_dim", 32),
        "policy_hidden_dims": mgmq.get("policy", {}).get("hidden_dims", [128, 64]),
        "value_hidden_dims": mgmq.get("value", {}).get("hidden_dims", [128, 64]),
        "dropout": mgmq.get("dropout", 0.3),
        "window_size": mgmq.get("history_length", 4),
        "obs_dim": mgmq.get("local_gnn", {}).get("obs_dim", 56),
        "max_neighbors": mgmq.get("local_gnn", {}).get("max_neighbors", 4),
        "vf_share_coeff": mgmq.get("vf_share_coeff", 1.0),
        "action_mode": mgmq.get("action_mode", "ratio"),
        "green_time_step": mgmq.get("green_time_step", 5),
    }


def get_ppo_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract network-agnostic PPO hyperparameters.

    Batch sizing and iteration count are NOT here — see ``get_scaling_config``;
    they are derived per-network from ``scaling`` + N_agents + episode length.
    """
    ppo = config.get("ppo", {})

    return {
        "learning_rate": ppo.get("learning_rate", 3e-4),
        "gamma": ppo.get("gamma", 0.99),
        "lambda_": ppo.get("lambda_", 0.95),
        "entropy_coeff": ppo.get("entropy_coeff", 0.01),
        "entropy_coeff_schedule": ppo.get("entropy_coeff_schedule", None),
        "clip_param": ppo.get("clip_param", 0.2),
        "kl_target": ppo.get("kl_target", 0.01),
        "kl_coeff_floor": ppo.get("kl_coeff_floor", 0.1),
        # Symmetric Δvalue clip (scale-free), not MSE clamp.
        "vf_clip_param": ppo.get("vf_clip_param", 0.2),
        "vf_loss_coeff": ppo.get("vf_loss_coeff", 0.5),
        "num_sgd_iter": ppo.get("num_sgd_iter", 6),
        "grad_clip": ppo.get("grad_clip", 1.0),
        "lr_schedule": ppo.get("lr_schedule", None),
        # v2 (§5.1): episodes per iteration with multi-scenario training (default 24).
        "episodes_per_iter": ppo.get("episodes_per_iter", 24),
        # Heterogeneous-cycle extensions (all off by default = legacy PPO).
        "smdp_discount": bool(ppo.get("smdp_discount", False)),
        "smdp_scale_lambda": bool(ppo.get("smdp_scale_lambda", False)),
        "time_weighted_loss": bool(ppo.get("time_weighted_loss", False)),
        "group_adv_norm": bool(ppo.get("group_adv_norm", False)),
        "group_reward_norm": bool(ppo.get("group_reward_norm", False)),
        "cycle_group_edges": list(ppo.get("cycle_group_edges", [80, 115])),
    }


def get_scaling_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract batch/iteration scaling knobs (used to derive batch & num_iter)."""
    scaling = config.get("scaling", {})
    return {
        "target_episodes_per_iter": scaling.get("target_episodes_per_iter", 8),
        "minibatch_per_iter": scaling.get("minibatch_per_iter", 4),
        "target_agent_steps": scaling.get("target_agent_steps", 5_000_000),
    }


def get_training_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract training settings.

    ``num_iterations`` and ``num_workers`` may be the literal string ``"auto"``,
    in which case the training script derives them at runtime from the scaling
    knobs and host CPU count.
    """
    training = config.get("training", {})

    return {
        "num_iterations": training.get("num_iterations", "auto"),
        "num_workers": training.get("num_workers", "auto"),
        "num_envs_per_worker": training.get("num_envs_per_worker", 1),
        "checkpoint_interval": training.get("checkpoint_interval", 20),
        "patience": training.get("patience", 50),
        "seed": training.get("seed", 42),
        "use_gpu": training.get("use_gpu", False),
        "output_dir": training.get("output_dir", "./results_mgmq"),
        # None keeps every checkpoint.
        "num_to_keep": training.get("num_to_keep", None),
        # v2: cap of num_iterations and early stopping counted in validations.
        "max_iterations": training.get("max_iterations", None),
        "early_stopping": dict(training.get("early_stopping") or {}),
    }


def get_reward_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract reward configuration from loaded config.
    
    Args:
        config: Full configuration dictionary from model_config.yml
        
    Returns:
        Reward configuration dictionary
    """
    reward = config.get("reward", {})
    
    reward_fn = reward.get("functions", ["queue", "throughput"])
    reward_weights = reward.get("weights", None)

    if reward_weights == "auto":
        reward_weights = None  # Trigger auto-compute below
    
    # Auto-compute equal weights if not provided
    if reward_weights is None and isinstance(reward_fn, list) and len(reward_fn) > 1:
        reward_weights = [1.0 / len(reward_fn)] * len(reward_fn)
    
    return {
        "reward_fn": reward_fn,
        "reward_weights": reward_weights,
    }


def get_cycle_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Return the normalised ``environment.cycle`` block.

    Without a ``cycle`` block the legacy single ``cycle_time`` is used for
    every intersection (``mode: fixed``), which reproduces the old behaviour.
    Raises ``ValueError`` on an inconsistent config.
    """
    env = config.get("environment", {}) or {}
    cycle_time = int(env.get("cycle_time", 90))
    raw = env.get("cycle")
    if raw is None:
        raw = {
            "mode": "fixed",
            "default": cycle_time,
            "reference": cycle_time,
            "max_retention_s": max(400, cycle_time),
        }
    cycle_cfg = normalize_cycle_config(raw, fallback_cycle=cycle_time)
    validate_cycle_config(cycle_cfg)
    # Both re-weight samples by cycle length; enabling both double-counts it.
    if cycle_cfg["random"].get("length_weighted") and (config.get("ppo") or {}).get("time_weighted_loss"):
        raise ValueError(
            "environment.cycle.random.length_weighted and ppo.time_weighted_loss must not both be "
            "true: each already compensates for short cycles emitting more samples."
        )
    return cycle_cfg


def build_cycle_override(
    base_cycle_config: Optional[Dict],
    cycle_mode: Optional[str] = None,
    cycle_default: Optional[int] = None,
    cycle_per_ts: Optional[str] = None,
) -> Optional[Dict]:
    """Apply --cycle-mode / --cycle-default / --cycle-per-ts on top of a cycle config.

    Returns ``None`` when no override was requested and there is no base config.
    """
    if cycle_mode is None and cycle_default is None and cycle_per_ts is None:
        return base_cycle_config
    cfg = dict(base_cycle_config or {})
    if cycle_mode is not None:
        cfg["mode"] = cycle_mode
    if cycle_default is not None:
        cfg["default"] = int(cycle_default)
    if cycle_per_ts is not None:
        cfg["per_ts"] = {str(k): int(v) for k, v in json.loads(cycle_per_ts).items()}
    largest = max([int(cfg.get("default") or 0), *cfg.get("per_ts", {}).values()] or [0])
    cfg["max_retention_s"] = max(float(cfg.get("max_retention_s", 400)), float(largest))
    cfg = normalize_cycle_config(cfg, fallback_cycle=int(cfg.get("default") or 90))
    validate_cycle_config(cfg)
    return cfg


def get_env_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract environment configuration from loaded config."""
    env = config.get("environment", {})
    rn = env.get("reward_norm", {})
    has_cycle_block = env.get("cycle") is not None
    max_green = env.get("max_green", 90)
    aggregation = dict(env.get("aggregation") or {})
    aggregation.setdefault("sampling_interval_s", 10)

    return {
        "num_seconds": env.get("num_seconds", 8000),
        "max_green": env.get("max_green", 90),
        "min_green": env.get("min_green", 5),
        "cycle_time": env.get("cycle_time", 90),
        "yellow_time": env.get("yellow_time", 3),
        "time_to_teleport": env.get("time_to_teleport", -1),
        "use_phase_standardizer": env.get("use_phase_standardizer", True),
        "action_mode": env.get("action_mode", "ratio"),
        "green_time_step": env.get("green_time_step", 5),
        "reward_norm_enabled": rn.get("enabled", True),
        "reward_norm_clip": rn.get("clip", 10.0),
        # Heterogeneous cycles
        "cycle_config": get_cycle_config(config),
        "per_ts_constraints": dict(env.get("per_ts_constraints") or {}),
        "green_time_norm": env.get("green_time_norm", max_green),
        "aggregation": aggregation,
        # An old YAML (no `cycle` block) must behave exactly as before.
        "compat_legacy": bool(env.get("compat_legacy", not has_cycle_block)),
        "init_green": env.get("init_green", "equal"),
        "fixed_plan": env.get("fixed_plan", None),
    }


def get_network_config(config: Dict[str, Any], project_root: Optional[Path] = None) -> Dict[str, Any]:
    """
    Extract network configuration from loaded config.
    
    Args:
        config: Full configuration dictionary from model_config.yml
        project_root: Project root directory for resolving relative paths.
                     If None, paths are returned as-is.
        
    Returns:
        Network configuration dictionary with resolved paths
    """
    network = config.get("network", {})
    
    network_name = network.get("name", "grid4x4")
    base_path = network.get("base_path")
    
    # Resolve base_path
    if base_path is None:
        if project_root:
            base_path = project_root / "network" / network_name
        else:
            base_path = Path("network") / network_name
    else:
        base_path = Path(base_path)
        if project_root and not base_path.is_absolute():
            base_path = project_root / base_path
    
    # Resolve net_file
    net_file = network.get("net_file", f"{network_name}.net.xml")
    if not Path(net_file).is_absolute():
        net_file = str(base_path / net_file)
    
    # Resolve route_files - can be a list or single string
    route_files_config = network.get("route_files", [f"{network_name}.rou.xml"])
    if isinstance(route_files_config, str):
        route_files_config = [route_files_config]
    
    route_files = []
    for rf in route_files_config:
        if not Path(rf).is_absolute():
            rf_path = base_path / rf
            if rf_path.exists():
                route_files.append(str(rf_path))
        else:
            if Path(rf).exists():
                route_files.append(rf)
    
    # If no route files found, use default
    if not route_files:
        default_route = base_path / f"{network_name}.rou.xml"
        route_files = [str(default_route)]
    
    # Join route files with comma for SUMO
    route_file = ",".join(route_files)
    
    # Resolve detector_file
    detector_file = network.get("detector_file", "detector.add.xml")
    if not Path(detector_file).is_absolute():
        detector_file = str(base_path / detector_file)
    
    # Resolve intersection_config
    intersection_config = network.get("intersection_config", "intersection_config.json")
    if not Path(intersection_config).is_absolute():
        intersection_config_path = base_path / intersection_config
        intersection_config = str(intersection_config_path) if intersection_config_path.exists() else None
    
    return {
        "network_name": network_name,
        "base_path": str(base_path),
        "net_file": net_file,
        "route_file": route_file,
        "detector_file": detector_file,
        "intersection_config": intersection_config,
    }


# ============================================================================
# SUMO command line shared by train / eval / baseline / scenario tools
# ============================================================================

DEFAULT_SUMO_OPTS = (
    "--step-length 1 "
    "--lateral-resolution 0.5 "
    "--ignore-route-errors "
    "--tls.actuated.jam-threshold 30 "
    "--no-internal-links true "
    "--device.rerouting.adaptation-steps 18 "
    "--device.rerouting.adaptation-interval 10"
)


SUMO_DEFAULTS: Dict[str, Any] = {
    "step_length": 1,
    "lateral_resolution": 0.5,
    "internal_links": False,        # False → --no-internal-links true (the historical setting)
    "time_to_teleport": None,       # None → environment.time_to_teleport
    "ignore_route_errors": True,
    "extra_args": (
        "--tls.actuated.jam-threshold 30 "
        "--device.rerouting.adaptation-steps 18 "
        "--device.rerouting.adaptation-interval 10"
    ),
}


def get_sumo_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Normalised ``sumo:`` block (defaults reproduce the historical command line).

    ``time_to_teleport`` is resolved here: ``sumo.time_to_teleport`` when set,
    else ``environment.time_to_teleport``. Every place that starts SUMO (train,
    validation, eval, baseline, scenario pipeline) must use this value.
    """
    cfg = dict(SUMO_DEFAULTS)
    cfg.update({k: v for k, v in ((config or {}).get("sumo") or {}).items()})
    unknown = set(cfg) - set(SUMO_DEFAULTS)
    if unknown:
        raise ValueError(f"sumo: unknown key(s) {sorted(unknown)}; allowed: {sorted(SUMO_DEFAULTS)}")
    if cfg["time_to_teleport"] is None:
        cfg["time_to_teleport"] = ((config or {}).get("environment") or {}).get("time_to_teleport", -1)
    cfg["time_to_teleport"] = int(cfg["time_to_teleport"])
    cfg["internal_links"] = bool(cfg["internal_links"])
    cfg["ignore_route_errors"] = bool(cfg["ignore_route_errors"])
    cfg["extra_args"] = str(cfg.get("extra_args") or "").strip()
    return cfg


def _fmt_num(v: Any) -> str:
    f = float(v)
    return str(int(f)) if f.is_integer() else repr(f)


def build_sumo_args(sumo_cfg: Optional[Dict[str, Any]], detector_file: Optional[str] = None) -> str:
    """``additional_sumo_cmd`` string shared by train / val / eval / baseline / scenario pipeline.

    The defaults (``SUMO_DEFAULTS``) give exactly the historical string
    ``DEFAULT_SUMO_OPTS``. ``--time-to-teleport`` is NOT part of it: the
    simulator passes it separately (``time_to_teleport`` env argument).
    """
    cfg = dict(SUMO_DEFAULTS)
    cfg.update(sumo_cfg or {})
    parts = [
        "--step-length", _fmt_num(cfg["step_length"]),
        "--lateral-resolution", _fmt_num(cfg["lateral_resolution"]),
    ]
    if cfg.get("ignore_route_errors", True):
        parts.append("--ignore-route-errors")
    extra = str(cfg.get("extra_args") or "").split()
    # Keep the historical order: jam-threshold, then --no-internal-links, then rerouting.
    head, tail = extra, []
    if "--tls.actuated.jam-threshold" in extra:
        i = extra.index("--tls.actuated.jam-threshold")
        head, tail = extra[: i + 2], extra[i + 2:]
    parts += head
    if not cfg.get("internal_links", False):
        parts += ["--no-internal-links", "true"]
    parts += tail
    s = " ".join(parts)
    if detector_file and Path(detector_file).exists():
        s = f"-a {detector_file} {s}"
    return s


def build_additional_sumo_cmd(detector_file: Optional[str], sumo_cfg: Optional[Dict[str, Any]] = None) -> str:
    """``additional_sumo_cmd`` used by training (detector file first when it exists)."""
    return build_sumo_args(sumo_cfg, detector_file)


# ============================================================================
# Episode start / end (scenario pipeline v2)
# ============================================================================

WARMUP_DEFAULTS: Dict[str, Any] = {
    "enabled": False,
    "train_s": [0, 900],     # drawn uniformly per training episode
    "eval_s": 300,           # fixed for validation, eval and the fixed-time baseline
    "controller": "native",  # the network's own programs run during warm-up
}

GRIDLOCK_DEFAULTS: Dict[str, Any] = {"enabled": False, "no_arrival_s": 600, "min_vehicles": 50}


def get_warmup_config(config: Dict[str, Any]) -> Dict[str, Any]:
    raw = ((config or {}).get("environment") or {}).get("warmup") or {}
    cfg = dict(WARMUP_DEFAULTS)
    cfg.update(raw)
    cfg["enabled"] = bool(cfg["enabled"])
    lo, hi = (list(cfg["train_s"]) + [None, None])[:2] if isinstance(cfg["train_s"], (list, tuple)) else (cfg["train_s"], cfg["train_s"])
    hi = lo if hi is None else hi
    lo, hi = int(lo), int(hi)
    if lo < 0 or hi < lo:
        raise ValueError(f"environment.warmup.train_s must be [lo, hi] with 0 <= lo <= hi, got {cfg['train_s']}")
    cfg["train_s"] = [lo, hi]
    cfg["eval_s"] = int(cfg["eval_s"])
    if cfg["eval_s"] < 0:
        raise ValueError("environment.warmup.eval_s must be >= 0")
    if cfg["controller"] != "native":
        raise ValueError("environment.warmup.controller: only 'native' is supported")
    return cfg


def get_gridlock_config(config: Dict[str, Any]) -> Dict[str, Any]:
    raw = ((config or {}).get("environment") or {}).get("gridlock_truncate") or {}
    cfg = dict(GRIDLOCK_DEFAULTS)
    cfg.update(raw)
    cfg["enabled"] = bool(cfg["enabled"])
    cfg["no_arrival_s"] = int(cfg["no_arrival_s"])
    cfg["min_vehicles"] = int(cfg["min_vehicles"])
    return cfg


def fraction_schedule_to_timesteps(schedule: Optional[List], total_timesteps: int) -> Optional[List[List[float]]]:
    """``[[fraction, value], ...]`` (fraction of the run in [0, 1]) → RLlib ``[[timestep, value], ...]``.

    RLlib's old-stack ``lr_schedule`` / ``entropy_coeff_schedule`` are piecewise-linear
    in the global timestep (agent steps sampled with ``count_steps_by="agent_steps"``),
    so ``timestep = fraction × num_iterations × train_batch_size``.
    """
    if not schedule:
        return None
    out = []
    for item in schedule:
        frac, value = float(item[0]), float(item[1])
        if not 0.0 <= frac <= 1.0:
            raise ValueError(f"schedule fractions must be in [0, 1], got {frac}")
        out.append([int(round(frac * int(total_timesteps))), value])
    if out[0][0] != 0:
        out.insert(0, [0, out[0][1]])
    for a, b in zip(out, out[1:]):
        if b[0] < a[0]:
            raise ValueError(f"schedule fractions must be non-decreasing: {schedule}")
    return out


# ============================================================================
# Multi-scenario training (domain randomisation over demand files)
# ============================================================================

SCENARIO_SAMPLING_MODES = ("uniform", "by_family", "round_robin", "by_regime", "plr")
SUMO_SEED_MODES = ("per_episode", "fixed", "random")
SCENARIO_GROUP_KEYS = ("none", "level", "regime")
VAL_MODES = ("rotating", "full", "legacy")

VAL_DEFAULTS: Dict[str, Any] = {
    "mode": "rotating",             # rotating | full | legacy
    "runs_per_eval": 16,            # stratified runs per eval in rotating mode (4/regime)
    "window": 3,                    # rolling window of recent evals for selection_score
    "seeds": 3,                     # fixed SUMO seed count (3 -> [42, 43, 44]) or explicit list
    "per_regime": 6,                # scenarios per regime from val_split (6 × 4 = 24)
    "gain_clip": 0.5,               # clip per-run gain to [-gain_clip, +gain_clip]
    "rng_seed": 42,                 # reproducible RNG seed for rotating sampling
}

SCENARIO_DEFAULTS: Dict[str, Any] = {
    "enabled": False,
    "manifest": "scenarios/manifest.json",
    "vtype_files": None,            # default: [<network>.rou.xml]
    "train_split": "train",
    "val_split": "val",
    "sampling": "uniform",
    "family_weights": {},
    "include_base_prob": 0.0,
    "sumo_seed_mode": "per_episode",
    "fixed_sumo_seed": None,        # None → the manifest's ft_sumo_seed
    "group_key": "none",            # 5.7: group reward/advantage normalisation key
    "val_every": 10,                # periodic validation (iterations); 0 disables it
    "val_workers": None,            # None → every training worker
    "val": dict(VAL_DEFAULTS),      # rotating/full validation & baseline cache settings
    "log": True,                    # print one "[Scenario] ..." line per episode
    # v2 (scenario pipeline v2, HUONG_DAN_KICH_BAN_V2_TONG_QUAT.md §3)
    "regime_weights": {"free": 0.15, "moderate": 0.30, "heavy": 0.35, "oversat": 0.20},
    "plr": {"lambda_stale": 0.3, "beta": 0.3, "regime_floor": 0.10, "history": 16},
    "val_seeds": None,              # legacy: None → the seeds stored in the manifest (ft_by_seed)
    "val_ids": None,                # legacy: None → every passed scenario of val_split; else only these ids
}


def resolve_val_seeds(seeds_cfg: Any, base_seed: int = 42) -> List[int]:
    """Resolve ``val.seeds``: int *n* → ``[42, 43, ..., 42+n-1]``, list → ``[int(s), ...]``."""
    if seeds_cfg is None:
        return [base_seed, base_seed + 1, base_seed + 2]
    if isinstance(seeds_cfg, int) and not isinstance(seeds_cfg, bool):
        n = int(seeds_cfg)
        if n < 1:
            raise ValueError(f"val.seeds count must be >= 1, got {n}")
        return [base_seed + i for i in range(n)]
    if isinstance(seeds_cfg, (list, tuple)):
        out = [int(s) for s in seeds_cfg]
        if not out:
            raise ValueError("val.seeds list must be non-empty")
        return out
    raise ValueError(f"val.seeds must be an int or list of ints, got {seeds_cfg!r}")


def get_scenario_config(config: Dict[str, Any], project_root: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Normalised ``network.scenarios`` block with absolute paths, or ``None`` when disabled.

    Only settings are returned; the manifest is read by :func:`load_scenario_pool`.
    Raises ``ValueError`` on an invalid value and ``FileNotFoundError`` when the
    manifest or a vType file is missing.
    """
    raw = (config.get("network", {}) or {}).get("scenarios")
    if not raw or not raw.get("enabled", False):
        return None
    cfg = dict(SCENARIO_DEFAULTS)
    cfg.update(raw)
    cfg["enabled"] = True
    if cfg["sampling"] not in SCENARIO_SAMPLING_MODES:
        raise ValueError(f"network.scenarios.sampling must be one of {SCENARIO_SAMPLING_MODES}, got {cfg['sampling']!r}")
    if cfg["sumo_seed_mode"] not in SUMO_SEED_MODES:
        raise ValueError(f"network.scenarios.sumo_seed_mode must be one of {SUMO_SEED_MODES}, got {cfg['sumo_seed_mode']!r}")
    if str(cfg["group_key"]) not in SCENARIO_GROUP_KEYS:
        raise ValueError(f"network.scenarios.group_key must be one of {SCENARIO_GROUP_KEYS}, got {cfg['group_key']!r}")
    cfg["group_key"] = str(cfg["group_key"])
    p = float(cfg["include_base_prob"] or 0.0)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"network.scenarios.include_base_prob must be in [0, 1], got {p}")
    cfg["include_base_prob"] = p
    cfg["family_weights"] = {str(k): float(v) for k, v in (cfg.get("family_weights") or {}).items()}
    cfg["regime_weights"] = {str(k): float(v) for k, v in (cfg.get("regime_weights") or {}).items()}
    if any(v < 0 for v in cfg["regime_weights"].values()):
        raise ValueError("network.scenarios.regime_weights must be >= 0")
    plr = dict(SCENARIO_DEFAULTS["plr"])
    plr.update(cfg.get("plr") or {})
    if not 0.0 <= float(plr["lambda_stale"]) <= 1.0 or float(plr["beta"]) <= 0:
        raise ValueError("network.scenarios.plr: lambda_stale in [0, 1] and beta > 0 required")
    cfg["plr"] = plr
    cfg["val_every"] = int(cfg.get("val_every") or 0)

    val_cfg = dict(VAL_DEFAULTS)
    val_cfg.update(raw.get("val") or {})
    val_cfg["mode"] = str(val_cfg.get("mode") or "rotating")
    if val_cfg["mode"] not in VAL_MODES:
        raise ValueError(f"network.scenarios.val.mode must be one of {VAL_MODES}, got {val_cfg['mode']!r}")
    val_cfg["runs_per_eval"] = int(val_cfg["runs_per_eval"])
    if val_cfg["runs_per_eval"] < 1:
        raise ValueError(f"network.scenarios.val.runs_per_eval must be >= 1, got {val_cfg['runs_per_eval']}")
    val_cfg["window"] = int(val_cfg["window"])
    if val_cfg["window"] < 1:
        raise ValueError(f"network.scenarios.val.window must be >= 1, got {val_cfg['window']}")
    val_cfg["per_regime"] = int(val_cfg["per_regime"])
    if val_cfg["per_regime"] < 1:
        raise ValueError(f"network.scenarios.val.per_regime must be >= 1, got {val_cfg['per_regime']}")
    val_cfg["gain_clip"] = float(val_cfg["gain_clip"]) if val_cfg.get("gain_clip") is not None else None
    val_cfg["rng_seed"] = int(val_cfg.get("rng_seed", 42))
    val_cfg["seed_list"] = resolve_val_seeds(val_cfg.get("seeds"))
    cfg["val"] = val_cfg

    net_cfg = get_network_config(config, project_root)
    base = Path(net_cfg["base_path"])
    manifest = Path(cfg["manifest"])
    if not manifest.is_absolute():
        manifest = base / manifest
    if not manifest.exists():
        raise FileNotFoundError(
            f"Scenario manifest not found: {manifest}. Generate it with "
            f"`python scripts/build_scenarios.py --network {net_cfg['network_name']}` (v2) or "
            f"`python scripts/generate_scenarios.py --network {net_cfg['network_name']}` (v1) "
            f"or set network.scenarios.enabled: false."
        )
    cfg["manifest"] = str(manifest)
    cfg["network_dir"] = str(base)
    vtype_files = cfg.get("vtype_files") or [f"{net_cfg['network_name']}.rou.xml"]
    resolved = []
    for vf in vtype_files:
        vp = Path(vf) if Path(vf).is_absolute() else base / vf
        if not vp.exists():
            raise FileNotFoundError(f"network.scenarios.vtype_files: {vp} does not exist")
        resolved.append(str(vp))
    cfg["vtype_files"] = resolved
    return cfg


def load_scenario_manifest(manifest_path: str) -> Dict[str, Any]:
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    if "scenarios" not in manifest:
        raise ValueError(f"{manifest_path} has no 'scenarios' list")
    return manifest


def _pool_entry(rec: Dict[str, Any], base_dir: Path, manifest: Dict[str, Any]) -> Dict[str, Any]:
    files = rec.get("files") or [rec["file"]]
    abs_files = []
    for f in files:
        fp = Path(f) if Path(f).is_absolute() else base_dir / f
        if not fp.exists():
            raise FileNotFoundError(
                f"Scenario {rec.get('split')}/{rec['id']}: file {fp} listed in the manifest does not exist"
            )
        abs_files.append(str(fp))
    validation = rec.get("validation") or {}
    v2 = int(manifest.get("schema_version") or 1) >= 2
    if v2:
        regime_actual = rec.get("regime_actual") or regime_from_level(rec.get("rho"))
        ft_by_seed = [dict(x) for x in (rec.get("ft_by_seed") or [])]
        first = ft_by_seed[0] if ft_by_seed else {}
        ft_rtw = first.get("rtw", validation.get("ft_rtw"))
        ft_seed = first.get("seed", rec.get("ft_sumo_seed", manifest.get("ft_sumo_seed")))
    else:
        # v1 manifest: no regime label; derive it from the demand level (≈ ρ, L_max = 1).
        regime_actual = rec.get("regime_actual") or regime_from_level(rec.get("level"))
        ft_rtw = validation.get("ft_raw_reward_tw")
        ft_seed = rec.get("ft_sumo_seed", manifest.get("ft_sumo_seed"))
        ft_by_seed = [{"seed": ft_seed, "rtw": ft_rtw}] if ft_rtw is not None and ft_seed is not None else []
    meta = {
        "split": rec.get("split"),
        "level": rec.get("level", rec.get("rho")),
        "level_name": rec.get("level_name"),
        "profile": rec.get("profile"),
        "skew": rec.get("skew", rec.get("spatial")),
        "spatial": rec.get("spatial", rec.get("skew")),
        "rho": rec.get("rho"),
        "regime_intended": rec.get("regime_intended"),
        "regime_actual": regime_actual,
        "seed": rec.get("seed", rec.get("scenario_seed")),
        "overload": bool(rec.get("overload", False)),
        "ft_raw_reward_tw": ft_rtw,
        "ft_sumo_seed": ft_seed,
        "ft_by_seed": ft_by_seed,
        "warmup_s": rec.get("warmup_s", manifest.get("warmup_eval_s")),
    }
    return {"id": rec["id"], "family": rec.get("family", rec["id"]), "files": abs_files, "meta": meta}


# Regime names in a fixed order: their index is the group id of group_reward_norm /
# group_adv_norm (same on every worker). Unknown names map to len(REGIMES).
REGIMES = ("free", "moderate", "heavy", "oversat")
REGIME_RHO_EDGES = (0.55, 0.85, 1.05)  # free < 0.55 ≤ moderate < 0.85 ≤ heavy < 1.05 ≤ oversat


def regime_from_level(level: Any) -> Optional[str]:
    """Regime of a v1 scenario from its demand level (multiple of a base flow ≈ capacity)."""
    if level is None:
        return None
    x = float(level)
    names = REGIMES
    for edge, name in zip(REGIME_RHO_EDGES, names):
        if x < edge - 1e-9:
            return name
    return names[-1]


def scenario_usable(rec: Dict[str, Any], manifest: Dict[str, Any]) -> bool:
    """v2: ``status == "ok"``; v1: ``validation.passed``."""
    if int(manifest.get("schema_version") or 1) >= 2:
        return rec.get("status") == "ok"
    return bool((rec.get("validation") or {}).get("passed", False))


def load_scenario_pool(
    scenario_cfg: Dict[str, Any],
    split: str,
    include_failed: bool = False,
    ids: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Scenarios of ``split`` (``"all"`` for every split) as JSON-serialisable pool entries.

    Only ``validation.passed == true`` entries are kept unless ``include_failed``.
    ``ids`` restricts the pool to these scenario ids (error if one is unknown).
    """
    manifest = load_scenario_manifest(scenario_cfg["manifest"])
    base_dir = Path(scenario_cfg.get("network_dir") or Path(scenario_cfg["manifest"]).parent.parent)
    pool, skipped = [], []
    for rec in manifest["scenarios"]:
        if split != "all" and rec.get("split") != split:
            continue
        if ids is not None and rec["id"] not in ids:
            continue
        passed = scenario_usable(rec, manifest)
        if not passed and not include_failed:
            skipped.append(rec["id"])
            continue
        pool.append(_pool_entry(rec, base_dir, manifest))
    if ids is not None:
        missing = sorted(set(ids) - {p["id"] for p in pool})
        if missing:
            raise ValueError(f"Unknown or not-passed scenario ids in split {split!r}: {missing}")
    if skipped:
        print(f"[scenarios] {len(skipped)} scenario(s) of split {split!r} skipped (not usable: v1 validation.passed=false / v2 status!=ok)")
    if not pool:
        raise ValueError(f"No usable scenario in split {split!r} of {scenario_cfg['manifest']}")
    return pool


def select_stratified_val_pool(
    scenario_cfg: Dict[str, Any],
    per_regime: int = 6,
    regimes: tuple = REGIMES,
    split: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Select a fixed stratified validation pool: ``per_regime`` scenarios per regime from ``val_split``.

    Deterministic (sorted by scenario id within each regime). If a regime has fewer
    than ``per_regime`` usable scenarios, logs a clear warning and takes all available.
    """
    target_split = split or scenario_cfg.get("val_split", "val")
    full_pool = load_scenario_pool(scenario_cfg, target_split)
    by_regime: Dict[str, List[Dict[str, Any]]] = {r: [] for r in regimes}
    extra_regimes: Dict[str, List[Dict[str, Any]]] = {}
    for entry in full_pool:
        reg = (entry.get("meta") or {}).get("regime_actual") or "unknown"
        if reg in by_regime:
            by_regime[reg].append(entry)
        else:
            extra_regimes.setdefault(reg, []).append(entry)

    selected: List[Dict[str, Any]] = []
    shortfalls = []
    for reg in regimes:
        avail = sorted(by_regime[reg], key=lambda x: str(x["id"]))
        take = avail[:per_regime]
        if len(take) < per_regime:
            shortfalls.append((reg, len(take), per_regime))
        selected.extend(take)
    if not selected and extra_regimes:
        for reg in sorted(extra_regimes):
            avail = sorted(extra_regimes[reg], key=lambda x: str(x["id"]))
            selected.extend(avail[:per_regime])
    if shortfalls:
        msg = ", ".join(f"{r}: {got}/{want}" for r, got, want in shortfalls)
        print(f"⚠ [val_pool] Split '{target_split}' has fewer than {per_regime} usable scenarios in some regimes "
              f"({msg}); taking all available (total {len(selected)} scenarios).")
    return selected


def load_base_scenario(scenario_cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The original demand file (``real_base``) as a pool entry, if the manifest has one."""
    manifest = load_scenario_manifest(scenario_cfg["manifest"])
    rec = manifest.get("base")
    if not rec:
        return None
    base_dir = Path(scenario_cfg.get("network_dir") or Path(scenario_cfg["manifest"]).parent.parent)
    rec = {**rec, "split": rec.get("split", "base")}
    return _pool_entry(rec, base_dir, manifest)


def get_manifest_ft_signature(scenario_cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return load_scenario_manifest(scenario_cfg["manifest"]).get("ft_reward_config")


def check_ft_signature(scenario_cfg: Dict[str, Any], env_config: Dict[str, Any]) -> List[str]:
    """Differences between the config the manifest's ft rewards were computed with and ``env_config``."""
    sig = get_manifest_ft_signature(scenario_cfg) or {}
    diffs = []
    # num_seconds is not compared: validation always runs the manifest's episode length.
    for key, env_key in (("reward_fn", "reward_fn"), ("reward_weights", "reward_weights"),
                         ("time_to_teleport", "time_to_teleport")):
        if key not in sig:
            continue
        a, b = sig[key], env_config.get(env_key)
        if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
            a = [x for x in (a or [])] if not isinstance(a, str) else [a]
            b = [x for x in (b or [])] if not isinstance(b, str) else [b]
            same = len(a) == len(b) and all(
                (abs(float(x) - float(y)) < 1e-9) if isinstance(x, (int, float)) else x == y
                for x, y in zip(a, b)
            )
        else:
            same = a == b
        if not same:
            diffs.append(f"{key}: manifest={sig[key]!r} vs run={env_config.get(env_key)!r}")
    return diffs


def summarize_pool(pool: List[Dict[str, Any]]) -> Dict[str, int]:
    """``{family_axis_value: count}`` for printing (levels, profiles, skews)."""
    out: Dict[str, int] = {}
    for p in pool:
        m = p.get("meta") or {}
        for axis in ("regime_actual", "level_name", "profile", "skew"):
            if m.get(axis) is None:
                continue
            key = f"{axis}={m.get(axis)}"
            out[key] = out.get(key, 0) + 1
    return out


def is_local_gnn_enabled(config: Dict[str, Any]) -> bool:
    """
    Check if Local GNN mode is enabled.
    
    Args:
        config: Full configuration dictionary from model_config.yml
        
    Returns:
        True if local GNN is enabled
    """
    return config.get("mgmq", {}).get("local_gnn", {}).get("enabled", False)


def get_history_length(config: Dict[str, Any]) -> int:
    """
    Get history length (window size) from config.
    
    Args:
        config: Full configuration dictionary from model_config.yml
        
    Returns:
        History length value
    """
    return config.get("mgmq", {}).get("history_length", 4)


def load_training_config(checkpoint_path: str) -> Optional[Dict[str, Any]]:
    """
    Load training configuration from the experiment directory.
    
    Args:
        checkpoint_path: Path to the checkpoint
        
    Returns:
        Training configuration dict or None if not found
    """
    try:
        checkpoint_dir = Path(checkpoint_path)
        
        # Add support for simple string paths that might handle PyArrow paths
        if not checkpoint_dir.exists():
            print(f"⚠ Warning: Checkpoint path does not exist: {checkpoint_path}")
            return None
        
        # Try to find mgmq_training_config.json in parent directories
        search_dirs = [
            checkpoint_dir.parent,  # checkpoint parent
            checkpoint_dir.parent.parent,  # experiment dir
            checkpoint_dir.parent.parent.parent,  # results dir
        ]
        
        for search_dir in search_dirs:
            config_file = search_dir / "mgmq_training_config.json"
            if config_file.exists():
                print(f"✓ Found training config: {config_file}")
                with open(config_file, "r") as f:
                    return json.load(f)
        
        # Also try to find in the checkpoint directory itself
        for parent in checkpoint_dir.parents:
            config_file = parent / "mgmq_training_config.json"
            if config_file.exists():
                print(f"✓ Found training config: {config_file}")
                with open(config_file, "r") as f:
                    return json.load(f)
        
        # Fallback: Try to load from params.json (RLlib default checkpoint config)
        params_file = checkpoint_dir.parent / "params.json"
        if params_file.exists():
            print(f"✓ Found RLlib params.json: {params_file}")
            with open(params_file, "r") as f:
                full_config = json.load(f)
                # Extract env_config from params.json
                if "env_config" in full_config:
                    # Also try to retrieve network name if possible
                    result = {"env_config": full_config["env_config"]}
                    
                    # Try to infer network name from path
                    path_str = str(checkpoint_path)
                    for net in ["grid4x4", "4x4loop", "zurich", "PhuQuoc"]:
                        if net in path_str:
                            result["network_name"] = net
                            break
                            
                    return result
        
        print("⚠ Warning: Training config not found")
        return None
        
    except Exception as e:
        print(f"⚠ Error loading training config: {e}")
        return None
