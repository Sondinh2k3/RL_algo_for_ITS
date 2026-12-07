"""Fixed-time reference reward of a demand file, computed with the RL environment.

``ft_raw_reward_tw`` is the time-weighted raw reward (Σ r_i·C_i / num_seconds /
N_agents, the same quantity as ``raw_reward_time_weighted`` during training) that
the network's own signal programs obtain on a demand file. It is the denominator
of the "gain vs fixed-time" metric used for checkpoint selection, so it MUST be
computed with the environment's reward functions and the native cycles.

The same SUMO run also writes ``--statistic-output`` / ``--log`` so the demand
quality counters (insertion ratio, teleports, *not allowed* warnings, ...) come
from exactly the simulation the agent will see.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    DEFAULT_SUMO_OPTS,
    build_cycle_override,
    build_sumo_args,
    get_env_config,
    get_gridlock_config,
    get_mgmq_config,
    get_network_config,
    get_reward_config,
    get_sumo_config,
    get_warmup_config,
)
from tools.demand_common import parse_sumo_outputs, sumo_output_args  # noqa: E402


def ft_reward_signature(yaml_config: Dict[str, Any]) -> Dict[str, Any]:
    """The config values ``ft_raw_reward_tw`` depends on (stored in the manifest)."""
    env = get_env_config(yaml_config)
    rew = get_reward_config(yaml_config)
    sumo = get_sumo_config(yaml_config)
    sig = {
        "reward_fn": list(rew["reward_fn"]) if isinstance(rew["reward_fn"], (list, tuple)) else rew["reward_fn"],
        "reward_weights": list(rew["reward_weights"]) if rew["reward_weights"] is not None else None,
        "num_seconds": int(env["num_seconds"]),
        "time_to_teleport": int(sumo["time_to_teleport"]),
        "cycle_mode": "native",
    }
    # v2 settings are only recorded when they differ from the historical ones, so a
    # v1 manifest's signature (and its cache) is unchanged.
    args = build_sumo_args(sumo)
    if args != DEFAULT_SUMO_OPTS:
        sig["sumo_args"] = args
    warm = get_warmup_config(yaml_config)
    if warm["enabled"]:
        sig["warmup_eval_s"] = int(warm["eval_s"])
    return sig


def fixed_time_env_kwargs(
    yaml_config: Dict[str, Any],
    route_files: Sequence[str],
    sumo_seed: int,
    extra_sumo_args: Sequence[str] = (),
    warmup_s: Optional[int] = None,
    num_seconds: Optional[int] = None,
) -> Dict[str, Any]:
    """SumoEnvironment kwargs of the fixed-time baseline (native cycles, raw rewards).

    SUMO options come from the YAML ``sumo:`` block (:func:`build_sumo_args`), the
    warm-up is the evaluation one (``environment.warmup.eval_s``, or ``warmup_s``).
    """
    network_cfg = get_network_config(yaml_config, ROOT)
    env_cfg = get_env_config(yaml_config)
    rew_cfg = get_reward_config(yaml_config)
    mgmq_cfg = get_mgmq_config(yaml_config)
    sumo_cfg = get_sumo_config(yaml_config)
    warm = get_warmup_config(yaml_config)
    if warmup_s is not None:
        warm = {**warm, "enabled": int(warmup_s) > 0, "eval_s": int(warmup_s)}
    for a in extra_sumo_args:
        if " " in str(a):
            raise ValueError(f"SUMO argument must not contain spaces: {a!r}")
    additional = build_sumo_args(sumo_cfg, network_cfg["detector_file"])
    if extra_sumo_args:
        additional = additional + " " + " ".join(str(a) for a in extra_sumo_args)
    return {
        "net_file": network_cfg["net_file"],
        "route_file": ",".join(route_files),
        "use_gui": False,
        "num_seconds": int(num_seconds if num_seconds is not None else env_cfg["num_seconds"]),
        "max_green": env_cfg["max_green"],
        "min_green": env_cfg["min_green"],
        "cycle_time": env_cfg["cycle_time"],
        "yellow_time": env_cfg["yellow_time"],
        "time_to_teleport": sumo_cfg["time_to_teleport"],
        "single_agent": False,
        "window_size": mgmq_cfg.get("window_size", 1),
        "preprocessing_config": network_cfg["intersection_config"],
        "additional_sumo_cmd": additional,
        "reward_fn": rew_cfg["reward_fn"],
        "reward_weights": rew_cfg["reward_weights"],
        "use_phase_standardizer": env_cfg["use_phase_standardizer"],
        "use_neighbor_obs": False,
        "normalize_reward": False,
        "sumo_seed": int(sumo_seed),
        "sumo_warnings": True,
        "fixed_ts": True,
        "cycle_config": build_cycle_override(env_cfg["cycle_config"], "native"),
        "per_ts_constraints": env_cfg["per_ts_constraints"],
        "green_time_norm": env_cfg["green_time_norm"],
        "aggregation": env_cfg["aggregation"],
        "compat_legacy": env_cfg["compat_legacy"],
        "init_green": env_cfg["init_green"],
        "fixed_plan": env_cfg["fixed_plan"],
        "add_system_info": False,
        "add_per_agent_info": False,
        "warmup": warm,
        "warmup_mode": "eval",
        # The baseline is never truncated: the scenario labels must see the full run.
        "gridlock_truncate": {"enabled": False},
    }


def _new_occupancy_samples(env, seen: Dict[str, float], t_min: float, counts: Dict[str, List[int]],
                           threshold: float = 0.9) -> None:
    """Count the detector occupancy samples (taken every sampling interval) above ``threshold``."""
    for ts_id, ts in env.simulator.traffic_signals.items():
        times = list(ts._sample_times)
        last = seen.get(ts_id, -1.0)
        occ = ts.detector_history["occupancy"]
        for i, t in enumerate(times):
            if t <= last or t <= t_min:
                continue
            for det, buf in occ.items():
                if i < len(buf):
                    c = counts.setdefault(f"{ts_id}|{det}", [0, 0])
                    c[0] += int(float(buf[i]) > threshold)
                    c[1] += 1
        if times:
            seen[ts_id] = max(last, times[-1])


def run_fixed_time(
    yaml_config: Dict[str, Any],
    route_files: Sequence[str],
    sumo_seed: int = 42,
    with_quality: bool = True,
    workdir: Optional[str] = None,
    warmup_s: Optional[int] = None,
    num_seconds: Optional[int] = None,
    with_summary: bool = False,
) -> Dict[str, Any]:
    """Run one fixed-time episode; return ``{"ft_raw_reward_tw", "ft_raw_reward", ...quality}``.

    ``with_summary`` also writes SUMO's ``--summary-output`` (``summary_file`` in the
    result, kept in ``workdir``) and measures ``detector_saturation``: the share of
    detector samples with occupancy > 0.9 after warm-up, averaged over the detectors.
    """
    from src.environment.drl_algo.env import SumoEnvironment

    tmp = workdir or tempfile.mkdtemp(prefix="ft_reward_")
    Path(tmp).mkdir(parents=True, exist_ok=True)
    stats_file, log_file = os.path.join(tmp, "statistics.xml"), os.path.join(tmp, "sumo.log")
    summary_file = os.path.join(tmp, "summary.xml")
    extra: List[str] = sumo_output_args(stats_file, log_file) if with_quality else []
    if with_summary:
        extra += ["--summary-output", summary_file]
    kwargs = fixed_time_env_kwargs(yaml_config, route_files, sumo_seed, extra, warmup_s=warmup_s,
                                   num_seconds=num_seconds)

    env = SumoEnvironment(**kwargs)
    env.simulator.log_cycles = False
    seen: Dict[str, float] = {}
    occ_counts: Dict[str, List[int]] = {}
    try:
        env.reset(seed=int(sumo_seed))
        t_w = float(env.simulator.warmup_time)
        done = False
        while not done:
            _, _, dones, _ = env.step({})
            done = bool(dones.get("__all__", False))
            if with_summary:
                _new_occupancy_samples(env, seen, t_w, occ_counts)
        n_agents = max(len(env.ts_ids), 1)
        out: Dict[str, Any] = {
            "ft_raw_reward_tw": float(env._episode_raw_reward_tw) / max(env.num_seconds, 1) / n_agents,
            "ft_raw_reward": float(env._episode_raw_reward),
            "ft_cycles": env.get_cycle_times(),
            "warmup_s": int(env.warmup_s),
            "t_start": t_w,
            "t_end": float(env.simulator.get_sim_time()),
            "num_agents": n_agents,
        }
        if with_summary:
            fr = [c[0] / c[1] for c in occ_counts.values() if c[1] > 0]
            out["detector_saturation"] = float(sum(fr) / len(fr)) if fr else 0.0
    finally:
        env.close()  # SUMO writes the statistic output on close
    if with_quality:
        out.update(parse_sumo_outputs(stats_file, log_file))
    if with_summary:
        out["summary_file"] = summary_file
    if workdir is None:
        for p in (stats_file, log_file):
            try:
                os.remove(p)
            except OSError:
                pass
        try:
            os.rmdir(tmp)
        except OSError:
            pass
    return out


if __name__ == "__main__":
    import argparse
    import json

    from src.config import load_model_config

    ap = argparse.ArgumentParser(description="Fixed-time time-weighted raw reward of a demand file")
    ap.add_argument("--routes", required=True, help="comma-separated route files (absolute or relative to cwd)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    res = run_fixed_time(load_model_config(a.config), [str(Path(p).resolve()) for p in a.routes.split(",")], a.seed)
    print(json.dumps(res, indent=2))
