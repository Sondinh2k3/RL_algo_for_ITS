#!/usr/bin/env python3
"""Run the SUMO simulation with a selectable signal controller.

Controllers (``--controller``, comma-separated to run several on the SAME
episodes): ``ai`` (trained MGMQ-PPO policy, needs ``--checkpoint``),
``max_pressure`` / ``mp`` and ``fixed_time`` / ``ft``.

All controllers share one environment configuration (YAML + the observation
settings of the checkpoint), the same scenarios, SUMO seeds, warm-up, cycle
lengths and decision instants, so their results are paired.

Two modes:

* single (default): ``--episodes`` episodes on the network's base demand
  (``network.route_files``), optionally with ``--gui``;
* grid: ``--scenario-split`` / ``--scenario-ids`` → scenario × cycle set × seed,
  one CSV per controller (same columns as eval_mgmq_ppo.py / eval_baseline_reward.py)
  and, when ``fixed_time`` is among the controllers, a comparison report of every
  other controller against it (tools/compare_evals.py).

Examples::

    # watch max-pressure in the GUI on the base demand
    python scripts/run_inference.py --controller mp --gui --episodes 1

    # AI vs MP vs fixed-time on the held-out test split, 3 seeds
    python scripts/run_inference.py --controller ai,mp,ft --checkpoint <ckpt> \\
        --scenario-split test --sumo-seeds 42,43,44 --cycle-grid native \\
        --out-prefix eval_results/test
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    build_cycle_override,
    build_sumo_args,
    get_env_config,
    get_mgmq_config,
    get_network_config,
    get_reward_config,
    get_sumo_config,
    get_warmup_config,
    is_local_gnn_enabled,
    load_model_config,
)
from src.controllers import Controller, build_controller, canonical_name  # noqa: E402
from src.environment.rllib_utils import SumoMultiAgentEnv, get_network_ts_ids  # noqa: E402
from src.evaluation.scenario_eval import (  # noqa: E402
    add_scenario_eval_args,
    grid_mode_requested,
    run_episode,
    run_grid_and_save,
)


# ----------------------------------------------------------------------------
# Environment configuration (shared by every controller)
# ----------------------------------------------------------------------------

def build_base_env_config(yaml_config: Dict[str, Any], network_name: str, args) -> Dict[str, Any]:
    """Environment config from the YAML (as eval_baseline_reward.py), without controller specifics."""
    yaml_config = copy.deepcopy(yaml_config)
    if network_name and network_name != yaml_config.get("network", {}).get("name"):
        yaml_config.setdefault("network", {})["name"] = network_name
    env_cfg = get_env_config(yaml_config)
    reward_cfg = get_reward_config(yaml_config)
    mgmq_cfg = get_mgmq_config(yaml_config)
    net_cfg = get_network_config(yaml_config, PROJECT_ROOT)
    sumo_cfg = get_sumo_config(yaml_config)

    if not Path(net_cfg["net_file"]).exists():
        raise FileNotFoundError(f"Network file not found: {net_cfg['net_file']}")
    preprocessing = net_cfg["intersection_config"]
    if not (preprocessing and Path(preprocessing).exists()):
        preprocessing = None

    return {
        "net_file": net_cfg["net_file"],
        "route_file": net_cfg["route_file"],
        "use_gui": bool(args.gui),
        "virtual_display": None,
        "render_mode": None,
        "num_seconds": int(args.num_seconds or env_cfg["num_seconds"]),
        "max_green": env_cfg["max_green"],
        "min_green": env_cfg["min_green"],
        "cycle_time": env_cfg["cycle_time"],
        "yellow_time": env_cfg["yellow_time"],
        "time_to_teleport": sumo_cfg["time_to_teleport"],
        "single_agent": False,
        "window_size": mgmq_cfg.get("window_size", 1),
        "preprocessing_config": preprocessing,
        "additional_sumo_cmd": build_sumo_args(sumo_cfg, net_cfg["detector_file"]),
        "reward_fn": reward_cfg["reward_fn"],
        "reward_weights": reward_cfg["reward_weights"],
        "use_phase_standardizer": env_cfg.get("use_phase_standardizer", True),
        "use_neighbor_obs": is_local_gnn_enabled(yaml_config),
        "max_neighbors": mgmq_cfg.get("max_neighbors", 4),
        "normalize_reward": False,
        "normalizer_state_file": None,
        "sumo_seed": args.seed,
        "fixed_ts": False,
        "action_mode": env_cfg.get("action_mode", "ratio"),
        "green_time_step": env_cfg.get("green_time_step", 5),
        "cycle_config": build_cycle_override(
            env_cfg["cycle_config"], args.cycle_mode, args.cycle_default, args.cycle_per_ts
        ),
        "per_ts_constraints": env_cfg["per_ts_constraints"],
        "green_time_norm": env_cfg["green_time_norm"],
        "aggregation": env_cfg["aggregation"],
        "compat_legacy": env_cfg["compat_legacy"],
        "init_green": env_cfg["init_green"],
        "fixed_plan": env_cfg.get("fixed_plan"),
        # Evaluation conditions (same as eval_mgmq_ppo.py / eval_baseline_reward.py).
        "warmup": get_warmup_config(yaml_config),
        "warmup_mode": "eval",
        "gridlock_truncate": {"enabled": False},
    }


def mp_options_from(yaml_config: Dict[str, Any], args) -> Dict[str, Any]:
    """``inference.max_pressure`` block of the YAML, overridden by the --mp-* options."""
    opts = dict(((yaml_config.get("inference") or {}).get("max_pressure")) or {})
    for key, val in (("cycling", args.mp_cycling), ("measure", args.mp_measure),
                     ("downstream", args.mp_downstream), ("sat_flow", args.mp_sat_flow),
                     ("search_range_m", args.mp_search_range), ("downstream_range_m", args.mp_downstream_range),
                     ("max_delta_green", args.mp_max_delta_green)):
        if val is not None:
            opts[key] = val
    if args.mp_debug:
        opts["debug"] = True
    return opts


# ----------------------------------------------------------------------------
# Single mode (base demand, optional GUI)
# ----------------------------------------------------------------------------

def run_single(controller: Controller, env_config: Dict[str, Any], episodes: int, seed: int) -> List[Dict[str, Any]]:
    from tools.demand_common import parse_sumo_outputs, sumo_output_args

    rows = []
    for ep in range(episodes):
        s = seed + ep
        with tempfile.TemporaryDirectory(prefix="infer_") as tmp:
            stats, logf = os.path.join(tmp, "statistics.xml"), os.path.join(tmp, "sumo.log")
            cfg = dict(env_config)
            cfg["additional_sumo_cmd"] = (cfg.get("additional_sumo_cmd") or "") + " " + " ".join(
                sumo_output_args(stats, logf))
            env = SumoMultiAgentEnv(**cfg)
            env.simulator.log_cycles = False
            t0 = time.time()
            try:
                res = run_episode(env, controller, sumo_seed=s)
            finally:
                env.close()
            q = parse_sumo_outputs(stats, logf) if Path(stats).exists() else {}
        row = {
            "controller": controller.name, "episode": ep, "sumo_seed": s,
            "rtw": res["rtw"], "mean_waiting_s": res["mean_waiting_s"], "mean_queue": res["mean_queue"],
            "throughput": q.get("arrived", res["throughput"]),
            "mean_travel_time_s": q.get("mean_duration_s"), "mean_time_loss_s": q.get("mean_time_loss_s"),
            "trip_waiting_s": q.get("mean_waiting_s"), "teleports": q.get("teleports_total", res["teleports"]),
            "cycles": res["cycles"], "seconds": round(time.time() - t0, 1),
        }
        rows.append(row)
        print(f"  [{controller.name}] ep={ep} seed={s}: travel={_f(row['mean_travel_time_s'])}s "
              f"time_loss={_f(row['mean_time_loss_s'])}s wait={_f(row['mean_waiting_s'])}s "
              f"arrived={row['throughput']} teleports={row['teleports']} ({row['seconds']:.0f}s)")
    return rows


def _f(v, nd=1):
    return "—" if v is None else f"{float(v):.{nd}f}"


def _mean(rows, key):
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    return float(np.mean(vals)) if vals else None


def print_single_summary(results: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    keys = ("mean_travel_time_s", "mean_time_loss_s", "mean_waiting_s", "throughput", "teleports", "rtw")
    summary = {name: {k: _mean(rows, k) for k in keys} for name, rows in results.items()}
    print("\n" + "=" * 92)
    print(f"{'controller':14s} {'travel (s)':>11s} {'time loss (s)':>14s} {'wait (s)':>9s} "
          f"{'arrived':>8s} {'teleports':>10s} {'rtw':>8s}")
    print("-" * 92)
    for name, s in summary.items():
        print(f"{name:14s} {_f(s['mean_travel_time_s']):>11s} {_f(s['mean_time_loss_s']):>14s} "
              f"{_f(s['mean_waiting_s']):>9s} {_f(s['throughput'], 0):>8s} {_f(s['teleports'], 1):>10s} "
              f"{_f(s['rtw'], 4):>8s}")
    print("=" * 92)
    return summary


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controller", type=str, default="ai",
                    help="ai | max_pressure (mp) | fixed_time (ft); comma-separated to run several")
    ap.add_argument("--checkpoint", type=str, default=None, help="Checkpoint dir (controller ai)")
    ap.add_argument("--network", type=str, default=None, help="Network name (default: YAML network.name)")
    ap.add_argument("--config", type=str, default=None, help="model_config.yml (default: src/config/model_config.yml)")
    ap.add_argument("--episodes", type=int, default=1, help="Single mode: episodes on the base demand")
    ap.add_argument("--seed", type=int, default=42, help="Single mode: SUMO seed of episode 0 (episode e: seed+e)")
    ap.add_argument("--num-seconds", type=int, default=None, help="Single mode: controlled seconds per episode")
    ap.add_argument("--gui", action="store_true", help="Run sumo-gui")
    ap.add_argument("--output", type=str, default=None, help="Single mode: JSON with per-episode rows + summary")
    g = ap.add_argument_group("cycles")
    g.add_argument("--cycle-mode", type=str, default=None, choices=["fixed", "native", "per_ts", "random"])
    g.add_argument("--cycle-default", type=int, default=None)
    g.add_argument("--cycle-per-ts", type=str, default=None, help='JSON, e.g. \'{"A0": 90}\'')
    g = ap.add_argument_group("fixed-time")
    g.add_argument("--fixed-plan", type=str, default=None, choices=["native", "scaled_native"])
    g = ap.add_argument_group("max-pressure (defaults: YAML inference.max_pressure)")
    g.add_argument("--mp-cycling", type=str, default=None, choices=["linear", "exponential"])
    g.add_argument("--mp-measure", type=str, default=None, choices=["occupancy", "queue"])
    g.add_argument("--mp-downstream", type=str, default=None, choices=["detectors", "sumo", "none"])
    g.add_argument("--mp-sat-flow", type=float, default=None)
    g.add_argument("--mp-search-range", type=float, default=None, help="detectors mode: max distance (m)")
    g.add_argument("--mp-downstream-range", type=float, default=None, help="sumo mode: stretch length (m)")
    g.add_argument("--mp-max-delta-green", type=int, default=None,
                   help="Cap the per-cycle change of each green (s); default off")
    g.add_argument("--mp-debug", action="store_true", help="Print MP structure and per-decision pressures")
    add_scenario_eval_args(ap)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    yaml_config = load_model_config(args.config)
    names = list(dict.fromkeys(canonical_name(n) for n in args.controller.split(",") if n.strip()))
    network_name = args.network or yaml_config.get("network", {}).get("name")

    base_cfg = build_base_env_config(yaml_config, network_name, args)
    network_name = Path(base_cfg["net_file"]).parent.name if not args.network else args.network
    ts_ids = get_network_ts_ids(network_name)

    controllers: List[Controller] = [
        build_controller(n, checkpoint=args.checkpoint, mp_options=mp_options_from(yaml_config, args),
                         fixed_plan=args.fixed_plan)
        for n in names
    ]
    # The policy's observation/action interface applies to every controller → identical envs.
    for c in controllers:
        if c.name == "ai":
            overrides = c.env_overrides
            changed = {k: v for k, v in overrides.items() if base_cfg.get(k) != v}
            if changed:
                print(f"✓ env settings taken from the checkpoint: {changed}")
            base_cfg.update(overrides)

    print("=" * 80)
    print(f"INFERENCE — network={network_name}, controllers={[c.name for c in controllers]}")
    for c in controllers:
        print(f"  {c.describe()}")
    cyc = base_cfg["cycle_config"] or {}
    print(f"  cycles: mode={cyc.get('mode')}  warm-up: {base_cfg['warmup']}")
    print("=" * 80)

    if grid_mode_requested(args):
        prefix = args.out_prefix or str(PROJECT_ROOT / "eval_results" / f"infer_{args.scenario_split or 'ids'}")
        outputs: Dict[str, str] = {}
        for c in controllers:
            cargs = copy.copy(args)
            cargs.out_prefix = f"{prefix}_{c.name}"
            env_cfg = {**base_cfg, **c.env_overrides} if c.name != "ai" else {**base_cfg}
            run_grid_and_save(cargs, yaml_config, PROJECT_ROOT, network_name, env_cfg,
                              (lambda ctrl=c: ctrl), c.name, f"{c.name}_{args.scenario_split or 'ids'}", ts_ids)
            outputs[c.name] = cargs.out_prefix + ".csv"
        if "fixed_time" in outputs:
            from tools.compare_evals import main as compare_main

            for name, csv_path in outputs.items():
                if name == "fixed_time":
                    continue
                out_md = f"{prefix}_{name}_vs_fixed_time.md"
                print(f"\n### {name} vs fixed_time")
                compare_main(["--ai", csv_path, "--baseline", outputs["fixed_time"], "--out", out_md,
                              "--title", f"{name} vs fixed-time ({args.scenario_split or 'ids'})"])
        return

    results: Dict[str, List[Dict[str, Any]]] = {}
    for c in controllers:
        env_cfg = {**base_cfg, **c.env_overrides} if c.name != "ai" else {**base_cfg}
        print(f"\n▶ {c.name}")
        results[c.name] = run_single(c, env_cfg, args.episodes, args.seed)
    summary = print_single_summary(results)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(
            {"controllers": [c.describe() for c in controllers], "summary": summary, "rows": results},
            indent=2, default=str))
        print(f"✓ {args.output}")


if __name__ == "__main__":
    main()
