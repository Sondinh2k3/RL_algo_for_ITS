#!/usr/bin/env python3
"""Offline final checkpoint selection over the full fixed validation pool.

Reads ``val_history.csv`` (and/or Ray Tune ``result.json``) from a trial directory,
ranks checkpoints by ``selection_score``, evaluates the top-k checkpoints on the full
fixed validation pool (default 24 scenarios × 3 seeds = 72 runs) using the cached
fixed-time & zero-action baselines, prints per-regime statistics with mean, median,
and 90% stratified bootstrap CI, and picks the checkpoint with the highest
regime-balanced mean gain.

Writes ``final_selection.json`` and ``final_selection.md`` into ``--trial-dir``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config.config_loader import (
    REGIMES,
    load_scenario_pool,
    resolve_val_seeds,
    select_stratified_val_pool,
)
from src.evaluation.scenario_eval import (
    VAL_GAIN_CLIP_DEFAULT,
    assign_scenarios,
    build_fixed_val_jobs,
    build_val_env_config,
    clip_gain,
    compute_rolling_val_summary,
    ensure_val_baselines,
    make_policy_act_fn,
    run_episode,
    summarize_val_rows,
)


# ============================================================================
# Statistics (stratified bootstrap 90% CI)
# ============================================================================

def stratified_regime_bootstrap_ci(
    rows: List[Dict[str, Any]],
    metric_key: str = "gain",
    n_bootstrap: int = 2000,
    ci_level: float = 0.90,
    seed: int = 42,
) -> Tuple[float, float]:
    """Stratified bootstrap CI for the regime-balanced mean of ``metric_key``.

    Resamples with replacement within each regime independently, computes each
    regime's mean and averages across regimes, then returns the
    ``((1 - ci_level) / 2, 1 - (1 - ci_level) / 2)`` percentiles.
    """
    by_regime: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        v = r.get(metric_key)
        if v is not None and np.isfinite(float(v)):
            by_regime[str(r.get("regime") or "unknown")].append(float(v))
    if not by_regime:
        return float("nan"), float("nan")

    arrays = [np.asarray(vals, dtype=float) for vals in by_regime.values() if vals]
    rng = np.random.default_rng(int(seed))
    boot = np.empty(int(n_bootstrap), dtype=float)
    for b in range(int(n_bootstrap)):
        reg_means = []
        for arr in arrays:
            idx = rng.integers(0, len(arr), size=len(arr))
            reg_means.append(float(np.mean(arr[idx])))
        boot[b] = float(np.mean(reg_means))
    alpha = (1.0 - float(ci_level)) / 2.0
    lo, hi = np.quantile(boot, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def compute_checkpoint_stats(
    rows: List[Dict[str, Any]],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Aggregate per-regime and overall stats (mean, median, win_rate, 90% CI)."""
    base = summarize_val_rows(rows)
    by_regime: Dict[str, List[float]] = defaultdict(list)
    by_regime_zero: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        reg = str(r.get("regime") or "unknown")
        g = r.get("gain")
        if g is not None and np.isfinite(float(g)):
            by_regime[reg].append(float(g))
        gz = r.get("gain_vs_zero")
        if gz is not None and np.isfinite(float(gz)):
            by_regime_zero[reg].append(float(gz))

    ci_lo, ci_hi = stratified_regime_bootstrap_ci(
        rows, metric_key="gain", n_bootstrap=n_bootstrap, ci_level=0.90, seed=seed
    )
    ci_zero_lo, ci_zero_hi = stratified_regime_bootstrap_ci(
        rows, metric_key="gain_vs_zero", n_bootstrap=n_bootstrap, ci_level=0.90, seed=seed + 1
    )

    per_regime: Dict[str, Dict[str, Any]] = {}
    ordered_regimes = [r for r in REGIMES if r in by_regime] + [
        r for r in sorted(by_regime) if r not in REGIMES
    ]
    for reg in ordered_regimes:
        vals = by_regime[reg]
        zvals = by_regime_zero.get(reg, [])
        per_regime[reg] = {
            "n": len(vals),
            "mean": float(np.mean(vals)),
            "median": float(np.median(vals)),
            "win_rate": float(np.mean([v > 0 for v in vals])),
            "gain_vs_zero_mean": float(np.mean(zvals)) if zvals else float("nan"),
        }

    return {
        "regime_mean_gain": base["gain_mean"],
        "run_mean_gain": base["gain_run_mean"],
        "median_gain": base["gain_median"],
        "min_gain": base["gain_min"],
        "win_rate": base["win_rate"],
        "ci90_low": ci_lo,
        "ci90_high": ci_hi,
        "regime_mean_gain_vs_zero": base["gain_vs_zero_mean"],
        "ci90_zero_low": ci_zero_lo,
        "ci90_zero_high": ci_zero_hi,
        "rtw_mean": base["rtw_mean"],
        "num_runs": base["num_runs"],
        "num_scenarios": base["num_scenarios"],
        "per_regime": per_regime,
    }


# ============================================================================
# Trial / checkpoint discovery & ranking
# ============================================================================

def resolve_trial_paths(trial_dir: Path) -> Tuple[Path, Path]:
    """Return ``(exp_dir, inner_trial_dir)`` from either an experiment dir or inner trial dir."""
    trial_dir = trial_dir.resolve()
    if not trial_dir.exists():
        raise FileNotFoundError(f"Trial directory does not exist: {trial_dir}")

    # Direct trial dir containing checkpoint_* folders
    if list(trial_dir.glob("checkpoint_*")):
        exp_dir = trial_dir.parent if (trial_dir.parent / "mgmq_training_config.json").exists() else trial_dir
        return exp_dir, trial_dir

    # Experiment dir containing a single (or latest) MGMQPPO_* trial subdir
    candidates = [
        d for d in sorted(trial_dir.iterdir())
        if d.is_dir() and list(d.glob("checkpoint_*"))
    ]
    if not candidates:
        raise FileNotFoundError(f"No checkpoint_* directories found under {trial_dir}")
    if len(candidates) > 1:
        print(f"⚠ Multiple trial subdirectories found; using latest: {candidates[-1].name}")
    return trial_dir, candidates[-1]


def load_result_json_scores(inner_trial_dir: Path) -> Dict[int, Dict[str, Any]]:
    """Map ``training_iteration -> record`` from Ray Tune's ``result.json``."""
    rpath = inner_trial_dir / "result.json"
    out: Dict[int, Dict[str, Any]] = {}
    if not rpath.exists():
        return out
    with open(rpath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            it = rec.get("training_iteration")
            if it is not None:
                out[int(it)] = rec
    return out


def load_val_history_scores(exp_dir: Path, inner_trial_dir: Path, window: int = 3) -> Dict[int, float]:
    """Recompute rolling ``selection_score`` per iteration from ``val_history.csv``."""
    csv_path = None
    for d in (exp_dir, inner_trial_dir):
        p = d / "val_history.csv"
        if p.exists():
            csv_path = p
            break
    if csv_path is None:
        return {}

    by_iter: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            it_raw = row.get("iteration")
            if it_raw is None or it_raw == "":
                continue
            it = int(float(it_raw))
            g_raw = row.get("gain")
            gain = float(g_raw) if g_raw not in (None, "", "None") else None
            gz_raw = row.get("gain_vs_zero")
            gz = float(gz_raw) if gz_raw not in (None, "", "None") else None
            by_iter[it].append({
                "scenario_id": row.get("scenario_id") or row.get("id"),
                "regime": row.get("regime") or "unknown",
                "seed": int(float(row["seed"])) if row.get("seed") not in (None, "") else 0,
                "R_ai": float(row["R_ai"]) if row.get("R_ai") not in (None, "", "None") else None,
                "gain": gain,
                "gain_vs_zero": gz,
            })

    scores: Dict[int, float] = {}
    history: List[List[Dict[str, Any]]] = []
    for it in sorted(by_iter):
        history.append(by_iter[it])
        summary = compute_rolling_val_summary(history, window=window)
        s = summary.get("val_gain_vs_ft_mean")
        if s is not None and np.isfinite(s):
            scores[it] = float(s)
    return scores


def discover_checkpoints(
    exp_dir: Path,
    inner_trial_dir: Path,
    window: int = 3,
    val_every: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Discover checkpoints, attach their ``training_iteration`` and ``selection_score``."""
    ckpt_dirs = sorted(
        [d for d in inner_trial_dir.glob("checkpoint_*") if d.is_dir()],
        key=lambda p: p.name,
    )
    result_by_iter = load_result_json_scores(inner_trial_dir)
    csv_scores = load_val_history_scores(exp_dir, inner_trial_dir, window=window)
    val_iters = sorted(csv_scores.keys())

    entries: List[Dict[str, Any]] = []
    for idx, cdir in enumerate(ckpt_dirs):
        it: Optional[int] = None
        meta_path = cdir / "checkpoint_meta.json"
        if meta_path.exists():
            try:
                it = int(json.loads(meta_path.read_text(encoding="utf-8"))["training_iteration"])
            except Exception:
                it = None
        if it is None and val_every and int(val_every) > 0:
            candidate_it = (idx + 1) * int(val_every)
            if candidate_it in result_by_iter or candidate_it in csv_scores:
                it = candidate_it
        if it is None and idx < len(val_iters):
            it = val_iters[idx]
        if it is None:
            # Final fallback: 1-based index
            it = idx + 1

        score: Optional[float] = None
        source = "unknown"
        if it in result_by_iter and result_by_iter[it].get("selection_score") is not None:
            v = float(result_by_iter[it]["selection_score"])
            if np.isfinite(v):
                score = v
                source = "result.json"
        if score is None and it in csv_scores:
            score = csv_scores[it]
            source = "val_history.csv"
        elif it in csv_scores and source == "result.json":
            source = "result.json+val_history.csv"

        entries.append({
            "checkpoint_name": cdir.name,
            "checkpoint_path": str(cdir),
            "iteration": int(it),
            "train_selection_score": score,
            "score_source": source,
        })
    return entries


# ============================================================================
# Parallel checkpoint evaluation (standalone, no Ray cluster required)
# ============================================================================

def _register_custom_rllib_components() -> None:
    """Register custom models & action distributions before Policy.from_checkpoint."""
    from ray.rllib.models import ModelCatalog
    from src.models.mgmq_model import MGMQTorchModel, LocalMGMQTorchModel
    from src.models.mlp_model import MLPTorchModel
    from src.models.masked_multi_categorical import register_masked_multi_categorical
    from src.models.masked_dirichlet import register_masked_dirichlet

    ModelCatalog.register_custom_model("mgmq_model", MGMQTorchModel)
    ModelCatalog.register_custom_model("local_mgmq_model", LocalMGMQTorchModel)
    ModelCatalog.register_custom_model("mlp_model", MLPTorchModel)
    register_masked_multi_categorical()
    register_masked_dirichlet()


def _eval_checkpoint_subset(
    args: Tuple[str, List[Dict[str, Any]], Dict[str, Any], int, Optional[float]],
) -> List[Dict[str, Any]]:
    """Worker function: load policy from checkpoint once and evaluate assigned jobs."""
    ckpt_path, mine, env_config, worker_idx, gain_clip = args
    if not mine:
        return []
    _register_custom_rllib_components()
    from ray.rllib.policy.policy import Policy
    from src.environment.rllib_utils import SumoMultiAgentEnv

    policy_dir = Path(ckpt_path) / "policies" / "default_policy"
    policy = Policy.from_checkpoint(str(policy_dir if policy_dir.exists() else ckpt_path))
    act = make_policy_act_fn(policy)

    env = SumoMultiAgentEnv(**{**env_config, "worker_index": worker_idx, "vector_index": 0})
    env.simulator.log_cycles = False
    rows: List[Dict[str, Any]] = []
    try:
        for job in mine:
            sid = str(job["scenario_id"])
            seed = int(job["seed"])
            r_ft = job["r_ft"]
            r_zero = job["r_zero"]
            t0 = time.perf_counter()
            res = run_episode(env, act, sumo_seed=seed, scenario_id=sid)
            r_ai = float(res["rtw"])
            rows.append({
                "scenario_id": sid,
                "regime": str(job.get("regime") or "unknown"),
                "seed": seed,
                "R_ai": r_ai,
                "R_ft": float(r_ft),
                "R_zero": float(r_zero),
                "gain": clip_gain(r_ai, r_ft, gain_clip),
                "gain_vs_zero": clip_gain(r_ai, r_zero, gain_clip),
                "teleports": res["teleports"],
                "mean_waiting_s": res["mean_waiting_s"],
                "seconds": time.perf_counter() - t0,
            })
    finally:
        try:
            env.close()
        except Exception:
            pass
    return rows


def evaluate_checkpoint_on_jobs(
    ckpt_path: str,
    enriched_jobs: List[Dict[str, Any]],
    val_env_config: Dict[str, Any],
    workers: int = 4,
    gain_clip: Optional[float] = VAL_GAIN_CLIP_DEFAULT,
) -> List[Dict[str, Any]]:
    """Evaluate one checkpoint over ``enriched_jobs`` in parallel."""
    k = max(1, min(int(workers), len(enriched_jobs)))
    if k == 1:
        return _eval_checkpoint_subset((ckpt_path, enriched_jobs, val_env_config, 0, gain_clip))
    wids = list(range(k))
    assignment = assign_scenarios(len(enriched_jobs), wids)
    tasks = [
        (ckpt_path, [enriched_jobs[j] for j in assignment[w]], val_env_config, w, gain_clip)
        for w in wids if assignment[w]
    ]
    rows: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(tasks)) as ex:
        for res in ex.map(_eval_checkpoint_subset, tasks):
            rows.extend(res)
    return rows


# ============================================================================
# Formatting & reporting
# ============================================================================

def format_selection_markdown(report: Dict[str, Any]) -> str:
    """Render a concise Markdown report for ``final_selection.md``."""
    lines = [
        "# Final Checkpoint Selection Report",
        "",
        f"- **Trial directory**: `{report['trial_dir']}`",
        f"- **Generated at**: {report['generated_at']}",
        f"- **Validation pool**: {report['pool_summary']['num_scenarios']} scenarios × "
        f"{len(report['pool_summary']['seeds'])} seeds = {report['pool_summary']['num_jobs']} runs",
        f"- **Baseline cache**: `{report['baseline_cache_path']}` "
        f"({'hit' if report['baseline_cache_hit'] else 'computed'})",
        f"- **Top-k evaluated**: {len(report['candidates'])}",
        "",
        "## Summary Comparison",
        "",
        "| Rank | Checkpoint | Iter | Train Score | Full Regime Mean | Median | 90% Bootstrap CI | Win Rate | Gain vs Zero |",
        "|---:|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for rank, c in enumerate(report["candidates"], start=1):
        st = c["stats"]
        mark = " **★**" if c["checkpoint_name"] == report["selected"]["checkpoint_name"] else ""
        ts = f"{c['train_selection_score']:+.4f}" if c["train_selection_score"] is not None else "N/A"
        lines.append(
            f"| {rank}{mark} | `{c['checkpoint_name']}` | {c['iteration']} | {ts} | "
            f"{st['regime_mean_gain']:+.4f} | {st['median_gain']:+.4f} | "
            f"[{st['ci90_low']:+.4f}, {st['ci90_high']:+.4f}] | "
            f"{st['win_rate']:.2%} | {st['regime_mean_gain_vs_zero']:+.4f} |"
        )

    lines.extend(["", "## Per-Regime Breakdown", ""])
    for c in report["candidates"]:
        st = c["stats"]
        lines.append(f"### `{c['checkpoint_name']}` (iter {c['iteration']})")
        lines.append("")
        lines.append("| Regime | n | Mean Gain | Median Gain | Win Rate | Gain vs Zero |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for reg, rs in st["per_regime"].items():
            lines.append(
                f"| {reg} | {rs['n']} | {rs['mean']:+.4f} | {rs['median']:+.4f} | "
                f"{rs['win_rate']:.2%} | {rs['gain_vs_zero_mean']:+.4f} |"
            )
        lines.append("")

    sel = report["selected"]
    lines.extend([
        "## Selected Checkpoint",
        "",
        f"- **Checkpoint**: `{sel['checkpoint_path']}` (iter {sel['iteration']})",
        f"- **Regime-balanced mean gain**: `{sel['stats']['regime_mean_gain']:+.4f}` "
        f"(90% CI `[{sel['stats']['ci90_low']:+.4f}, {sel['stats']['ci90_high']:+.4f}]`)",
        f"- **Median gain**: `{sel['stats']['median_gain']:+.4f}`",
        f"- **Win rate**: `{sel['stats']['win_rate']:.2%}`",
        f"- **Gain vs zero-action**: `{sel['stats']['regime_mean_gain_vs_zero']:+.4f}`",
        "",
    ])
    return "\n".join(lines)


def print_console_table(report: Dict[str, Any]) -> None:
    """Print summary and per-regime table to console."""
    print("\n" + "=" * 100)
    print("  FINAL CHECKPOINT SELECTION (FULL FIXED VALIDATION POOL)")
    print("=" * 100)
    print(f"  Pool: {report['pool_summary']['num_scenarios']} scenarios × "
          f"{len(report['pool_summary']['seeds'])} seeds = {report['pool_summary']['num_jobs']} runs")
    print(f"  Baseline cache: {report['baseline_cache_path']} "
          f"({'hit' if report['baseline_cache_hit'] else 'computed'})")
    print("-" * 100)
    print(f"  {'Rank':<5s} {'Checkpoint':<18s} {'Iter':>5s} {'TrainSel':>9s} {'RegMean':>9s} "
          f"{'Median':>8s} {'90% CI':>21s} {'WinRate':>8s} {'vsZero':>8s}")
    for rank, c in enumerate(report["candidates"], start=1):
        st = c["stats"]
        star = "*" if c["checkpoint_name"] == report["selected"]["checkpoint_name"] else " "
        ts = f"{c['train_selection_score']:+9.4f}" if c["train_selection_score"] is not None else f"{'N/A':>9s}"
        ci = f"[{st['ci90_low']:+.4f}, {st['ci90_high']:+.4f}]"
        print(f"  {rank:<3d}{star} {c['checkpoint_name']:<18s} {c['iteration']:>5d} {ts} "
              f"{st['regime_mean_gain']:+9.4f} {st['median_gain']:+8.4f} {ci:>21s} "
              f"{st['win_rate']:>7.1%} {st['regime_mean_gain_vs_zero']:+8.4f}")
    print("-" * 100)
    for c in report["candidates"]:
        st = c["stats"]
        reg_str = "  ".join(
            f"{reg}: mean={rs['mean']:+.4f} med={rs['median']:+.4f} win={rs['win_rate']:.0%} (n={rs['n']})"
            for reg, rs in st["per_regime"].items()
        )
        print(f"  {c['checkpoint_name']} (iter {c['iteration']}): {reg_str}")
    sel = report["selected"]
    print("=" * 100)
    print(f"  ★ SELECTED: {sel['checkpoint_path']} (iter {sel['iteration']}, "
          f"regime_mean_gain={sel['stats']['regime_mean_gain']:+.4f}, "
          f"90% CI=[{sel['stats']['ci90_low']:+.4f}, {sel['stats']['ci90_high']:+.4f}])")
    print("=" * 100 + "\n")


# ============================================================================
# Main CLI
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate top-k checkpoints on the full fixed val pool and select the best one."
    )
    parser.add_argument("--trial-dir", type=str, required=True,
                        help="Path to the experiment directory or inner Ray trial directory.")
    parser.add_argument("--top-k", type=int, default=4,
                        help="Number of top checkpoints (by train selection_score) to evaluate (default: 4).")
    parser.add_argument("--workers", type=int, default=None,
                        help="Parallel worker processes (default: min(8, cpu_count)).")
    parser.add_argument("--max-per-regime", type=int, default=None,
                        help="Optional cap on scenarios per regime (for smoke testing on a reduced pool).")
    parser.add_argument("--max-seeds", type=int, default=None,
                        help="Optional cap on number of SUMO seeds (for smoke testing on a reduced pool).")
    parser.add_argument("--bootstrap-samples", type=int, default=2000,
                        help="Number of stratified bootstrap resamples for 90%% CI (default: 2000).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for bootstrap resampling (default: 42).")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for final_selection.json/.md (default: --trial-dir).")
    args = parser.parse_args()

    exp_dir, inner_trial_dir = resolve_trial_paths(Path(args.trial_dir))
    cfg_path = exp_dir / "mgmq_training_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Training config not found: {cfg_path}")
    train_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    sc_info = train_cfg.get("scenarios") or {}
    if not sc_info or not sc_info.get("manifest"):
        raise ValueError(f"{cfg_path} does not contain multi-scenario configuration.")

    val_settings = dict(sc_info.get("val") or {})
    window = int(val_settings.get("window", 3))
    val_every = sc_info.get("val_every")
    gain_clip = val_settings.get("gain_clip", VAL_GAIN_CLIP_DEFAULT)
    per_regime = int(args.max_per_regime or val_settings.get("per_regime", 6))
    seed_list = val_settings.get("seed_list") or resolve_val_seeds(val_settings.get("seeds", 3))
    if args.max_seeds is not None:
        seed_list = seed_list[: max(1, int(args.max_seeds))]

    # Reconstruct scenario_cfg & val_pool
    env_config = dict(train_cfg["env_config"])
    scenario_cfg = dict(env_config.get("scenario_cfg") or {})
    scenario_cfg.setdefault("manifest", sc_info["manifest"])
    network_dir = sc_info.get("network_dir") or scenario_cfg.get("network_dir") or str(
        Path(sc_info["manifest"]).parent.parent
    )
    scenario_cfg["network_dir"] = network_dir

    if args.max_per_regime is not None:
        val_pool = select_stratified_val_pool(scenario_cfg, per_regime=per_regime)
    elif sc_info.get("val_ids"):
        try:
            val_pool = load_scenario_pool(scenario_cfg, scenario_cfg.get("val_split", "val"), ids=sc_info["val_ids"])
        except Exception:
            val_pool = select_stratified_val_pool(scenario_cfg, per_regime=per_regime)
    else:
        val_pool = select_stratified_val_pool(scenario_cfg, per_regime=per_regime)

    val_env_config = build_val_env_config(
        env_config, val_pool, scenario_cfg, use_manifest_num_seconds=False
    )
    all_jobs = build_fixed_val_jobs(val_pool, seed_list)

    # 1. Discover & rank checkpoints by train selection_score
    all_ckpts = discover_checkpoints(exp_dir, inner_trial_dir, window=window, val_every=val_every)
    if not all_ckpts:
        raise RuntimeError(f"No checkpoints found in {inner_trial_dir}")

    ranked = sorted(
        all_ckpts,
        key=lambda c: (
            c["train_selection_score"] is not None,
            c["train_selection_score"] if c["train_selection_score"] is not None else float("-inf"),
            c["iteration"],
        ),
        reverse=True,
    )
    top_k = ranked[: max(1, int(args.top_k))]
    print(f"[select] Found {len(all_ckpts)} checkpoint(s); evaluating top-{len(top_k)} on {len(all_jobs)} runs:")
    for c in top_k:
        ts = f"{c['train_selection_score']:+.4f}" if c["train_selection_score"] is not None else "N/A"
        print(f"  - {c['checkpoint_name']} (iter {c['iteration']}, train_selection_score={ts}, src={c['score_source']})")

    # 2. Ensure cached baselines (fixed-time + zero-action)
    workers = int(args.workers or min(8, max(1, (os.cpu_count() or 2) - 2)))
    baselines, base_s, cache_hit, cache_path = ensure_val_baselines(
        val_env_config, all_jobs, network_dir, algorithm=None, workers=workers
    )
    enriched_jobs = [
        {**j, "r_ft": baselines[(j["scenario_id"], int(j["seed"]))]["r_ft"],
         "r_zero": baselines[(j["scenario_id"], int(j["seed"]))]["r_zero"]}
        for j in all_jobs
    ]

    # 3. Evaluate each top-k checkpoint on the full pool
    candidates = []
    for c in top_k:
        t0 = time.perf_counter()
        print(f"\n⏳ [select] Evaluating {c['checkpoint_name']} (iter {c['iteration']}) on {len(enriched_jobs)} runs...")
        rows = evaluate_checkpoint_on_jobs(
            c["checkpoint_path"],
            enriched_jobs,
            val_env_config,
            workers=workers,
            gain_clip=gain_clip,
        )
        elapsed = time.perf_counter() - t0
        stats = compute_checkpoint_stats(rows, n_bootstrap=args.bootstrap_samples, seed=args.seed)
        print(f"✓ [select] {c['checkpoint_name']}: regime_mean_gain={stats['regime_mean_gain']:+.4f} "
              f"90%CI=[{stats['ci90_low']:+.4f}, {stats['ci90_high']:+.4f}] "
              f"win={stats['win_rate']:.1%} ({elapsed:.1f}s)")
        candidates.append({
            **c,
            "eval_seconds": float(elapsed),
            "stats": stats,
            "rows": rows,
        })

    # 4. Sort candidates by full regime-balanced mean gain
    candidates.sort(key=lambda c: c["stats"]["regime_mean_gain"], reverse=True)
    selected = candidates[0]

    report = {
        "generated_at": datetime.now().isoformat(),
        "trial_dir": str(exp_dir),
        "inner_trial_dir": str(inner_trial_dir),
        "top_k": int(args.top_k),
        "gain_clip": gain_clip,
        "pool_summary": {
            "num_scenarios": len(val_pool),
            "seeds": list(seed_list),
            "num_jobs": len(all_jobs),
            "scenario_ids": [p["id"] for p in val_pool],
        },
        "baseline_cache_path": str(cache_path),
        "baseline_cache_hit": bool(cache_hit),
        "baseline_compute_seconds": float(base_s),
        "selected": {k: v for k, v in selected.items() if k != "rows"},
        "candidates": candidates,
    }

    print_console_table(report)

    out_dir = Path(args.output_dir).resolve() if args.output_dir else exp_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "final_selection.json"
    md_path = out_dir / "final_selection.md"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    md_path.write_text(format_selection_markdown(report), encoding="utf-8")
    print(f"✓ Saved: {json_path}")
    print(f"✓ Saved: {md_path}")


if __name__ == "__main__":
    main()
