"""Unit tests (no SUMO required) for rotating validation, baseline cache, rolling window,
gain clipping, episodes_per_iter scaling, and offline checkpoint selection helpers.
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.train_mgmq_ppo import derive_runtime_scaling
from src.config.config_loader import (
    REGIMES,
    resolve_val_seeds,
    select_stratified_val_pool,
)
from src.evaluation.scenario_eval import (
    baseline_cache_path,
    build_fixed_val_jobs,
    clip_gain,
    compute_baseline_cache_key,
    compute_rolling_val_summary,
    load_baseline_cache,
    make_zero_action_act_fn,
    sample_rotating_jobs,
    save_baseline_cache,
)
from tools.select_final_checkpoint import (
    compute_checkpoint_stats,
    stratified_regime_bootstrap_ci,
)


def _make_fake_val_pool(counts_per_regime=None):
    counts = counts_per_regime or {r: 6 for r in REGIMES}
    pool = []
    idx = 0
    for reg in REGIMES:
        for k in range(counts.get(reg, 0)):
            sid = f"val-{reg}-{k:02d}"
            pool.append({
                "id": sid,
                "family": f"{reg}|flat|balanced",
                "files": [f"/fake/network/scenarios_v2/val/{sid}.rou.xml"],
                "meta": {"split": "val", "regime_actual": reg, "rho": 0.5 + 0.1 * idx},
            })
            idx += 1
    return pool


# ---------------------------------------------------------------------------
# 1. Rotating validation sampling: reproducible & 4 per regime
# ---------------------------------------------------------------------------

def test_rotating_val_reproducible_and_stratified_4_per_regime():
    pool = _make_fake_val_pool({r: 6 for r in REGIMES})
    all_jobs = build_fixed_val_jobs(pool, seeds=3)
    assert len(all_jobs) == 24 * 3 == 72

    # Same seed & eval_index -> identical selection
    draw_a = sample_rotating_jobs(all_jobs, runs_per_eval=16, rng_seed=42, eval_index=0)
    draw_b = sample_rotating_jobs(all_jobs, runs_per_eval=16, rng_seed=42, eval_index=0)
    assert [(j["scenario_id"], j["seed"]) for j in draw_a] == [(j["scenario_id"], j["seed"]) for j in draw_b]
    assert len(draw_a) == 16

    # Exactly 4 runs per regime, no duplicates
    counts = collections.Counter(j["regime"] for j in draw_a)
    assert counts == {r: 4 for r in REGIMES}
    assert len({(j["scenario_id"], j["seed"]) for j in draw_a}) == 16

    # Different eval_index -> different subset, still 4 per regime
    draw_next = sample_rotating_jobs(all_jobs, runs_per_eval=16, rng_seed=42, eval_index=1)
    assert collections.Counter(j["regime"] for j in draw_next) == {r: 4 for r in REGIMES}
    assert [(j["scenario_id"], j["seed"]) for j in draw_next] != [(j["scenario_id"], j["seed"]) for j in draw_a]

    # Different rng_seed -> different subset
    draw_seed99 = sample_rotating_jobs(all_jobs, runs_per_eval=16, rng_seed=99, eval_index=0)
    assert [(j["scenario_id"], j["seed"]) for j in draw_seed99] != [(j["scenario_id"], j["seed"]) for j in draw_a]


# ---------------------------------------------------------------------------
# 2. Rolling window pools exactly the last 3 evals
# ---------------------------------------------------------------------------

def test_rolling_window_pools_last_3_evals():
    def _batch(gains_by_regime, zero_offset=-0.05):
        rows = []
        for reg, vals in gains_by_regime.items():
            for i, g in enumerate(vals):
                rows.append({
                    "scenario_id": f"{reg}-{i}",
                    "regime": reg,
                    "seed": 42,
                    "R_ai": 1.0,
                    "R_ft": 1.0,
                    "R_zero": 1.0,
                    "gain": g,
                    "gain_vs_zero": g + zero_offset,
                })
        return rows

    # 4 consecutive evals; eval 0 has extreme negative values that MUST drop out at eval 3 (window=3)
    e0 = _batch({"free": [-0.4, -0.4], "moderate": [-0.4, -0.4], "heavy": [-0.4, -0.4], "oversat": [-0.4, -0.4]})
    e1 = _batch({"free": [0.1, 0.1], "moderate": [0.1, 0.1], "heavy": [0.1, 0.1], "oversat": [0.1, 0.1]})
    e2 = _batch({"free": [0.2, 0.2], "moderate": [0.2, 0.2], "heavy": [0.2, 0.2], "oversat": [0.2, 0.2]})
    e3 = _batch({"free": [0.3, 0.3], "moderate": [0.3, 0.3], "heavy": [0.3, 0.3], "oversat": [0.3, 0.3]})

    # After 1 eval: pools only e0
    s1 = compute_rolling_val_summary([e0], window=3)
    assert s1["val_window_evals"] == 1
    assert s1["val_window_runs"] == 8
    assert pytest.approx(s1["val_gain_vs_ft_mean"], abs=1e-9) == -0.4
    assert pytest.approx(s1["val_gain_vs_ft_current"], abs=1e-9) == -0.4

    # After 3 evals: pools e0, e1, e2 -> mean(-0.4, 0.1, 0.2) = -0.1 / 3 = -0.033333...
    s3 = compute_rolling_val_summary([e0, e1, e2], window=3)
    assert s3["val_window_evals"] == 3
    assert s3["val_window_runs"] == 24
    assert pytest.approx(s3["val_gain_vs_ft_mean"], abs=1e-9) == (-0.4 + 0.1 + 0.2) / 3.0
    assert pytest.approx(s3["val_gain_vs_ft_current"], abs=1e-9) == 0.2

    # After 4 evals: pools ONLY e1, e2, e3 (e0 dropped!) -> mean(0.1, 0.2, 0.3) = 0.2
    s4 = compute_rolling_val_summary([e0, e1, e2, e3], window=3)
    assert s4["val_window_evals"] == 3
    assert s4["val_window_runs"] == 24
    assert pytest.approx(s4["val_gain_vs_ft_mean"], abs=1e-9) == 0.2
    assert pytest.approx(s4["val_gain_vs_ft_current"], abs=1e-9) == 0.3
    assert pytest.approx(s4["val_gain_vs_zero_action"], abs=1e-9) == 0.15
    assert pytest.approx(s4["val_win_rate"], abs=1e-9) == 1.0


def test_rolling_summary_weights_regimes_equally():
    # Unbalanced run counts across regimes: free has 4 runs (+0.4), oversat has 1 run (0.0)
    # Regime-balanced mean must be (0.4 + 0.0) / 2 = 0.2, NOT (4*0.4 + 0)/5 = 0.32
    rows = [
        {"scenario_id": f"f{i}", "regime": "free", "seed": 42, "R_ai": 1.0, "gain": 0.4, "gain_vs_zero": 0.4}
        for i in range(4)
    ] + [
        {"scenario_id": "o0", "regime": "oversat", "seed": 42, "R_ai": 1.0, "gain": 0.0, "gain_vs_zero": 0.0}
    ]
    s = compute_rolling_val_summary([rows], window=3)
    assert pytest.approx(s["val_gain_vs_ft_mean"], abs=1e-9) == 0.2
    assert pytest.approx(s["val_gain_vs_ft_scenario_mean"], abs=1e-9) == 0.32


# ---------------------------------------------------------------------------
# 3. Gain clipping
# ---------------------------------------------------------------------------

def test_clip_gain_bounds_and_signs():
    # Positive base: (1.2 - 1.0) / 1.0 = +0.2
    assert pytest.approx(clip_gain(1.2, 1.0, 0.5), abs=1e-9) == 0.2
    # Negative base (typical negative reward): (-0.8 - (-1.0)) / |-1.0| = +0.2
    assert pytest.approx(clip_gain(-0.8, -1.0, 0.5), abs=1e-9) == 0.2
    # Clipped above +0.5
    assert clip_gain(5.0, 1.0, 0.5) == 0.5
    # Clipped below -0.5
    assert clip_gain(-10.0, -1.0, 0.5) == -0.5
    # Near-zero or None base -> None
    assert clip_gain(1.0, 0.0, 0.5) is None
    assert clip_gain(1.0, None, 0.5) is None
    assert clip_gain(None, 1.0, 0.5) is None
    # Unclipped when clip_val=None
    assert pytest.approx(clip_gain(2.0, 1.0, None), abs=1e-9) == 1.0


# ---------------------------------------------------------------------------
# 4. Baseline cache key changes when env_config or job list changes
# ---------------------------------------------------------------------------

def test_baseline_cache_hash_changes_on_env_config_change(tmp_path):
    pool = _make_fake_val_pool({r: 2 for r in REGIMES})
    jobs = build_fixed_val_jobs(pool, seeds=[42, 43, 44])

    base_env = {
        "net_file": "/path/to/leductho.net.xml",
        "num_seconds": 3600,
        "max_green": 90,
        "min_green": 15,
        "yellow_time": 3,
        "time_to_teleport": 300,
        "additional_sumo_cmd": "--step-length 1 --lateral-resolution 0.5",
        "reward_fn": ["queue", "throughput"],
        "reward_weights": [0.7, 0.3],
        "action_mode": "discrete_adjustment",
        "cycle_config": {"mode": "native", "default": 120, "reference": 142},
        "init_green": "equal",
        "warmup": {"enabled": True, "eval_s": 300, "controller": "native"},
        "warmup_mode": "eval",
        "gridlock_truncate": {"enabled": False},
    }

    k0 = compute_baseline_cache_key(base_env, jobs)
    # Identical config & reordered jobs -> SAME hash
    k0_reordered = compute_baseline_cache_key(dict(base_env), list(reversed(jobs)))
    assert k0 == k0_reordered

    # Changing warmup eval_s -> DIFFERENT hash
    env_warmup = {**base_env, "warmup": {"enabled": True, "eval_s": 600, "controller": "native"}}
    assert compute_baseline_cache_key(env_warmup, jobs) != k0

    # Changing time_to_teleport -> DIFFERENT hash
    env_ttt = {**base_env, "time_to_teleport": 500}
    assert compute_baseline_cache_key(env_ttt, jobs) != k0

    # Changing internal links in additional_sumo_cmd -> DIFFERENT hash
    env_il = {**base_env, "additional_sumo_cmd": "--step-length 1 --no-internal-links true"}
    assert compute_baseline_cache_key(env_il, jobs) != k0

    # Changing init_green -> DIFFERENT hash
    env_ig = {**base_env, "init_green": "native_scaled"}
    assert compute_baseline_cache_key(env_ig, jobs) != k0

    # Changing seed list -> DIFFERENT hash
    jobs_diff_seed = build_fixed_val_jobs(pool, seeds=[42, 43, 99])
    assert compute_baseline_cache_key(base_env, jobs_diff_seed) != k0

    # Save & load round-trip
    cpath = baseline_cache_path(tmp_path, k0)
    fake_baselines = {
        (j["scenario_id"], int(j["seed"])): {"r_ft": -0.5, "r_zero": -0.48}
        for j in jobs
    }
    save_baseline_cache(cpath, k0, {"test": True}, fake_baselines)
    loaded = load_baseline_cache(cpath, k0, jobs)
    assert loaded == fake_baselines
    # Mismatched expected key -> cache miss (None)
    assert load_baseline_cache(cpath, "wrong_key", jobs) is None


# ---------------------------------------------------------------------------
# 5. Additional helpers: zero-action, seeds, stratified shortfall, scaling, CI
# ---------------------------------------------------------------------------

def test_zero_action_discrete_adjustment():
    act = make_zero_action_act_fn("discrete_adjustment", num_phases=8, num_discrete_actions=7)
    out = act({"ts_0": np.zeros(56), "ts_1": np.zeros(56)})
    assert set(out.keys()) == {"ts_0", "ts_1"}
    assert np.array_equal(out["ts_0"], np.full(8, 3, dtype=int))


def test_resolve_val_seeds():
    assert resolve_val_seeds(3) == [42, 43, 44]
    assert resolve_val_seeds([10, 20]) == [10, 20]
    with pytest.raises(ValueError):
        resolve_val_seeds(0)


def test_select_stratified_val_pool_warns_on_shortfall(tmp_path, capsys):
    # Build a tiny manifest with 2 free, 1 moderate, 3 heavy, 2 oversat
    scenarios = []
    for reg, n in (("free", 2), ("moderate", 1), ("heavy", 3), ("oversat", 2)):
        for i in range(n):
            f = tmp_path / f"{reg}_{i}.rou.xml"
            f.write_text("<routes/>")
            scenarios.append({
                "id": f"val-{reg}-{i}",
                "split": "val",
                "file": str(f),
                "status": "ok",
                "regime_actual": reg,
            })
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"schema_version": 2, "scenarios": scenarios}))
    sc_cfg = {"manifest": str(manifest_path), "network_dir": str(tmp_path), "val_split": "val"}

    selected = select_stratified_val_pool(sc_cfg, per_regime=2)
    captured = capsys.readouterr().out
    assert "moderate: 1/2" in captured
    counts = collections.Counter(p["meta"]["regime_actual"] for p in selected)
    assert counts == {"free": 2, "moderate": 1, "heavy": 2, "oversat": 2}


def test_derive_runtime_scaling_episodes_per_iter():
    scaling_cfg = {"target_episodes_per_iter": 8, "minibatch_per_iter": 4, "target_agent_steps": 500000}
    r24 = derive_runtime_scaling(
        num_agents=3,
        num_seconds=3600,
        cycle_time=120,
        scaling_cfg=scaling_cfg,
        num_iterations_cfg="auto",
        num_workers_cfg=8,
        scenarios=True,
        min_episodes_per_iter=24,
    )
    r32 = derive_runtime_scaling(
        num_agents=3,
        num_seconds=3600,
        cycle_time=120,
        scaling_cfg=scaling_cfg,
        num_iterations_cfg="auto",
        num_workers_cfg=8,
        scenarios=True,
        min_episodes_per_iter=32,
    )
    assert r24["episodes_per_iter"] == 24
    assert r32["episodes_per_iter"] == 32
    assert r24["train_batch_size"] == 3 * 30 * 24
    assert r32["train_batch_size"] == 3 * 30 * 32


def test_stratified_bootstrap_ci_and_checkpoint_stats():
    rows = []
    for reg, base in (("free", 0.10), ("moderate", 0.20), ("heavy", 0.05), ("oversat", -0.05)):
        for i in range(6):
            rows.append({
                "scenario_id": f"{reg}-{i}",
                "regime": reg,
                "seed": 42 + (i % 3),
                "R_ai": 1.0,
                "R_ft": 1.0,
                "R_zero": 1.0,
                "gain": base + (i - 2.5) * 0.01,
                "gain_vs_zero": base,
            })
    stats = compute_checkpoint_stats(rows, n_bootstrap=500, seed=42)
    assert pytest.approx(stats["regime_mean_gain"], abs=1e-9) == 0.075
    assert stats["ci90_low"] < stats["regime_mean_gain"] < stats["ci90_high"]
    lo2, hi2 = stratified_regime_bootstrap_ci(rows, n_bootstrap=500, seed=42)
    assert lo2 == stats["ci90_low"] and hi2 == stats["ci90_high"]
