"""Tests of the scenario pipeline v2 (HUONG_DAN_KICH_BAN_V2_TONG_QUAT.md §8).

1–6  pure Python (no SUMO).
7–11 need SUMO (+ the leductho / grid4x4 networks); 8 is slow → RUN_SLOW=1.
12   needs SUMO + Ray; slow → RUN_SLOW=1 (smoke train, see also the report).
"""

from __future__ import annotations

import collections
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config.config_loader import (  # noqa: E402
    DEFAULT_SUMO_OPTS,
    build_sumo_args,
    fraction_schedule_to_timesteps,
    get_gridlock_config,
    get_sumo_config,
    get_warmup_config,
    load_scenario_pool,
    regime_from_level,
)
from src.environment.drl_algo.scenario_sampler import (  # noqa: E402
    ScenarioSampler,
    WarmupSampler,
    apply_regime_floor,
    regime_index,
)
from src.scenarios.labels import label_regime, label_status, relative_slope, run_metrics, sustainable  # noqa: E402
from src.scenarios.sampling import (  # noqa: E402
    deep_merge,
    intended_regime_sequence,
    largest_remainder,
    load_spec,
    make_profile,
    sample_scenario,
    split_quota,
    spatial_weights,
)

SUMO_AVAILABLE = shutil.which("sumo") is not None
RUN_SLOW = os.environ.get("RUN_SLOW") == "1"
try:
    import ray  # noqa: F401
    RAY_AVAILABLE = True
except ImportError:
    RAY_AVAILABLE = False


def _fake_network(n_src=6, n_dst=5):
    srcs = [{"edge": f"s{i}", "lanes": 1 + i % 3, "group": "major" if i % 2 else "minor",
             "nearest_tls": f"T{i % 3}"} for i in range(n_src)]
    dsts = [{"edge": f"d{i}", "lanes": 1 + i % 2} for i in range(n_dst)]
    return {"sources": srcs, "destinations": dsts}


# ---------------------------------------------------------------------------
# 1. Spec merge
# ---------------------------------------------------------------------------

def test_deep_merge_and_override(tmp_path):
    base = {"a": 1, "b": {"x": 1, "y": [1, 2]}, "c": {"k": {"v": 1}}}
    out = deep_merge(base, {"b": {"y": [3]}, "c": {"k": {"w": 2}}, "d": 4})
    assert out == {"a": 1, "b": {"x": 1, "y": [3]}, "c": {"k": {"v": 1, "w": 2}}, "d": 4}
    assert base["b"]["y"] == [1, 2]  # not mutated

    ov = tmp_path / "scenario_spec_v2.yml"
    ov.write_text("splits:\n  train: {n: 10}\nregimes:\n  heavy: {rho: [0.9, 1.0]}\n")
    spec = load_spec(ov)
    default = load_spec()
    assert spec["splits"]["train"]["n"] == 10
    assert spec["splits"]["train"]["regime_weights"] == default["splits"]["train"]["regime_weights"]
    assert spec["regimes"]["heavy"]["rho"] == [0.9, 1.0]
    assert spec["regimes"]["free"] == default["regimes"]["free"]


def test_spec_validation_rejects_bad_values(tmp_path):
    ov = tmp_path / "bad.yml"
    ov.write_text("time_slice_s: 7\n")
    with pytest.raises(ValueError):
        load_spec(ov)
    ov.write_text("profiles:\n  weird: {weight: 1}\n")
    with pytest.raises(ValueError):
        load_spec(ov)


# ---------------------------------------------------------------------------
# 2. Sampling: reproducible, splits disjoint
# ---------------------------------------------------------------------------

def test_sampling_reproducible_and_splits_disjoint():
    spec = load_spec()
    net = _fake_network()
    seeds = {}
    for split in ("train", "val", "test", "ood"):
        regs = intended_regime_sequence(spec, split)
        assert collections.Counter(regs) == collections.Counter(
            {r: k for r, k in split_quota(spec, split).items() if k})
        a = [sample_scenario(spec, net, split, i, r, 5000.0) for i, r in enumerate(regs)]
        b = [sample_scenario(spec, net, split, i, r, 5000.0) for i, r in enumerate(regs)]
        assert a == b
        seeds[split] = {p["scenario_seed"] for p in a}
        assert len(seeds[split]) == len(a)
        for p in a:
            lo, hi = (spec["splits"]["ood"]["regimes"] if split == "ood" else spec["regimes"])[p["regime_intended"]]["rho"]
            assert lo <= p["rho"] <= hi
            assert abs(np.mean(p["profile_factors"]) - 1.0) < 1e-3
            assert abs(sum(p["source_weights"].values()) - 1.0) < 1e-4
            assert abs(sum(p["dest_weights"].values()) - 1.0) < 1e-4
            n_slices = (spec["horizon_s"] + spec["warmup_max_s"]) // spec["time_slice_s"]
            assert len(p["profile_factors"]) == n_slices
    for s1 in seeds:
        for s2 in seeds:
            if s1 < s2:
                assert not (seeds[s1] & seeds[s2]), (s1, s2)
    # A refill tag changes the seed.
    p0 = sample_scenario(spec, net, "train", 3, "heavy", 5000.0)
    p1 = sample_scenario(spec, net, "train", 3, "heavy", 5000.0, tag="refill1")
    assert p0["scenario_seed"] != p1["scenario_seed"]


def test_quota_and_profiles_and_spatial():
    assert largest_remainder(160, {"free": .15, "moderate": .30, "heavy": .35, "oversat": .20}) == \
        {"free": 24, "moderate": 48, "heavy": 56, "oversat": 32}
    assert sum(largest_remainder(7, {"a": 1, "b": 1, "c": 1}).values()) == 7
    spec = load_spec()
    assert split_quota(spec, "val") == {"free": 6, "moderate": 6, "heavy": 6, "oversat": 6}
    rng = np.random.default_rng(0)
    rec, _ = make_profile("recovery", {}, 15, rng)
    assert rec[:5].mean() > 1.2 and rec[-5:].mean() < 0.8
    sh, p = make_profile("shock", {"spike": [2.0, 2.0], "spike_len_slices": [2, 2]}, 15, rng)
    assert p["spike_len_slices"] == 2 and sh.max() / np.median(sh) == pytest.approx(2.0)
    net = _fake_network()
    w, p = spatial_weights("axis_major", {"share": [0.7, 0.7]}, net["sources"], np.random.default_rng(0))
    major = sum(v for s, v in zip(net["sources"], w.values()) if s["group"] == "major")
    assert major == pytest.approx(0.7, abs=1e-4)
    w, p = spatial_weights("hotspot", {"boost": [2.0, 2.0]}, net["sources"], np.random.default_rng(1))
    hot = [s for s in net["sources"] if s["nearest_tls"] == p["hotspot_tls"]]
    cold = [s for s in net["sources"] if s["nearest_tls"] != p["hotspot_tls"]]
    assert w[hot[0]["edge"]] / hot[0]["lanes"] == pytest.approx(2 * w[cold[0]["edge"]] / cold[0]["lanes"], rel=1e-3)


# ---------------------------------------------------------------------------
# 3. regime_actual / status from synthetic metrics
# ---------------------------------------------------------------------------

VCFG = {"insertion_ok": 0.97, "insertion_heavy": 0.85, "broken_insertion": 0.5,
        "gridlock_no_arrival_s": 600, "gridlock_min_vehicles": 50}
TH = {"delay_free_moderate": 60.0, "delay_moderate_heavy": 120.0}


def _m(**kw):
    base = {"insertion_ratio": 1.0, "growth_end": 0.0, "growth_max": 0.0, "mean_delay": 30.0,
            "not_allowed": 0, "no_route": 0, "longest_no_arrival_s": 0.0}
    base.update(kw)
    return base


@pytest.mark.parametrize("metrics,regime", [
    (_m(), "free"),
    (_m(mean_delay=59.9), "free"),
    (_m(mean_delay=60.0), "moderate"),
    (_m(mean_delay=119.0), "moderate"),
    (_m(mean_delay=120.0), "heavy"),
    (_m(mean_delay=80.0, growth_max=0.05), "heavy"),       # queue grew and cleared
    (_m(mean_delay=30.0, growth_max=0.05), "free"),        # demand peak only, low delay
    (_m(insertion_ratio=0.96), "heavy"),
    (_m(insertion_ratio=0.85), "heavy"),
    (_m(insertion_ratio=0.849), "oversat"),
    (_m(growth_end=0.021), "oversat"),                     # queue still growing at the end
])
def test_label_regime(metrics, regime):
    assert label_regime(metrics, TH, VCFG, slope_tol=0.02) == regime


def test_label_status():
    assert label_status(_m(), VCFG) == ("ok", None)
    assert label_status(_m(insertion_ratio=0.6), VCFG)[0] == "ok"          # oversaturated is NOT broken
    assert label_status(_m(insertion_ratio=0.49), VCFG)[0] == "broken"
    assert label_status(_m(not_allowed=1), VCFG)[0] == "broken"
    assert label_status(_m(no_route=2), VCFG)[0] == "broken"
    assert label_status(_m(longest_no_arrival_s=600), VCFG)[0] == "broken"
    assert label_status(_m(longest_no_arrival_s=599), VCFG)[0] == "ok"
    assert label_status({**_m(), "error": "boom"}, VCFG)[0] == "broken"


def test_run_metrics_synthetic_series():
    t = np.arange(0, 3901, 1.0)
    running = np.full_like(t, 100.0)
    arrived = np.floor(t / 2.0)  # one arrival every 2 s
    s = {"time": t, "running": running, "waiting": np.zeros_like(t), "arrived": arrived,
         "inserted": arrived + 100, "loaded": arrived + 100, "halting": np.zeros_like(t), "teleports": 0 * t}
    departs = np.arange(0, 4500, 2.0)
    m = run_metrics(s, departs, 300, 3900)
    assert m["insertion_ratio"] == 1.0 and abs(m["slope_vehicles"]) < 1e-9 and abs(m["growth_end"]) < 1e-6
    # Growing network + backlog → oversaturated signature.
    s2 = dict(s, running=100 + t / 10.0, waiting=np.maximum(0, t - 2000) / 5.0)
    m2 = run_metrics(s2, departs, 300, 3900)
    assert m2["growth_end"] > 0.02 and m2["slope_vehicles"] > 0 and m2["insertion_ratio"] < 1
    # Deadlock: no arrival from t=1000 with 100 vehicles in the network.
    s3 = dict(s, arrived=np.where(t < 1000, arrived, arrived[1000]))
    assert run_metrics(s3, departs, 300, 3900)["longest_no_arrival_s"] >= 2800
    assert relative_slope(np.arange(10) * 60.0, np.full(10, 5.0)) == pytest.approx(0.0, abs=1e-12)
    assert sustainable([{"insertion_ratio": 0.98, "slope_vehicles": 0.01},
                        {"insertion_ratio": 0.97, "slope_vehicles": 0.03}], 0.97, 0.02)  # mean of seeds
    assert not sustainable([{"insertion_ratio": 0.96, "slope_vehicles": 0.0}], 0.97, 0.02)


# ---------------------------------------------------------------------------
# 4. Samplers
# ---------------------------------------------------------------------------

def _regime_pool():
    pool = []
    for r, n in (("free", 3), ("moderate", 5), ("heavy", 4), ("oversat", 2)):
        for k in range(n):
            pool.append({"id": f"{r}{k}", "files": [f"/tmp/{r}{k}.xml"], "meta": {"regime_actual": r}})
    return pool


def test_by_regime_frequencies():
    w = {"free": 0.15, "moderate": 0.30, "heavy": 0.35, "oversat": 0.20}
    s = ScenarioSampler(_regime_pool(), {"sampling": "by_regime", "regime_weights": w}, seed=(1, 1, 0))
    n = 8000
    c = collections.Counter(s.next()["meta"]["regime_actual"] for _ in range(n))
    for r, p in w.items():
        assert abs(c[r] / n - p) < 0.03, (r, c[r] / n, p)
    # Uniform inside a regime.
    s.reseed((1, 1, 0))
    ids = collections.Counter(x["id"] for x in (s.next() for _ in range(n)) if x["meta"]["regime_actual"] == "oversat")
    assert abs(ids["oversat0"] - ids["oversat1"]) / sum(ids.values()) < 0.1


def test_by_regime_missing_regime_renormalised():
    pool = [p for p in _regime_pool() if p["meta"]["regime_actual"] != "oversat"]
    s = ScenarioSampler(pool, {"sampling": "by_regime",
                               "regime_weights": {"free": 1, "moderate": 1, "heavy": 2, "oversat": 5}}, seed=0)
    c = collections.Counter(s.next()["meta"]["regime_actual"] for _ in range(4000))
    assert abs(c["heavy"] / 4000 - 0.5) < 0.04


def test_plr_floor_and_priority():
    pool = _regime_pool()
    cfg = {"sampling": "plr", "plr": {"lambda_stale": 0.0, "beta": 0.3, "regime_floor": 0.10}}
    s = ScenarioSampler(pool, cfg, seed=3)
    # High score for one heavy scenario, low for the rest.
    for i, p in enumerate(pool):
        s.update_score(i, 5.0 if p["id"] == "heavy0" else 0.01 * (i + 1))
    probs = s.plr_probs()
    assert probs.sum() == pytest.approx(1.0)
    regimes = [p["meta"]["regime_actual"] for p in pool]
    for r in set(regimes):
        assert sum(pr for pr, x in zip(probs, regimes) if x == r) >= 0.10 - 1e-9
    c = collections.Counter(s.next()["id"] for _ in range(3000))
    assert c.most_common(1)[0][0] == "heavy0"
    assert s.stats()["plr_entropy"] > 0
    # Floor helper on its own.
    p = apply_regime_floor(np.array([0.97, 0.01, 0.01, 0.01]), ["a", "b", "c", "c"], 0.1)
    assert p[1] == pytest.approx(0.1) and p[2] + p[3] == pytest.approx(0.1)
    assert regime_index("heavy") == 2 and regime_index("??") == 4


def test_warmup_sampler_stream():
    cfg = {"enabled": True, "train_s": [0, 900], "eval_s": 300}
    a = WarmupSampler(cfg, "train", seed=(1, 2, 0))
    b = WarmupSampler(cfg, "train", seed=(1, 2, 0))
    seq = [a.next() for _ in range(50)]
    assert seq == [b.next() for _ in range(50)] and 0 <= min(seq) and max(seq) <= 900 and len(set(seq)) > 10
    assert {WarmupSampler(cfg, "eval", seed=1).next() for _ in range(3)} == {300}
    assert WarmupSampler({**cfg, "enabled": False}, "train", seed=1).next() == 0


# ---------------------------------------------------------------------------
# 5. Manifest v1 + v2
# ---------------------------------------------------------------------------

def _write(path: Path, text: str = "<routes/>"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_manifest_v1_and_v2(tmp_path):
    net = tmp_path / "net"
    _write(net / "s" / "a.rou.xml")
    _write(net / "s" / "b.rou.xml")
    v1 = {"version": 1, "ft_sumo_seed": 42, "scenarios": [
        {"id": "a", "split": "val", "file": "s/a.rou.xml", "level": 0.7, "level_name": "L070",
         "validation": {"passed": True, "ft_raw_reward_tw": -1.0}},
        {"id": "b", "split": "val", "file": "s/b.rou.xml", "level": 1.0,
         "validation": {"passed": False, "ft_raw_reward_tw": -2.0}}]}
    (net / "m1.json").write_text(json.dumps(v1))
    pool = load_scenario_pool({"manifest": str(net / "m1.json"), "network_dir": str(net)}, "val")
    assert [p["id"] for p in pool] == ["a"]
    assert pool[0]["meta"]["regime_actual"] == "moderate"          # derived from the level
    assert pool[0]["meta"]["ft_by_seed"] == [{"seed": 42, "rtw": -1.0}]

    v2 = {"schema_version": 2, "ft_sumo_seed": 42, "scenarios": [
        {"id": "a", "split": "val", "file": "s/a.rou.xml", "rho": 0.9, "regime_intended": "heavy",
         "regime_actual": "oversat", "profile": "shock", "spatial": "hotspot", "status": "ok",
         "ft_by_seed": [{"seed": 42, "rtw": -1.5}, {"seed": 43, "rtw": -1.7}]},
        {"id": "b", "split": "val", "file": "s/b.rou.xml", "rho": 0.4, "regime_actual": "free",
         "status": "broken", "ft_by_seed": []}]}
    (net / "m2.json").write_text(json.dumps(v2))
    pool = load_scenario_pool({"manifest": str(net / "m2.json"), "network_dir": str(net)}, "val")
    assert [p["id"] for p in pool] == ["a"]
    m = pool[0]["meta"]
    assert m["regime_actual"] == "oversat" and m["rho"] == 0.9 and m["spatial"] == "hotspot"
    assert m["ft_raw_reward_tw"] == -1.5 and m["ft_sumo_seed"] == 42 and len(m["ft_by_seed"]) == 2
    assert regime_from_level(0.3) == "free" and regime_from_level(1.2) == "oversat"


def test_validation_jobs_and_regime_mean():
    from src.evaluation.scenario_eval import summarize_validation, validation_jobs

    pool = [{"id": "a", "meta": {"regime_actual": "free", "ft_by_seed": [{"seed": 1, "rtw": -1.0},
                                                                         {"seed": 2, "rtw": -2.0}]}},
            {"id": "b", "meta": {"regime_actual": "free", "ft_by_seed": [{"seed": 1, "rtw": -1.0}]}},
            {"id": "c", "meta": {"regime_actual": "oversat", "ft_raw_reward_tw": -4.0, "ft_sumo_seed": 7}}]
    jobs = validation_jobs(pool)
    assert [(j["scenario"]["id"], j["seed"]) for j in jobs] == [("a", 1), ("a", 2), ("b", 1), ("c", 7)]
    rows = [{"id": "a", "regime": "free", "rtw": 0, "gain": 0.2}, {"id": "a", "regime": "free", "rtw": 0, "gain": 0.0},
            {"id": "b", "regime": "free", "rtw": 0, "gain": 0.3}, {"id": "c", "regime": "oversat", "rtw": 0, "gain": -0.1}]
    s = summarize_validation(rows, 4)
    # free: mean(0.1, 0.3) = 0.2; oversat: -0.1 → mean over regimes 0.05 (not the scenario mean 0.1)
    assert s["val_gain_vs_ft_mean"] == pytest.approx(0.05)
    assert s["val_gain_vs_ft_scenario_mean"] == pytest.approx(0.1)
    assert s["val_complete"] == 1.0 and s["val_gain/regime=free"] == pytest.approx(0.2)


# ---------------------------------------------------------------------------
# 6. Schedules, sumo block
# ---------------------------------------------------------------------------

def test_fraction_schedule_to_timesteps():
    sch = fraction_schedule_to_timesteps([[0, 3e-4], [0.6, 1e-4], [1.0, 1e-4]], 400 * 2400)
    assert sch == [[0, 3e-4], [576000, 1e-4], [960000, 1e-4]]
    assert fraction_schedule_to_timesteps(None, 10) is None
    assert fraction_schedule_to_timesteps([[0.5, 1.0]], 100) == [[0, 1.0], [50, 1.0]]
    with pytest.raises(ValueError):
        fraction_schedule_to_timesteps([[0, 1.0], [1.5, 0.5]], 100)
    if RAY_AVAILABLE:
        from ray.rllib.utils.schedules import PiecewiseSchedule  # same interpolation as the policy mixins

        ps = PiecewiseSchedule(sch, outside_value=sch[-1][-1], framework=None)
        assert ps.value(288000) == pytest.approx(2e-4)
        assert ps.value(10 ** 7) == pytest.approx(1e-4)


def test_sumo_block_defaults_reproduce_old_string():
    assert build_sumo_args(get_sumo_config({})) == DEFAULT_SUMO_OPTS
    assert build_sumo_args(None) == DEFAULT_SUMO_OPTS
    assert "--no-internal-links" not in build_sumo_args({"internal_links": True})
    assert get_sumo_config({"environment": {"time_to_teleport": 500}})["time_to_teleport"] == 500
    assert get_sumo_config({"environment": {"time_to_teleport": 500}, "sumo": {"time_to_teleport": 300}})[
        "time_to_teleport"] == 300
    with pytest.raises(ValueError):
        get_sumo_config({"sumo": {"bogus": 1}})
    assert not get_warmup_config({})["enabled"] and not get_gridlock_config({})["enabled"]


# ---------------------------------------------------------------------------
# 7. analyze (SUMO tools)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not SUMO_AVAILABLE, reason="SUMO not installed")
@pytest.mark.parametrize("network", ["leductho", "grid4x4"])
def test_analyze_network(network):
    from src.scenarios.network_profile import analyze_network
    from tools.demand_common import read_net

    d = ROOT / "network" / network
    prof = analyze_network(read_net(str(d / f"{network}.net.xml")), str(d / f"{network}.net.xml"),
                           str(d / f"{network}.rou.xml"), load_spec(), str(d / "intersection_config.json"),
                           str(d / "detector.add.xml"))
    assert prof["sources"] and prof["destinations"]
    assert {s["group"] for s in prof["sources"]} == {"major", "minor"}
    assert all(s["allows"] for s in prof["sources"])
    assert any(s["nearest_tls"] for s in prof["sources"])
    assert prof["detector_coverage"] and prof["detector_coverage_summary"]["lanes"] > 0
    assert abs(sum(prof["vehicle_mix"].values()) - 1) < 1e-9
    if network == "leductho":  # corridor: the PCA axis is clear
        assert prof["axis"]["mode"] == "pca" and prof["axis"]["eigen_ratio"] > 10
        assert prof["detector_coverage_summary"]["without_detector"] == 0


# ---------------------------------------------------------------------------
# 8. calibrate (reduced) — slow
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not (SUMO_AVAILABLE and RAY_AVAILABLE and RUN_SLOW), reason="slow (RUN_SLOW=1), SUMO")
def test_calibrate_reduced(tmp_path):
    import subprocess

    spec = tmp_path / "spec.yml"
    spec.write_text("horizon_s: 1200\nwarmup_max_s: 300\nwarmup_eval_s: 300\n"
                    "calibration: {bisect_rounds: 2, slope_window_s: 600, curve_rho: [0.5]}\n")
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_scenarios.py"), "--network", "leductho",
                        "--spec", str(spec), "--stages", "analyze,calibrate", "--jobs", "4", "--out-dir", str(out)],
                       capture_output=True, text=True, timeout=3600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    cal = json.loads((out / "calibration.json").read_text())
    assert cal["d_cap"] > 0
    assert cal["checks"]["half_sustainable"] and cal["checks"]["double_fails"]
    ok = [p["d_vph"] for p in cal["points"] if p["sustainable"]]
    assert max(ok) == pytest.approx(cal["d_cap"])


# ---------------------------------------------------------------------------
# 9–11. Environment: warm-up, gridlock truncation, internal links
# ---------------------------------------------------------------------------

LDT = ROOT / "network" / "leductho"


def _env_kwargs(route_files, **over):
    from src.config import build_cycle_override, get_env_config, get_reward_config, load_model_config

    y = load_model_config()
    env = get_env_config(y)
    rew = get_reward_config(y)
    kw = dict(
        net_file=str(LDT / "leductho.net.xml"), route_file=",".join(route_files), use_gui=False,
        num_seconds=600, max_green=env["max_green"], min_green=env["min_green"], cycle_time=env["cycle_time"],
        yellow_time=env["yellow_time"], time_to_teleport=300, single_agent=False,
        preprocessing_config=str(LDT / "intersection_config.json"),
        additional_sumo_cmd=build_sumo_args({"internal_links": over.pop("internal_links", True)},
                                            str(LDT / "detector.add.xml")),
        reward_fn=rew["reward_fn"], reward_weights=rew["reward_weights"], use_phase_standardizer=True,
        use_neighbor_obs=True, max_neighbors=4, sumo_seed=42, sumo_warnings=False,
        cycle_config=build_cycle_override(env["cycle_config"], "native"), compat_legacy=False,
        aggregation={"sampling_interval_s": 10}, add_per_agent_info=True, add_system_info=False,
        action_mode="discrete_adjustment",
    )
    kw.update(over)
    return kw


def _flat_obs(o):
    if isinstance(o, dict):
        return np.concatenate([np.asarray(v, dtype=float).reshape(-1) for v in o.values()])
    return np.asarray(o, dtype=float).reshape(-1)


@pytest.mark.skipif(not (SUMO_AVAILABLE and RAY_AVAILABLE), reason="SUMO + env deps required")
def test_warmup_env():
    from src.environment.drl_algo.env import SumoEnvironment

    routes = [str(LDT / "leductho.rou.xml"), str(LDT / "leductho-base.rou.xml")]
    env = SumoEnvironment(**_env_kwargs(routes, warmup={"enabled": True, "eval_s": 300, "train_s": [0, 900]},
                                        warmup_mode="eval"))
    env.simulator.debug_phase_timing = True
    env.simulator.log_cycles = False
    try:
        obs, _ = env.reset(seed=42)
        assert env.warmup_s == 300 and env.simulator.get_sim_time() == pytest.approx(300)
        assert any(np.abs(_flat_obs(o)).sum() > 0 for o in obs.values())  # traffic already observed
        cycles = env.get_cycle_times()
        done = False
        while not done:
            acts = {ts: env.action_spaces(ts).sample() for ts in obs} if obs else {}
            obs, _, dones, info = env.step(acts)
            done = dones["__all__"]
        assert env.simulator.get_sim_time() == pytest.approx(300 + 600)  # exactly num_seconds of control
        for ts, log in env.simulator.replan_log.items():
            times = [e["t"] for e in log]
            assert times[0] == pytest.approx(300)
            assert all(t == pytest.approx(300 + k * cycles[ts]) for k, t in enumerate(times)), (ts, times)
    finally:
        env.close()


@pytest.mark.skipif(not (SUMO_AVAILABLE and RAY_AVAILABLE), reason="SUMO + Ray required")
def test_gridlock_truncation(tmp_path):
    """Vehicles stopping on the boundary edges for the whole episode: no arrival → truncated."""
    from src.environment.rllib_utils import SumoMultiAgentEnv

    from src.scenarios.network_profile import analyze_network
    from tools.demand_common import read_net, route_exists

    net = read_net(str(LDT / "leductho.net.xml"))
    prof = analyze_network(net, str(LDT / "leductho.net.xml"), str(LDT / "leductho.rou.xml"), load_spec(),
                           str(LDT / "intersection_config.json"), str(LDT / "detector.add.xml"))
    prof["reachable"] = {"passenger": {
        s["edge"]: [d["edge"] for d in prof["destinations"]
                    if d["edge"] != s["reverse"] and route_exists(net, s["edge"], d["edge"], "passenger")]
        for s in prof["sources"]}}
    lines = ['<routes>']
    k = 0
    for i in range(12):  # sorted by departure time
        for s in prof["sources"]:
            dsts = (prof["reachable"].get("passenger") or {}).get(s["edge"])
            if not dsts:
                continue
            lines.append(f'  <trip id="v{k}" type="car" depart="{i * 2}" from="{s["edge"]}" to="{dsts[0]}" '
                         f'departLane="free" departPos="base"><stop edge="{dsts[0]}" endPos="5" duration="100000"/></trip>')
            k += 1
    lines.append('</routes>')
    rf = tmp_path / "stuck.rou.xml"
    rf.write_text("\n".join(lines))
    env = SumoMultiAgentEnv(**_env_kwargs([str(LDT / "leductho.rou.xml"), str(rf)], num_seconds=1800,
                                          time_to_teleport=-1,
                                          gridlock_truncate={"enabled": True, "no_arrival_s": 120, "min_vehicles": 20}))
    env.simulator.log_cycles = False
    try:
        obs, _ = env.reset(seed=1)
        while True:
            acts = {ts: env.action_spaces(ts).sample() for ts in obs}
            obs, rew, terms, truncs, infos = env.step(acts)
            if truncs["__all__"]:
                break
        assert env.gridlock_truncated
        assert env.simulator.get_sim_time() < 1800
        assert not terms["__all__"] and all(truncs[ts] for ts in env.ts_ids)
        assert set(obs) == set(env.ts_ids) and set(rew) == set(env.ts_ids)  # every agent gets obs/reward
    finally:
        env.close()


@pytest.mark.skipif(not (SUMO_AVAILABLE and RAY_AVAILABLE), reason="SUMO + env deps required")
def test_internal_links_same_feature_shapes():
    from src.environment.drl_algo.env import SumoEnvironment

    routes = [str(LDT / "leductho.rou.xml"), str(LDT / "leductho-base.rou.xml")]
    shapes = {}
    for il in (False, True):
        env = SumoEnvironment(**_env_kwargs(routes, internal_links=il, num_seconds=400))
        env.simulator.log_cycles = False
        try:
            obs, _ = env.reset(seed=3)
            done = False
            while not done:
                acts = {ts: env.action_spaces(ts).sample() for ts in obs}
                obs, _, dones, _ = env.step(acts)
                done = dones["__all__"]
            shapes[il] = {ts: _flat_obs(o).shape for ts, o in obs.items()}
            assert all(np.isfinite(_flat_obs(o)).all() for o in obs.values())
            # Internal lanes are never observed: controlled lanes are the incoming ones only.
            for ts in env.ts_ids:
                assert not any(l.startswith(":") for l in env.simulator.traffic_signals[ts].lanes)
        finally:
            env.close()
    assert shapes[False] == shapes[True]


# ---------------------------------------------------------------------------
# 12. smoke train (slow)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not (SUMO_AVAILABLE and RAY_AVAILABLE and RUN_SLOW), reason="slow (RUN_SLOW=1), SUMO + Ray")
@pytest.mark.parametrize("network", ["leductho", "grid4x4"])
def test_smoke_train_v2(tmp_path, network):
    import subprocess

    import yaml

    manifest = ROOT / "network" / network / "scenarios_v2" / "manifest.json"
    if not manifest.exists():
        pytest.skip(f"no v2 manifest for {network}: python scripts/build_scenarios.py --network {network}")
    y = yaml.safe_load((ROOT / "src" / "config" / "model_config.yml").read_text())
    y["network"].update({"name": network, "net_file": f"{network}.net.xml", "route_files": [f"{network}.rou.xml"]})
    y["network"]["scenarios"]["val_every"] = 2
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(yaml.safe_dump(y))
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "train_mgmq_ppo.py"), "--config", str(cfg),
                        "--network", network, "--iterations", "2", "--workers", "2", "--output-dir", str(tmp_path),
                        "--experiment-name", "smoke"], capture_output=True, text=True, timeout=7200)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    assert list(tmp_path.glob("smoke/**/val_history.csv"))
