"""Tests for multi-scenario training (HUONG_DAN_DA_KICH_BAN.md §7).

1–2: pure Python (sampler, manifest loader).
3–5: need SUMO + the leductho network.
6:   needs SUMO + Ray; slow (~minutes) → only with RUN_SLOW=1.
7:   regression without scenarios: tests/test_heterogeneous_cycles.py::test_sumo_legacy_regression
     plus test_no_scenario_block_keeps_route_file below.
"""

from __future__ import annotations

import collections
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.environment.drl_algo.scenario_sampler import BASE_INDEX, ScenarioSampler  # noqa: E402

NET_DIR = ROOT / "network" / "leductho"
SUMO_AVAILABLE = shutil.which("sumo") is not None and (NET_DIR / "leductho.net.xml").exists()
try:
    import ray  # noqa: F401
    RAY_AVAILABLE = True
except ImportError:
    RAY_AVAILABLE = False


def _pool(n_fam=4, per_fam=3):
    pool = []
    for f in range(n_fam):
        for k in range(per_fam):
            pool.append({"id": f"s{f}_{k}", "family": f"L{f}|flat|bal", "files": [f"/tmp/s{f}_{k}.rou.xml"],
                         "meta": {"level": 0.5 + 0.1 * f, "ft_sumo_seed": 7}})
    return pool


BASE = {"id": "real_base", "family": "real_base", "files": ["/tmp/base.rou.xml"], "meta": {"level": 1.0}}


# ---------------------------------------------------------------------------
# 1. ScenarioSampler
# ---------------------------------------------------------------------------

def test_sampler_reproducible():
    a = ScenarioSampler(_pool(), {"sampling": "uniform"}, seed=(42, 1, 0))
    b = ScenarioSampler(_pool(), {"sampling": "uniform"}, seed=(42, 1, 0))
    seq_a = [(s["id"], s["sumo_seed"]) for s in (a.next() for _ in range(50))]
    seq_b = [(s["id"], s["sumo_seed"]) for s in (b.next() for _ in range(50))]
    assert seq_a == seq_b
    a.reseed((42, 1, 0))
    assert [(s["id"], s["sumo_seed"]) for s in (a.next() for _ in range(50))] == seq_a


def test_sampler_workers_differ():
    seqs = []
    for w in range(1, 4):
        s = ScenarioSampler(_pool(), {"sampling": "uniform"}, seed=(42, w, 0), worker_index=w)
        seqs.append([s.next()["id"] for _ in range(30)])
    assert seqs[0] != seqs[1] and seqs[1] != seqs[2] and seqs[0] != seqs[2]


def test_sampler_sumo_seed_modes():
    per_ep = ScenarioSampler(_pool(), {"sumo_seed_mode": "per_episode"}, seed=(1, 2, 0))
    seeds = [per_ep.next()["sumo_seed"] for _ in range(20)]
    assert len(set(seeds)) == 20 and all(0 <= s < 2 ** 31 for s in seeds)
    fixed = ScenarioSampler(_pool(), {"sumo_seed_mode": "fixed"}, seed=(1, 2, 0))
    assert {fixed.next()["sumo_seed"] for _ in range(10)} == {7}  # meta.ft_sumo_seed
    rnd = ScenarioSampler(_pool(), {"sumo_seed_mode": "random"}, seed=(1, 2, 0))
    assert {rnd.next()["sumo_seed"] for _ in range(10)} == {None}


def test_sampler_family_weights():
    cfg = {"sampling": "by_family", "family_weights": {"L3|*|*": 3.0, "L0|*": 0.0}}
    s = ScenarioSampler(_pool(), cfg, seed=(0, 1, 0))
    n = 6000
    fams = collections.Counter(s.next()["family"] for _ in range(n))
    assert fams["L0|flat|bal"] == 0
    # weights 0, 1, 1, 3 → expected shares 0, 0.2, 0.2, 0.6
    assert abs(fams["L3|flat|bal"] / n - 0.6) < 0.03
    assert abs(fams["L1|flat|bal"] / n - 0.2) < 0.03


def test_sampler_include_base_prob():
    never = ScenarioSampler(_pool(), {"include_base_prob": 0.0}, seed=0, base_scenario=BASE)
    assert all(never.next()["id"] != "real_base" for _ in range(500))
    always = ScenarioSampler(_pool(), {"include_base_prob": 1.0}, seed=0, base_scenario=BASE)
    s = always.next()
    assert s["id"] == "real_base" and s["index"] == BASE_INDEX
    some = ScenarioSampler(_pool(), {"include_base_prob": 0.25}, seed=0, base_scenario=BASE)
    share = np.mean([some.next()["id"] == "real_base" for _ in range(4000)])
    assert abs(share - 0.25) < 0.03
    with pytest.raises(ValueError):
        ScenarioSampler(_pool(), {"include_base_prob": 0.5}, seed=0)


def test_sampler_round_robin_offsets():
    pool = _pool(2, 4)  # 8 scenarios
    ids = [p["id"] for p in pool]
    w1 = ScenarioSampler(pool, {"sampling": "round_robin"}, seed=0, worker_index=1, num_workers=4)
    w3 = ScenarioSampler(pool, {"sampling": "round_robin"}, seed=0, worker_index=3, num_workers=4)
    assert [w1.next()["id"] for _ in range(8)] == ids
    assert [w3.next()["id"] for _ in range(8)] == ids[4:] + ids[:4]


def test_sampler_get_does_not_advance_stream():
    a = ScenarioSampler(_pool(), {}, seed=3)
    b = ScenarioSampler(_pool(), {}, seed=3)
    a.get("s2_1")
    assert a.next()["id"] == b.next()["id"]
    with pytest.raises(KeyError):
        a.get("nope")


def test_sampler_stream_independent_of_cycle_stream():
    """Scenario draws do not depend on how many cycle draws happened (separate RNG)."""
    from src.environment.drl_algo.cycle_schedule import CycleScheduler, TsTimingInfo

    timings = {"A": TsTimingInfo("A", 4, 12, 120, [27] * 4, 15, 90)}
    cyc = CycleScheduler({"mode": "random", "random": {"choices": [90, 120]}}, seed=(42, 1, 0))
    a = ScenarioSampler(_pool(), {}, seed=(42, 1, 0))
    b = ScenarioSampler(_pool(), {}, seed=(42, 1, 0))
    seq_a = []
    for _ in range(20):
        cyc.sample(timings)
        seq_a.append(a.next()["id"])
    assert seq_a == [b.next()["id"] for _ in range(20)]


# ---------------------------------------------------------------------------
# 2. Manifest loader
# ---------------------------------------------------------------------------

def _write_manifest(tmp_path, records, base=None):
    net = tmp_path / "network" / "toy"
    (net / "scenarios" / "train").mkdir(parents=True)
    (net / "toy.rou.xml").write_text("<routes/>")
    for r in records:
        if r.pop("_create", True):
            (net / r["file"]).write_text("<routes/>")
    manifest = {"ft_sumo_seed": 42, "scenarios": records, "base": base}
    (net / "scenarios" / "manifest.json").write_text(json.dumps(manifest))
    config = {"network": {"name": "toy", "base_path": str(net), "net_file": "toy.net.xml",
                          "scenarios": {"enabled": True}}}
    return config


def _rec(sid, split, passed=True, create=True):
    return {"id": sid, "split": split, "file": f"scenarios/train/{sid}.rou.xml", "level": 1.0,
            "profile": "flat", "skew": "bal", "family": "L100|flat|bal", "_create": create,
            "validation": {"passed": passed, "ft_raw_reward_tw": 0.5}}


def test_manifest_keeps_only_passed_of_split(tmp_path):
    from src.config import get_scenario_config, load_scenario_pool

    config = _write_manifest(tmp_path, [_rec("a", "train"), _rec("b", "train", passed=False),
                                        _rec("c", "val"), _rec("d", "train")])
    cfg = get_scenario_config(config)
    pool = load_scenario_pool(cfg, "train")
    assert [p["id"] for p in pool] == ["a", "d"]
    assert all(Path(f).is_absolute() and Path(f).exists() for p in pool for f in p["files"])
    assert pool[0]["meta"]["ft_raw_reward_tw"] == 0.5 and pool[0]["meta"]["ft_sumo_seed"] == 42
    assert [p["id"] for p in load_scenario_pool(cfg, "val")] == ["c"]
    json.dumps(pool)  # must be serialisable into env_config / mgmq_training_config.json
    assert cfg["vtype_files"][0].endswith("toy.rou.xml")


def test_manifest_missing_file_raises(tmp_path):
    from src.config import get_scenario_config, load_scenario_pool

    config = _write_manifest(tmp_path, [_rec("a", "train"), _rec("gone", "train", create=False)])
    with pytest.raises(FileNotFoundError, match="gone"):
        load_scenario_pool(get_scenario_config(config), "train")


def test_manifest_unknown_ids_and_empty_split(tmp_path):
    from src.config import get_scenario_config, load_scenario_pool

    cfg = get_scenario_config(_write_manifest(tmp_path, [_rec("a", "train")]))
    with pytest.raises(ValueError):
        load_scenario_pool(cfg, "train", ids=["a", "zzz"])
    with pytest.raises(ValueError):
        load_scenario_pool(cfg, "test")


def test_scenarios_disabled_or_missing_manifest(tmp_path):
    from src.config import get_scenario_config

    assert get_scenario_config({"network": {"name": "toy"}}) is None
    assert get_scenario_config({"network": {"name": "toy", "scenarios": {"enabled": False}}}) is None
    with pytest.raises(FileNotFoundError):
        get_scenario_config({"network": {"name": "toy", "base_path": str(tmp_path),
                                         "scenarios": {"enabled": True}}})
    with pytest.raises(ValueError):
        cfg = _write_manifest(tmp_path, [_rec("a", "train")])
        cfg["network"]["scenarios"]["sampling"] = "bogus"
        get_scenario_config(cfg)


def test_no_scenario_block_keeps_route_file():
    """Without network.scenarios the env config is unchanged (no scenario keys)."""
    from src.config import get_network_config, get_scenario_config

    config = {"network": {"name": "leductho", "route_files": ["leductho.rou.xml", "leductho-base.rou.xml"]}}
    assert get_scenario_config(config, ROOT) is None
    assert get_network_config(config, ROOT)["route_file"].endswith("leductho-base.rou.xml")


# ---------------------------------------------------------------------------
# 3. fix_demand_vtypes (SUMO)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not SUMO_AVAILABLE, reason="SUMO / leductho network not available")
def test_fix_demand_vtypes(tmp_path):
    from tools.fix_demand_vtypes import fix_demand

    out = tmp_path / "base.rou.xml"
    rep = fix_demand(str(NET_DIR / "leductho.net.xml"), str(NET_DIR / "leductho.rou.xml"),
                     str(NET_DIR / "leductho-demo.rou.xml"), str(out), seed=0, verbose=False)
    text = out.read_text()
    assert 'type="td_0"' not in text
    assert "<vType" not in text and "<vTypeDistribution" not in text
    assert rep["routes_out"] + rep["dropped_by_duarouter"] + rep["dropped_no_vtype"] == rep["trips_in"]
    root = ET.parse(out).getroot()
    assert all(v.get("departPos") == "base" for v in root.iter("vehicle"))
    proc = subprocess.run(["sumo", "-n", str(NET_DIR / "leductho.net.xml"),
                           "-r", f"{NET_DIR / 'leductho.rou.xml'},{out}", "--end", "5", "--no-step-log"],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 4. generate_scenarios with a tiny spec (SUMO)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not SUMO_AVAILABLE, reason="SUMO / leductho network not available")
def test_generate_scenarios_tiny_spec(tmp_path):
    import yaml

    from scripts.generate_scenarios import main as gen_main

    spec = yaml.safe_load((NET_DIR / "scenario_spec.yml").read_text())
    spec["levels"] = {"L040": 0.4}
    spec["profiles"] = {"flat": [1] * 12}
    spec["skews"] = {"ew70": {"EW": 0.7, "NS": 0.3}}
    spec["splits"] = {"train": {"seeds": [0], "combos": "all"}, "include_base_in": []}
    spec_file = tmp_path / "spec.yml"
    spec_file.write_text(yaml.safe_dump(spec))
    out_dir = tmp_path / "scen"
    gen_main(["--network", "leductho", "--spec", str(spec_file), "--splits", "train",
              "--out-dir", str(out_dir), "--jobs", "1", "--no-ft"])
    manifest = json.loads((out_dir / "manifest.json").read_text())
    (rec,) = manifest["scenarios"]
    f = Path(rec["file"])
    assert f.is_absolute() and f.exists()
    expected = manifest["base_veh_per_hour"] * 0.4
    assert abs(rec["veh_loaded"] - expected) <= 0.10 * expected
    ew = rec["source_share"]["E"] + rec["source_share"]["W"]
    assert abs(ew - 0.70) <= 0.05, rec["source_share"]
    v = rec["validation"]
    assert v["not_allowed"] == 0 and v["no_route"] == 0 and v["passed"]
    assert "<vType" not in f.read_text()


# ---------------------------------------------------------------------------
# 5. Env reset with a 2-scenario pool (SUMO)
# ---------------------------------------------------------------------------

def _env_kwargs(**over):
    base = NET_DIR
    kw = dict(
        net_file=str(base / "leductho.net.xml"),
        route_file=",".join(str(base / f) for f in ("leductho.rou.xml", "leductho-base.rou.xml")),
        num_seconds=300, max_green=90, min_green=15, cycle_time=120, yellow_time=3, time_to_teleport=500,
        use_phase_standardizer=True, use_neighbor_obs=True, max_neighbors=4, window_size=1,
        preprocessing_config=str(base / "intersection_config.json"),
        reward_fn=["queue", "throughput"], reward_weights=[0.7, 0.3], action_mode="discrete_adjustment",
        additional_sumo_cmd=f"-a {base / 'detector.add.xml'} --step-length 1 --no-internal-links true "
                            "--ignore-route-errors",
        sumo_seed=42, sumo_warnings=False, compat_legacy=False, cycle_seed=7,
        cycle_config={"mode": "random", "default": 120, "reference": 120,
                      "random": {"choices": [90, 105, 120, 135]}},
    )
    kw.update(over)
    return kw


@pytest.mark.skipif(not SUMO_AVAILABLE, reason="SUMO / leductho network not available")
def test_env_reset_with_scenario_pool():
    from src.environment.rllib_utils import SumoMultiAgentEnv

    pool = [
        {"id": "base", "family": "real", "files": [str(NET_DIR / "leductho-base.rou.xml")], "meta": {"level": 1.0}},
        {"id": "demo", "family": "demo", "files": [str(NET_DIR / "leductho-demo.rou.xml")], "meta": {"level": 0.5}},
    ]
    scfg = {"sampling": "uniform", "sumo_seed_mode": "per_episode", "log": False,
            "vtype_files": [str(NET_DIR / "leductho.rou.xml")]}
    env = SumoMultiAgentEnv(**_env_kwargs(scenario_pool=pool, scenario_cfg=scfg))
    ref = SumoMultiAgentEnv(**_env_kwargs())  # no pool: cycle draws must be identical
    expected = ScenarioSampler(pool, scfg, seed=(7, 0, 0))
    expected.next()  # the env's constructor already started one episode
    try:
        for _ in range(4):
            _, info = env.reset()
            ref.reset()
            sc = env.get_current_scenario()
            exp = expected.next()
            assert (sc["id"], sc["sumo_seed"]) == (exp["id"], exp["sumo_seed"])
            sim = env.simulator
            assert sim.current_route_file == ",".join(scfg["vtype_files"] + sc["files"])
            assert str(sim.sumo_seed) == str(sc["sumo_seed"])
            assert env.get_cycle_times() == ref.get_cycle_times()
            obs, _, _, _, info = env.step({ts: np.zeros(8, dtype=int) for ts in env.ts_ids})
            assert obs  # agents whose cycle ended this step (heterogeneous cycles)
            for ts in obs:
                assert info[ts]["scenario_idx"] == sc["index"]
        # Forced scenario (eval): options={"scenario_id": ...} + explicit seed wins.
        env.reset(seed=5, options={"scenario_id": "demo"})
        assert env.get_current_scenario()["id"] == "demo" and str(env.simulator.sumo_seed) == "5"
        assert ref.get_current_scenario() is None
    finally:
        env.close()
        ref.close()


# ---------------------------------------------------------------------------
# 6. Smoke train with periodic validation (SUMO + Ray, slow)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not (SUMO_AVAILABLE and RAY_AVAILABLE and os.environ.get("RUN_SLOW") == "1"),
                    reason="needs SUMO + Ray; set RUN_SLOW=1 (takes several minutes)")
def test_smoke_train_with_validation(tmp_path):
    manifest = NET_DIR / "scenarios" / "manifest.json"
    if not manifest.exists():
        pytest.skip("scenario manifest not generated")
    m = json.loads(manifest.read_text())
    val_ids = [r["id"] for r in m["scenarios"] if r["split"] == "val" and r["validation"]["passed"]][:2]
    train_ids = [r["id"] for r in m["scenarios"] if r["split"] == "train" and r["validation"]["passed"]][:4]
    if len(val_ids) < 2 or not train_ids:
        pytest.skip("not enough validated scenarios")
    script = f"""
import sys, json
sys.argv = ["train"]
sys.path.insert(0, {str(ROOT)!r})
import scripts.train_mgmq_ppo as T
from src.config import *
cfg = load_model_config()
sc = get_scenario_config(cfg, T.Path({str(ROOT)!r}))
pool = load_scenario_pool(sc, "train", ids={train_ids!r})
val = load_scenario_pool(sc, "val", ids={val_ids!r})
sc["base_scenario"] = None; sc["include_base_prob"] = 0.0; sc["num_workers"] = 2
net = get_network_config(cfg, T.Path({str(ROOT)!r}))
env = get_env_config(cfg)
T.train_mgmq_ppo(network_name="leductho", net_file=net["net_file"], route_file=net["route_file"],
    detector_file=net["detector_file"], preprocessing_config=net["intersection_config"],
    num_iterations=2, num_workers=2, checkpoint_interval=1, experiment_name="smoke",
    output_dir={str(tmp_path)!r}, num_seconds=900, cycle_time=env["cycle_time"],
    max_green=env["max_green"], min_green=env["min_green"], yellow_time=env["yellow_time"],
    gat_hidden_dim=32, gat_output_dim=32, graphsage_hidden_dim=64, gru_hidden_dim=64,
    policy_hidden_dims=[128, 64], value_hidden_dims=[256, 128, 64], dropout=0.1,
    reward_fn=["queue", "throughput"], reward_weights=[0.7, 0.3], action_mode="discrete_adjustment",
    train_batch_size=96, minibatch_size=48, num_sgd_iter=1,
    cycle_config=env["cycle_config"], compat_legacy=env["compat_legacy"],
    green_time_norm=env["green_time_norm"], aggregation=env["aggregation"],
    scenario_cfg=sc, scenario_pool=pool, val_pool=val, val_every=1)
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=3600,
                          cwd=str(ROOT))
    assert proc.returncode == 0, proc.stdout[-5000:] + proc.stderr[-5000:]
    results = list(tmp_path.glob("smoke/*/result.json"))
    assert results, proc.stdout[-3000:]
    rows = [json.loads(line) for line in results[0].read_text().splitlines()]
    assert len(rows) == 2
    for r in rows:
        assert r["selection_score_is_val"] == 1.0
        assert r["val_num_scenarios"] == 2 and np.isfinite(r["selection_score"])
        assert r["selection_score"] == r["val_gain_vs_ft_mean"]
    assert list(tmp_path.glob("smoke/*/checkpoint_*")), "no checkpoint written"
