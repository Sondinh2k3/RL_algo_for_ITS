"""Tests for per-intersection (heterogeneous) cycle lengths.

Tests 1-4 (+ neighbour sync / direction order) need neither SUMO nor Ray:
``FakeDataProvider`` implements the data-provider interface of
``TrafficSignal`` with a test-controlled simulation clock.

Tests 5-6 need SUMO (``$SUMO_HOME``) and run on the ``leductho`` network.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.environment.drl_algo.cycle_schedule import (  # noqa: E402
    CycleScheduler,
    TsTimingInfo,
    expected_decisions_per_agent,
)
from src.environment.drl_algo.observations import (  # noqa: E402
    DefaultObservationFunction,
    NeighborTemporalObservationFunction,
)
from src.environment.drl_algo.traffic_signal import (  # noqa: E402
    MAX_HISTORY_SAMPLES,
    TrafficSignal,
    _rebalance_to_total,
)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class FakeDataProvider:
    """Minimal SUMO-free data provider; ``queue`` of every detector = t / 1000."""

    DET_LENGTH = 100.0

    def __init__(self):
        self.t = 0.0
        self.phase_calls = []

    # timing
    def get_sim_time(self):
        return self.t

    def should_act(self, ts_id, next_action_time):
        return self.t >= next_action_time

    # topology
    def get_controlled_lanes(self, ts_id):
        return [f"{ts_id}_lane{i}" for i in range(4)]

    def get_detector_length(self, det_id):
        return self.DET_LENGTH

    # detectors
    def get_detector_jam_length(self, det_id):
        return self.t / 10.0  # queue ratio = jam / length = t / 1000

    def get_detector_vehicle_count(self, det_id):
        return 0

    def get_detector_vehicle_ids(self, det_id):
        return []

    def get_detector_halting_number(self, det_id):
        return 0

    def get_detector_occupancy(self, det_id):
        return 0.0

    def get_detector_mean_speed(self, det_id):
        return 0.0

    def get_detector_lane_id(self, det_id):
        return det_id

    def get_lane_max_speed(self, lane_id):
        return 13.9

    def get_vehicle_length(self, veh_id):
        return 5.0

    def get_lane_vehicles(self, lane_id):
        return []

    def get_vehicle_speed(self, veh_id):
        return 0.0

    def get_vehicle_allowed_speed(self, veh_id):
        return 13.9

    def get_vehicle_waiting_time(self, veh_id, lane_id):
        return 0.0

    def get_total_teleport_count(self):
        return 0

    # actuation
    def set_traffic_light_phase(self, ts_id, green_times):
        self.phase_calls.append((ts_id, list(green_times)))


def make_ts(
    provider,
    ts_id="A0",
    cycle=150,
    num_phases=4,
    transition=None,
    min_green=10,
    max_green=90,
    compat_legacy=False,
    green_time_norm=None,
    observation_class=DefaultObservationFunction,
    neighbor_provider=None,
    action_mode="discrete_adjustment",
    **kwargs,
):
    transition = 3 * num_phases if transition is None else transition
    dets = [f"{ts_id}_e2_{i}" for i in range(4)]
    return TrafficSignal(
        ts_id=ts_id,
        delta_time=cycle,
        yellow_time=3,
        min_green=min_green,
        max_green=max_green,
        begin_time=0,
        reward_fn="queue",
        reward_weights=None,
        data_provider=provider,
        num_green_phases=num_phases,
        observation_class=observation_class,
        detectors=[[], dets],
        detectors_e2_length={d: FakeDataProvider.DET_LENGTH for d in dets},
        neighbor_provider=neighbor_provider,
        max_neighbors=4,
        action_mode=action_mode,
        fixed_transition_time=float(transition),
        compat_legacy=compat_legacy,
        green_time_norm=green_time_norm,
        **kwargs,
    )


def timing(ts_id, n=4, transition=16.0, native=90.0, min_green=15, max_green=90):
    return TsTimingInfo(
        ts_id=ts_id,
        num_green_phases=n,
        transition_time=transition,
        native_cycle=native,
        native_greens=[(native - transition) / n] * n,
        min_green=min_green,
        max_green=max_green,
    )


RANDOM_CFG = {
    "mode": "random",
    "default": 120,
    "reference": 120,
    "random": {
        "choices": [60, 75, 90, 100, 105, 120, 135, 145, 150],
        "homogeneous_prob": 0.0,
        "native_prob": 0.0,
    },
}


# ---------------------------------------------------------------------------
# 1. CycleScheduler
# ---------------------------------------------------------------------------

class TestCycleScheduler:
    timings = {
        "big": timing("big", n=4, transition=16.0, native=120.0),   # C_min = 76
        "small": timing("small", n=2, transition=8.0, native=60.0),  # C_min = 38
    }

    def test_fixed_native_per_ts(self):
        fixed = CycleScheduler({"mode": "fixed", "default": 120}).sample(self.timings)
        assert fixed == {"big": 120, "small": 120}

        native = CycleScheduler({"mode": "native", "default": 120}).sample(self.timings)
        assert native == {"big": 120, "small": 60}

        per_ts = CycleScheduler({"mode": "per_ts", "default": 100, "per_ts": {"small": 90}}).sample(self.timings)
        assert per_ts == {"big": 100, "small": 90}
        assert all(isinstance(c, int) for c in per_ts.values())

    def test_random_only_feasible(self):
        sched = CycleScheduler(RANDOM_CFG, seed=0)
        for _ in range(200):
            cycles = sched.sample(self.timings)
            for ts, c in cycles.items():
                assert isinstance(c, int)
                assert self.timings[ts].is_feasible(c)
            assert cycles["big"] not in (60, 75)

    def test_infeasible_raises_with_details(self):
        with pytest.raises(ValueError) as exc:
            CycleScheduler({"mode": "fixed", "default": 60}).sample(self.timings)
        msg = str(exc.value)
        assert "big" in msg and "C=60" in msg and "76" in msg
        assert "transition_time=16.0" in msg and "num_green_phases=4" in msg

    def test_random_no_feasible_candidate_raises(self):
        cfg = {**RANDOM_CFG, "random": {"choices": [60, 70]}}
        with pytest.raises(ValueError, match="big"):
            CycleScheduler(cfg, seed=0).sample(self.timings)

    def test_seed_reproducible(self):
        a = [CycleScheduler(RANDOM_CFG, seed=7).sample(self.timings) for _ in range(1)]
        s1, s2 = CycleScheduler(RANDOM_CFG, seed=7), CycleScheduler(RANDOM_CFG, seed=7)
        assert [s1.sample(self.timings) for _ in range(20)] == [s2.sample(self.timings) for _ in range(20)]
        s3 = CycleScheduler(RANDOM_CFG, seed=1)
        s3.reseed(7)
        assert s3.sample(self.timings) == a[0]

    def test_homogeneous_prob_one(self):
        cfg = {**RANDOM_CFG, "random": {**RANDOM_CFG["random"], "homogeneous_prob": 1.0}}
        sched = CycleScheduler(cfg, seed=3)
        for _ in range(50):
            cycles = sched.sample(self.timings)
            assert len(set(cycles.values())) == 1
            assert cycles["big"] >= 76

    def test_native_prob_one(self):
        cfg = {**RANDOM_CFG, "random": {**RANDOM_CFG["random"], "native_prob": 1.0}}
        assert CycleScheduler(cfg, seed=0).sample(self.timings) == {"big": 120, "small": 60}

    def test_expected_decisions(self):
        assert expected_decisions_per_agent({"mode": "fixed", "default": 150}, 3600) == pytest.approx(24.0)
        cands = np.array(RANDOM_CFG["random"]["choices"], dtype=float)
        assert expected_decisions_per_agent(RANDOM_CFG, 3600) == pytest.approx(3600 * np.mean(1 / cands))


# ---------------------------------------------------------------------------
# 2. Cycle conservation under discrete_adjustment
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cycle", [60, 90, 120, 145])
@pytest.mark.parametrize("num_phases", [2, 3, 4])
def test_cycle_conservation(cycle, num_phases):
    provider = FakeDataProvider()
    ts = make_ts(provider, cycle=cycle, num_phases=num_phases, min_green=10, max_green=90)
    rng = np.random.default_rng(cycle * 10 + num_phases)
    transition = 3 * num_phases
    for _ in range(50):
        ts.set_next_phase(rng.integers(0, 7, size=8))
        greens = ts.green_times
        assert all(isinstance(g, int) for g in greens)
        assert sum(greens) + transition == cycle
        assert all(10 <= g <= 90 for g in greens)
    assert ts.next_action_time == provider.t + cycle


# ---------------------------------------------------------------------------
# 3. Aggregation window
# ---------------------------------------------------------------------------

def _drive(provider, ts, until):
    while provider.t < until:
        provider.t += 1
        ts.update_detectors_history()


def test_window_aggregation_own_cycle():
    provider = FakeDataProvider()
    ts = make_ts(provider, cycle=150, compat_legacy=False)
    _drive(provider, ts, 450)
    samples = np.array(list(ts._sample_times))
    expected = float(np.mean(samples[(samples > 300) & (samples <= 450)] / 1000.0))
    assert len(samples[(samples > 300) & (samples <= 450)]) == 15
    assert ts.get_lanes_queue_by_detectors() == pytest.approx([expected] * 4)
    # Explicit window (neighbour snapshot of a 90 s agent)
    exp90 = float(np.mean(samples[(samples > 360) & (samples <= 450)] / 1000.0))
    assert ts.get_lanes_queue_by_detectors(window_s=90) == pytest.approx([exp90] * 4)


def test_window_aggregation_legacy_last_five():
    provider = FakeDataProvider()
    ts = make_ts(provider, cycle=150, compat_legacy=True)
    _drive(provider, ts, 450)
    samples = np.array(list(ts._sample_times))
    expected = float(np.mean(samples[-MAX_HISTORY_SAMPLES:] / 1000.0))
    assert ts.get_lanes_queue_by_detectors() == pytest.approx([expected] * 4)


def test_reward_history_keeps_full_cycle():
    provider = FakeDataProvider()
    new = make_ts(provider, cycle=150, compat_legacy=False)
    legacy = make_ts(provider, ts_id="B0", cycle=150, compat_legacy=True)
    while provider.t < 150:
        provider.t += 1
        new.update_detectors_history()
        legacy.update_detectors_history()
    assert len(new.reward_metrics_history["waiting_time"]) == 15
    assert len(legacy.reward_metrics_history["waiting_time"]) == MAX_HISTORY_SAMPLES


# ---------------------------------------------------------------------------
# 4. Green-ratio normalisation
# ---------------------------------------------------------------------------

def test_green_ratio_uses_global_norm():
    provider = FakeDataProvider()
    ts = make_ts(provider, cycle=150, num_phases=2, transition=6, min_green=10, max_green=100,
                 green_time_norm=90, action_mode="ratio")
    ts.current_green_times = [72, 72]
    ratios = ts.get_green_time_ratios()
    assert ratios[:2] == pytest.approx([72 / 90, 72 / 90])
    assert np.all(ratios[2:] == 0)

    legacy = make_ts(provider, ts_id="B0", cycle=150, num_phases=2, transition=6, min_green=10,
                     max_green=100, green_time_norm=None, action_mode="ratio")
    legacy.current_green_times = [72, 72]
    assert legacy.get_green_time_ratios()[:2] == pytest.approx([0.72, 0.72])


# ---------------------------------------------------------------------------
# Neighbour synchronisation + direction order (bug B)
# ---------------------------------------------------------------------------

class FakeNeighborProvider:
    def __init__(self, traffic_signals, adjacency, directions):
        self.traffic_signals = traffic_signals
        self.adjacency_map = adjacency
        self.direction_map = directions
        self.max_neighbors = 4

    def get_neighbor_ids(self, ts_id):
        return self.adjacency_map.get(ts_id, [])[: self.max_neighbors]

    def get_neighbor_directions(self, ts_id):
        dirs = [self.direction_map.get(ts_id, {}).get(n, 0) for n in self.get_neighbor_ids(ts_id)]
        return (dirs + [-1] * self.max_neighbors)[: self.max_neighbors]

    def get_neighbor_direction(self, ts_id, nid):
        return self.direction_map.get(ts_id, {}).get(nid, 0)

    def get_neighbor_snapshot(self, ts_id, window_s):
        ts = self.traffic_signals.get(ts_id)
        return None if ts is None else ts.compute_features_snapshot(window_s)

    def get_observation_history(self, ts_id, window_size):
        ts = self.traffic_signals.get(ts_id)
        return None if ts is None else ts.get_observation_history(window_size)


def _neighbor_setup(compat_legacy):
    provider = FakeDataProvider()
    signals = {}
    # Unsorted adjacency on purpose: Z (East) listed before B (South).
    nprov = FakeNeighborProvider(signals, {"A": ["Z", "B"]}, {"A": {"Z": 1, "B": 2}})
    for ts_id, cycle in (("A", 90), ("B", 150), ("Z", 120)):
        signals[ts_id] = make_ts(
            provider, ts_id=ts_id, cycle=cycle, compat_legacy=compat_legacy,
            observation_class=NeighborTemporalObservationFunction, neighbor_provider=nprov,
        )
    return provider, signals


def test_neighbor_directions_follow_sorted_order():
    provider, signals = _neighbor_setup(compat_legacy=False)
    _drive(provider, signals["A"], 90)
    obs = signals["A"].compute_observation()
    # sorted → [B, Z]; B is South (2/4), Z is East (1/4)
    assert obs["neighbor_mask"][:2].tolist() == [1.0, 1.0]
    assert obs["neighbor_directions"][:2] == pytest.approx([0.5, 0.25])
    assert obs["neighbor_directions"][2:].tolist() == [-1.0, -1.0]


def test_neighbor_features_same_window_as_decider():
    provider, signals = _neighbor_setup(compat_legacy=False)
    while provider.t < 450:
        provider.t += 1
        for ts in signals.values():
            ts.update_detectors_history()
    obs = signals["A"].compute_observation()
    samples = np.array(list(signals["B"]._sample_times))
    exp = float(np.mean(samples[(samples > 450 - 90) & (samples <= 450)] / 1000.0))
    # neighbour B (150 s cycle) aggregated over A's own 90 s window; queue = feature index 1
    latest_b = obs["neighbor_features"][0, -1]
    assert latest_b[1] == pytest.approx(exp, abs=1e-6)
    assert obs["self_features"].shape == (1, 56)
    assert obs["neighbor_features"].shape == (4, 1, 56)


# ---------------------------------------------------------------------------
# 6.5 helper: rebalance refactor is behaviour-preserving
# ---------------------------------------------------------------------------

def _rebalance_reference(new_green, total, min_g, max_g):
    """Verbatim copy of the pre-refactor clip + rebalance loop."""
    new_green = np.maximum(np.asarray(new_green, dtype=int), min_g)
    if max_g is not None:
        new_green = np.minimum(new_green, max_g)
    diff = int(total - new_green.sum())
    if diff != 0:
        n = len(new_green)
        guard = 0
        max_iter = 4 * n * (max(1, max_g if max_g is not None else total))
        while diff != 0 and guard < max_iter:
            if diff > 0:
                order = np.argsort(new_green)
                added = False
                for idx in order:
                    if max_g is None or new_green[idx] < max_g:
                        new_green[idx] += 1
                        diff -= 1
                        added = True
                        break
                if not added:
                    break
            else:
                order = np.argsort(-new_green)
                removed = False
                for idx in order:
                    if new_green[idx] > min_g:
                        new_green[idx] -= 1
                        diff += 1
                        removed = True
                        break
                if not removed:
                    break
            guard += 1
    return new_green


def test_rebalance_matches_reference():
    rng = np.random.default_rng(0)
    for _ in range(500):
        n = int(rng.integers(2, 5))
        min_g = int(rng.integers(5, 20))
        max_g = None if rng.random() < 0.2 else int(rng.integers(min_g + 10, 100))
        total = int(rng.integers(min_g * n, (max_g or 100) * n + 1))
        greens = rng.integers(-10, 120, size=n)
        np.testing.assert_array_equal(
            _rebalance_to_total(greens, total, min_g, max_g),
            _rebalance_reference(greens, total, min_g, max_g),
        )


def test_init_green_native_scaled():
    provider = FakeDataProvider()
    ts = make_ts(provider, cycle=120, num_phases=2, transition=6, min_green=10, max_green=90,
                 init_green="native_scaled", native_greens=[60.0, 30.0])
    assert sum(ts.current_green_times) == 114
    assert ts.current_green_times == [76, 38]


# ---------------------------------------------------------------------------
# 5-6. SUMO integration (leductho)
# ---------------------------------------------------------------------------

SUMO_AVAILABLE = bool(os.environ.get("SUMO_HOME")) and (ROOT / "network" / "leductho").exists()


def _leductho_env(**overrides):
    pytest.importorskip("traci")
    pytest.importorskip("libsumo")
    from src.environment.drl_algo.env import SumoEnvironment

    base = ROOT / "network" / "leductho"
    cfg = dict(
        net_file=str(base / "leductho.net.xml"),
        route_file=",".join(str(base / f) for f in ("leductho.rou.xml", "leductho-demo.rou.xml")),
        num_seconds=900,
        max_green=90,
        min_green=15,
        cycle_time=150,
        yellow_time=3,
        time_to_teleport=500,
        use_phase_standardizer=True,
        use_neighbor_obs=True,
        max_neighbors=4,
        window_size=1,
        preprocessing_config=str(base / "intersection_config.json"),
        reward_fn=["queue", "throughput"],
        reward_weights=[0.7, 0.3],
        action_mode="discrete_adjustment",
        # Same SUMO flags as scripts/train_mgmq_ppo.py
        additional_sumo_cmd=(
            f"-a {base / 'detector.add.xml'} --step-length 1 --lateral-resolution 0.5 "
            "--ignore-route-errors --tls.actuated.jam-threshold 30 --no-internal-links true "
            "--device.rerouting.adaptation-steps 18 --device.rerouting.adaptation-interval 10"
        ),
        sumo_seed=42,
        sumo_warnings=False,
    )
    cfg.update(overrides)
    return SumoEnvironment(**cfg)


@pytest.mark.skipif(not SUMO_AVAILABLE, reason="SUMO / leductho network not available")
def test_sumo_async_cycles():
    ts_ids = list(json.loads((ROOT / "network/leductho/intersection_config.json").read_text())["intersections"])
    per_ts = dict(zip(ts_ids, (90, 120, 145)))
    env = _leductho_env(
        cycle_config={"mode": "per_ts", "default": 120, "reference": 120, "per_ts": per_ts},
        compat_legacy=False,
    )
    try:
        obs, _ = env.reset(seed=1)
        assert env.get_cycle_times() == per_ts
        sim = env.simulator
        rng = np.random.default_rng(0)
        done = False
        while not done:
            actions = {ts: rng.integers(0, 7, size=8) for ts in obs}
            t_before = sim.get_sim_step()
            obs, rewards, dones, info = env.step(actions)
            done = dones["__all__"]
            t = sim.get_sim_step()
            if not done:
                for ts in obs:
                    assert t % per_ts[ts] == 0, (ts, t)
            else:
                assert set(obs) == set(ts_ids) and set(rewards) == set(ts_ids)
            for ts in obs:
                assert info[ts]["cycle_time"] == per_ts[ts]
            assert t > t_before
        for ts in ts_ids:
            assert sim.traffic_signals[ts].delta_time == per_ts[ts]
    finally:
        env.close()


@pytest.mark.skipif(not SUMO_AVAILABLE, reason="SUMO / leductho network not available")
def test_sumo_phase_period_equals_cycle():
    ts_ids = list(json.loads((ROOT / "network/leductho/intersection_config.json").read_text())["intersections"])
    per_ts = dict(zip(ts_ids, (90, 120, 145)))
    env = _leductho_env(
        cycle_config={"mode": "per_ts", "default": 120, "reference": 120, "per_ts": per_ts},
        compat_legacy=False, fixed_ts=True, fixed_plan="scaled_native", num_seconds=600,
    )
    try:
        env.reset(seed=1)
        sim = env.simulator
        prev = {ts: sim.sumo.trafficlight.getPhase(ts) for ts in ts_ids}
        starts = {ts: [] for ts in ts_ids}
        while sim.get_sim_step() < 600:
            sim.sumo.simulationStep()
            t = sim.get_sim_step()
            for ts in ts_ids:
                ph = sim.sumo.trafficlight.getPhase(ts)
                if ph == 0 and prev[ts] != 0:
                    starts[ts].append(t)
                prev[ts] = ph
        for ts in ts_ids:
            gaps = np.diff(starts[ts])
            assert len(gaps) > 0 and np.all(gaps == per_ts[ts]), (ts, starts[ts])
    finally:
        env.close()


@pytest.mark.skipif(not SUMO_AVAILABLE, reason="SUMO / leductho network not available")
def test_sumo_legacy_regression():
    """No `cycle` block (compat_legacy, fixed 150 s) reproduces the pre-change trace.

    tests/data/legacy_trace_leductho.json was recorded with the code before
    per-intersection cycles were added (same seed, same random actions).
    """
    trace = json.loads((ROOT / "tests/data/legacy_trace_leductho.json").read_text())
    env = _leductho_env(num_seconds=3600)
    try:
        obs, _ = env.reset(seed=42)
        rng = np.random.default_rng(123)
        for expected in trace:
            actions = {ts: rng.integers(0, 7, size=8) for ts in sorted(obs)}
            assert {k: v.tolist() for k, v in actions.items()} == expected["actions"]
            obs, rewards, _, _ = env.step(actions)
            assert env.sim_step == expected["t"]
            assert {k: float(v) for k, v in rewards.items()} == expected["rewards"]
            for ts, o in obs.items():
                for key, val in o.items():
                    np.testing.assert_array_equal(np.asarray(val), np.asarray(expected["obs"][ts][key]))
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------

def test_config_without_cycle_block_is_legacy():
    from src.config.config_loader import get_env_config

    cfg = get_env_config({"environment": {"cycle_time": 150, "max_green": 90}})
    assert cfg["compat_legacy"] is True
    assert cfg["cycle_config"]["mode"] == "fixed"
    assert cfg["cycle_config"]["default"] == 150 and cfg["cycle_config"]["reference"] == 150
    assert cfg["green_time_norm"] == 90


def test_config_cycle_block_and_validation():
    from src.config.config_loader import get_env_config

    cfg = get_env_config({"environment": {"cycle_time": 150, "cycle": RANDOM_CFG}})
    assert cfg["compat_legacy"] is False
    assert cfg["cycle_config"]["mode"] == "random"
    with pytest.raises(ValueError, match="max_retention_s"):
        get_env_config({"environment": {"cycle": {**RANDOM_CFG, "max_retention_s": 100}}})
    with pytest.raises(ValueError, match="reference"):
        get_env_config({"environment": {"cycle": {"mode": "fixed", "default": 90, "reference": 0}}})
    with pytest.raises(ValueError, match="min"):
        get_env_config({"environment": {"cycle": {"mode": "random", "random": {"min": 150, "max": 90}}}})


def test_repo_yaml_loads():
    from src.config import load_model_config, get_env_config, get_ppo_config

    config = load_model_config()
    env_cfg = get_env_config(config)
    ppo_cfg = get_ppo_config(config)
    assert env_cfg["cycle_config"]["mode"] in ("fixed", "native", "per_ts", "random")
    json.dumps(env_cfg)  # must stay serialisable into mgmq_training_config.json
    assert isinstance(ppo_cfg["smdp_discount"], bool)


# ---------------------------------------------------------------------------
# 8.1 policy_meta.json cycle contract
# ---------------------------------------------------------------------------

def _load_export_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("export_mgmq_policy", ROOT / "scripts/export_mgmq_policy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakePolicy:
    config = {"model": {"custom_model": "local_mgmq_model"}}


def test_policy_meta_cycle_contract(tmp_path):
    mod = _load_export_module()
    training_config = {
        "mgmq_config": {"obs_dim": 56, "window_size": 1, "max_neighbors": 4, "num_discrete_actions": 7},
        "env_config": {"cycle_time": 150, "max_green": 90, "green_time_norm": 90, "compat_legacy": False,
                       "aggregation": {"sampling_interval_s": 10}, "cycle_config": RANDOM_CFG},
    }
    mod._write_policy_meta(output_dir=tmp_path, checkpoint=tmp_path, policy=_FakePolicy(),
                           training_config=training_config, output_names=["logits"])
    meta = json.loads((tmp_path / "policy_meta.json").read_text())
    contract = meta["cycle_contract"]
    assert contract["trained_cycle_mode"] == "random"
    assert contract["trained_cycle_range_s"] == [60, 150]
    assert contract["cycle_reference_s"] == 120 and contract["green_time_norm"] == 90
    assert contract["compat_legacy"] is False
    assert meta["input_names"] == ["self_features", "neighbor_features", "neighbor_mask",
                                   "neighbor_directions", "action_mask"]


def test_policy_meta_old_training_config(tmp_path):
    mod = _load_export_module()
    old = {"mgmq_config": {}, "env_config": {"cycle_time": 150, "max_green": 90}}
    mod._write_policy_meta(output_dir=tmp_path, checkpoint=tmp_path, policy=_FakePolicy(),
                           training_config=old, output_names=["logits"])
    contract = json.loads((tmp_path / "policy_meta.json").read_text())["cycle_contract"]
    assert contract["compat_legacy"] is True
    assert contract["trained_cycle_range_s"] == [150, 150]


def _phase_segments(trace, start, end):
    """[(phase, seconds)] of runs in ``trace`` ({t: phase in effect during (t-1, t]}) over (start, end]."""
    segs = []
    for t in range(int(start) + 1, int(end) + 1):
        ph = trace[float(t)]
        if segs and segs[-1][0] == ph:
            segs[-1][1] += 1
        else:
            segs.append([ph, 1])
    return [tuple(s) for s in segs]


@pytest.mark.skipif(not SUMO_AVAILABLE, reason="SUMO / leductho network not available")
def test_sumo_rl_mode_real_phase_durations():
    """RL mode: each re-plan lands on a cycle boundary and SUMO runs exactly the planned greens."""
    ts_ids = list(json.loads((ROOT / "network/leductho/intersection_config.json").read_text())["intersections"])
    per_ts = dict(zip(ts_ids, (90, 120, 145)))
    env = _leductho_env(
        cycle_config={"mode": "per_ts", "default": 120, "reference": 120, "per_ts": per_ts},
        compat_legacy=False, num_seconds=900,
    )
    try:
        sim = env.simulator
        sim.debug_phase_timing = True
        obs, _ = env.reset(seed=3)
        rng = np.random.default_rng(5)
        done = False
        while not done:
            obs, _, dones, _ = env.step({ts: rng.integers(0, 7, size=8) for ts in obs})
            done = dones["__all__"]

        for ts in ts_ids:
            cycle = per_ts[ts]
            log = sim.replan_log[ts]
            trace = dict(sim.phase_trace[ts])
            assert len(log) >= 4, (ts, len(log))

            # Before every setPhase(ts, 0): the last phase has fully run out, or
            # SUMO has just wrapped to phase 0 by itself (elapsed = 0).
            for entry in log:
                last = entry["num_phases"] - 1
                ran_out = entry["phase"] == last and abs(entry["remaining"]) < 1e-6
                wrapped = entry["phase"] == 0 and abs(entry["elapsed"]) < 1e-6
                assert ran_out or wrapped, (ts, entry)

            # Three consecutive cycles: real phase durations == plan, total == C_i.
            for k in range(3):
                start, nxt = log[k]["t"], log[k + 1]["t"]
                assert nxt - start == cycle, (ts, start, nxt)
                segs = _phase_segments(trace, start, start + cycle)
                durations = log[k]["durations"]
                assert [p for p, _ in segs] == list(range(len(durations))), (ts, segs)
                assert [d for _, d in segs] == [int(d) for d in durations], (ts, segs, durations)
                greens = [segs[i][1] for i in log[k]["green_phase_indices"]]
                assert greens == log[k]["green_times"], (ts, greens, log[k]["green_times"])
                assert sum(d for _, d in segs) == cycle
    finally:
        env.close()


def test_length_weighted_and_time_weighted_loss_rejected():
    from src.config.config_loader import get_env_config

    cycle = {**RANDOM_CFG, "random": {**RANDOM_CFG["random"], "length_weighted": True}}
    with pytest.raises(ValueError, match="length_weighted"):
        get_env_config({"environment": {"cycle": cycle}, "ppo": {"time_weighted_loss": True}})
    # Either one alone is fine.
    get_env_config({"environment": {"cycle": cycle}, "ppo": {"time_weighted_loss": False}})
    get_env_config({"environment": {"cycle": RANDOM_CFG}, "ppo": {"time_weighted_loss": True}})


def test_selection_score_prefers_time_weighted():
    pytest.importorskip("torch")
    from src.callbacks.diagnostic_callback import selection_score

    full = {"env_runners": {"episode_reward_mean": 5.0,
                            "custom_metrics": {"raw_reward_time_weighted_mean": 0.7}}}
    assert selection_score(full) == (0.7, True)
    assert selection_score({"env_runners": {"episode_reward_mean": 5.0}}) == (5.0, False)
    assert selection_score({}) == (float("-inf"), False)
