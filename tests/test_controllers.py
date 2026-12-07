"""Inference controllers: max-pressure core, controller registry, MP / fixed-time in SUMO."""

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.controllers import (  # noqa: E402
    FixedTimeController,
    MaxPressureController,
    allocate_green,
    build_controller,
    canonical_name,
)


def test_allocate_green_linear_proportional():
    g = allocate_green([30.0, 10.0], 120.0, "linear")
    assert g == pytest.approx([90.0, 30.0])


def test_allocate_green_zero_pressure_is_equal_split():
    assert allocate_green([0.0, -5.0, 0.0], 90.0) == pytest.approx([30.0, 30.0, 30.0])


def test_allocate_green_exponential_sums_to_budget_and_keeps_order():
    g = allocate_green([4.0, 1.0, 1.0], 100.0, "exponential")
    assert sum(g) == pytest.approx(100.0)
    assert g[0] > g[1] == pytest.approx(g[2])


def test_registry_aliases():
    assert canonical_name("MP") == "max_pressure"
    assert canonical_name("ft") == "fixed_time"
    assert canonical_name("ai") == "ai"
    with pytest.raises(ValueError):
        canonical_name("webster")
    assert isinstance(build_controller("mp"), MaxPressureController)
    ft = build_controller("fixed-time", fixed_plan="native")
    assert isinstance(ft, FixedTimeController) and ft.env_overrides == {"fixed_ts": True, "fixed_plan": "native"}
    with pytest.raises(ValueError):
        build_controller("ai")  # no checkpoint


def test_mp_config_validation():
    with pytest.raises(ValueError):
        build_controller("mp", mp_options={"downstream": "oracle"})


@pytest.fixture(scope="module")
def leductho_env_config():
    pytest.importorskip("traci")
    import argparse

    from scripts.run_inference import build_base_env_config
    from src.config import load_model_config

    args = argparse.Namespace(gui=False, num_seconds=600, seed=42, cycle_mode="native",
                              cycle_default=None, cycle_per_ts=None)
    cfg = build_base_env_config(load_model_config(None), "leductho", args)
    cfg["warmup"] = {"enabled": True, "train_s": [120, 120], "eval_s": 120}
    return cfg


@pytest.mark.parametrize("downstream", ["detectors", "sumo"])
def test_mp_controls_leductho_and_keeps_cycles(leductho_env_config, downstream):
    from src.environment.rllib_utils import SumoMultiAgentEnv
    from src.evaluation.scenario_eval import run_episode

    mp = MaxPressureController(downstream=downstream)
    env = SumoMultiAgentEnv(**{**leductho_env_config, **mp.env_overrides})
    try:
        res = run_episode(env, mp, sumo_seed=42)
        sim = env.simulator
        assert mp.last_greens, "MP never acted"
        for ts_id, greens in mp.last_greens.items():
            ts = sim.traffic_signals[ts_id]
            assert sum(greens) == ts.total_green_time          # cycle length preserved
            assert min(greens) >= ts.min_green                 # min green respected
            assert list(ts.current_green_times) == greens      # applied to the signal
            # Program actually running in SUMO has those durations.
            logic = sim.sumo.trafficlight.getAllProgramLogics(ts_id)[0]
            idx = sim.ts_green_phase_indices[ts_id]
            assert [int(logic.phases[i].duration) for i in idx] == greens
        assert res["steps"] > 0
    finally:
        env.close()


def test_fixed_time_controller_applies_no_action(leductho_env_config):
    from src.environment.rllib_utils import SumoMultiAgentEnv
    from src.evaluation.scenario_eval import run_episode

    ft = FixedTimeController()
    env = SumoMultiAgentEnv(**{**leductho_env_config, **ft.env_overrides})
    try:
        assert env.fixed_ts
        res = run_episode(env, ft, sumo_seed=42)
        assert res["steps"] > 0 and np.isfinite(res["rtw"])
    finally:
        env.close()
