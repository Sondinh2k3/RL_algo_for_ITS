"""Signal controllers selectable at inference time: AI (MGMQ-PPO), max-pressure, fixed-time.

    from src.controllers import build_controller
    ctrl = build_controller("max_pressure", mp_options={"downstream": "sumo"})
    env = SumoMultiAgentEnv(**{**env_config, **ctrl.env_overrides})
    run_episode(env, ctrl, sumo_seed=42)

See ``scripts/run_inference.py`` for the command-line entry point.
"""

from typing import Any, Dict, Optional

from .base import Controller
from .fixed_time import FixedTimeController
from .max_pressure import MaxPressureConfig, MaxPressureController, allocate_green

CONTROLLER_ALIASES = {
    "ai": "ai", "rl": "ai", "mgmq": "ai",
    "mp": "max_pressure", "max_pressure": "max_pressure", "maxpressure": "max_pressure",
    "ft": "fixed_time", "fixed_time": "fixed_time", "fixed": "fixed_time", "fixedtime": "fixed_time",
}
CONTROLLERS = ("ai", "max_pressure", "fixed_time")


def canonical_name(name: str) -> str:
    key = str(name).strip().lower().replace("-", "_")
    if key not in CONTROLLER_ALIASES:
        raise ValueError(f"unknown controller {name!r}; choose from {', '.join(CONTROLLERS)} (aliases: mp, ft)")
    return CONTROLLER_ALIASES[key]


def build_controller(
    name: str,
    checkpoint: Optional[str] = None,
    mp_options: Optional[Dict[str, Any]] = None,
    fixed_plan: Optional[str] = None,
) -> Controller:
    """Instantiate a controller by name (``ai`` | ``max_pressure`` | ``fixed_time`` or alias)."""
    name = canonical_name(name)
    if name == "ai":
        if not checkpoint:
            raise ValueError("controller 'ai' needs --checkpoint")
        from .rl_policy import RLPolicyController  # imports Ray / torch only when needed

        return RLPolicyController(checkpoint)
    if name == "max_pressure":
        return MaxPressureController(MaxPressureConfig(**(mp_options or {})))
    return FixedTimeController(fixed_plan=fixed_plan)


__all__ = [
    "Controller", "FixedTimeController", "MaxPressureController", "MaxPressureConfig",
    "allocate_green", "build_controller", "canonical_name", "CONTROLLERS",
]
