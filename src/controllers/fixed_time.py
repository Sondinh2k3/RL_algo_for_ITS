"""Fixed-time controller: the signal programs of the network run unchanged.

The environment is built with ``fixed_ts=True``: no action is applied, SUMO runs
the tlLogic of the ``.net.xml`` (``fixed_plan: native``) or its greens scaled to
each cycle C_i (``scaled_native``, identical to native at the native cycles).
Rewards / metrics are still computed every C_i, exactly as for the AI.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from .base import Controller


class FixedTimeController(Controller):
    name = "fixed_time"

    def __init__(self, fixed_plan: Optional[str] = None) -> None:
        super().__init__()
        self.fixed_plan = fixed_plan

    @property
    def env_overrides(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"fixed_ts": True}
        if self.fixed_plan:
            out["fixed_plan"] = self.fixed_plan
        return out

    def __call__(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        return {}

    def describe(self) -> Dict[str, Any]:
        return {"controller": self.name, "fixed_plan": self.fixed_plan or "auto"}
