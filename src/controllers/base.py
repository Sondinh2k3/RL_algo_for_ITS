"""Common interface of the signal controllers used at inference time.

A controller is a callable ``controller(obs_dict) -> action_dict`` that
``src.evaluation.scenario_eval.run_episode`` can drive, plus two hooks:

* ``env_overrides`` – keys merged into the environment config before the env is
  built (e.g. ``{"fixed_ts": True}`` for the fixed-time plan);
* ``on_reset(env)`` – called after every ``env.reset()`` (the simulator rebuilds
  its ``TrafficSignal`` objects on each reset, so state-reading controllers such
  as max-pressure re-bind here).

Every controller runs on exactly the same environment (scenario, SUMO seed,
warm-up, cycle lengths C_i, decision instants), so results are paired.
"""

from __future__ import annotations

from typing import Any, Dict


class Controller:
    """Base class: no-op controller (the env falls back to its default action)."""

    #: Short name used in CSV rows, file names and the CLI (``--controller``).
    name: str = "base"

    def __init__(self) -> None:
        self.env = None

    @property
    def env_overrides(self) -> Dict[str, Any]:
        return {}

    def on_reset(self, env) -> None:
        self.env = env

    def __call__(self, obs: Dict[str, Any]) -> Dict[str, Any]:  # pragma: no cover - abstract
        raise NotImplementedError

    def describe(self) -> Dict[str, Any]:
        """JSON-serialisable settings (written to the run summary)."""
        return {"controller": self.name}
