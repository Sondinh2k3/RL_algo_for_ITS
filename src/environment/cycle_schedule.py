"""Per-intersection cycle-length scheduling.

This module is the single place that decides the cycle length C_i of every
intersection for an episode. It has no SUMO dependency: the simulator collects
the static timing of every signal program into ``TsTimingInfo`` objects and
asks ``CycleScheduler.sample()`` for ``{ts_id: C_i}``.

Modes (``cycle_cfg["mode"]``):
  * ``fixed``  – every intersection uses ``default`` (legacy behaviour).
  * ``native`` – each intersection uses the total duration of its tlLogic.
  * ``per_ts`` – ``per_ts[ts_id]``, falling back to ``default``.
  * ``random`` – drawn per episode (training-time domain randomisation).

Cycle lengths are always integers (seconds). An infeasible cycle raises
``ValueError`` instead of being clipped silently.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

CYCLE_MODES = ("fixed", "native", "per_ts", "random")

DEFAULT_RANDOM_CFG = {
    "choices": None,
    "min": None,
    "max": None,
    "step": 5,
    "homogeneous_prob": 0.0,
    "native_prob": 0.0,
    "length_weighted": False,
}


@dataclass
class TsTimingInfo:
    ts_id: str
    num_green_phases: int
    transition_time: float          # sum of non-green (yellow / all-red) durations
    native_cycle: float             # sum of all phase durations in the original tlLogic
    native_greens: List[float]      # original green durations (green_phase_indices order)
    min_green: int
    max_green: Optional[int]        # None or <= 0 means unbounded

    @property
    def min_feasible_cycle(self) -> int:
        return int(math.ceil(self.transition_time + self.min_green * self.num_green_phases))

    @property
    def max_feasible_cycle(self) -> Optional[int]:
        if not self.max_green or self.max_green <= 0:
            return None
        return int(math.floor(self.transition_time + self.max_green * self.num_green_phases))

    def is_feasible(self, c: int) -> bool:
        hi = self.max_feasible_cycle
        return c >= self.min_feasible_cycle and (hi is None or c <= hi)

    def describe(self) -> str:
        return (
            f"ts_id={self.ts_id}, feasible=[{self.min_feasible_cycle}, {self.max_feasible_cycle}], "
            f"transition_time={self.transition_time}, num_green_phases={self.num_green_phases}, "
            f"min_green={self.min_green}, max_green={self.max_green}"
        )


def normalize_cycle_config(cycle_cfg: Optional[dict], fallback_cycle: int = 90) -> dict:
    """Fill defaults and type-normalise a ``cycle`` config block."""
    cfg = dict(cycle_cfg or {})
    mode = cfg.get("mode", "fixed")
    if mode not in CYCLE_MODES:
        raise ValueError(f"cycle.mode must be one of {CYCLE_MODES}, got {mode!r}")
    default = int(cfg.get("default") if cfg.get("default") is not None else fallback_cycle)
    reference = cfg.get("reference")
    reference = float(reference) if reference is not None else float(default)

    random_cfg = dict(DEFAULT_RANDOM_CFG)
    random_cfg.update(cfg.get("random") or {})
    if random_cfg.get("choices"):
        random_cfg["choices"] = [int(c) for c in random_cfg["choices"]]
    else:
        random_cfg["choices"] = None

    per_ts = {str(k): int(v) for k, v in (cfg.get("per_ts") or {}).items()}

    out = {
        "mode": mode,
        "default": default,
        "reference": reference,
        "per_ts": per_ts,
        "random": random_cfg,
        "max_retention_s": float(cfg.get("max_retention_s", 400)),
    }
    return out


def candidate_cycles_from_cfg(cycle_cfg: dict) -> List[int]:
    """Candidate cycles of the ``random`` mode (sorted, unique, int)."""
    rnd = cycle_cfg.get("random") or {}
    choices = rnd.get("choices")
    if choices:
        return sorted({int(c) for c in choices})
    lo, hi = rnd.get("min"), rnd.get("max")
    if lo is None or hi is None:
        return [int(cycle_cfg.get("default", 90))]
    step = max(1, int(rnd.get("step") or 1))
    return list(range(int(lo), int(hi) + 1, step))


def validate_cycle_config(cycle_cfg: dict) -> None:
    """Raise ``ValueError`` on an inconsistent cycle config."""
    if cycle_cfg["reference"] <= 0:
        raise ValueError(f"cycle.reference must be > 0, got {cycle_cfg['reference']}")
    if cycle_cfg["default"] <= 0:
        raise ValueError(f"cycle.default must be > 0, got {cycle_cfg['default']}")

    rnd = cycle_cfg["random"]
    if cycle_cfg["mode"] == "random" and not rnd.get("choices"):
        lo, hi = rnd.get("min"), rnd.get("max")
        if lo is None or hi is None:
            raise ValueError("cycle.random needs non-empty `choices` or both `min` and `max`")
        if int(lo) > int(hi):
            raise ValueError(f"cycle.random.min ({lo}) must be <= cycle.random.max ({hi})")
    for key in ("homogeneous_prob", "native_prob"):
        p = float(rnd.get(key) or 0.0)
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"cycle.random.{key} must be in [0, 1], got {p}")

    largest = [cycle_cfg["default"], *cycle_cfg["per_ts"].values()]
    if cycle_cfg["mode"] == "random":
        largest.extend(candidate_cycles_from_cfg(cycle_cfg))
    if cycle_cfg["max_retention_s"] < max(largest):
        raise ValueError(
            f"cycle.max_retention_s ({cycle_cfg['max_retention_s']}) must be >= the largest "
            f"configured cycle ({max(largest)})"
        )


class CycleScheduler:
    def __init__(self, cycle_cfg: dict, seed=None):
        self.cfg = normalize_cycle_config(cycle_cfg, fallback_cycle=int((cycle_cfg or {}).get("default", 90)))
        self.rng = np.random.default_rng(seed)

    def reseed(self, seed) -> None:
        self.rng = np.random.default_rng(seed)

    def candidate_cycles(self) -> List[int]:
        return candidate_cycles_from_cfg(self.cfg)

    # ------------------------------------------------------------------

    def _choose(self, candidates: List[int]) -> int:
        if self.cfg["random"].get("length_weighted"):
            p = np.asarray(candidates, dtype=np.float64)
            return int(self.rng.choice(candidates, p=p / p.sum()))
        return int(self.rng.choice(candidates))

    @staticmethod
    def _check(timings: Dict[str, TsTimingInfo], cycles: Dict[str, int]) -> Dict[str, int]:
        for ts_id, c in cycles.items():
            info = timings[ts_id]
            if not info.is_feasible(c):
                raise ValueError(f"Infeasible cycle C={c}s for intersection: {info.describe()}")
        return cycles

    def sample(self, timings: Dict[str, TsTimingInfo]) -> Dict[str, int]:
        """Return ``{ts_id: C_i}`` (int seconds) for the current episode."""
        mode = self.cfg["mode"]
        if mode == "fixed":
            return self._check(timings, {ts: int(self.cfg["default"]) for ts in timings})
        if mode == "native":
            return self._check(timings, {ts: int(round(t.native_cycle)) for ts, t in timings.items()})
        if mode == "per_ts":
            per_ts = self.cfg["per_ts"]
            return self._check(
                timings, {ts: int(per_ts.get(ts, self.cfg["default"])) for ts in timings}
            )
        return self._sample_random(timings)

    def _sample_random(self, timings: Dict[str, TsTimingInfo]) -> Dict[str, int]:
        rnd = self.cfg["random"]
        candidates = self.candidate_cycles()
        # Draw both switches every episode so the RNG stream does not depend on branches.
        u_native, u_homog = self.rng.random(), self.rng.random()

        if u_native < float(rnd.get("native_prob") or 0.0):
            native = {ts: int(round(t.native_cycle)) for ts, t in timings.items()}
            # An infeasible native plan (e.g. native greens below min_green)
            # falls through to independent sampling instead of failing training.
            if all(timings[ts].is_feasible(c) for ts, c in native.items()):
                return native

        if u_homog < float(rnd.get("homogeneous_prob") or 0.0):
            common = [c for c in candidates if all(t.is_feasible(c) for t in timings.values())]
            if common:
                c = self._choose(common)
                return {ts: c for ts in timings}

        cycles: Dict[str, int] = {}
        for ts, info in timings.items():
            feasible = [c for c in candidates if info.is_feasible(c)]
            if not feasible:
                raise ValueError(
                    f"No feasible candidate cycle in {candidates} for intersection: {info.describe()}"
                )
            cycles[ts] = self._choose(feasible)
        return cycles


def expected_decisions_per_agent(
    cycle_cfg: dict,
    num_seconds: float,
    ts_ids: Optional[List[str]] = None,
    native_cycles: Optional[Dict[str, float]] = None,
) -> float:
    """Expected number of decisions per agent per episode (used to size batches)."""
    cfg = normalize_cycle_config(cycle_cfg, fallback_cycle=int((cycle_cfg or {}).get("default", 90)))
    mode = cfg["mode"]
    default = cfg["default"]
    if mode == "fixed":
        return num_seconds / default
    if mode == "per_ts":
        ids = list(ts_ids or cfg["per_ts"].keys())
        if not ids:
            return num_seconds / default
        return float(np.mean([num_seconds / cfg["per_ts"].get(ts, default) for ts in ids]))
    if mode == "native":
        if native_cycles:
            return float(np.mean([num_seconds / c for c in native_cycles.values() if c > 0]))
        return num_seconds / default
    cands = np.asarray(candidate_cycles_from_cfg(cfg), dtype=np.float64)
    if cfg["random"].get("length_weighted"):
        p = cands / cands.sum()
    else:
        p = np.full(len(cands), 1.0 / len(cands))
    return float(num_seconds * np.sum(p / cands))
