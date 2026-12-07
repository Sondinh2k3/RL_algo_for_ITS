"""Per-episode choice of the demand scenario (multi-scenario training).

Like ``CycleScheduler`` this module has no SUMO dependency: the simulator asks
``ScenarioSampler.next()`` for the route files of the next episode.

Pool entries are plain JSON-serialisable dicts (they live in RLlib's
``env_config`` and in ``mgmq_training_config.json``)::

    {"id": "train-L100-peak-ew70-s0", "family": "L100|peak|ew70",
     "files": ["/abs/.../train-L100-peak-ew70-s0.rou.xml"],
     "meta": {"level": 1.0, "profile": "peak", "skew": "ew70", "ft_raw_reward_tw": 0.48, ...}}

Sampling modes (``cfg["sampling"]``):
  * ``uniform``     – every pool entry equally likely;
  * ``by_family``   – draw a family (``level|profile|skew``) by ``family_weights``
                      (fnmatch patterns, first match wins, default 1), then a
                      file of that family uniformly;
  * ``round_robin`` – walk the pool in order; worker *w* of *W* starts at
                      ``(w-1)·N/W`` so the workers are out of phase;
  * ``by_regime``   – (v2) draw a regime (``meta.regime_actual``) by
                      ``regime_weights`` (regimes absent from the pool are dropped
                      and the rest renormalised), then a file of it uniformly;
  * ``plr``         – (v2, Prioritized Level Replay, Jiang et al. 2021) draw by
                      ``P = (1-λ)·P_score + λ·P_stale`` with
                      ``P_score ∝ rank(score)^(-1/β)``; ``score`` = mean positive
                      GAE advantage of the scenario's recent trajectories
                      (:meth:`update_score`, fed by the training callback). Unseen
                      scenarios get the best score so each is tried; every regime
                      keeps at least ``regime_floor`` of the probability mass.

With probability ``include_base_prob`` the original demand (``base_scenario``)
is returned instead. The RNG stream is seeded with ``(seed..., "scenario")``,
separate from the cycle scheduler's stream, so a change on one side never
shifts the draws of the other. The switch variable is drawn every episode so
the stream does not depend on branches.

SUMO seed per episode (``cfg["sumo_seed_mode"]``):
  * ``per_episode`` – derived from ``(seed..., episode_counter)``: the same file
                      gives different vehicle behaviour across episodes but the
                      run is reproducible;
  * ``fixed``       – ``meta.ft_sumo_seed`` (the seed the fixed-time reference
                      was computed with), else ``cfg["fixed_sumo_seed"]``, else 42;
  * ``random``      – ``None``: the simulator keeps its own setting.
"""

from __future__ import annotations

import fnmatch
import zlib
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

SCENARIO_STREAM = zlib.crc32(b"scenario")
SUMO_SEED_STREAM = zlib.crc32(b"sumo_seed")
WARMUP_STREAM = zlib.crc32(b"warmup")
BASE_INDEX = -1

# Fixed regime order: the index is the normalisation group id (same on every worker).
REGIMES = ("free", "moderate", "heavy", "oversat")


def regime_index(name: Optional[str]) -> int:
    """Index of a regime name in :data:`REGIMES` (unknown / None → ``len(REGIMES)``)."""
    try:
        return REGIMES.index(str(name))
    except ValueError:
        return len(REGIMES)


def entry_regime(entry: Dict[str, Any]) -> str:
    return str((entry.get("meta") or {}).get("regime_actual") or "unknown")


class WarmupSampler:
    """Per-episode warm-up length (own RNG stream, independent of scenario / cycle draws).

    ``mode="train"`` draws uniformly in ``train_s = [lo, hi]`` (integer seconds);
    ``mode="eval"`` always returns ``eval_s``. Disabled → 0.
    """

    def __init__(self, cfg: Optional[Dict[str, Any]] = None, mode: str = "train", seed: Any = None):
        cfg = dict(cfg or {})
        self.enabled = bool(cfg.get("enabled", False))
        lo_hi = cfg.get("train_s", [0, 0])
        if not isinstance(lo_hi, (list, tuple)):
            lo_hi = [lo_hi, lo_hi]
        self.lo, self.hi = int(lo_hi[0]), int(lo_hi[-1])
        self.eval_s = int(cfg.get("eval_s", 0) or 0)
        if mode not in ("train", "eval"):
            raise ValueError(f"warmup mode must be 'train' or 'eval', got {mode!r}")
        self.mode = mode
        self.reseed(seed)

    def reseed(self, seed: Any) -> None:
        self.rng = np.random.default_rng(seed_entropy(seed) + [WARMUP_STREAM])

    def next(self) -> int:
        # Draw every episode (also in eval mode) so the stream does not depend on the mode.
        u = int(self.rng.integers(self.lo, self.hi + 1)) if self.hi >= self.lo else 0
        if not self.enabled:
            return 0
        return self.eval_s if self.mode == "eval" else u


def seed_entropy(seed: Any) -> List[int]:
    """Flatten an int / str / (nested) tuple seed into a list of non-negative ints."""
    if seed is None:
        return []
    if isinstance(seed, (list, tuple)):
        out: List[int] = []
        for s in seed:
            out.extend(seed_entropy(s))
        return out
    if isinstance(seed, str):
        if seed.lstrip("-").isdigit():
            return [abs(int(seed))]
        return [zlib.crc32(seed.encode())]
    return [abs(int(seed))]


def family_weight(family: str, patterns: Dict[str, float]) -> float:
    for pat, w in patterns.items():
        if fnmatch.fnmatchcase(family, pat):
            return float(w)
    return 1.0


class ScenarioSampler:
    def __init__(
        self,
        pool: List[Dict[str, Any]],
        cfg: Optional[Dict[str, Any]] = None,
        seed: Any = None,
        base_scenario: Optional[Dict[str, Any]] = None,
        worker_index: int = 0,
        vector_index: int = 0,
        num_workers: int = 1,
    ):
        if not pool:
            raise ValueError("ScenarioSampler needs a non-empty pool")
        cfg = dict(cfg or {})
        self.pool = [dict(p) for p in pool]
        for p in self.pool:
            if not p.get("files"):
                raise ValueError(f"scenario {p.get('id')!r} has no files")
            p.setdefault("family", p["id"])
            p.setdefault("meta", {})
        self.sampling = cfg.get("sampling", "uniform")
        if self.sampling not in ("uniform", "by_family", "round_robin", "by_regime", "plr"):
            raise ValueError(f"unknown sampling mode {self.sampling!r}")
        self.include_base_prob = float(cfg.get("include_base_prob", 0.0) or 0.0)
        self.sumo_seed_mode = cfg.get("sumo_seed_mode", "per_episode")
        if self.sumo_seed_mode not in ("per_episode", "fixed", "random"):
            raise ValueError(f"unknown sumo_seed_mode {self.sumo_seed_mode!r}")
        self.fixed_sumo_seed = cfg.get("fixed_sumo_seed")
        self.base = dict(base_scenario) if base_scenario else None
        if self.include_base_prob > 0 and self.base is None:
            raise ValueError("include_base_prob > 0 but no base scenario was given")
        self.worker_index = int(worker_index or 0)
        self.vector_index = int(vector_index or 0)
        self.num_workers = max(1, int(num_workers or 1))
        self.index_of = {p["id"]: i for i, p in enumerate(self.pool)}

        # Families (insertion order) and their probabilities.
        self.families: Dict[str, List[int]] = {}
        for i, p in enumerate(self.pool):
            self.families.setdefault(p["family"], []).append(i)
        self.family_names = list(self.families)
        w = np.asarray([family_weight(f, cfg.get("family_weights") or {}) for f in self.family_names], dtype=float)
        if np.any(w < 0) or w.sum() <= 0:
            raise ValueError("family_weights must be >= 0 and not all zero")
        self.family_p = w / w.sum()

        # Regimes (v2): by_regime weights and the PLR regime floor.
        self.regimes: Dict[str, List[int]] = {}
        for i, p in enumerate(self.pool):
            self.regimes.setdefault(entry_regime(p), []).append(i)
        self.regime_names = list(self.regimes)
        rw = dict(cfg.get("regime_weights") or {})
        if self.sampling == "by_regime":
            missing = [r for r, v in rw.items() if v > 0 and r not in self.regimes]
            if missing:
                print(f"[ScenarioSampler] ⚠ regimes {missing} have weight > 0 but no scenario in the pool; "
                      f"their weight is redistributed")
            unknown = [r for r in self.regime_names if r not in rw]
            if unknown:
                print(f"[ScenarioSampler] ⚠ regimes {unknown} of the pool have no weight in regime_weights (never drawn)")
        rp = np.asarray([float(rw.get(r, 0.0)) for r in self.regime_names], dtype=float)
        if self.sampling == "by_regime" and rp.sum() <= 0:
            raise ValueError("by_regime: no regime of the pool has a positive weight")
        self.regime_p = rp / rp.sum() if rp.sum() > 0 else np.full(len(rp), 1.0 / len(rp))

        plr = dict(cfg.get("plr") or {})
        self.plr_lambda = float(plr.get("lambda_stale", 0.3))
        self.plr_beta = float(plr.get("beta", 0.3))
        self.plr_floor = float(plr.get("regime_floor", 0.10))
        self.plr_history = int(plr.get("history", 16))
        if self.plr_floor * len(self.regime_names) > 1.0 + 1e-9:
            raise ValueError(f"plr.regime_floor={self.plr_floor} × {len(self.regime_names)} regimes > 1")
        self._scores: Dict[int, List[float]] = {}
        self._last_drawn = np.zeros(len(self.pool), dtype=float)
        self.last_probs: Optional[np.ndarray] = None
        self.reseed(seed)

    # ------------------------------------------------------------------

    def reseed(self, seed: Any) -> None:
        self._entropy = seed_entropy(seed)
        self.rng = np.random.default_rng(self._entropy + [SCENARIO_STREAM])
        self.episode = 0
        n = len(self.pool)
        w = max(self.worker_index - 1, 0) % self.num_workers
        self._rr_pos = (w * n // self.num_workers + self.vector_index) % n
        self._last_drawn = np.zeros(n, dtype=float)

    def _sumo_seed(self, entry: Dict[str, Any]) -> Optional[int]:
        if self.sumo_seed_mode == "random":
            return None
        if self.sumo_seed_mode == "fixed":
            s = (entry.get("meta") or {}).get("ft_sumo_seed")
            if s is None:
                s = self.fixed_sumo_seed if self.fixed_sumo_seed is not None else 42
            return int(s)
        ss = np.random.SeedSequence(self._entropy + [SUMO_SEED_STREAM, self.episode])
        return int(ss.generate_state(1)[0] % (2 ** 31))

    def _pick_index(self) -> int:
        n = len(self.pool)
        if self.sampling == "uniform":
            return int(self.rng.integers(n))
        if self.sampling == "by_family":
            fam = self.family_names[int(self.rng.choice(len(self.family_names), p=self.family_p))]
            members = self.families[fam]
            return int(members[int(self.rng.integers(len(members)))])
        if self.sampling == "by_regime":
            reg = self.regime_names[int(self.rng.choice(len(self.regime_names), p=self.regime_p))]
            members = self.regimes[reg]
            return int(members[int(self.rng.integers(len(members)))])
        if self.sampling == "plr":
            p = self.plr_probs()
            self.last_probs = p
            return int(self.rng.choice(n, p=p))
        idx = self._rr_pos
        self._rr_pos = (self._rr_pos + 1) % n
        return idx

    def _result(self, entry: Dict[str, Any], index: int, sumo_seed: Optional[int]) -> Dict[str, Any]:
        return {
            "id": entry["id"],
            "family": entry.get("family", entry["id"]),
            "files": list(entry["files"]),
            "meta": dict(entry.get("meta") or {}),
            "sumo_seed": sumo_seed,
            "index": int(index),
        }

    def next(self) -> Dict[str, Any]:
        """Scenario of the next episode: ``{"id", "family", "files", "meta", "sumo_seed", "index"}``."""
        u_base = self.rng.random()
        if self.base is not None and u_base < self.include_base_prob:
            entry, idx = self.base, BASE_INDEX
        else:
            idx = self._pick_index()
            entry = self.pool[idx]
        out = self._result(entry, idx, self._sumo_seed(entry))
        self.episode += 1
        if idx >= 0:
            self._last_drawn[idx] = self.episode
        return out

    # ------------------------------------------------------------------
    # Prioritized Level Replay
    # ------------------------------------------------------------------

    def update_score(self, index: int, score: float) -> None:
        """Record one trajectory's score (mean positive GAE advantage) of pool entry ``index``."""
        index = int(index)
        if not 0 <= index < len(self.pool) or not np.isfinite(score):
            return
        hist = self._scores.setdefault(index, [])
        hist.append(float(score))
        if len(hist) > self.plr_history:
            del hist[: len(hist) - self.plr_history]

    def scores(self) -> np.ndarray:
        """Current score per pool entry; unseen entries get the best seen score (tried first)."""
        n = len(self.pool)
        out = np.full(n, np.nan)
        for i, h in self._scores.items():
            if h:
                out[i] = float(np.mean(h))
        best = np.nanmax(out) if np.any(np.isfinite(out)) else 1.0
        out[~np.isfinite(out)] = best
        return out

    def plr_probs(self) -> np.ndarray:
        """``(1-λ)·P_score + λ·P_stale``, then the per-regime floor."""
        n = len(self.pool)
        score = self.scores()
        # rank 1 = highest score; ties broken by index (stable).
        order = np.argsort(-score, kind="stable")
        rank = np.empty(n, dtype=float)
        rank[order] = np.arange(1, n + 1)
        p_score = rank ** (-1.0 / self.plr_beta)
        p_score /= p_score.sum()
        stale = np.maximum(float(self.episode) - self._last_drawn, 0.0)
        p_stale = stale / stale.sum() if stale.sum() > 0 else np.full(n, 1.0 / n)
        p = (1.0 - self.plr_lambda) * p_score + self.plr_lambda * p_stale
        return apply_regime_floor(p / p.sum(), [entry_regime(e) for e in self.pool], self.plr_floor)

    def stats(self) -> Dict[str, float]:
        """Entropy of the last PLR distribution (``nan`` for other modes)."""
        p = self.last_probs
        if p is None:
            return {"plr_entropy": float("nan")}
        q = p[p > 0]
        return {"plr_entropy": float(-(q * np.log(q)).sum()), "plr_entropy_max": float(np.log(len(p)))}

    def get(self, scenario_id: str, sumo_seed: Optional[int] = None) -> Dict[str, Any]:
        """A specific scenario (eval). Does not advance the random stream."""
        if scenario_id in self.index_of:
            idx = self.index_of[scenario_id]
            entry = self.pool[idx]
        elif self.base is not None and scenario_id == self.base["id"]:
            idx, entry = BASE_INDEX, self.base
        else:
            raise KeyError(f"scenario {scenario_id!r} is not in the pool")
        seed = sumo_seed if sumo_seed is not None else self._sumo_seed(entry)
        return self._result(entry, idx, seed)

    def ids(self) -> List[str]:
        return [p["id"] for p in self.pool]


def level_groups(pool: Iterable[Dict[str, Any]], base: Optional[Dict[str, Any]] = None) -> Dict[float, int]:
    """``{level: group index}`` over the distinct levels of a pool (sorted ascending)."""
    levels = {float((p.get("meta") or {}).get("level") or 1.0) for p in pool}
    if base is not None:
        levels.add(float((base.get("meta") or {}).get("level") or 1.0))
    return {lv: i for i, lv in enumerate(sorted(levels))}


def apply_regime_floor(p: np.ndarray, regimes: List[str], floor: float) -> np.ndarray:
    """Raise every regime's total mass to at least ``floor`` (rescaling the others).

    Members of a deficient regime are scaled up proportionally (uniformly if
    their mass is 0); the other regimes share the remaining mass in proportion
    to their current mass. Iterates because rescaling can push a regime below.
    """
    p = np.asarray(p, dtype=float).copy()
    names = sorted(set(regimes))
    if floor <= 0 or len(names) <= 1:
        return p / p.sum()
    idx = {r: np.asarray([i for i, x in enumerate(regimes) if x == r]) for r in names}
    fixed: set = set()
    for _ in range(len(names)):
        mass = {r: float(p[idx[r]].sum()) for r in names}
        low = [r for r in names if r not in fixed and mass[r] < floor - 1e-12]
        if not low:
            break
        fixed.update(low)
        for r in fixed:
            m = float(p[idx[r]].sum())
            if m < floor - 1e-12:
                if m <= 0:
                    p[idx[r]] = floor / len(idx[r])
                else:
                    p[idx[r]] *= floor / m
        rest = [r for r in names if r not in fixed]
        rest_mass = sum(float(p[idx[r]].sum()) for r in rest)
        target = 1.0 - sum(float(p[idx[r]].sum()) for r in fixed)
        if rest and rest_mass > 0:
            for r in rest:
                p[idx[r]] *= target / rest_mass
    return p / p.sum()


def regime_groups(pool: Iterable[Dict[str, Any]], base: Optional[Dict[str, Any]] = None) -> Dict[str, int]:
    """``{regime name: group index}`` (fixed :data:`REGIMES` order, unknown → len(REGIMES))."""
    names = {entry_regime(p) for p in pool}
    if base is not None:
        names.add(entry_regime(base))
    return {r: regime_index(r) for r in names}
