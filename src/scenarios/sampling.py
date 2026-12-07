"""Scenario pipeline v2: spec handling and procedural sampling of scenario parameters.

Pure Python + numpy (no SUMO): everything here is unit-testable.

A scenario is a set of parameters drawn from the spec's distributions with its own
``scenario_seed`` (derived from the root seed, the split and the scenario index):

    regime → rho ~ U(regime range) → profile (+ amplitude, shift, spikes)
           → spatial pattern (+ share / boost / Dirichlet) → destination weights

All drawn values are returned so the manifest can regenerate the exact file.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

DEFAULT_SPEC_PATH = Path(__file__).resolve().parent.parent / "config" / "scenario_spec_default.yml"
GENERATOR_VERSION = 1  # bump when the sampling / trip generation changes (invalidates the cache)

BUILTIN_PROFILES = ("flat", "am_peak", "pm_peak", "double_peak", "ramp_up", "recovery", "shock", "double_shock")
BUILTIN_SPATIAL = ("balanced", "axis_major", "axis_minor", "hotspot", "random_od")


# ============================================================================
# Spec
# ============================================================================

def deep_merge(base: Dict[str, Any], override: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Recursive merge: dicts merge key by key; lists / scalars of ``override`` replace."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_spec(override_path: Optional[Path] = None, default_path: Path = DEFAULT_SPEC_PATH) -> Dict[str, Any]:
    """Default spec deep-merged with an optional override file; validated."""
    with open(default_path, "r", encoding="utf-8") as f:
        spec = yaml.safe_load(f) or {}
    if override_path is not None and Path(override_path).exists():
        with open(override_path, "r", encoding="utf-8") as f:
            spec = deep_merge(spec, yaml.safe_load(f) or {})
    validate_spec(spec)
    return spec


def validate_spec(spec: Dict[str, Any]) -> None:
    for key in ("horizon_s", "warmup_max_s", "time_slice_s", "regimes", "profiles", "spatial", "splits"):
        if key not in spec:
            raise ValueError(f"scenario spec: missing key {key!r}")
    total = int(spec["horizon_s"]) + int(spec["warmup_max_s"])
    if total % int(spec["time_slice_s"]):
        raise ValueError("horizon_s + warmup_max_s must be a multiple of time_slice_s")
    if int(spec.get("warmup_eval_s", 0)) > int(spec["warmup_max_s"]):
        raise ValueError("warmup_eval_s must be <= warmup_max_s")
    for name, r in spec["regimes"].items():
        lo, hi = r["rho"]
        if not 0 < lo <= hi:
            raise ValueError(f"regimes.{name}.rho must be 0 < lo <= hi")
    for name, p in spec["profiles"].items():
        if profile_kind(name, p) not in BUILTIN_PROFILES:
            raise ValueError(f"profiles.{name}: unknown kind (set `kind:` to one of {BUILTIN_PROFILES})")
    for name, p in spec["spatial"].items():
        if spatial_kind(name, p) not in BUILTIN_SPATIAL:
            raise ValueError(f"spatial.{name}: unknown kind (set `kind:` to one of {BUILTIN_SPATIAL})")
    tw = (spec["splits"].get("train") or {}).get("regime_weights") or {}
    for r in tw:
        if r not in spec["regimes"]:
            raise ValueError(f"splits.train.regime_weights: unknown regime {r!r}")


def stable_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def derive_seed(root_seed: int, *parts: Any) -> int:
    """Seed of one draw, derived from the root seed (stable across runs and machines)."""
    h = hashlib.sha256("|".join([str(root_seed), *map(str, parts)]).encode()).digest()
    return int.from_bytes(h[:4], "little")


def profile_kind(name: str, p: Optional[Dict[str, Any]]) -> str:
    return str((p or {}).get("kind") or name)


def spatial_kind(name: str, p: Optional[Dict[str, Any]]) -> str:
    kind = str((p or {}).get("kind") or name)
    if kind not in BUILTIN_SPATIAL:
        for b in BUILTIN_SPATIAL:
            if kind.startswith(b):
                return b
    return kind


# ============================================================================
# Split quotas
# ============================================================================

def largest_remainder(n: int, weights: Dict[str, float]) -> Dict[str, int]:
    """Integer counts summing to ``n`` proportional to ``weights`` (Hamilton's method)."""
    names = [k for k, w in weights.items() if w > 0]
    if not names or n <= 0:
        return {k: 0 for k in weights}
    tot = sum(weights[k] for k in names)
    raw = {k: n * weights[k] / tot for k in names}
    out = {k: int(math.floor(v)) for k, v in raw.items()}
    rest = n - sum(out.values())
    for k in sorted(names, key=lambda k: (-(raw[k] - out[k]), names.index(k)))[:rest]:
        out[k] += 1
    return {k: out.get(k, 0) for k in weights}


def split_regimes(spec: Dict[str, Any], split: str) -> Dict[str, Dict[str, Any]]:
    """Regime definitions available to ``split`` (OOD replaces them with its own)."""
    sp = spec["splits"][split] or {}
    if split == "ood" and sp.get("regimes"):
        return dict(sp["regimes"])
    return dict(spec["regimes"])


def split_quota(spec: Dict[str, Any], split: str) -> Dict[str, int]:
    """Target number of scenarios per regime of a split."""
    sp = spec["splits"][split] or {}
    n = int(sp.get("n", 0))
    regimes = split_regimes(spec, split)
    if sp.get("regime_weights"):
        w = {r: float(sp["regime_weights"].get(r, 0.0)) for r in regimes}
    else:  # stratified (val / test / ood)
        w = {r: 1.0 for r in regimes}
    return largest_remainder(n, w)


def intended_regime_sequence(spec: Dict[str, Any], split: str) -> List[str]:
    """Regime of scenario index 0..n-1 (quota order, deterministic)."""
    q = split_quota(spec, split)
    seq = []
    for r, k in q.items():
        seq += [r] * k
    rng = np.random.default_rng(derive_seed(spec["root_seed"], "regime_order", split))
    return [seq[i] for i in rng.permutation(len(seq))]


# ============================================================================
# Profiles
# ============================================================================

def _gauss(x, c, s):
    return np.exp(-0.5 * ((x - c) / s) ** 2)


def make_profile(kind: str, pdef: Dict[str, Any], n: int, rng: np.random.Generator,
                 amp_range: Sequence[float] = (0.7, 1.3), max_shift: int = 1) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Per-slice factors (mean 1) and the drawn parameters.

    Draw order (fixed for every kind, so the stream does not depend on the kind):
    amplitude, shift, spike value, spike length, spike start(s).
    """
    amp = float(rng.uniform(*amp_range))
    shift = int(rng.integers(-max_shift, max_shift + 1)) if max_shift > 0 else 0
    sp_lo, sp_hi = (pdef or {}).get("spike", [1.6, 2.2])
    spike = float(rng.uniform(sp_lo, sp_hi))
    kl, kh = (pdef or {}).get("spike_len_slices", [1, 3])
    k = int(rng.integers(int(kl), int(kh) + 1))
    k = max(1, min(k, max(1, n // 3)))
    starts = sorted(int(s) for s in rng.choice(np.arange(1, max(2, n - k)), size=2, replace=False)) \
        if n - k > 2 else [0, 0]
    x = (np.arange(n) + 0.5) / n
    dx = shift / n
    params: Dict[str, Any] = {"amplitude": round(amp, 4), "shift_slices": shift}
    if kind == "flat":
        f = np.ones(n)
        params = {}
    elif kind == "am_peak":
        f = 1 + 0.8 * amp * _gauss(x, 1 / 3 + dx, 0.12)
    elif kind == "pm_peak":
        f = 1 + 0.8 * amp * _gauss(x, 2 / 3 + dx, 0.12)
    elif kind == "double_peak":
        f = 1 + 0.6 * amp * (_gauss(x, 0.25 + dx, 0.08) + _gauss(x, 0.75 + dx, 0.08))
    elif kind == "ramp_up":
        a = min(0.4 * amp, 0.9)
        f = 1 + a * (2 * x - 1)
    elif kind == "recovery":
        a = min(0.4 * amp, 0.9)
        half = n // 2 + shift
        f = np.where(np.arange(n) < half, 1 + a, 1 - a)
    elif kind == "shock":
        f = np.ones(n)
        f[starts[0]:starts[0] + k] = spike
        params = {"spike": round(spike, 4), "spike_len_slices": k, "spike_start": starts[0]}
    elif kind == "double_shock":
        f = np.ones(n)
        s0, s1 = starts
        if s1 < s0 + k:  # keep the spikes apart
            s1 = min(n - k, s0 + k + 1)
        f[s0:s0 + k] = spike
        f[s1:s1 + k] = spike
        params = {"spike": round(spike, 4), "spike_len_slices": k, "spike_starts": [s0, s1]}
    else:
        raise ValueError(f"unknown profile kind {kind!r}")
    f = np.clip(f, 0.05, None)
    return f / f.mean(), params


# ============================================================================
# Spatial / destination weights
# ============================================================================

def spatial_weights(kind: str, sdef: Dict[str, Any], sources: List[Dict[str, Any]],
                    rng: np.random.Generator) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """``{source edge: weight}`` (sum 1) and the drawn parameters.

    Draw order is fixed (share, boost, hotspot index, Dirichlet vector).
    """
    lo, hi = (sdef or {}).get("share", [0.6, 0.8])
    share = float(rng.uniform(lo, hi))
    blo, bhi = (sdef or {}).get("boost", [1.5, 2.5])
    boost = float(rng.uniform(blo, bhi))
    tls_list = sorted({s["nearest_tls"] for s in sources if s.get("nearest_tls")})
    hot_i = int(rng.integers(len(tls_list))) if tls_list else -1
    alpha = float((sdef or {}).get("dirichlet_alpha", 2.0))
    dvec = rng.dirichlet(np.full(len(sources), alpha)) if sources else np.zeros(0)

    lanes = np.asarray([float(s["lanes"]) for s in sources])
    params: Dict[str, Any] = {}
    if kind == "balanced":
        w = lanes.copy()
    elif kind in ("axis_major", "axis_minor"):
        target = "major" if kind == "axis_major" else "minor"
        in_g = np.asarray([s.get("group") == target for s in sources])
        if in_g.all() or not in_g.any():
            w = lanes.copy()
            params = {"share": None, "note": f"no {'minor' if in_g.all() else target} source: balanced"}
        else:
            w = np.where(in_g, share * lanes / lanes[in_g].sum(), (1 - share) * lanes / lanes[~in_g].sum())
            params = {"share": round(share, 4), "group": target}
    elif kind == "hotspot":
        w = lanes.copy()
        if hot_i >= 0:
            hot = tls_list[hot_i]
            w = np.where([s.get("nearest_tls") == hot for s in sources], lanes * boost, lanes)
            params = {"hotspot_tls": hot, "boost": round(boost, 4)}
    elif kind == "random_od":
        w = lanes * dvec
        params = {"dirichlet_alpha": alpha}
    else:
        raise ValueError(f"unknown spatial kind {kind!r}")
    w = np.clip(w, 0, None)
    if w.sum() <= 0:
        w = lanes.copy()
    w = w / w.sum()
    return {s["edge"]: round(float(x), 6) for s, x in zip(sources, w)}, params


def destination_weights(dests: List[Dict[str, Any]], alpha: Optional[float],
                        rng: np.random.Generator) -> Dict[str, float]:
    """lanes × Dirichlet(alpha) (``alpha=None`` → ∝ lanes), sum 1."""
    lanes = np.asarray([float(d["lanes"]) for d in dests])
    w = lanes * rng.dirichlet(np.full(len(dests), float(alpha))) if alpha else lanes.copy()
    w = w / w.sum()
    return {d["edge"]: round(float(x), 6) for d, x in zip(dests, w)}


# ============================================================================
# Scenario parameters
# ============================================================================

def _weighted_choice(rng: np.random.Generator, options: Dict[str, Dict[str, Any]]) -> str:
    names = list(options)
    w = np.asarray([float((options[k] or {}).get("weight", 1.0)) for k in names])
    return names[int(rng.choice(len(names), p=w / w.sum()))]


def split_profiles(spec: Dict[str, Any], split: str) -> Dict[str, Dict[str, Any]]:
    out = dict(spec["profiles"])
    if split == "ood":
        out.update((spec["splits"]["ood"] or {}).get("profiles_extra") or {})
    return out


def split_spatial(spec: Dict[str, Any], split: str) -> Dict[str, Dict[str, Any]]:
    out = dict(spec["spatial"])
    if split == "ood":
        out.update((spec["splits"]["ood"] or {}).get("spatial_extra") or {})
    return out


def sample_scenario(spec: Dict[str, Any], network: Dict[str, Any], split: str, index: int,
                    regime: str, d_cap: float, rho_range: Optional[Sequence[float]] = None,
                    tag: str = "") -> Dict[str, Any]:
    """All parameters of scenario ``index`` of ``split`` (deterministic in the root seed).

    ``rho_range`` overrides the regime's range (refill rounds); ``tag`` is part of
    the seed so refilled scenarios never reuse a seed.
    """
    scenario_seed = derive_seed(spec["root_seed"], split, index, tag)
    rng = np.random.default_rng(scenario_seed)
    regimes = split_regimes(spec, split)
    lo, hi = rho_range if rho_range is not None else regimes[regime]["rho"]
    rho = float(rng.uniform(lo, hi))

    n_slices = (int(spec["horizon_s"]) + int(spec["warmup_max_s"])) // int(spec["time_slice_s"])
    profiles = split_profiles(spec, split)
    prof_name = _weighted_choice(rng, profiles)
    prof_rng = np.random.default_rng(derive_seed(scenario_seed, "profile"))
    factors, prof_params = make_profile(profile_kind(prof_name, profiles[prof_name]), profiles[prof_name],
                                        n_slices, prof_rng, spec.get("profile_amplitude", [0.7, 1.3]),
                                        int(spec.get("profile_shift_slices", 1)))

    spatial = split_spatial(spec, split)
    sp_name = _weighted_choice(rng, spatial)
    sp_rng = np.random.default_rng(derive_seed(scenario_seed, "spatial"))
    src_w, sp_params = spatial_weights(spatial_kind(sp_name, spatial[sp_name]), spatial[sp_name],
                                       network["sources"], sp_rng)

    dst_rng = np.random.default_rng(derive_seed(scenario_seed, "destinations"))
    dst_alpha = (spec.get("destinations") or {}).get("dirichlet_alpha", 3.0)
    dst_w = destination_weights(network["destinations"], dst_alpha, dst_rng)

    sid = f"{split}-{index:03d}"
    return {
        "id": sid,
        "split": split,
        "index": int(index),
        "scenario_seed": int(scenario_seed),
        "regime_intended": regime,
        "rho": round(rho, 5),
        "d_vph": round(rho * float(d_cap), 3),
        "profile": prof_name,
        "profile_params": prof_params,
        "profile_factors": [round(float(x), 5) for x in factors],
        "spatial": sp_name,
        "spatial_params": sp_params,
        "source_weights": src_w,
        "dest_alpha": dst_alpha,
        "dest_weights": dst_w,
        "family": f"{regime}|{prof_name}|{sp_name}",
        "trip_seed": int(derive_seed(scenario_seed, "trips")),
        "refill_tag": tag or None,
    }


def calibration_params(network: Dict[str, Any], spec: Dict[str, Any], d_vph: float, seed: int) -> Dict[str, Any]:
    """Flat, balanced, destinations ∝ lanes: the demand of the capacity search."""
    n_slices = (int(spec["horizon_s"]) + int(spec["warmup_max_s"])) // int(spec["time_slice_s"])
    rng = np.random.default_rng(0)
    src_w, _ = spatial_weights("balanced", {}, network["sources"], rng)
    dst_w = destination_weights(network["destinations"], None, rng)
    return {
        "id": f"cal-{int(round(d_vph))}-s{seed}",
        "split": "calibration",
        "d_vph": round(float(d_vph), 3),
        "profile": "flat",
        "profile_factors": [1.0] * n_slices,
        "spatial": "balanced",
        "source_weights": src_w,
        "dest_weights": dst_w,
        "trip_seed": int(derive_seed(spec["root_seed"], "calibration", round(float(d_vph), 3), seed)),
    }
