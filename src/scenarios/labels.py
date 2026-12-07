"""Scenario pipeline v2: run metrics from SUMO outputs and the regime / status labels.

No SUMO import: SUMO output files are parsed with ElementTree, the rest is numpy.

Time series come from ``--summary-output`` (one row per simulated second):
``running`` (vehicles in the network), ``waiting`` (insertion backlog),
``arrived`` (cumulative), ``inserted`` (cumulative), ``halting``.

Labels (docs/HUONG_DAN_KICH_BAN_V2_TONG_QUAT.md §2.5), all relative to the network:

* ``status = broken`` only for (a) SUMO error / *not allowed* / *No route*
  warnings, (b) deadlock: no arrival for ``gridlock_no_arrival_s`` while more than
  ``gridlock_min_vehicles`` vehicles are in the network, (c) insertion < 0.5.
* ``regime_actual`` from what fixed-time measured, not from the intended rho:
    - ``oversat``: insertion < insertion_heavy, or the queue still grows at the end;
    - ``heavy``:   insertion in [insertion_heavy, insertion_ok), or delay ≥ the
                   calibrated delay at the moderate/heavy boundary, or the queue grew
                   during the episode (and cleared) with delay above free level;
    - ``moderate`` / ``free``: split by the calibrated delay at the free/moderate boundary.

"Queue growth" is the slope of the demand-normalised accumulation
``T(t) = (running + waiting) / λ(t)`` (Little: mean time a vehicle spends in the
system), with ``λ(t)`` the planned departure rate around ``t`` — so a demand peak
alone (time-varying profiles) is not mistaken for congestion. Under a flat demand
it reduces to the slope of the number of vehicles (the calibration criterion).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REGIMES = ("free", "moderate", "heavy", "oversat")


# ============================================================================
# Parsing
# ============================================================================

def parse_summary(path: str) -> Dict[str, np.ndarray]:
    """``--summary-output`` → arrays keyed by attribute (time, running, waiting, arrived, ...)."""
    cols: Dict[str, List[float]] = {k: [] for k in ("time", "loaded", "inserted", "running", "waiting",
                                                    "arrived", "halting", "teleports")}
    for _, el in ET.iterparse(path, events=("end",)):
        if el.tag == "step":
            for k in cols:
                v = el.get(k)
                cols[k].append(float(v) if v is not None else 0.0)
            el.clear()
    return {k: np.asarray(v, dtype=float) for k, v in cols.items()}


def planned_departures(route_files: Iterable[str]) -> np.ndarray:
    """Sorted depart times of every ``<vehicle>`` / ``<trip>`` (``<flow>`` expanded uniformly)."""
    out: List[float] = []
    for path in route_files:
        for _, el in ET.iterparse(path, events=("end",)):
            if el.tag in ("vehicle", "trip"):
                d = el.get("depart")
                try:
                    out.append(float(d))
                except (TypeError, ValueError):
                    pass
                el.clear()
            elif el.tag == "flow":
                b, e = float(el.get("begin", 0)), float(el.get("end", 0))
                n = el.get("number")
                if n is None and el.get("vehsPerHour"):
                    n = float(el.get("vehsPerHour")) * (e - b) / 3600.0
                if n is None and el.get("period"):
                    n = (e - b) / float(el.get("period"))
                n = int(round(float(n or 0)))
                if n > 0:
                    out.extend(np.linspace(b, e, n, endpoint=False).tolist())
                el.clear()
    return np.sort(np.asarray(out, dtype=float))


# ============================================================================
# Metrics
# ============================================================================

def _per_minute(t: np.ndarray, x: np.ndarray, t0: float, t1: float) -> Tuple[np.ndarray, np.ndarray]:
    """Samples of ``x`` every 60 s in [t0, t1] (nearest step at or before)."""
    grid = np.arange(t0, t1 + 1e-9, 60.0)
    if len(t) == 0 or len(grid) == 0:
        return grid, np.zeros(len(grid))
    idx = np.clip(np.searchsorted(t, grid, side="right") - 1, 0, len(t) - 1)
    return grid, x[idx]


def relative_slope(t_s: np.ndarray, y: np.ndarray) -> float:
    """Least-squares slope of ``y`` per minute divided by ``mean(y)`` (0 if flat / empty)."""
    if len(y) < 3:
        return 0.0
    m = float(np.mean(y))
    if m <= 1e-9:
        return 0.0
    slope = np.polyfit(t_s / 60.0, y, 1)[0]
    return float(slope / m)


def demand_rate(departs: np.ndarray, t: np.ndarray, half_window_s: float = 150.0) -> np.ndarray:
    """Planned departures per second in ``[t - w, t + w]``."""
    if len(departs) == 0:
        return np.zeros(len(t))
    lo = np.searchsorted(departs, t - half_window_s, side="left")
    hi = np.searchsorted(departs, t + half_window_s, side="right")
    return (hi - lo) / (2 * half_window_s)


def run_metrics(series: Dict[str, np.ndarray], departs: Optional[np.ndarray], t_start: float, t_end: float,
                slope_window_s: float = 1800.0, gridlock_min_vehicles: int = 50) -> Dict[str, float]:
    """Metrics of one run over the controlled period ``[t_start, t_end]`` (after warm-up).

    Returns insertion_ratio, slope_vehicles (relative, per minute, last window),
    growth_end / growth_max (demand-normalised accumulation slope), max_vehicles_in_net,
    longest_no_arrival_s (with > gridlock_min_vehicles in the network), arrived (after t_start).
    """
    t = series["time"]
    if len(t) == 0:
        return {"insertion_ratio": 0.0, "slope_vehicles": 0.0, "growth_end": 0.0, "growth_max": 0.0,
                "max_vehicles_in_net": 0, "longest_no_arrival_s": 0.0, "arrived": 0}
    t_end = min(float(t_end), float(t[-1]))
    last = int(np.searchsorted(t, t_end, side="right") - 1)
    first = int(np.clip(np.searchsorted(t, t_start, side="left"), 0, len(t) - 1))
    inserted, waiting = float(series["inserted"][last]), float(series["waiting"][last])
    ins_ratio = inserted / (inserted + waiting) if (inserted + waiting) > 0 else 1.0

    # Number of vehicles in the network over the last window (calibration criterion).
    w0 = max(float(t_start), t_end - float(slope_window_s))
    grid, running = _per_minute(t, series["running"], w0, t_end)
    slope_veh = relative_slope(grid - grid[0] if len(grid) else grid, running)

    # Demand-normalised accumulation T(t) = (running + waiting) / λ(t) (s).
    g_all, run_all = _per_minute(t, series["running"], t_start, t_end)
    _, wait_all = _per_minute(t, series["waiting"], t_start, t_end)
    growth_end = growth_max = 0.0
    if departs is not None and len(g_all) >= 3:
        lam = demand_rate(departs, g_all)
        ok = lam > 1e-3
        T = np.where(ok, (run_all + wait_all) / np.maximum(lam, 1e-3), np.nan)
        mean_T = float(np.nanmean(T)) if np.any(ok) else 0.0
        n_win = max(3, int(round(slope_window_s / 60.0)) + 1)

        def _slope(sel):
            s = sel & ok
            if s.sum() < 3 or mean_T <= 0:
                return 0.0
            return float(np.polyfit(g_all[s] / 60.0, T[s], 1)[0] / mean_T)

        idx = np.arange(len(g_all))
        growth_end = _slope(idx >= len(g_all) - n_win)
        for s0 in range(0, max(1, len(g_all) - n_win + 1), 5):
            growth_max = max(growth_max, _slope((idx >= s0) & (idx < s0 + n_win)))
    else:
        growth_end = slope_veh
        growth_max = slope_veh

    # Longest period without arrival while the network is full (deadlock).
    sel = slice(first, last + 1)
    tt, arr, run = t[sel], series["arrived"][sel], series["running"][sel]
    longest, start = 0.0, None
    for i in range(len(tt)):
        stuck = run[i] > gridlock_min_vehicles and (i == 0 or arr[i] <= arr[i - 1])
        if stuck:
            start = tt[i] if start is None else start
            longest = max(longest, float(tt[i] - start))
        else:
            start = None
    return {
        "insertion_ratio": float(ins_ratio),
        "slope_vehicles": float(slope_veh),
        "growth_end": float(growth_end),
        "growth_max": float(growth_max),
        "max_vehicles_in_net": int(np.max(series["running"][sel])) if last >= first else 0,
        "mean_vehicles_in_net": float(np.mean(series["running"][sel])) if last >= first else 0.0,
        "longest_no_arrival_s": float(longest),
        "arrived": int(series["arrived"][last] - (series["arrived"][first - 1] if first > 0 else 0.0)),
        "backlog_end": int(waiting),
    }


# ============================================================================
# Calibration helpers
# ============================================================================

def sustainable(rows: Sequence[Dict[str, float]], insertion_min: float, slope_tol: float) -> bool:
    """Capacity criterion, mean over seeds: insertion ≥ insertion_min and slope ≤ slope_tol."""
    if not rows:
        return False
    ins = float(np.mean([r["insertion_ratio"] for r in rows]))
    slope = float(np.mean([r["slope_vehicles"] for r in rows]))
    return ins >= insertion_min and slope <= slope_tol


def interp_curve(points: Sequence[Dict[str, float]], x_key: str, y_key: str, x: float) -> Optional[float]:
    """Linear interpolation of ``y(x)`` over calibration points (clamped at the ends)."""
    pts = sorted(((float(p[x_key]), float(p[y_key])) for p in points
                  if p.get(x_key) is not None and p.get(y_key) is not None))
    if not pts:
        return None
    xs, ys = zip(*pts)
    return float(np.interp(float(x), xs, ys))


# ============================================================================
# Labels
# ============================================================================

def label_status(m: Dict[str, Any], vcfg: Dict[str, Any]) -> Tuple[str, Optional[str]]:
    """``("ok", None)`` or ``("broken", reason)``."""
    if m.get("error"):
        return "broken", f"sumo error: {str(m['error']).splitlines()[0][:200]}"
    bad = int(m.get("not_allowed") or 0) + int(m.get("no_route") or 0)
    if bad > 0:
        return "broken", f"{bad} 'not allowed' / 'No route' warning(s)"
    if float(m.get("longest_no_arrival_s") or 0) >= float(vcfg.get("gridlock_no_arrival_s", 600)):
        return "broken", (f"deadlock: no arrival for {m['longest_no_arrival_s']:.0f}s with "
                          f"> {vcfg.get('gridlock_min_vehicles', 50)} vehicles in the network")
    if float(m.get("insertion_ratio") or 0) < float(vcfg.get("broken_insertion", 0.5)):
        return "broken", f"insertion_ratio {m.get('insertion_ratio', 0):.3f} < {vcfg.get('broken_insertion', 0.5)}"
    return "ok", None


def label_regime(m: Dict[str, Any], thresholds: Dict[str, float], vcfg: Dict[str, Any],
                 slope_tol: float) -> str:
    """``regime_actual`` from fixed-time metrics (see the module docstring)."""
    ins = float(m.get("insertion_ratio") or 0.0)
    delay = float(m.get("mean_delay") or 0.0)
    d_mod = float(thresholds["delay_free_moderate"])
    d_heavy = float(thresholds["delay_moderate_heavy"])
    if ins < float(vcfg.get("insertion_heavy", 0.85)):
        return "oversat"
    if float(m.get("growth_end") or 0.0) > slope_tol:
        return "oversat"
    if ins < float(vcfg.get("insertion_ok", 0.97)):
        return "heavy"
    if delay >= d_heavy or (float(m.get("growth_max") or 0.0) > slope_tol and delay >= d_mod):
        return "heavy"
    if delay >= d_mod:
        return "moderate"
    return "free"
