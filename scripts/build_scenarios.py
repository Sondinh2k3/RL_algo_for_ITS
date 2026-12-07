"""Scenario pipeline v2: one command builds a calibrated, labelled scenario set for any network.

    python scripts/build_scenarios.py --network <net> [--spec <file>] \\
        [--stages analyze,calibrate,generate,validate,report] [--jobs N] [--force]

Stages (outputs in ``network/<net>/scenarios_v2/``, see HUONG_DAN_KICH_BAN_V2_TONG_QUAT.md §2):

  analyze    network_profile.json  boundary sources / destinations (+ allowed vClasses, reachable
                                   destinations), major axis (PCA), first signal of each source,
                                   E2 detector coverage, vehicle mix
  calibrate  calibration.json      D_cap: highest flat / balanced demand fixed-time (native cycles)
                                   sustains (insertion ≥ 0.97 and no growth of the vehicles in the
                                   network), mean of 2 seeds; doubling search then interval
                                   refinement; delay curve (regime thresholds); base_ratio
  generate   <split>/<id>.rou.xml  scenarios SAMPLED from the spec (regime → rho → profile →
                                   spatial → destinations), each with its own scenario_seed
  validate   build_state.json      fixed-time run (env reward functions, warm-up eval_s, sumo
                                   block) → metrics, ft reward per seed, regime_actual, status;
                                   regimes missing from a split's quota are refilled (≤ 3 rounds)
  report     manifest.json         schema v2 + report.md

Every stage is cached on the hash of its inputs (``--force`` reruns). The spec is
``src/config/scenario_spec_default.yml`` deep-merged with ``network/<net>/scenario_spec.yml``
(overrides only, optional). Load levels are rho = D / D_cap: no threshold is tied to a network.
"""

from __future__ import annotations

import argparse
import collections
import datetime as _dt
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import time
import traceback
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.scenarios.labels import (  # noqa: E402
    REGIMES,
    interp_curve,
    label_regime,
    label_status,
    parse_summary,
    planned_departures,
    run_metrics,
    sustainable,
)
from src.scenarios.sampling import (  # noqa: E402
    GENERATOR_VERSION,
    calibration_params,
    derive_seed,
    intended_regime_sequence,
    load_spec,
    sample_scenario,
    split_quota,
    split_regimes,
    stable_hash,
)
from tools.demand_common import (  # noqa: E402
    format_table,
    parse_sumo_outputs,
    read_net,
    route_exists,
    run_duarouter,
    sha256_of,
    sumo_version,
)

STAGES = ("analyze", "calibrate", "generate", "validate", "report")
SCHEMA_VERSION = 2
VALIDATOR_VERSION = 1
DEFAULT_OUT = "scenarios_v2"


# ============================================================================
# Context
# ============================================================================

class Ctx:
    def __init__(self, args):
        self.network = args.network
        self.net_dir = ROOT / "network" / args.network
        if not self.net_dir.exists():
            raise FileNotFoundError(f"network directory not found: {self.net_dir}")
        self.out_dir = Path(args.out_dir).resolve() if args.out_dir else self.net_dir / DEFAULT_OUT
        spec_override = Path(args.spec) if args.spec else self.net_dir / "scenario_spec_v2.yml"
        self.spec_override = spec_override if spec_override.exists() else None
        self.spec = load_spec(self.spec_override)
        if args.n_scale != 1.0:
            for name, sp in self.spec["splits"].items():
                if isinstance(sp, dict) and "n" in sp:
                    k = len(split_regimes(self.spec, name)) if name != "train" else 1
                    sp["n"] = max(k, int(round(sp["n"] * args.n_scale)))
        self.jobs = max(1, int(args.jobs))
        self.force = bool(args.force)
        self.net_file = str(self.net_dir / f"{args.network}.net.xml")
        self.vtype_file = str(self.net_dir / (self.spec.get("vtype_file") or f"{args.network}.rou.xml"))
        self.base_file = str(self.net_dir / self.spec["base_file"]) if self.spec.get("base_file") else None
        if self.base_file and not Path(self.base_file).exists():
            raise FileNotFoundError(f"spec.base_file {self.base_file} does not exist")
        from src.config import get_network_config, load_model_config

        cfg_path = args.config or self.spec.get("model_config")
        if cfg_path and not Path(cfg_path).is_absolute():
            cfg_path = str(ROOT / cfg_path)
        self.yaml_config = load_model_config(cfg_path)
        self.yaml_config.setdefault("network", {})["name"] = args.network
        for k in ("net_file", "route_files", "detector_file", "intersection_config", "base_path"):
            self.yaml_config["network"].pop(k, None)  # defaults of network/<net>/
        self.yaml_config["network"].pop("scenarios", None)  # validation runs one fixed file
        self.yaml_config.setdefault("environment", {})["num_seconds"] = int(self.spec["horizon_s"])
        warm = dict(self.yaml_config["environment"].get("warmup") or {})
        warm.update({"enabled": True, "eval_s": int(self.spec["warmup_eval_s"])})
        self.yaml_config["environment"]["warmup"] = warm
        self.network_cfg = get_network_config(self.yaml_config, ROOT)
        self.model_config_path = cfg_path or str(ROOT / "src" / "config" / "model_config.yml")

    # -- paths
    def path(self, *parts) -> Path:
        return self.out_dir.joinpath(*parts)

    def file_ref(self, split: str, sid: str) -> str:
        p = self.path(split, f"{sid}.rou.xml")
        try:
            return str(p.relative_to(self.net_dir))
        except ValueError:
            return str(p)

    def abs_file(self, ref: str) -> str:
        return ref if Path(ref).is_absolute() else str(self.net_dir / ref)

    # -- SUMO settings shared with training (sumo block, time_to_teleport)
    def sumo(self) -> Dict[str, Any]:
        from src.config import build_sumo_args, get_sumo_config

        cfg = get_sumo_config(self.yaml_config)
        return {"cfg": cfg, "args": build_sumo_args(cfg), "time_to_teleport": cfg["time_to_teleport"]}


def _load_json(path: Path) -> Dict[str, Any]:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")
    os.replace(tmp, path)


def _file_sha(path: Optional[str]) -> Optional[str]:
    return sha256_of(path) if path and Path(path).exists() else None


def run_parallel(fn: Callable, jobs: List[Dict[str, Any]], n_workers: int, label: str,
                 on_result: Optional[Callable] = None) -> List[Dict[str, Any]]:
    """Run ``fn(job)`` in a spawn process pool; errors are returned as ``{"_error": ...}``."""
    if not jobs:
        return []
    out: List[Dict[str, Any]] = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(n_workers, len(jobs)), mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(fn, j): j for j in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                res = fut.result()
            except Exception as e:  # pool-level failure
                res = {"_error": f"{e}\n{traceback.format_exc()}", "_job": futs[fut].get("key")}
            out.append(res)
            if on_result:
                on_result(i, len(jobs), res, time.time() - t0)
            elif "_error" in res:
                print(f"  [{label} {i}/{len(jobs)}] ✗ {res.get('_job')}: {res['_error'].splitlines()[0]}", flush=True)
    return out


# ============================================================================
# Stage: analyze
# ============================================================================

def stage_analyze(ctx: Ctx) -> Dict[str, Any]:
    from src.scenarios.network_profile import analyze_network

    out = ctx.path("network_profile.json")
    inputs = {
        "net": _file_sha(ctx.net_file), "vtypes": _file_sha(ctx.vtype_file),
        "ic": _file_sha(ctx.network_cfg["intersection_config"]), "det": _file_sha(ctx.network_cfg["detector_file"]),
        "spec": {k: ctx.spec.get(k) for k in ("vehicle_distribution", "vehicle_mix", "exclude_vclass",
                                              "uturn_radius_m", "destinations")},
        "v": GENERATOR_VERSION,
    }
    h = stable_hash(inputs)
    prev = _load_json(out)
    if prev.get("input_hash") == h and not ctx.force:
        print(f"[analyze] cached ({out.name})")
        return prev
    t0 = time.time()
    net = read_net(ctx.net_file)
    prof = analyze_network(net, ctx.net_file, ctx.vtype_file, ctx.spec,
                           ctx.network_cfg["intersection_config"], ctx.network_cfg["detector_file"])
    # Reachable destinations per (vClass, source), U-turns excluded.
    radius = float(ctx.spec.get("uturn_radius_m", 60))
    forbid = bool((ctx.spec.get("destinations") or {}).get("forbid_u_turn", True))
    cache: dict = {}
    reach: Dict[str, Dict[str, List[str]]] = {}
    for vc in sorted(set(prof["vclass_of_type"].values())):
        reach[vc] = {}
        for s in prof["sources"]:
            if vc not in s["allows"]:
                continue
            cand = []
            for d in prof["destinations"]:
                if vc not in d["allows"] or d["edge"] == s["edge"]:
                    continue
                if forbid and (d["edge"] == s["reverse"] or math.dist(s["xy"], d["xy"]) <= radius):
                    continue
                if route_exists(net, s["edge"], d["edge"], vc, cache):
                    cand.append(d["edge"])
            if cand:
                reach[vc][s["edge"]] = cand
    prof["reachable"] = reach
    prof["input_hash"] = h
    prof["generated_at"] = _dt.datetime.now().isoformat(timespec="seconds")
    _save_json(out, prof)
    groups = collections.Counter(s["group"] for s in prof["sources"])
    print(f"[analyze] {len(prof['tls'])} signals, {len(prof['sources'])} sources "
          f"({groups.get('major', 0)} major / {groups.get('minor', 0)} minor, axis {prof['axis']['mode']} "
          f"{prof['axis']['angle_deg']}°), {len(prof['destinations'])} destinations, "
          f"{prof['source_lanes_total']} source lanes ({time.time() - t0:.1f}s)")
    print(f"[analyze] vehicle mix ({prof['vehicle_mix_source']}): "
          + ", ".join(f"{v}={p:.2f}" for v, p in prof["vehicle_mix"].items()))
    dc = prof["detector_coverage_summary"]
    if prof["detector_warnings"]:
        print(f"[analyze] ⚠ detector coverage: {dc['short']} lane(s) with E2 shorter than min(lane, 100 m), "
              f"{dc['without_detector']} without E2 (mean coverage {dc['coverage_mean']}). Queues longer than the "
              f"detector saturate the measurement; extend the detectors with the network's detector tool.")
    for vc, r in reach.items():
        if not r:
            print(f"[analyze] ⚠ vClass {vc}: no boundary source with a reachable destination")
    return prof


# ============================================================================
# Route generation (worker)
# ============================================================================

def write_routes(params: Dict[str, Any], gctx: Dict[str, Any], out_file: str) -> Dict[str, Any]:
    """Trips per vType and time slice from the boundary, routed per vClass by duarouter."""
    prof = gctx["profile"]
    rng = np.random.default_rng(int(params["trip_seed"]))
    slice_s = int(gctx["slice_s"])
    factors = np.asarray(params["profile_factors"], dtype=float)
    src_w = params["source_weights"]
    dst_w = params["dest_weights"]
    trips = []
    for v, p_v in prof["vehicle_mix"].items():
        vc = prof["vclass_of_type"][v]
        reach = prof["reachable"].get(vc) or {}
        srcs = [e for e in reach if src_w.get(e, 0) > 0]
        if not srcs:
            continue
        sp = np.asarray([src_w[e] for e in srcs], dtype=float)
        sp /= sp.sum()
        dtab = {}
        for e in srcs:
            cand = [d for d in reach[e] if dst_w.get(d, 0) > 0] or list(reach[e])
            w = np.asarray([max(dst_w.get(d, 0.0), 1e-9) for d in cand])
            dtab[e] = (cand, w / w.sum())
        for k, f in enumerate(factors):
            expected = float(params["d_vph"]) * f * p_v * slice_s / 3600.0
            n = int(math.floor(expected)) + int(rng.random() < expected - math.floor(expected))
            if n <= 0:
                continue
            departs = np.sort(rng.uniform(k * slice_s, (k + 1) * slice_s, size=n))
            s_idx = rng.choice(len(srcs), size=n, p=sp)
            for i in range(n):
                src = srcs[s_idx[i]]
                cand, dp = dtab[src]
                dst = cand[int(rng.choice(len(cand), p=dp))]
                trips.append((float(departs[i]), f"{v}_{k}_{i}", v, src, dst))
    trips.sort(key=lambda t: t[0])
    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="v2_gen_") as tmp:
        trips_file = os.path.join(tmp, "trips.xml")
        with open(trips_file, "w", encoding="utf-8") as f:
            f.write('<?xml version="1.0" encoding="UTF-8"?>\n<routes>\n')
            for dep, tid, v, src, dst in trips:
                f.write(f'    <trip id="{tid}" type="{v}" depart="{dep:.2f}" from="{src}" to="{dst}" '
                        f'departLane="best" departSpeed="max" departPos="base"/>\n')
            f.write("</routes>\n")
        dua = run_duarouter(gctx["net_file"], gctx["vtype_file"], trips_file, out_file)
    return {"trips_generated": len(trips), "veh_loaded": dua["routes"], "dropped_by_duarouter": dua["dropped"],
            "sha256": sha256_of(out_file), "bytes": Path(out_file).stat().st_size}


def _gen_job(job: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    try:
        res = write_routes(job["params"], job["gctx"], job["out_file"])
        res.update({"_job": job["key"], "_elapsed_s": time.time() - t0})
        return res
    except Exception as e:
        return {"_job": job["key"], "_error": f"{e}\n{traceback.format_exc()}"}


# ============================================================================
# Plain SUMO run (calibration) and fixed-time env run (validation) — workers
# ============================================================================

def run_sumo_plain(net_file: str, route_files: Sequence[str], end_s: int, seed: int, sumo_args: str,
                   time_to_teleport: int, t_start: float, slope_window_s: float) -> Dict[str, Any]:
    """Fixed-time (the network's own programs) headless run → metrics."""
    import subprocess

    import sumolib

    with tempfile.TemporaryDirectory(prefix="v2_sumo_") as tmp:
        stats, logf, summ = (os.path.join(tmp, n) for n in ("statistics.xml", "sumo.log", "summary.xml"))
        cmd = [sumolib.checkBinary("sumo"), "-n", net_file, "-r", ",".join(route_files),
               "--begin", "0", "--end", str(int(end_s)), "--seed", str(int(seed)),
               "--time-to-teleport", str(int(time_to_teleport)),
               "--statistic-output", stats, "--log", logf, "--summary-output", summ,
               "--duration-log.statistics", "true", "--no-step-log", *sumo_args.split()]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not Path(stats).exists():
            raise RuntimeError(f"sumo failed ({proc.returncode}):\n{proc.stderr[-3000:]}")
        q = parse_sumo_outputs(stats, logf)
        series = parse_summary(summ)
    departs = planned_departures([r for r in route_files if "rou" in Path(r).name])
    m = run_metrics(series, departs, t_start, end_s, slope_window_s)
    m.update({"mean_delay": q["mean_time_loss_s"], "mean_waiting_s": q["mean_waiting_s"],
              "teleports_total": q["teleports_total"], "jam_teleports": q["jam_teleports"],
              "yield_teleports": q["yield_teleports"], "wrong_lane_teleports": q["wrong_lane_teleports"],
              "collisions": q["collisions"], "not_allowed": q["not_allowed"], "no_route": q["no_route"]})
    return m


def _sumo_job(job: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    try:
        gctx = job["gctx"]
        with tempfile.TemporaryDirectory(prefix="v2_cal_") as tmp:
            rou = os.path.join(tmp, "cal.rou.xml")
            gen = write_routes(job["params"], gctx, rou)
            m = run_sumo_plain(gctx["net_file"], [gctx["vtype_file"], rou], job["end_s"], job["seed"],
                               job["sumo_args"], job["time_to_teleport"], job["t_start"], job["slope_window_s"])
        m.update({"_job": job["key"], "d_vph": job["params"]["d_vph"], "seed": job["seed"],
                  "veh_loaded": gen["veh_loaded"], "_elapsed_s": time.time() - t0})
        return m
    except Exception as e:
        return {"_job": job["key"], "_error": f"{e}\n{traceback.format_exc()}"}


def _quiet_worker() -> None:
    """Silence this worker process (and the SUMO it starts): warnings still go to ``--log``."""
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
    except OSError:
        pass


def _val_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """Fixed-time run in the RL environment (env reward functions) → metrics + ft reward."""
    t0 = time.time()
    _quiet_worker()
    try:
        from tools.ft_reward import run_fixed_time

        with tempfile.TemporaryDirectory(prefix="v2_val_") as tmp:
            res = run_fixed_time(job["yaml_config"], job["route_files"], sumo_seed=job["seed"], with_quality=True,
                                 workdir=tmp, warmup_s=job["warmup_s"], num_seconds=job["horizon_s"],
                                 with_summary=True)
            series = parse_summary(res["summary_file"])
        departs = planned_departures(job["route_files"][1:])
        m = run_metrics(series, departs, res["t_start"], res["t_end"], job["slope_window_s"],
                        job["gridlock_min_vehicles"])
        m.update({
            "ft_rtw": res["ft_raw_reward_tw"], "mean_delay": res["mean_time_loss_s"],
            "mean_waiting_s": res["mean_waiting_s"], "teleports_total": res["teleports_total"],
            "jam_teleports": res["jam_teleports"], "yield_teleports": res["yield_teleports"],
            "wrong_lane_teleports": res["wrong_lane_teleports"], "collisions": res["collisions"],
            "not_allowed": res["not_allowed"], "no_route": res["no_route"],
            "detector_saturation": res.get("detector_saturation"), "num_agents": res["num_agents"],
            "warmup_s": res["warmup_s"],
        })
        m.update({"_job": job["key"], "seed": job["seed"], "_elapsed_s": time.time() - t0})
        return m
    except Exception as e:
        return {"_job": job["key"], "seed": job.get("seed"), "_error": f"{e}\n{traceback.format_exc()}"}


def _gctx(ctx: Ctx, prof: Dict[str, Any]) -> Dict[str, Any]:
    return {"profile": {k: prof[k] for k in ("vehicle_mix", "vclass_of_type", "reachable")},
            "net_file": ctx.net_file, "vtype_file": ctx.vtype_file, "slice_s": int(ctx.spec["time_slice_s"])}


# ============================================================================
# Stage: calibrate
# ============================================================================

def measure_base_vph(base_file: str, horizon_s: float) -> float:
    departs = planned_departures([base_file])
    return float(np.sum(departs < horizon_s)) * 3600.0 / float(horizon_s)


def _finalize_calibration(ctx: Ctx, res: Dict[str, Any], out: Path) -> Dict[str, Any]:
    """Fields that do not need simulation (not part of the cache key): base_ratio, noise check."""
    res = dict(res)
    d_cap = float(res["d_cap"])
    base_vph = measure_base_vph(ctx.base_file, float(ctx.spec["horizon_s"])) if ctx.base_file else None
    res["base_file"] = str(Path(ctx.base_file).relative_to(ctx.net_dir)) if ctx.base_file else None
    res["d_base"] = base_vph
    res["base_ratio"] = (base_vph / d_cap) if base_vph else None
    res.setdefault("checks", {})["failing_below_d_cap"] = [
        p["d_vph"] for p in res.get("points", []) if not p["sustainable"] and p["d_vph"] < d_cap - 1e-6]
    if res.get("base_ratio"):
        print(f"[calibrate] D_base = {base_vph:.0f} veh/h → base_ratio = {res['base_ratio']:.3f}")
    _save_json(out, res)
    return res


def stage_calibrate(ctx: Ctx, prof: Dict[str, Any]) -> Dict[str, Any]:
    out = ctx.path("calibration.json")
    cal = dict(ctx.spec["calibration"])
    sumo = ctx.sumo()
    horizon, warm = int(ctx.spec["horizon_s"]), int(ctx.spec["warmup_eval_s"])
    end_s = warm + horizon
    inputs = {"profile": prof["input_hash"], "cal": cal, "sumo": sumo["args"], "ttt": sumo["time_to_teleport"],
              "horizon": horizon, "warm": warm, "max": ctx.spec["warmup_max_s"], "slice": ctx.spec["time_slice_s"],
              "root_seed": ctx.spec["root_seed"], "v": GENERATOR_VERSION}
    h = stable_hash(inputs)
    prev = _load_json(out)
    if prev.get("input_hash") == h and not ctx.force:
        print(f"[calibrate] cached: D_cap = {prev['d_cap']:.0f} veh/h ({out.name})")
        return _finalize_calibration(ctx, prev, out)

    gctx = _gctx(ctx, prof)
    seeds = [int(s) for s in cal["seeds"]]
    points: Dict[float, Dict[str, Any]] = {}
    t0 = time.time()

    def evaluate(ds: Sequence[float]) -> None:
        todo = [round(float(d), 1) for d in ds if round(float(d), 1) not in points]
        jobs = [{"key": f"D={d:.0f} s={s}", "params": calibration_params(prof, ctx.spec, d, s), "gctx": gctx,
                 "seed": s, "end_s": end_s, "sumo_args": sumo["args"], "time_to_teleport": sumo["time_to_teleport"],
                 "t_start": warm, "slope_window_s": float(cal["slope_window_s"])} for d in todo for s in seeds]
        res = run_parallel(_sumo_job, jobs, ctx.jobs, "calibrate")
        errs = [r for r in res if "_error" in r]
        if errs:
            raise RuntimeError("calibration run failed:\n" + errs[0]["_error"])
        for d in todo:
            rows = [r for r in res if round(float(r["d_vph"]), 1) == d]
            ok = sustainable(rows, float(cal["insertion_min"]), float(cal["slope_tol"]))
            agg = {k: float(np.mean([r[k] for r in rows])) for k in
                   ("insertion_ratio", "slope_vehicles", "growth_end", "mean_delay", "mean_waiting_s",
                    "teleports_total", "jam_teleports", "max_vehicles_in_net", "collisions")}
            points[d] = {"d_vph": d, "sustainable": bool(ok), **agg, "seeds": seeds,
                         "per_seed": [{k: r.get(k) for k in ("seed", "insertion_ratio", "slope_vehicles",
                                                             "mean_delay", "teleports_total")} for r in rows]}
            print(f"  [calibrate] D={d:7.0f} veh/h  ins={agg['insertion_ratio']:.3f}  "
                  f"slope={agg['slope_vehicles']:+.4f}/min  delay={agg['mean_delay']:.1f}s  "
                  f"teleports={agg['teleports_total']:.0f}  → {'OK' if ok else 'FAIL'}", flush=True)

    d0 = float(prof["source_lanes_total"]) * float(cal["capacity_per_lane_vph"]) * float(cal["initial_fraction"])
    lo = hi = None
    d = d0
    evaluate([d])
    if points[round(d, 1)]["sustainable"]:
        lo = d
        for _ in range(int(cal["max_doublings"])):
            d *= 2
            evaluate([d])
            if not points[round(d, 1)]["sustainable"]:
                hi = d
                break
            lo = d
    else:
        hi = d
        for _ in range(int(cal["max_doublings"])):
            d /= 2
            evaluate([d])
            if points[round(d, 1)]["sustainable"]:
                lo = d
                break
            hi = d
    if lo is None or hi is None:
        raise RuntimeError(f"capacity search did not bracket D_cap (lo={lo}, hi={hi}); check the network / demand")
    # Interval refinement: k interior points per round (k = jobs // seeds) give the same final
    # precision as `bisect_rounds` bisection rounds (interval / 2^rounds) in fewer sequential rounds.
    k = max(1, ctx.jobs // len(seeds))
    target = (hi - lo) / (2 ** int(cal["bisect_rounds"]))
    rounds = 0
    while hi - lo > target + 1e-9:
        cand = [lo + (hi - lo) * (i + 1) / (k + 1) for i in range(k)]
        evaluate(cand)
        rounds += 1
        for c in cand:
            if points[round(c, 1)]["sustainable"]:
                lo = max(lo, c)
        hi = min([c for c in cand if not points[round(c, 1)]["sustainable"] and c > lo] + [hi])
    d_cap = float(lo)

    # Delay curve (regime thresholds) + monotonicity check (D_cap/2 passes, 2·D_cap fails).
    curve_rho = sorted(set(float(r) for r in cal.get("curve_rho", [])) | {0.5, 2.0})
    evaluate([r * d_cap for r in curve_rho])
    pts = sorted(points.values(), key=lambda p: p["d_vph"])
    for p in pts:
        p["rho"] = round(p["d_vph"] / d_cap, 4)
    non_mono = [p["d_vph"] for p in pts if p["sustainable"] and p["d_vph"] > d_cap + 1e-6]
    # Failing points below D_cap: the criterion is noisy close to the threshold (2 seeds).
    fail_below = [p["d_vph"] for p in pts if not p["sustainable"] and p["d_vph"] < d_cap - 1e-6]
    vcfg = ctx.spec["validation"]
    thresholds = {
        "delay_ref": interp_curve(pts, "rho", "mean_delay", 0.5),
        "delay_free_moderate": interp_curve(pts, "rho", "mean_delay", float(vcfg["free_moderate_rho"])),
        "delay_moderate_heavy": interp_curve(pts, "rho", "mean_delay", float(vcfg["moderate_heavy_rho"])),
    }
    res = {
        "input_hash": h,
        "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "d_cap": d_cap,
        "d0": d0,
        "bracket": [float(lo), float(hi)],
        "refine_rounds": rounds,
        "points_per_round": k,
        "criteria": {"insertion_min": cal["insertion_min"], "slope_tol": cal["slope_tol"],
                     "slope_window_s": cal["slope_window_s"], "seeds": seeds},
        "checks": {
            "half_sustainable": bool(points[round(0.5 * d_cap, 1)]["sustainable"]),
            "double_fails": not bool(points[round(2.0 * d_cap, 1)]["sustainable"]),
            "sustainable_above_d_cap": non_mono,
            "failing_below_d_cap": fail_below,
        },
        "thresholds": thresholds,
        "sumo_args": sumo["args"],
        "time_to_teleport": sumo["time_to_teleport"],
        "end_s": end_s,
        "points": pts,
        "elapsed_s": time.time() - t0,
    }
    res = _finalize_calibration(ctx, res, out)
    base_vph = res.get("d_base")
    rows = [{"rho": p["rho"], "D veh/h": p["d_vph"], "ins": p["insertion_ratio"], "slope/min": p["slope_vehicles"],
             "delay_s": p["mean_delay"], "teleports": p["teleports_total"], "ok": p["sustainable"]} for p in pts]
    print(format_table(rows, list(rows[0]), title="\n[calibrate] fixed-time, native cycles, flat / balanced"))
    print(f"\n[calibrate] D_cap = {d_cap:.0f} veh/h  (D0={d0:.0f}, {rounds} refinement round(s) × {k} points, "
          f"{time.time() - t0:.0f}s)")
    if non_mono or fail_below or not res["checks"]["half_sustainable"] or not res["checks"]["double_fails"]:
        print(f"[calibrate] ⚠ monotonicity check: {res['checks']}")
    print(f"[calibrate] delay thresholds: " + ", ".join(f"{k}={v:.1f}s" for k, v in thresholds.items() if v is not None))
    return res


# ============================================================================
# Stages: generate + validate (with refill)
# ============================================================================

def _splits(ctx: Ctx, only: Optional[List[str]]) -> List[str]:
    names = [s for s in ("train", "val", "test", "ood") if s in ctx.spec["splits"]]
    return [s for s in names if not only or s in only]


def _val_signature(ctx: Ctx) -> Dict[str, Any]:
    from tools.ft_reward import ft_reward_signature

    return {"ft": ft_reward_signature(ctx.yaml_config), "v": VALIDATOR_VERSION,
            "ic": _file_sha(ctx.network_cfg["intersection_config"]), "det": _file_sha(ctx.network_cfg["detector_file"]),
            "vtypes": _file_sha(ctx.vtype_file), "slope_window_s": ctx.spec["calibration"]["slope_window_s"],
            "gridlock_min_vehicles": ctx.spec["validation"]["gridlock_min_vehicles"],
            "yaml_cycle": (ctx.yaml_config.get("environment") or {}).get("cycle")}


def _seeds_for(ctx: Ctx, split: str) -> List[int]:
    seeds = [int(s) for s in ctx.spec["validation"]["sumo_seeds"]]
    n = int((ctx.spec["splits"].get(split) or {}).get("seeds_per_scenario", 1)) if split in ctx.spec["splits"] else 1
    if split == "base":
        n = int((ctx.spec["splits"].get("val") or {}).get("seeds_per_scenario", 1))
    return seeds[:max(1, n)]


def generate_records(ctx: Ctx, prof: Dict[str, Any], records: List[Dict[str, Any]], state: Dict[str, Any]) -> None:
    gctx = _gctx(ctx, prof)
    jobs = []
    for rec in records:
        p = rec["params"]
        gen_hash = stable_hash({"params": p, "profile": prof["input_hash"], "v": GENERATOR_VERSION})
        out_file = ctx.abs_file(rec["file"])
        old = state["records"].get(rec["id"]) or {}
        if (not ctx.force and old.get("gen_hash") == gen_hash and Path(out_file).exists()
                and old.get("gen", {}).get("sha256") == sha256_of(out_file)):
            rec.update({k: old[k] for k in ("gen", "gen_hash")})
            rec["runs"] = old.get("runs", {})
            continue
        rec["gen_hash"] = gen_hash
        rec["runs"] = {}
        jobs.append({"key": rec["id"], "params": p, "gctx": gctx, "out_file": out_file})
    if jobs:
        t0 = time.time()
        print(f"[generate] {len(jobs)} file(s) to generate ({len(records) - len(jobs)} cached), jobs={ctx.jobs}")
        res = run_parallel(_gen_job, jobs, ctx.jobs, "generate")
        by_id = {r["_job"]: r for r in res}
        for rec in records:
            r = by_id.get(rec["id"])
            if r is None:
                continue
            if "_error" in r:
                rec["gen"] = {"error": r["_error"]}
                print(f"  ✗ {rec['id']}: {r['_error'].splitlines()[0]}")
            else:
                rec["gen"] = {k: r[k] for k in ("trips_generated", "veh_loaded", "dropped_by_duarouter",
                                                "sha256", "bytes")}
        print(f"[generate] done in {time.time() - t0:.0f}s")
    for rec in records:
        state["records"][rec["id"]] = rec


def validate_records(ctx: Ctx, records: List[Dict[str, Any]], val_sig_hash: str) -> None:
    jobs = []
    for rec in records:
        if (rec.get("gen") or {}).get("error"):
            continue
        for seed in _seeds_for(ctx, rec["split"]):
            run = (rec.get("runs") or {}).get(str(seed))
            if run and run.get("val_hash") == val_sig_hash and not ctx.force and "_error" not in run:
                continue
            jobs.append({"key": rec["id"], "seed": seed, "yaml_config": ctx.yaml_config,
                         "route_files": [ctx.vtype_file, ctx.abs_file(rec["file"])],
                         "warmup_s": int(ctx.spec["warmup_eval_s"]), "horizon_s": int(ctx.spec["horizon_s"]),
                         "slope_window_s": float(ctx.spec["calibration"]["slope_window_s"]),
                         "gridlock_min_vehicles": int(ctx.spec["validation"]["gridlock_min_vehicles"])})
    if not jobs:
        return
    by_id = {r["id"]: r for r in records}
    t0 = time.time()
    print(f"[validate] {len(jobs)} fixed-time run(s), jobs={ctx.jobs}")

    def show(i, n, r, el):
        if "_error" in r:
            print(f"  [validate {i}/{n}] ✗ {r['_job']} seed={r.get('seed')}: {r['_error'].splitlines()[0]}", flush=True)
        else:
            print(f"  [validate {i}/{n}] {r['_job']} seed={r['seed']}: ins={r['insertion_ratio']:.3f} "
                  f"growth={r['growth_end']:+.3f} delay={r['mean_delay']:.1f}s tp={r['teleports_total']} "
                  f"sat={r['detector_saturation'] or 0:.2f} ft_rtw={r['ft_rtw']:.4f} ({r['_elapsed_s']:.0f}s, "
                  f"total {el / 60:.1f} min)", flush=True)

    res = run_parallel(_val_job, jobs, ctx.jobs, "validate", on_result=show)
    for r in res:
        rec = by_id.get(r.get("_job"))
        if rec is None:
            continue
        r = {k: v for k, v in r.items() if k != "_job"}
        r["val_hash"] = val_sig_hash
        if "_error" in r:
            r["error"] = r.pop("_error")
        rec.setdefault("runs", {})[str(r.get("seed"))] = r
    print(f"[validate] done in {(time.time() - t0) / 60:.1f} min")


def label_record(ctx: Ctx, rec: Dict[str, Any], cal: Dict[str, Any]) -> None:
    """``metrics`` (first seed), ``ft_by_seed``, ``regime_actual``, ``status`` of a record."""
    vcfg = ctx.spec["validation"]
    if (rec.get("gen") or {}).get("error"):
        rec.update({"status": "broken", "status_reason": "generation failed: " + rec["gen"]["error"].splitlines()[0],
                    "regime_actual": None, "metrics": {}, "ft_by_seed": []})
        return
    seeds = _seeds_for(ctx, rec["split"])
    runs = rec.get("runs") or {}
    first = runs.get(str(seeds[0]))
    if first is None:
        rec.update({"status": "pending", "status_reason": "not validated", "regime_actual": None})
        return
    m = dict(first)
    status, reason = label_status(m, vcfg)
    rec["metrics"] = {k: v for k, v in m.items() if k not in ("val_hash", "_elapsed_s")}
    rec["status"], rec["status_reason"] = status, reason
    rec["regime_actual"] = None if m.get("error") else label_regime(
        m, cal["thresholds"], vcfg, float(ctx.spec["calibration"]["slope_tol"]))
    rec["ft_by_seed"] = [{"seed": int(s), "rtw": runs[str(s)]["ft_rtw"]} for s in seeds
                         if str(s) in runs and runs[str(s)].get("ft_rtw") is not None]
    if status == "ok" and len(rec["ft_by_seed"]) < len(seeds):
        rec["status"], rec["status_reason"] = "broken", "fixed-time run failed for a validation seed"


def _make_record(ctx: Ctx, params: Dict[str, Any]) -> Dict[str, Any]:
    return {"id": params["id"], "split": params["split"], "file": ctx.file_ref(params["split"], params["id"]),
            "params": params}


def stage_generate_validate(ctx: Ctx, prof: Dict[str, Any], cal: Dict[str, Any], splits: List[str],
                            do_generate: bool, do_validate: bool) -> Dict[str, Any]:
    state_path = ctx.path("build_state.json")
    state = _load_json(state_path) or {}
    state.setdefault("records", {})
    d_cap = float(cal["d_cap"])

    # Planned scenarios (+ refills kept from earlier runs, which are part of the set).
    wanted: Dict[str, Dict[str, Any]] = {}
    for split in splits:
        for i, regime in enumerate(intended_regime_sequence(ctx.spec, split)):
            p = sample_scenario(ctx.spec, prof, split, i, regime, d_cap)
            wanted[p["id"]] = _make_record(ctx, p)
    for rid, old in state["records"].items():
        p = old.get("params") or {}
        if p.get("refill_tag") and old.get("split") in splits and p.get("d_cap_used") == d_cap:
            wanted[rid] = {k: old[k] for k in ("id", "split", "file", "params")}
    records = list(wanted.values())

    if do_generate:
        generate_records(ctx, prof, records, state)
    else:
        for rec in records:
            old = state["records"].get(rec["id"]) or {}
            rec.update({k: old[k] for k in ("gen", "gen_hash", "runs") if k in old})
            state["records"][rec["id"]] = rec
    _save_json(state_path, state)

    vsig = stable_hash(_val_signature(ctx))
    if do_validate:
        validate_records(ctx, records, vsig)
        _save_json(state_path, state)
    for rec in records:
        label_record(ctx, rec, cal)

    # Refill: regimes missing from a split's quota (by regime_actual, status ok).
    rounds = int(ctx.spec["validation"].get("refill_rounds", 3)) if (do_generate and do_validate) else 0
    for rnd in range(1, rounds + 1):
        deficits = _deficits(ctx, records, splits)
        if not deficits:
            break
        new = []
        rho_obs = collections.defaultdict(list)
        for r in records:
            if r.get("status") == "ok" and r.get("regime_actual"):
                rho_obs[r["regime_actual"]].append(float(r["params"]["rho"]))
        for split, miss in deficits.items():
            next_idx = 1 + max(int(r["params"]["index"]) for r in records if r["split"] == split)
            for regime, k in miss.items():
                obs = sorted(rho_obs.get(regime, []))
                rng_ = [obs[0], obs[-1]] if len(obs) >= 2 and obs[-1] > obs[0] else None
                for _ in range(int(math.ceil(1.25 * k))):
                    p = sample_scenario(ctx.spec, prof, split, next_idx, regime, d_cap, rho_range=rng_,
                                        tag=f"refill{rnd}")
                    p["d_cap_used"] = d_cap
                    new.append(_make_record(ctx, p))
                    next_idx += 1
        print(f"[refill {rnd}/{rounds}] " + "; ".join(
            f"{s}: " + ", ".join(f"{r}+{k}" for r, k in m.items()) for s, m in deficits.items())
              + f" → {len(new)} new scenario(s)")
        generate_records(ctx, prof, new, state)
        validate_records(ctx, new, vsig)
        for rec in new:
            label_record(ctx, rec, cal)
        records += new
        _save_json(state_path, state)
    left = _deficits(ctx, records, splits)
    if left:
        print("⚠ regime quota still not met after refill: " + "; ".join(
            f"{s}: " + ", ".join(f"{r} −{k}" for r, k in m.items()) for s, m in left.items()))

    # Drop files of this build's splits that are no longer part of the set.
    keep = {ctx.abs_file(r["file"]) for r in records}
    for split in splits:
        d = ctx.path(split)
        for f in sorted(d.glob("*.rou.xml")) if d.exists() else []:
            if str(f) not in keep:
                f.unlink()
    state["records"] = {rid: r for rid, r in state["records"].items()
                        if r.get("split") not in splits or rid in {x["id"] for x in records}}
    state["val_signature"] = _val_signature(ctx)
    _save_json(state_path, state)
    return state


def _deficits(ctx: Ctx, records: List[Dict[str, Any]], splits: List[str]) -> Dict[str, Dict[str, int]]:
    out = {}
    for split in splits:
        quota = split_quota(ctx.spec, split)
        if not set(quota) <= set(REGIMES):  # OOD: intended regimes are outside the labels
            continue
        have = collections.Counter(r.get("regime_actual") for r in records
                                   if r["split"] == split and r.get("status") == "ok")
        miss = {reg: q - have.get(reg, 0) for reg, q in quota.items() if q - have.get(reg, 0) > 0}
        if miss:
            out[split] = miss
    return out


def validate_base(ctx: Ctx, cal: Dict[str, Any], state: Dict[str, Any], do_validate: bool) -> Optional[Dict[str, Any]]:
    """The real demand (``base_file``) as a scenario: validated with the val seeds."""
    if not ctx.base_file:
        return None
    rel = str(Path(ctx.base_file).relative_to(ctx.net_dir))
    rec = state.get("base") or {}
    if rec.get("gen", {}).get("sha256") != sha256_of(ctx.base_file):
        rec = {}
    rec.update({"id": "real_base", "split": "base", "file": rel,
                "params": {"id": "real_base", "split": "base", "regime_intended": None, "profile": "real",
                           "spatial": "real", "rho": (cal.get("base_ratio") or None),
                           "d_vph": cal.get("d_base"), "family": "real_base"},
                "gen": {"sha256": sha256_of(ctx.base_file), "bytes": Path(ctx.base_file).stat().st_size,
                        "veh_loaded": int(len(planned_departures([ctx.base_file])))}})
    if do_validate:
        validate_records(ctx, [rec], stable_hash(_val_signature(ctx)))
    label_record(ctx, rec, cal)
    state["base"] = rec
    return rec


# ============================================================================
# Stage: report
# ============================================================================

def _manifest_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    p = rec["params"]
    out = {
        "id": rec["id"], "split": rec["split"], "file": rec["file"], "family": p.get("family"),
        "scenario_seed": p.get("scenario_seed"), "regime_intended": p.get("regime_intended"),
        "regime_actual": rec.get("regime_actual"), "rho": p.get("rho"), "d_vph": p.get("d_vph"),
        "profile": p.get("profile"), "spatial": p.get("spatial"),
        "status": rec.get("status"), "status_reason": rec.get("status_reason"),
        "ft_by_seed": rec.get("ft_by_seed", []), "metrics": rec.get("metrics", {}),
        "params": p,
    }
    out.update({k: (rec.get("gen") or {}).get(k) for k in ("sha256", "bytes", "veh_loaded", "trips_generated",
                                                          "dropped_by_duarouter")})
    return out


def stage_report(ctx: Ctx, prof: Dict[str, Any], cal: Dict[str, Any], state: Dict[str, Any],
                 build_seconds: Dict[str, float]) -> Dict[str, Any]:
    from src.config import get_warmup_config
    from tools.ft_reward import ft_reward_signature

    for rec in state["records"].values():
        label_record(ctx, rec, cal)
    if state.get("base"):
        label_record(ctx, state["base"], cal)
    recs = sorted(state["records"].values(), key=lambda r: (r["split"], int(r["params"]["index"])))
    scenarios = [_manifest_record(r) for r in recs]
    inc = ctx.spec["splits"].get("include_base") or {}
    base = _manifest_record(state["base"]) if state.get("base") else None
    if base:
        for split in ("val", "test"):
            if inc.get(split):
                scenarios.append({**base, "split": split})
    sumo = ctx.sumo()
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "network": ctx.network,
        "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "sumo_version": sumo_version(),
        "spec_override": str(ctx.spec_override.relative_to(ROOT)) if ctx.spec_override else None,
        "spec_hash": stable_hash(ctx.spec),
        "spec": ctx.spec,
        "model_config": str(Path(ctx.model_config_path).resolve().relative_to(ROOT))
        if Path(ctx.model_config_path).resolve().is_relative_to(ROOT) else ctx.model_config_path,
        "paths_relative_to": f"network/{ctx.network}",
        "vtype_files": [Path(ctx.vtype_file).name],
        "root_seed": ctx.spec["root_seed"],
        "horizon_s": int(ctx.spec["horizon_s"]),
        "warmup_max_s": int(ctx.spec["warmup_max_s"]),
        "warmup_eval_s": int(ctx.spec["warmup_eval_s"]),
        "d_cap": float(cal["d_cap"]),
        "d_base": cal.get("d_base"),
        "base_ratio": cal.get("base_ratio"),
        "thresholds": cal["thresholds"],
        "sumo_args": sumo["args"],
        "internal_links": bool(sumo["cfg"]["internal_links"]),
        "time_to_teleport": sumo["time_to_teleport"],
        "ft_reward_config": ft_reward_signature(ctx.yaml_config),
        "ft_sumo_seed": int(ctx.spec["validation"]["sumo_seeds"][0]),
        "include_base_train_prob": float(inc.get("train_prob", 0.0) or 0.0) if base else 0.0,
        "vehicle_mix": prof["vehicle_mix"],
        "base": base,
        "scenarios": scenarios,
    }
    _save_json(ctx.path("manifest.json"), manifest)
    md = render_report(ctx, prof, cal, manifest, build_seconds)
    ctx.path("report.md").write_text(md, encoding="utf-8")
    print(f"[report] {ctx.path('manifest.json')}  ({len(scenarios)} entries)")
    print(f"[report] {ctx.path('report.md')}")
    return manifest


def _counts_table(rows: List[Dict[str, Any]], key: str, splits: List[str], regimes: List[str]) -> List[str]:
    lines = ["| split | " + " | ".join(regimes) + " | total |", "|---|" + "---:|" * (len(regimes) + 1)]
    for s in splits:
        c = collections.Counter(r.get(key) for r in rows if r["split"] == s)
        lines.append(f"| {s} | " + " | ".join(str(c.get(g, 0)) for g in regimes) + f" | {sum(c.values())} |")
    return lines


def render_report(ctx: Ctx, prof: Dict[str, Any], cal: Dict[str, Any], manifest: Dict[str, Any],
                  build_seconds: Dict[str, float]) -> str:
    sc = [r for r in manifest["scenarios"] if r["id"] != "real_base"]
    splits = [s for s in ("train", "val", "test", "ood") if any(r["split"] == s for r in sc)]
    L = [f"# Scenario set v2 — `{ctx.network}`", "",
         f"Generated {manifest['generated_at']} by `scripts/build_scenarios.py` ({manifest['sumo_version']}).", ""]
    L += ["## Capacity", "",
          f"- **D_cap = {cal['d_cap']:.0f} veh/h** — highest flat / balanced demand that fixed-time at the native "
          f"cycles sustains (insertion ≥ {cal['criteria']['insertion_min']}, slope of vehicles in the network over "
          f"the last {cal['criteria']['slope_window_s'] // 60:.0f} min ≤ {cal['criteria']['slope_tol']} × mean per "
          f"minute; mean of seeds {cal['criteria']['seeds']}).",
          f"- D0 = {cal['d0']:.0f} veh/h ({prof['source_lanes_total']} source lanes × "
          f"{ctx.spec['calibration']['capacity_per_lane_vph']} × {ctx.spec['calibration']['initial_fraction']}); "
          f"bracket {cal['bracket'][0]:.0f}–{cal['bracket'][1]:.0f} after {cal['refine_rounds']} refinement round(s).",
          ]
    if cal.get("base_ratio"):
        L.append(f"- Real demand D_base = {cal['d_base']:.0f} veh/h → **base_ratio = {cal['base_ratio']:.3f}**"
                 + (" (the real demand is already close to capacity)" if cal["base_ratio"] > 0.85 else ""))
    L.append(f"- Monotonicity: D_cap/2 sustainable = {cal['checks']['half_sustainable']}, 2·D_cap fails = "
             f"{cal['checks']['double_fails']}" + (f"; ⚠ sustainable above D_cap: {cal['checks']['sustainable_above_d_cap']}"
                                                    if cal['checks']['sustainable_above_d_cap'] else "")
             + (f"; failing below D_cap (noise near the threshold): {cal['checks'].get('failing_below_d_cap')}"
                if cal['checks'].get('failing_below_d_cap') else ""))
    th = cal["thresholds"]
    L.append(f"- Regime delay thresholds (fixed-time mean time loss): free/moderate {th['delay_free_moderate']:.1f}s "
             f"(ρ={ctx.spec['validation']['free_moderate_rho']}), moderate/heavy {th['delay_moderate_heavy']:.1f}s "
             f"(ρ={ctx.spec['validation']['moderate_heavy_rho']}); delay_ref(ρ=0.5) = {th['delay_ref']:.1f}s")
    L += ["", "| ρ | D (veh/h) | insertion | slope /min | delay (s) | teleports | sustainable |",
          "|---:|---:|---:|---:|---:|---:|:---:|"]
    for p in cal["points"]:
        L.append(f"| {p['rho']:.3f} | {p['d_vph']:.0f} | {p['insertion_ratio']:.3f} | {p['slope_vehicles']:+.4f} | "
                 f"{p['mean_delay']:.1f} | {p['teleports_total']:.0f} | {'✓' if p['sustainable'] else '✗'} |")
    L += ["", "## SUMO settings", "",
          f"- `{manifest['sumo_args']}` + `--time-to-teleport {manifest['time_to_teleport']}`",
          f"- internal links: **{'on' if manifest['internal_links'] else 'off (--no-internal-links)'}**. Results "
          f"obtained with a different setting are not directly comparable.",
          f"- warm-up: validation / eval {manifest['warmup_eval_s']} s; routes cover "
          f"{manifest['horizon_s'] + manifest['warmup_max_s']} s (horizon {manifest['horizon_s']} s + training "
          f"warm-up ≤ {manifest['warmup_max_s']} s)", ""]
    regimes = list(REGIMES)
    L += ["## Scenarios per split × regime", "", "Intended (sampled ρ range):", ""]
    intended = sorted({r["regime_intended"] for r in sc if r.get("regime_intended")},
                      key=lambda x: (REGIMES.index(x) if x in REGIMES else 9, x))
    L += _counts_table(sc, "regime_intended", splits, intended)
    L += ["", "Actual (fixed-time measurement, status ok only):", ""]
    L += _counts_table([r for r in sc if r["status"] == "ok"], "regime_actual", splits, regimes)
    conf = collections.Counter((r.get("regime_intended"), r.get("regime_actual")) for r in sc if r["status"] == "ok")
    L += ["", "Intended → actual:", "", "| intended \\ actual | " + " | ".join(regimes) + " |",
          "|---|" + "---:|" * len(regimes)]
    for i in intended:
        L.append(f"| {i} | " + " | ".join(str(conf.get((i, a), 0)) for a in regimes) + " |")
    if manifest.get("base"):
        b = manifest["base"]
        L += ["", f"Real demand `real_base`: status {b['status']}, regime_actual **{b['regime_actual']}**, "
                  f"ρ = {b['rho']}, included in " + ", ".join(s for s in ("val", "test")
                                                            if (ctx.spec['splits'].get('include_base') or {}).get(s))]
    broken = [r for r in sc if r["status"] != "ok"]
    L += ["", f"## Broken scenarios ({len(broken)})", ""]
    if broken:
        L += ["| split | id | regime intended | ρ | reason |", "|---|---|---|---:|---|"]
        L += [f"| {r['split']} | {r['id']} | {r['regime_intended']} | {r['rho']} | {r['status_reason']} |"
              for r in broken]
    else:
        L.append("None.")
    L += ["", "## Fixed-time metrics by regime (status ok)", "",
          "| regime | n | ρ (mean) | insertion | delay (s) | growth_end | teleports | detector saturation | ft rtw |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    ok = [r for r in sc if r["status"] == "ok"]
    for g in regimes:
        rs = [r for r in ok if r["regime_actual"] == g]
        if not rs:
            continue

        def mean(key, src="metrics"):
            vals = [float(r[src][key]) if src else float(r[key]) for r in rs
                    if (r[src].get(key) if src else r.get(key)) is not None]
            return float(np.mean(vals)) if vals else float("nan")
        L.append(f"| {g} | {len(rs)} | {mean('rho', None):.2f} | {mean('insertion_ratio'):.3f} | "
                 f"{mean('mean_delay'):.1f} | {mean('growth_end'):+.3f} | {mean('teleports_total'):.1f} | "
                 f"{mean('detector_saturation'):.3f} | {mean('ft_rtw'):.4f} |")
    dc = prof["detector_coverage_summary"]
    L += ["", "## Detector coverage", "",
          f"{dc['lanes']} controlled incoming lanes: {dc['without_detector']} without E2, {dc['short']} with E2 shorter "
          f"than min(lane, 100 m); mean coverage {dc['coverage_mean']}. When the queue is longer than the detector the "
          f"measurement saturates and the agent cannot tell a moderate from a severe jam (see the saturation by regime "
          f"above). The pipeline does not change detectors."]
    if prof["detector_warnings"]:
        L += ["", "<details><summary>warnings</summary>", ""] + [f"- {w}" for w in prof["detector_warnings"]] + \
             ["", "</details>"]
    L += ["", "## Network analysis", "",
          f"- {len(prof['tls'])} signals; major axis: {prof['axis']['mode']} ({prof['axis']['angle_deg']}°, eigenvalue "
          f"ratio {prof['axis']['eigen_ratio']})",
          f"- {len(prof['sources'])} sources (" + ", ".join(f"{k} {v}" for k, v in
                                                          collections.Counter(s['group'] for s in prof['sources']).items())
          + f"), {len(prof['destinations'])} destinations; vehicle mix from {prof['vehicle_mix_source']}", ""]
    L += ["## Build", "", "| stage | seconds |", "|---|---:|"] + [f"| {k} | {v:.0f} |" for k, v in build_seconds.items()]
    total_mb = sum((r.get("bytes") or 0) for r in sc) / 1e6
    L += ["", f"{len(sc)} scenario files, {total_mb:.1f} MB.", ""]
    return "\n".join(L)


# ============================================================================
# Main
# ============================================================================

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--network", required=True)
    ap.add_argument("--spec", default=None, help="override spec (default: network/<net>/scenario_spec_v2.yml if it exists)")
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--splits", default=None, help="restrict generate/validate to these splits (comma-separated)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--force", action="store_true", help="ignore the caches")
    ap.add_argument("--config", default=None, help="model YAML (reward functions, environment, sumo block)")
    ap.add_argument("--out-dir", default=None, help=f"default: network/<net>/{DEFAULT_OUT}")
    ap.add_argument("--n-scale", type=float, default=1.0, help="scale every split size (quick tests)")
    args = ap.parse_args(argv)

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = set(stages) - set(STAGES)
    if unknown:
        ap.error(f"unknown stage(s) {sorted(unknown)}")
    ctx = Ctx(args)
    ctx.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[build_scenarios] network={ctx.network} out={ctx.out_dir} spec override="
          f"{ctx.spec_override or '(none)'} jobs={ctx.jobs}")
    print(f"[build_scenarios] SUMO: {ctx.sumo()['args']} --time-to-teleport {ctx.sumo()['time_to_teleport']}")
    t_all = time.time()
    secs: Dict[str, float] = {}

    t0 = time.time()
    prof = stage_analyze(ctx) if "analyze" in stages else _load_json(ctx.path("network_profile.json"))
    secs["analyze"] = time.time() - t0
    if not prof:
        raise SystemExit("network_profile.json missing: run the analyze stage")
    need_cal = any(s in stages for s in ("calibrate", "generate", "validate", "report"))
    t0 = time.time()
    cal = stage_calibrate(ctx, prof) if "calibrate" in stages else _load_json(ctx.path("calibration.json"))
    secs["calibrate"] = time.time() - t0
    if need_cal and not cal:
        raise SystemExit("calibration.json missing: run the calibrate stage")

    splits = _splits(ctx, [s.strip() for s in args.splits.split(",")] if args.splits else None)
    state = _load_json(ctx.path("build_state.json")) or {"records": {}}
    if "generate" in stages or "validate" in stages:
        t0 = time.time()
        state = stage_generate_validate(ctx, prof, cal, splits, "generate" in stages, "validate" in stages)
        validate_base(ctx, cal, state, "validate" in stages)
        _save_json(ctx.path("build_state.json"), state)
        secs["generate+validate"] = time.time() - t0
    if "report" in stages:
        prev_secs = (_load_json(ctx.path("build_state.json")).get("build_seconds") or {})
        secs = {**prev_secs, **{k: v for k, v in secs.items() if v > 1.0 or k not in prev_secs}}
        state["build_seconds"] = secs
        _save_json(ctx.path("build_state.json"), state)
        manifest = stage_report(ctx, prof, cal, state, secs)
        sc = [r for r in manifest["scenarios"] if r["id"] != "real_base"]
        rows = []
        for s in ("train", "val", "test", "ood"):
            rs = [r for r in sc if r["split"] == s]
            if not rs:
                continue
            c = collections.Counter(r["regime_actual"] for r in rs if r["status"] == "ok")
            rows.append({"split": s, "files": len(rs), "ok": sum(1 for r in rs if r["status"] == "ok"),
                         **{g: c.get(g, 0) for g in REGIMES},
                         "MB": sum((r.get("bytes") or 0) for r in rs) / 1e6})
        if rows:
            print(format_table(rows, list(rows[0]), title="\nScenarios (regime_actual, status ok)"))
    print(f"\n✓ elapsed {time.time() - t_all:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
