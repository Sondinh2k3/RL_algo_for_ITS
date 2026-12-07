"""Generate a calibrated, validated set of demand scenarios for multi-scenario training.

Reads ``network/<net>/scenario_spec.yml`` and writes

  network/<net>/scenarios/<split>/<id>.rou.xml     (routes, no vType definitions)
  network/<net>/scenarios/weights/<skew>.src.xml   (source weights, for inspection)
  network/<net>/scenarios/manifest.json            (what training / eval read)

A scenario is ``(level, profile, skew, seed)``:

  * level   – multiplier of the base flow (veh/h measured on the base demand file);
  * profile – per-time-slice factors (normalised to mean 1);
  * skew    – share of the demand entering from the E/W vs N/S boundary.

Trips are drawn per vType and time slice from the network's boundary edges
(sources leave a boundary node, destinations reach one), only on edges the
vType's vClass may use, with U-turn destinations excluded. Every file is routed
per vClass by duarouter and validated with a fixed-time run of the RL
environment (native cycles), which also yields ``ft_raw_reward_tw``.

Usage:
    python scripts/generate_scenarios.py --network leductho --calibrate
    python scripts/generate_scenarios.py --network leductho --splits train,val,test,ood --jobs 8
    python scripts/generate_scenarios.py --network leductho --only-validate --splits val
"""

from __future__ import annotations

import argparse
import collections
import datetime as _dt
import hashlib
import itertools
import json
import math
import multiprocessing as mp
import os
import sys
import tempfile
import time
import traceback
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.demand_common import (  # noqa: E402
    check_route_file,
    format_table,
    read_net,
    read_vtypes,
    route_exists,
    run_duarouter,
    sha256_of,
    sumo_version,
    vclass_of,
)

DIRECTIONS = ("N", "E", "S", "W")
AXIS_OF = {"N": "NS", "S": "NS", "E": "EW", "W": "EW"}
MANIFEST_VERSION = 1


# ============================================================================
# Spec / seeds
# ============================================================================

def load_spec(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    for key in ("base_demand", "levels", "profiles", "skews", "splits"):
        if key not in spec:
            raise ValueError(f"{path}: missing key {key!r}")
    spec.setdefault("time_slice_s", 300)
    spec.setdefault("duration_s", 3600)
    spec.setdefault("root_seed", 0)
    spec.setdefault("uturn_radius_m", 60)
    spec.setdefault("exclude_vclass", [])
    spec.setdefault("vehicle_mix", "from_base")
    spec.setdefault("validation", {})
    if spec["duration_s"] % spec["time_slice_s"]:
        raise ValueError("duration_s must be a multiple of time_slice_s")
    return spec


def stable_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def derive_seed(root_seed: int, *parts: Any) -> int:
    """Seed of one file / one draw, derived from the single root seed (stable across runs)."""
    h = hashlib.sha256(("|".join([str(root_seed), *map(str, parts)])).encode()).digest()
    return int.from_bytes(h[:4], "little")


# ============================================================================
# Base demand
# ============================================================================

def measure_base(base_file: str, duration_s: float) -> Tuple[float, Dict[str, float], int]:
    """``(veh_per_hour, {vtype: share}, n_vehicles)`` of a routes/trips file."""
    root = ET.parse(base_file).getroot()
    counts: collections.Counter = collections.Counter()
    for el in root:
        if el.tag in ("vehicle", "trip"):
            counts[el.get("type", "DEFAULT_VEHTYPE")] += 1
        elif el.tag == "flow":
            raise ValueError(f"{base_file}: <flow> is not supported for base measurement; give veh_per_hour")
    n = sum(counts.values())
    if n == 0:
        raise ValueError(f"{base_file}: no vehicles")
    return n * 3600.0 / duration_s, {k: v / n for k, v in sorted(counts.items())}, n


def resolve_mix(spec: Dict[str, Any], base_mix: Dict[str, float], vtypes: Dict[str, str]) -> Dict[str, float]:
    mix = base_mix if spec["vehicle_mix"] in (None, "from_base") else dict(spec["vehicle_mix"])
    excluded = set(spec.get("exclude_vclass") or [])
    mix = {v: float(p) for v, p in mix.items() if p > 0 and vclass_of(v, vtypes) not in excluded}
    tot = sum(mix.values())
    if tot <= 0:
        raise ValueError("vehicle mix is empty after exclude_vclass")
    return {v: p / tot for v, p in mix.items()}


# ============================================================================
# Network: boundary sources / destinations
# ============================================================================

def _reverse_edge(e):
    for o in e.getToNode().getOutgoing():
        if o.getToNode() == e.getFromNode():
            return o
    return None


def _bearing(xy, center) -> str:
    ang = math.degrees(math.atan2(xy[1] - center[1], xy[0] - center[0]))
    if -45 <= ang < 45:
        return "E"
    if 45 <= ang < 135:
        return "N"
    if -135 <= ang < -45:
        return "S"
    return "W"


def analyse_network(net, spec: Dict[str, Any]) -> Dict[str, Any]:
    """Boundary sources / destinations with their direction, lanes and boundary node."""
    edges = [e for e in net.getEdges() if e.getFunction() != "internal"]
    tls_nodes = []
    for tl in net.getTrafficLights():
        for conn in tl.getConnections():
            tls_nodes.append(conn[0].getEdge().getToNode())
    nodes = tls_nodes or net.getNodes()
    center = (float(np.mean([n.getCoord()[0] for n in nodes])), float(np.mean([n.getCoord()[1] for n in nodes])))

    def is_source(e):
        rev = _reverse_edge(e)
        return all(i is rev for i in e.getFromNode().getIncoming())

    def is_dest(e):
        rev = _reverse_edge(e)
        return all(o is rev for o in e.getToNode().getOutgoing())

    def record(e, node):
        return {
            "edge": e.getID(),
            "lanes": int(e.getLaneNumber()),
            "node": node.getID(),
            "xy": [float(c) for c in node.getCoord()],
            "dir": _bearing(node.getCoord(), center),
            "reverse": (_reverse_edge(e).getID() if _reverse_edge(e) is not None else None),
        }

    sources = [record(e, e.getFromNode()) for e in edges if is_source(e)]
    dests = [record(e, e.getToNode()) for e in edges if is_dest(e)]

    for key, items in (("sources", sources), ("destinations", dests)):
        override = spec.get(key)
        if override:
            by_id = {e.getID(): e for e in edges}
            new = []
            for d, ids in override.items():
                for eid in ids:
                    if eid not in by_id:
                        raise ValueError(f"spec.{key}: unknown edge {eid!r}")
                    e = by_id[eid]
                    r = record(e, e.getFromNode() if key == "sources" else e.getToNode())
                    r["dir"] = d
                    new.append(r)
            items[:] = new
    if not sources or not dests:
        raise RuntimeError("No boundary source or destination edge found; set spec.sources/destinations")
    return {"center": list(center), "sources": sources, "destinations": dests}


def print_endpoints(endpoints: Dict[str, Any]) -> None:
    print(f"\nTLS centroid: ({endpoints['center'][0]:.1f}, {endpoints['center'][1]:.1f})")
    for key in ("sources", "destinations"):
        print(f"{key}:")
        for d in DIRECTIONS:
            items = [r for r in endpoints[key] if r["dir"] == d]
            if not items:
                print(f"  ⚠ {d}: no edge")
            for r in items:
                print(f"  {d}: {r['edge']:24s} lanes={r['lanes']}  node={r['node']}")


# ============================================================================
# Weights
# ============================================================================

def source_weights(sources, skew: Dict[str, Any], vclass: str, net, warn: Optional[set] = None) -> Dict[str, float]:
    """``{edge: weight}`` (sums to 1) over the sources that allow ``vclass``.

    by_lanes: ∝ lanes. ``{EW: a, NS: b}``: axis E+W gets a, N+S gets b, ∝ lanes
    inside the axis; an axis without (allowed) source gives its share to the other.
    """
    allowed = [s for s in sources if net.getEdge(s["edge"]).allows(vclass)]
    if not allowed:
        return {}
    if skew.get("mode", None) == "by_lanes" or not ({"EW", "NS"} & set(skew)):
        tot = sum(s["lanes"] for s in allowed)
        return {s["edge"]: s["lanes"] / tot for s in allowed}
    shares = {"EW": float(skew.get("EW", 0.0)), "NS": float(skew.get("NS", 0.0))}
    groups = {ax: [s for s in allowed if AXIS_OF[s["dir"]] == ax] for ax in shares}
    empty = [ax for ax, g in groups.items() if not g]
    if empty:
        if warn is not None and (tuple(empty), vclass) not in warn:
            warn.add((tuple(empty), vclass))
            print(f"⚠ skew {skew}: no source on axis {empty} for vClass {vclass}; its share goes to the other axis")
        for ax in empty:
            shares[ax] = 0.0
    tot_share = sum(shares.values())
    out = {}
    for ax, g in groups.items():
        if not g or shares[ax] <= 0:
            continue
        lanes = sum(s["lanes"] for s in g)
        for s in g:
            out[s["edge"]] = shares[ax] / tot_share * s["lanes"] / lanes
    return out


def destination_table(sources, dests, vclass: str, net, uturn_radius: float, cache: dict) -> Dict[str, Tuple[List[str], np.ndarray]]:
    """Per source: destinations (∝ lanes) reachable by ``vclass``, U-turns excluded."""
    table = {}
    for s in sources:
        cand, w = [], []
        for d in dests:
            if d["edge"] == s["reverse"] or d["edge"] == s["edge"]:
                continue
            if math.dist(s["xy"], d["xy"]) <= uturn_radius:
                continue
            if not route_exists(net, s["edge"], d["edge"], vclass, cache):
                continue
            cand.append(d["edge"])
            w.append(d["lanes"])
        if cand:
            w = np.asarray(w, dtype=float)
            table[s["edge"]] = (cand, w / w.sum())
    return table


def write_weight_files(path_prefix: Path, net, weights: Dict[str, float], suffix: str) -> None:
    """randomTrips-style weight file listing every edge (0 for non-sources)."""
    lines = ['<edgedata>', '    <interval id="w" begin="0" end="86400">']
    for e in net.getEdges():
        if e.getFunction() == "internal":
            continue
        lines.append(f'        <edge id="{e.getID()}" value="{weights.get(e.getID(), 0.0):.6f}"/>')
    lines += ['    </interval>', '</edgedata>', '']
    Path(f"{path_prefix}.{suffix}.xml").write_text("\n".join(lines), encoding="utf-8")


# ============================================================================
# Profiles
# ============================================================================

def profile_factors(prof: Any, n_slices: int, rng: np.random.Generator) -> np.ndarray:
    if isinstance(prof, dict):
        base, spike, k = float(prof.get("base", 0.85)), float(prof.get("spike", 1.8)), int(prof.get("spike_slices", 2))
        if not 1 <= k <= n_slices:
            raise ValueError(f"shock.spike_slices must be in [1, {n_slices}]")
        f = np.full(n_slices, base)
        start = int(rng.integers(0, n_slices - k + 1))
        f[start:start + k] = spike
    else:
        f = np.asarray(prof, dtype=float)
        if len(f) != n_slices:
            raise ValueError(f"profile has {len(f)} slices, expected {n_slices}")
    if np.any(f < 0) or f.sum() <= 0:
        raise ValueError("profile factors must be >= 0 and not all zero")
    return f / f.mean()


# ============================================================================
# Scenario list
# ============================================================================

def scenario_id(split: str, level: str, profile: str, skew: str, seed: int) -> str:
    return f"{split}-{level}-{profile}-{skew}-s{seed}"


def build_scenarios(spec: Dict[str, Any], splits: List[str]) -> List[Dict[str, Any]]:
    out = []
    levels, profiles, skews = spec["levels"], spec["profiles"], spec["skews"]
    for split in splits:
        if split == "calibration":
            cal = spec.get("calibration") or {}
            for lv in cal.get("levels", [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8]):
                name = f"C{int(round(lv * 100)):03d}"
                prof, sk, seed = cal.get("profile", "flat"), cal.get("skew", "bal"), int(cal.get("seed", 0))
                out.append(_scn("calibration", name, float(lv), prof, profiles[prof], sk, skews[sk], seed))
            continue
        sp = (spec["splits"] or {}).get(split)
        if sp is None:
            raise ValueError(f"split {split!r} is not defined in spec.splits")
        lv_all, sk_all = dict(levels), dict(skews)
        lv_all.update(sp.get("extra_levels") or {})
        sk_all.update(sp.get("extra_skews") or {})
        combos = list(itertools.product(lv_all, profiles, sk_all))
        if sp.get("extra_levels") or sp.get("extra_skews"):
            extra_l, extra_s = set(sp.get("extra_levels") or {}), set(sp.get("extra_skews") or {})
            combos = [c for c in combos if c[0] in extra_l or c[2] in extra_s]
        if sp.get("combos", "all") == "sample":
            n = int(sp.get("n", len(combos)))
            rng = np.random.default_rng(derive_seed(spec["root_seed"], "combos", split))
            pick = sorted(rng.choice(len(combos), size=min(n, len(combos)), replace=False).tolist())
            combos = [combos[i] for i in pick]
        for seed in sp.get("seeds", [0]):
            for lv, pr, sk in combos:
                out.append(_scn(split, lv, float(lv_all[lv]), pr, profiles[pr], sk, sk_all[sk], int(seed)))
    return out


def _scn(split, level_name, level, profile, profile_def, skew, skew_def, seed):
    sid = scenario_id(split, level_name, profile, skew, seed)
    return {
        "id": sid, "split": split, "level_name": level_name, "level": level,
        "profile": profile, "profile_def": profile_def, "skew": skew, "skew_def": skew_def,
        "seed": seed, "family": f"{level_name}|{profile}|{skew}",
    }


# ============================================================================
# Worker: generate + validate one file
# ============================================================================

def generate_file(job: Dict[str, Any]) -> Dict[str, Any]:
    """Draw the trips of one scenario, route them with duarouter; return the manifest record."""
    sc, ctx = job["scenario"], job["ctx"]
    net = read_net(ctx["net_file"])
    file_seed = derive_seed(ctx["root_seed"], sc["id"])
    rng = np.random.default_rng(file_seed)
    n_slices = ctx["duration_s"] // ctx["slice_s"]
    factors = profile_factors(sc["profile_def"], n_slices, rng)

    trips = []
    src_count: collections.Counter = collections.Counter()
    warn: set = set()
    cache: dict = {}
    dir_of = {s["edge"]: s["dir"] for s in ctx["endpoints"]["sources"]}
    for v, p_v in ctx["mix"].items():
        vclass = ctx["vclass"][v]
        sw = source_weights(ctx["endpoints"]["sources"], sc["skew_def"], vclass, net, warn)
        dtab = destination_table(ctx["endpoints"]["sources"], ctx["endpoints"]["destinations"], vclass, net,
                                 ctx["uturn_radius_m"], cache)
        sw = {e: w for e, w in sw.items() if e in dtab}
        if not sw:
            print(f"⚠ {sc['id']}: no usable source for vType {v} ({vclass}); skipped")
            continue
        s_edges = list(sw)
        s_p = np.asarray([sw[e] for e in s_edges], dtype=float)
        s_p /= s_p.sum()
        for k in range(n_slices):
            expected = ctx["base_vph"] * sc["level"] * factors[k] * p_v * ctx["slice_s"] / 3600.0
            if expected < 0.5:
                continue
            n = int(round(expected))
            t0, t1 = k * ctx["slice_s"], (k + 1) * ctx["slice_s"]
            departs = np.sort(rng.uniform(t0, t1, size=n))
            srcs = rng.choice(len(s_edges), size=n, p=s_p)
            for i in range(n):
                src = s_edges[srcs[i]]
                cand, d_p = dtab[src]
                dst = cand[int(rng.choice(len(cand), p=d_p))]
                trips.append((float(departs[i]), f"{v}_{k}_{i}", v, src, dst))
                src_count[dir_of[src]] += 1
    trips.sort(key=lambda t: t[0])

    out_file = Path(ctx["network_dir"]) / sc["file"]
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gen_scn_") as tmp:
        trips_file = os.path.join(tmp, "trips.xml")
        with open(trips_file, "w", encoding="utf-8") as f:
            f.write('<?xml version="1.0" encoding="UTF-8"?>\n<routes>\n')
            for dep, tid, v, src, dst in trips:
                f.write(f'    <trip id="{tid}" type="{v}" depart="{dep:.2f}" from="{src}" to="{dst}" '
                        f'departLane="best" departSpeed="max" departPos="base"/>\n')
            f.write("</routes>\n")
        dua = run_duarouter(ctx["net_file"], ctx["vtype_file"], trips_file, str(out_file))

    n_src = sum(src_count.values()) or 1
    return {
        "id": sc["id"], "split": sc["split"], "file": sc["file"],
        "level": sc["level"], "level_name": sc["level_name"], "profile": sc["profile"],
        "skew": sc["skew"], "seed": sc["seed"], "family": sc["family"],
        "file_seed": file_seed,
        "profile_factors": [round(float(x), 4) for x in factors],
        "trips_generated": len(trips),
        "veh_loaded": dua["routes"],
        "veh_per_hour": dua["routes"] * 3600.0 / ctx["duration_s"],
        "dropped_by_duarouter": dua["dropped"],
        "source_share": {d: src_count.get(d, 0) / n_src for d in DIRECTIONS},
        "params_hash": job["params_hash"],
        "sha256": sha256_of(str(out_file)),
        "bytes": out_file.stat().st_size,
    }


def validate_file(rec: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Fixed-time run (native cycles) → quality counters (+ ft_raw_reward_tw)."""
    vcfg = ctx["validation"]
    route_files = [ctx["vtype_file"], str(Path(ctx["network_dir"]) / rec["file"])]
    seed = int(vcfg.get("sumo_seed", 42))
    if ctx["with_ft"]:
        from tools.ft_reward import run_fixed_time

        with tempfile.TemporaryDirectory(prefix="val_scn_") as tmp:
            res = run_fixed_time(ctx["yaml_config"], route_files, sumo_seed=seed, with_quality=True, workdir=tmp)
        res.pop("ft_cycles", None)
    else:
        res = check_route_file(ctx["net_file"], route_files, end=ctx["duration_s"],
                               time_to_teleport=ctx["time_to_teleport"], seed=seed)
        res["ft_raw_reward_tw"] = None
    load_ok = (res["insertion_ratio"] >= float(vcfg.get("min_insertion_ratio", 0.95))
               and res["jam_teleports"] <= int(vcfg.get("max_jam_teleports", 20)))
    allowed_ok = res["not_allowed_or_no_route"] <= int(vcfg.get("max_not_allowed_warnings", 0))
    overload = not load_ok
    passed = allowed_ok and (load_ok or rec["split"] in (vcfg.get("allow_overload_in") or []))
    keep = ("insertion_ratio", "loaded", "inserted", "arrived", "backlog", "jam_teleports",
            "wrong_lane_teleports", "yield_teleports", "teleports_total", "collisions",
            "not_allowed", "no_route", "mean_waiting_s", "mean_time_loss_s", "ft_raw_reward_tw")
    val = {k: res.get(k) for k in keep}
    val["passed"] = bool(passed)
    val["sumo_seed"] = seed
    return {"validation": val, "overload": bool(overload)}


def _work(job: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    try:
        rec = job.get("record")
        if job["generate"]:
            rec = generate_file(job)
        if job["validate"]:
            rec.update(validate_file(rec, job["ctx"]))
        rec["_elapsed_s"] = time.time() - t0
        return rec
    except Exception as e:  # report and keep the other jobs running
        return {"id": job["scenario"]["id"], "split": job["scenario"]["split"], "_error": f"{e}\n{traceback.format_exc()}"}


# ============================================================================
# Main
# ============================================================================

def _load_manifest(path: Path) -> Dict[str, Any]:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _print_split_summary(records: List[Dict[str, Any]]) -> None:
    rows = []
    by_split = collections.defaultdict(list)
    for r in records:
        by_split[r["split"]].append(r)
    for split, rs in by_split.items():
        vals = [r.get("validation") or {} for r in rs]
        rows.append({
            "split": split, "files": len(rs),
            "passed": sum(1 for v in vals if v.get("passed")),
            "overload": sum(1 for r in rs if r.get("overload")),
            "veh/h(mean)": float(np.mean([r.get("veh_per_hour", 0) for r in rs])),
            "ins_ratio(min)": float(np.min([v.get("insertion_ratio") or 0 for v in vals])) if vals else 0.0,
            "jam_tp(max)": max([v.get("jam_teleports") or 0 for v in vals] or [0]),
            "wait_s(mean)": float(np.mean([v.get("mean_waiting_s") or 0 for v in vals])) if vals else 0.0,
            "MB": sum(r.get("bytes", 0) for r in rs) / 1e6,
        })
    print(format_table(rows, list(rows[0].keys()) if rows else [], title="\nSummary by split"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--network", default="leductho")
    ap.add_argument("--spec", default=None, help="default: network/<net>/scenario_spec.yml")
    ap.add_argument("--config", default=None, help="model_config.yml (reward functions for ft_raw_reward_tw)")
    ap.add_argument("--splits", default="train,val,test,ood")
    ap.add_argument("--calibrate", action="store_true", help="generate + check flat/bal files at the calibration levels")
    ap.add_argument("--only-validate", action="store_true", help="re-validate existing files, do not regenerate")
    ap.add_argument("--force", action="store_true", help="regenerate files even if unchanged")
    ap.add_argument("--no-validate", action="store_true", help="skip validation (files are NOT usable for training)")
    ap.add_argument("--no-ft", action="store_true", help="validate with plain SUMO, without ft_raw_reward_tw")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--out-dir", default=None, help="default: network/<net>/scenarios (tests use a temp dir)")
    args = ap.parse_args(argv)

    t_start = time.time()
    net_dir = ROOT / "network" / args.network
    spec_path = Path(args.spec) if args.spec else net_dir / "scenario_spec.yml"
    spec = load_spec(spec_path)
    scen_dir = Path(args.out_dir).resolve() if args.out_dir else net_dir / "scenarios"
    manifest_path = scen_dir / "manifest.json"

    def file_ref(split: str, sid: str) -> str:
        """Path stored in the manifest: relative to network/<net>/ when inside it, else absolute."""
        p = scen_dir / split / f"{sid}.rou.xml"
        try:
            return str(p.relative_to(net_dir))
        except ValueError:
            return str(p)
    net_file = str(net_dir / f"{args.network}.net.xml")

    # --- model config (reward functions / env settings used by the ft reward) ---
    from src.config import get_env_config, load_model_config

    yaml_config = load_model_config(args.config)
    yaml_config.setdefault("network", {})["name"] = args.network
    yaml_config["network"].pop("scenarios", None)  # the validation env runs one fixed file
    env_cfg = get_env_config(yaml_config)

    # --- base demand ---
    bd = spec["base_demand"]
    vtype_file = str(net_dir / bd.get("vtype_file", f"{args.network}.rou.xml"))
    vtypes, _ = read_vtypes(vtype_file)
    base_file_rel = bd.get("source")
    base_vph, base_mix, n_base = (None, {}, 0)
    if base_file_rel:
        base_vph, base_mix, n_base = measure_base(str(net_dir / base_file_rel), spec["duration_s"])
    if bd.get("veh_per_hour"):
        base_vph = float(bd["veh_per_hour"])
    if not base_vph:
        raise ValueError("base_demand needs `source` or `veh_per_hour`")
    mix = resolve_mix(spec, base_mix, vtypes)
    print(f"Base demand: {base_vph:.0f} veh/h ({n_base} vehicles in {base_file_rel})")
    print("Vehicle mix: " + ", ".join(f"{v}={p:.3f}" for v, p in mix.items()))

    # --- network endpoints ---
    net = read_net(net_file)
    endpoints = analyse_network(net, spec)
    print_endpoints(endpoints)

    # --- weight files (for inspection in sumo-gui / randomTrips) ---
    wdir = scen_dir / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    all_skews = dict(spec["skews"])
    for sp in (spec["splits"] or {}).values():
        if isinstance(sp, dict):
            all_skews.update(sp.get("extra_skews") or {})
    for sk_name, sk in all_skews.items():
        write_weight_files(wdir / sk_name, net, source_weights(endpoints["sources"], sk, "passenger", net), "src")
        dst_w = {d["edge"]: d["lanes"] for d in endpoints["destinations"]}
        tot = sum(dst_w.values())
        write_weight_files(wdir / sk_name, net, {k: v / tot for k, v in dst_w.items()}, "dst")

    from tools.ft_reward import ft_reward_signature

    ctx = {
        "net_file": net_file, "vtype_file": vtype_file, "network_dir": str(net_dir),
        "root_seed": int(spec["root_seed"]), "duration_s": int(spec["duration_s"]),
        "slice_s": int(spec["time_slice_s"]), "base_vph": float(base_vph), "mix": mix,
        "vclass": {v: vclass_of(v, vtypes) for v in mix}, "endpoints": endpoints,
        "uturn_radius_m": float(spec["uturn_radius_m"]), "validation": spec["validation"],
        "with_ft": not args.no_ft and not args.calibrate, "yaml_config": yaml_config,
        "time_to_teleport": int(env_cfg["time_to_teleport"]),
    }
    gen_signature = {
        "base_vph": round(float(base_vph), 6), "mix": mix, "endpoints": endpoints,
        "root_seed": ctx["root_seed"], "duration_s": ctx["duration_s"], "slice_s": ctx["slice_s"],
        "uturn_radius_m": ctx["uturn_radius_m"],
    }

    splits = ["calibration"] if args.calibrate else [s.strip() for s in args.splits.split(",") if s.strip()]
    scenarios = build_scenarios(spec, splits)
    for sc in scenarios:
        sc["file"] = file_ref(sc["split"], sc["id"])

    manifest = _load_manifest(manifest_path)
    old = {(r["split"], r["id"]): r for r in manifest.get("scenarios", [])}
    if args.calibrate:
        old = {(r["split"], r["id"]): r for r in (manifest.get("calibration") or {}).get("scenarios", [])}

    jobs = []
    for sc in scenarios:
        params_hash = stable_hash({"scenario": {k: sc[k] for k in ("id", "level", "profile_def", "skew_def", "seed")},
                                   "gen": gen_signature})
        prev = old.get((sc["split"], sc["id"]))
        path = net_dir / sc["file"]
        unchanged = (prev is not None and prev.get("params_hash") == params_hash and path.exists()
                     and prev.get("sha256") == sha256_of(str(path)))
        if args.only_validate:
            if prev is None or not path.exists():
                print(f"⚠ {sc['id']}: no existing file to validate; skipped")
                continue
            jobs.append({"scenario": sc, "ctx": ctx, "generate": False, "validate": True,
                         "record": dict(prev), "params_hash": params_hash})
            continue
        generate = args.force or not unchanged
        validate = not args.no_validate and (generate or not (prev or {}).get("validation")
                                             or (prev or {}).get("ft_reward_config") != ft_reward_signature(yaml_config)
                                             and ctx["with_ft"])
        jobs.append({"scenario": sc, "ctx": ctx, "generate": generate, "validate": validate,
                     "record": None if generate else dict(prev), "params_hash": params_hash})

    # Base demand (real_base): validated once, referenced by path in val/test.
    include_base = [] if args.calibrate else [s for s in (spec["splits"].get("include_base_in") or []) if s in splits]
    base_job = None
    if include_base and base_file_rel:
        base_rec = {"id": "real_base", "split": "base", "file": base_file_rel, "level": 1.0, "level_name": "L100",
                    "profile": "real", "skew": "real", "seed": None, "family": "real_base",
                    "veh_loaded": n_base, "veh_per_hour": base_vph,
                    "sha256": sha256_of(str(net_dir / base_file_rel)),
                    "bytes": (net_dir / base_file_rel).stat().st_size}
        prev = manifest.get("base")
        reuse = (prev and prev.get("sha256") == base_rec["sha256"] and prev.get("validation")
                 and not args.only_validate and not args.force
                 and manifest.get("ft_reward_config") == ft_reward_signature(yaml_config))
        if reuse:
            base_rec = prev
        elif not args.no_validate:
            base_job = {"scenario": {"id": "real_base", "split": "base"}, "ctx": ctx, "generate": False,
                        "validate": True, "record": base_rec}
    else:
        base_rec = manifest.get("base")

    todo = [j for j in jobs if j["generate"] or j["validate"]] + ([base_job] if base_job else [])
    print(f"\n{len(scenarios)} scenario(s) in {splits}: {sum(j['generate'] for j in jobs)} to generate, "
          f"{sum(j['validate'] for j in jobs) + (1 if base_job else 0)} to validate, jobs={args.jobs}")

    results: Dict[Tuple[str, str], Dict[str, Any]] = {}
    errors = []
    if todo:
        ctx_mp = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=ctx_mp) as ex:
            futs = {ex.submit(_work, j): j for j in todo}
            for i, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                if "_error" in rec:
                    errors.append(rec)
                    print(f"[{i}/{len(todo)}] ✗ {rec['id']}: {rec['_error'].splitlines()[0]}")
                    continue
                v = rec.get("validation") or {}
                print(f"[{i}/{len(todo)}] {rec['id']}: veh={rec.get('veh_loaded')} "
                      f"ins={v.get('insertion_ratio', float('nan')):.3f} jam={v.get('jam_teleports')} "
                      f"wait={v.get('mean_waiting_s', float('nan')):.1f}s "
                      f"ft_rtw={v.get('ft_raw_reward_tw')} passed={v.get('passed')} "
                      f"({rec.get('_elapsed_s', 0):.0f}s)", flush=True)
                results[(rec["split"], rec["id"])] = rec
    for j in jobs:
        key = (j["scenario"]["split"], j["scenario"]["id"])
        if key not in results and j["record"] is not None and not j["generate"]:
            results[key] = j["record"]
    if base_job and ("base", "real_base") in results:
        base_rec = results.pop(("base", "real_base"))

    new_records = []
    for sc in scenarios:
        rec = results.get((sc["split"], sc["id"]))
        if rec is None:
            continue
        rec.pop("_elapsed_s", None)
        rec["ft_sumo_seed"] = int(spec["validation"].get("sumo_seed", 42))
        if ctx["with_ft"] and rec.get("validation"):
            rec["ft_reward_config"] = ft_reward_signature(yaml_config)
        new_records.append(rec)
    if base_rec:
        base_rec.pop("_elapsed_s", None)
        base_rec["ft_sumo_seed"] = int(spec["validation"].get("sumo_seed", 42))
        base_rec["overload"] = bool(base_rec.get("overload", False))

    # ---------------- calibration report ----------------
    if args.calibrate:
        vcfg = spec["validation"]
        rows, l_max = [], None
        for r in sorted(new_records, key=lambda r: r["level"]):
            v = r.get("validation") or {}
            ok = (v.get("insertion_ratio", 0) >= float(vcfg.get("min_insertion_ratio", 0.95))
                  and (v.get("jam_teleports") or 0) <= int(vcfg.get("max_jam_teleports", 20)))
            if ok and (l_max is None or all(rr["ok"] for rr in rows)):
                l_max = r["level"]
            rows.append({"level": r["level"], "veh/h": r.get("veh_per_hour", 0.0),
                         "insertion_ratio": v.get("insertion_ratio", 0.0), "backlog": v.get("backlog"),
                         "jam_teleports": v.get("jam_teleports"), "wrong_lane": v.get("wrong_lane_teleports"),
                         "collisions": v.get("collisions"), "mean_waiting_s": v.get("mean_waiting_s", 0.0),
                         "ok": ok})
        print(format_table(rows, list(rows[0].keys()), title="\nCalibration (flat / bal, fixed-time, native cycles)"))
        print(f"\n→ Proposed L_max = {l_max} (highest level with insertion_ratio ≥ "
              f"{vcfg.get('min_insertion_ratio', 0.95)} and jam teleports ≤ {vcfg.get('max_jam_teleports', 20)}, "
              f"all lower levels also passing)")
        train_levels = list((spec["levels"] or {}).values())
        if l_max is not None and train_levels and max(train_levels) > l_max + 1e-9:
            print(f"⚠ spec.levels go up to {max(train_levels)} > L_max={l_max}: lower them before generating train.")
        manifest["calibration"] = {"generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
                                   "l_max": l_max, "rows": rows, "scenarios": new_records}
        scen_dir.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"✓ calibration saved in {manifest_path}")
        return

    # ---------------- merge into the manifest ----------------
    kept = [r for r in manifest.get("scenarios", []) if r["split"] not in splits]
    for split in splits:
        if split in include_base and base_rec:
            new_records.append({**base_rec, "split": split})
    if not args.only_validate:
        # Remove files of regenerated splits that are no longer in the spec.
        wanted = {r["file"] for r in new_records}
        for split in splits:
            for f in sorted((scen_dir / split).glob("*.rou.xml")) if (scen_dir / split).exists() else []:
                rel = file_ref(split, f.name[:-len(".rou.xml")])
                if rel not in wanted:
                    print(f"  removing stale file {rel}")
                    f.unlink()
    manifest.update({
        "version": MANIFEST_VERSION,
        "network": args.network,
        "spec_file": str(spec_path.relative_to(ROOT)) if spec_path.is_relative_to(ROOT) else str(spec_path),
        "spec_hash": stable_hash(spec),
        "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "sumo_version": sumo_version(),
        "paths_relative_to": f"network/{args.network}",
        "vtype_files": [Path(vtype_file).name],
        "root_seed": ctx["root_seed"],
        "base_veh_per_hour": round(float(base_vph), 3),
        "vehicle_mix": mix,
        "endpoints": endpoints,
        "ft_sumo_seed": int(spec["validation"].get("sumo_seed", 42)),
        "ft_reward_config": ft_reward_signature(yaml_config) if ctx["with_ft"] else manifest.get("ft_reward_config"),
        "validation_criteria": spec["validation"],
        "base": base_rec,
        "scenarios": kept + new_records,
    })
    scen_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    l_max = (manifest.get("calibration") or {}).get("l_max")
    if l_max is not None:
        too_high = sorted({r["level"] for r in new_records if r["split"] == "train" and r["level"] > l_max + 1e-9})
        if too_high:
            print(f"⚠ train levels {too_high} exceed the calibrated L_max={l_max}")

    _print_split_summary([r for r in new_records if r["id"] != "real_base"])
    failed = [r for r in new_records if not (r.get("validation") or {}).get("passed")]
    if failed:
        print(f"\n✗ {len(failed)} file(s) did NOT pass validation (excluded from training/eval pools):")
        for r in failed:
            v = r.get("validation") or {}
            print(f"   {r['split']}/{r['id']}: ins={v.get('insertion_ratio')} jam={v.get('jam_teleports')} "
                  f"not_allowed={v.get('not_allowed')} no_route={v.get('no_route')}")
    if errors:
        print(f"\n✗ {len(errors)} job(s) failed:")
        for e in errors:
            print(f"--- {e['split']}/{e['id']}\n{e['_error']}")
    total_mb = sum(r.get("bytes", 0) for r in manifest["scenarios"] if r["id"] != "real_base") / 1e6
    print(f"\n✓ manifest: {manifest_path}  ({len(manifest['scenarios'])} entries, {total_mb:.1f} MB of scenario files)")
    print(f"✓ elapsed: {time.time() - t_start:.0f}s")
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
