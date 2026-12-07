"""Scenario pipeline v2, stage ``analyze``: what the generator needs to know about a network.

Everything is derived from the files of ``network/<net>/`` (no per-network code):

* boundary sources / destinations (edges leaving / reaching a boundary node, as in v1),
  each with the vClasses of the vehicle mix it allows; edges no vType may use are dropped;
* direction groups: the **major axis** is the first principal component of the signal
  coordinates (PCA); a source is ``major`` when its bearing from the signals' centroid is
  within 45° of that axis, else ``minor``. With < 3 signals or an eigenvalue ratio < 1.5
  the E-W axis is used (E/W sources major, N/S minor);
* the first signal on the shortest path from each source (``hotspot`` pattern);
* E2 detector coverage of every incoming lane of the controlled signals (warning when a
  detector is shorter than ``min(lane length, 100 m)``: queues longer than the detector
  saturate the measurement);
* the vehicle mix: the ``vTypeDistribution`` of the vType file, else ``vehicle_mix``.
"""

from __future__ import annotations

import heapq
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.scenarios.demand import read_vtypes, vclass_of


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


def vehicle_mix(vtype_file: str, spec: Dict[str, Any]) -> Tuple[Dict[str, float], Dict[str, str], str]:
    """``({vtype: share}, {vtype: vClass}, source)`` after ``exclude_vclass``."""
    vtypes, dists = read_vtypes(vtype_file)
    source = None
    mix: Dict[str, float] = {}
    want = spec.get("vehicle_distribution")
    if dists and (want is None or want in dists):
        dist_id = want or next(iter(dists))
        members, probs = dists[dist_id]
        for m, p in zip(members, probs):
            mix[m] = mix.get(m, 0.0) + float(p)
        source = f"vTypeDistribution {dist_id!r} of {Path(vtype_file).name}"
    elif spec.get("vehicle_mix"):
        mix = {str(k): float(v) for k, v in spec["vehicle_mix"].items()}
        source = "spec.vehicle_mix"
    else:
        raise ValueError(f"{vtype_file} has no vTypeDistribution and spec.vehicle_mix is not set")
    excluded = set(spec.get("exclude_vclass") or [])
    vclass = {v: vclass_of(v, vtypes) for v in mix}
    mix = {v: p for v, p in mix.items() if p > 0 and vclass[v] not in excluded}
    tot = sum(mix.values())
    if tot <= 0:
        raise ValueError("vehicle mix is empty after exclude_vclass")
    return {v: p / tot for v, p in mix.items()}, {v: vclass[v] for v in mix}, source


def read_e2_detectors(detector_file: Optional[str], net=None) -> Dict[str, List[Dict[str, Any]]]:
    """``{stop-line lane: [{id, length, approach_length}]}`` of the E2 (laneAreaDetector) definitions.

    A multi-lane detector (``lanes="up ... down"``, ``pos`` on the first lane,
    ``endPos`` on the last) is keyed by its last lane; its length is the covered
    part of every lane, ``approach_length`` the total length of those lanes.
    """
    out: Dict[str, List[Dict[str, Any]]] = {}
    if not detector_file or not Path(detector_file).exists():
        return out

    def lane_len(lid):
        try:
            return float(net.getLane(lid).getLength()) if net is not None else float("nan")
        except Exception:
            return float("nan")

    for el in ET.parse(detector_file).getroot().iter("laneAreaDetector"):
        lanes = (el.get("lanes") or el.get("lane") or "").split()
        if not lanes:
            continue
        lens = [lane_len(l) for l in lanes]
        pos = float(el.get("pos", 0.0))
        if len(lanes) > 1:
            end = float(el.get("endPos", lens[-1]))
            length = (lens[0] - pos) + sum(lens[1:-1]) + end
        elif el.get("length") is not None:
            length = float(el.get("length"))
        elif el.get("endPos") is not None:
            length = float(el.get("endPos")) - pos
        else:
            length = float("nan")
        out.setdefault(lanes[-1], []).append({"id": el.get("id"), "length": abs(length),
                                              "approach_length": float(np.nansum(lens))})
    return out


def analyze_network(net, net_file: str, vtype_file: str, spec: Dict[str, Any],
                    intersection_config: Optional[str] = None, detector_file: Optional[str] = None) -> Dict[str, Any]:
    """The ``network_profile.json`` content (see the module docstring)."""
    mix, vclass_of_type, mix_source = vehicle_mix(vtype_file, spec)
    vclasses = sorted(set(vclass_of_type.values()))

    # --- controlled signals (intersection_config first, else every TLS) ---
    ts_ids: List[str] = []
    ic_lanes: Dict[str, List[str]] = {}
    if intersection_config and Path(intersection_config).exists():
        with open(intersection_config, "r", encoding="utf-8") as f:
            ic = json.load(f)
        ic = ic.get("intersections") or ic
        ts_ids = list(ic.keys())
        # The lanes the environment observes (TrafficSignal.lanes) when the config lists them.
        for ts, c in ic.items():
            lbd = (c or {}).get("lanes_by_direction") or {}
            ic_lanes[ts] = [l for d in ("N", "E", "S", "W") for l in (lbd.get(d) or [])]
    tls_by_id = {tl.getID(): tl for tl in net.getTrafficLights()}
    if not ts_ids:
        ts_ids = list(tls_by_id)
    tls_xy: Dict[str, Tuple[float, float]] = {}
    edge_to_tls: Dict[str, str] = {}
    controlled_lanes: Dict[str, List[Any]] = {}
    for ts in ts_ids:
        tl = tls_by_id.get(ts)
        if tl is None:
            continue
        pts, lanes = [], []
        for conn in tl.getConnections():
            in_lane = conn[0]
            node = in_lane.getEdge().getToNode()
            pts.append(node.getCoord())
            edge_to_tls.setdefault(in_lane.getEdge().getID(), ts)
            if in_lane not in lanes:
                lanes.append(in_lane)
        if ic_lanes.get(ts):
            lanes = []
            for lid in ic_lanes[ts]:
                try:
                    lanes.append(net.getLane(lid))
                except Exception:
                    pass
        if pts:
            tls_xy[ts] = (float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts])))
            controlled_lanes[ts] = lanes
    if not tls_xy:
        raise RuntimeError("no traffic light with connections found in the network")
    xy = np.asarray(list(tls_xy.values()))
    center = xy.mean(axis=0)

    # --- major axis: PCA of the signal coordinates ---
    axis_mode, axis_vec, eig_ratio = "ew_ns", np.array([1.0, 0.0]), None
    if len(xy) >= 3:
        cov = np.cov((xy - center).T)
        vals, vecs = np.linalg.eigh(cov)
        eig_ratio = float(vals[1] / max(vals[0], 1e-9))
        if eig_ratio >= 1.5:
            axis_mode, axis_vec = "pca", vecs[:, 1] / np.linalg.norm(vecs[:, 1])
    axis_angle = float(math.degrees(math.atan2(axis_vec[1], axis_vec[0])))

    def group_of(node_xy) -> Tuple[str, float]:
        v = np.asarray(node_xy) - center
        if np.linalg.norm(v) < 1e-9:
            return "major", 0.0
        ang = math.degrees(math.acos(min(1.0, abs(float(v @ axis_vec)) / float(np.linalg.norm(v)))))
        return ("major" if ang <= 45.0 else "minor"), ang

    # --- boundary sources / destinations ---
    edges = [e for e in net.getEdges() if e.getFunction() != "internal"]

    def is_source(e):
        rev = _reverse_edge(e)
        return all(i is rev for i in e.getFromNode().getIncoming())

    def is_dest(e):
        rev = _reverse_edge(e)
        return all(o is rev for o in e.getToNode().getOutgoing())

    def record(e, node):
        allows = [vc for vc in vclasses if e.allows(vc)]
        grp, ang = group_of(node.getCoord())
        rev = _reverse_edge(e)
        return {
            "edge": e.getID(), "lanes": int(e.getLaneNumber()), "node": node.getID(),
            "xy": [float(c) for c in node.getCoord()], "dir": _bearing(node.getCoord(), center),
            "group": grp, "axis_angle_deg": round(ang, 2), "allows": allows,
            "reverse": rev.getID() if rev is not None else None,
        }

    sources = [record(e, e.getFromNode()) for e in edges if is_source(e)]
    dests = [record(e, e.getToNode()) for e in edges if is_dest(e)]
    dropped = [r["edge"] for r in sources + dests if not r["allows"]]
    sources = [r for r in sources if r["allows"]]
    dests = [r for r in dests if r["allows"]]
    if not sources or not dests:
        raise RuntimeError("no usable boundary source / destination edge (check the vehicle mix vClasses)")

    # --- first signal downstream of each source (Dijkstra on edge length) ---
    for s in sources:
        s["nearest_tls"] = _first_tls(net, s["edge"], edge_to_tls)

    # --- detector coverage ---
    dets = read_e2_detectors(detector_file, net)
    coverage, warnings = [], []
    for ts, lanes in controlled_lanes.items():
        for lane in lanes:
            lid = lane.getID()
            own = dets.get(lid, [])
            # Approach length: the lane plus the upstream lanes a multi-lane detector spans.
            llen = max([float(lane.getLength())] + [d["approach_length"] for d in own if np.isfinite(d["approach_length"])])
            dl = sum(d["length"] for d in own if np.isfinite(d["length"]))
            row = {"tls": ts, "lane": lid, "lane_length": round(llen, 1), "detector_length": round(dl, 1),
                   "coverage": round(dl / llen, 3) if llen > 0 else None}
            coverage.append(row)
            need = min(llen, 100.0)
            if dl <= 0:
                warnings.append(f"{ts} {lid}: no E2 detector")
            elif dl + 1e-6 < need - 1.0:
                warnings.append(f"{ts} {lid}: E2 {dl:.0f} m < min(lane {llen:.0f} m, 100 m)")
    cov_vals = [r["coverage"] for r in coverage if r["coverage"] is not None]

    return {
        "network": Path(net_file).stem.replace(".net", ""),
        "net_file": Path(net_file).name,
        "vtype_file": Path(vtype_file).name,
        "vehicle_mix": mix,
        "vehicle_mix_source": mix_source,
        "vclass_of_type": vclass_of_type,
        "tls": {ts: [round(x, 2), round(y, 2)] for ts, (x, y) in tls_xy.items()},
        "center": [round(float(c), 2) for c in center],
        "axis": {"mode": axis_mode, "angle_deg": round(axis_angle, 2),
                 "eigen_ratio": round(eig_ratio, 3) if eig_ratio is not None else None},
        "sources": sources,
        "destinations": dests,
        "dropped_edges": dropped,
        "source_lanes_total": int(sum(s["lanes"] for s in sources)),
        "detector_coverage": coverage,
        "detector_coverage_summary": {
            "lanes": len(coverage),
            "without_detector": sum(1 for r in coverage if r["detector_length"] <= 0),
            "short": len([w for w in warnings if "<" in w]),
            "coverage_mean": round(float(np.mean(cov_vals)), 3) if cov_vals else None,
            "coverage_min": round(float(np.min(cov_vals)), 3) if cov_vals else None,
        },
        "detector_warnings": warnings,
    }


def _first_tls(net, edge_id: str, edge_to_tls: Dict[str, str], max_edges: int = 5000) -> Optional[str]:
    """First controlled signal reached from ``edge_id`` (shortest path by length)."""
    start = net.getEdge(edge_id)
    dist = {edge_id: 0.0}
    heap = [(0.0, edge_id)]
    seen = 0
    while heap and seen < max_edges:
        d, eid = heapq.heappop(heap)
        if d > dist.get(eid, float("inf")):
            continue
        seen += 1
        if eid in edge_to_tls:
            return edge_to_tls[eid]
        e = start if eid == edge_id else net.getEdge(eid)
        for nxt in e.getOutgoing():
            nd = d + float(e.getLength())
            if nd < dist.get(nxt.getID(), float("inf")):
                dist[nxt.getID()] = nd
                heapq.heappush(heap, (nd, nxt.getID()))
    return None
