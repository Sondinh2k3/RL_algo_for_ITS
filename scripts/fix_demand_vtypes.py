"""Give every trip a concrete vType whose vClass may use its origin and destination.

``leductho-demo.rou.xml`` uses ``type="td_0"``, a vTypeDistribution. SUMO draws the
type *after* the origin/destination were chosen, so a bicycle may get an edge
where bicycles are not allowed ("not allowed to depart", "No route", wrong-lane
teleports). This tool keeps the OD pairs and depart times and:

1. draws a vType per trip with the distribution's probabilities (seeded RNG);
2. if that vClass cannot depart on ``from``, arrive on ``to`` or has no path
   between them, redraws among the vTypes that can (renormalised probabilities);
   trips no vType can serve are dropped and counted;
3. writes ``type=<vtype> departLane=best departSpeed=max departPos=base``;
4. routes the trips per vClass with ``duarouter`` and removes the vType
   definitions duarouter copies into its output (they would clash with the
   vType file when SUMO loads both).

Usage:
    python scripts/fix_demand_vtypes.py --network leductho \
        --input leductho-demo.rou.xml --output leductho-base.rou.xml
"""

from __future__ import annotations

import argparse
import collections
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.scenarios.demand import (  # noqa: E402
    read_net,
    read_vtypes,
    route_exists,
    run_duarouter,
    vclass_of,
)

TRIP_ATTRS = {"departLane": "best", "departSpeed": "max", "departPos": "base"}


def assign_vtypes(trips, members, probs, vtypes, net, rng, exclude_vclass=()):
    """Return ``(kept_trips, stats)``; each kept trip gets a concrete ``type``."""
    members = [m for m in members if vclass_of(m, vtypes) not in exclude_vclass]
    if not members:
        raise ValueError("every vType of the distribution is excluded")
    p_all = np.asarray([probs[i] for i, m in enumerate(members)], dtype=float)
    p_all = p_all / p_all.sum()
    vclasses = [vclass_of(m, vtypes) for m in members]
    cache: dict = {}
    kept, stats = [], collections.Counter()
    for trip in trips:
        frm, to = trip.get("from"), trip.get("to")
        # Draw first (exactly the original distribution) ...
        idx = int(rng.choice(len(members), p=p_all))
        if not route_exists(net, frm, to, vclasses[idx], cache):
            # ... and redraw only among vTypes that can make this trip.
            ok = [i for i in range(len(members)) if route_exists(net, frm, to, vclasses[i], cache)]
            if not ok:
                stats["dropped_no_vtype"] += 1
                continue
            p = p_all[ok] / p_all[ok].sum()
            idx = ok[int(rng.choice(len(ok), p=p))]
            stats["redrawn"] += 1
        trip.set("type", members[idx])
        for k, v in TRIP_ATTRS.items():
            trip.set(k, v)
        kept.append(trip)
        stats[f"type:{members[idx]}"] += 1
    return kept, stats, dict(zip(members, p_all.tolist()))


def fix_demand(net_file, vtype_file, input_file, output_file, dist_id="td_0", seed=0,
               exclude_vclass=(), verbose=True):
    vtypes, dists = read_vtypes(vtype_file)
    if dist_id not in dists:
        raise KeyError(f"vTypeDistribution {dist_id!r} not found in {vtype_file}")
    members, probs = dists[dist_id]
    net = read_net(net_file)
    rng = np.random.default_rng(seed)

    tree = ET.parse(input_file)
    root = tree.getroot()
    trips = [t for t in root.findall("trip")]
    others = [el for el in root if el.tag not in ("trip",)]
    if any(el.tag in ("vehicle", "flow") for el in others):
        print("⚠ input contains <vehicle>/<flow> elements; only <trip> elements are processed")
    n_in = len(trips)
    kept, stats, target = assign_vtypes(trips, members, probs, vtypes, net, rng, exclude_vclass)

    new_root = ET.Element("routes")
    for t in sorted(kept, key=lambda t: float(t.get("depart"))):
        new_root.append(t)
    with tempfile.TemporaryDirectory(prefix="fix_demand_") as tmp:
        trips_file = os.path.join(tmp, "typed.trips.xml")
        ET.ElementTree(new_root).write(trips_file, encoding="UTF-8", xml_declaration=True)
        dua = run_duarouter(net_file, vtype_file, trips_file, output_file)

    # Actual vType mix of the routed output.
    out_types = collections.Counter(v.get("type") for v in ET.parse(output_file).getroot().iter("vehicle"))
    n_out = sum(out_types.values())
    report = {
        "trips_in": n_in,
        "dropped_no_vtype": stats.get("dropped_no_vtype", 0),
        "redrawn": stats.get("redrawn", 0),
        "dropped_by_duarouter": dua["dropped"],
        "routes_out": n_out,
        "vtypes_stripped": dua["vtypes_stripped"],
        "target_mix": target,
        "actual_mix": {k: out_types.get(k, 0) / max(n_out, 1) for k in target},
    }
    if verbose:
        print(f"trips in              : {n_in}")
        print(f"redrawn vType         : {report['redrawn']}")
        print(f"dropped (no vType ok) : {report['dropped_no_vtype']}")
        print(f"dropped by duarouter  : {report['dropped_by_duarouter']}")
        print(f"routes out            : {n_out}  →  {output_file}")
        print(f"vType defs stripped   : {report['vtypes_stripped']}")
        print("vType mix (target → actual):")
        for k in target:
            print(f"  {k:18s} {target[k]:.3f} → {report['actual_mix'][k]:.3f}")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--network", default="leductho")
    ap.add_argument("--net-file", default=None)
    ap.add_argument("--vtypes", default=None, help="vType file (default: <net>.rou.xml)")
    ap.add_argument("--input", default=None, help="trips file (default: <net>-demo.rou.xml)")
    ap.add_argument("--output", default=None, help="routes file (default: <net>-base.rou.xml)")
    ap.add_argument("--dist", default="td_0", help="vTypeDistribution id used by the trips")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude-vclass", default="",
                    help="comma-separated vClasses never assigned (e.g. bicycle). Default: none")
    args = ap.parse_args(argv)

    base = Path(__file__).resolve().parent.parent / "network" / args.network
    rel = lambda p, d: str(Path(p) if p and Path(p).is_absolute() else base / (p or d))  # noqa: E731
    fix_demand(
        net_file=rel(args.net_file, f"{args.network}.net.xml"),
        vtype_file=rel(args.vtypes, f"{args.network}.rou.xml"),
        input_file=rel(args.input, f"{args.network}-demo.rou.xml"),
        output_file=rel(args.output, f"{args.network}-base.rou.xml"),
        dist_id=args.dist,
        seed=args.seed,
        exclude_vclass=tuple(v for v in args.exclude_vclass.split(",") if v),
    )


if __name__ == "__main__":
    main()
