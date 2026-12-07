"""Check the quality of a SUMO demand file under fixed-time control.

Runs SUMO headless (no RL) with the signal programs stored in the .net.xml and
the same simulation options as training, then reports:

  * loaded / inserted / arrived, vehicles still waiting for insertion at the end
  * teleports by cause (jam, yield, wrong lane) and collisions
  * *not allowed* / *No route* warnings
  * mean waiting time per arrived trip

Usage:
    python scripts/check_demand_quality.py --network leductho \
        --routes leductho.rou.xml,leductho-base.rou.xml \
        --compare leductho.rou.xml,leductho-demo.rou.xml

Several ``--routes``/``--compare`` sets are reported side by side. Relative paths
are resolved against ``network/<network>/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.scenarios.demand import check_route_file, format_table  # noqa: E402

COLUMNS = [
    "label", "loaded", "inserted", "insertion_ratio", "arrived", "backlog",
    "teleports_total", "jam_teleports", "wrong_lane_teleports", "yield_teleports",
    "collisions", "not_allowed", "no_route", "mean_waiting_s",
]


def _resolve(files: str, base: Path):
    out = []
    for f in files.split(","):
        f = f.strip()
        if not f:
            continue
        p = Path(f)
        out.append(str(p if p.is_absolute() or p.exists() else base / p))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--network", default="leductho")
    ap.add_argument("--net-file", default=None, help="default: network/<net>/<net>.net.xml")
    ap.add_argument("--routes", action="append", required=True,
                    help="comma-separated route files (vType file first); may be repeated")
    ap.add_argument("--compare", action="append", default=[],
                    help="another comma-separated route-file set to report next to --routes")
    ap.add_argument("--end", type=int, default=3600)
    ap.add_argument("--time-to-teleport", type=int, default=500)
    ap.add_argument("--seeds", default="42", help="comma-separated SUMO seeds (results are averaged)")
    ap.add_argument("--json", default=None, help="write results to this JSON file")
    args = ap.parse_args(argv)

    root = Path(__file__).resolve().parent.parent
    base = root / "network" / args.network
    net_file = args.net_file or str(base / f"{args.network}.net.xml")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    rows = []
    for spec in [*args.routes, *args.compare]:
        files = _resolve(spec, base)
        per_seed = [check_route_file(net_file, files, end=args.end,
                                     time_to_teleport=args.time_to_teleport, seed=s) for s in seeds]
        row = {"label": ",".join(Path(f).name for f in files), "files": files, "seeds": seeds}
        for k in per_seed[0]:
            vals = [r[k] for r in per_seed]
            row[k] = sum(vals) / len(vals)
            if all(isinstance(v, int) for v in vals) and len(vals) == 1:
                row[k] = vals[0]
        rows.append(row)

    print(format_table(rows, COLUMNS, title=f"Demand quality (fixed-time, {args.end}s, seeds={seeds})"))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2))
        print(f"\n✓ wrote {args.json}")
    return rows


if __name__ == "__main__":
    main()
