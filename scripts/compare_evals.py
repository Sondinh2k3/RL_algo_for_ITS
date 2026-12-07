"""Compare a policy's per-scenario eval CSV with the fixed-time baseline CSV.

Both CSVs come from the grid mode of ``scripts/eval_mgmq_ppo.py`` and
``tools/eval_baseline_reward.py`` (same columns). Rows are joined on
``(split, scenario_id, cycles, sumo_seed)``.

Reported per split and per axis (regime_actual, profile, spatial, cycles; v1: level, skew):
  * rtw gain            (R_ai − R_ft) / |R_ft|   (higher is better)
  * waiting reduction   (W_ft − W_ai) / W_ft     (mean waiting time of vehicles in the network)
  * travel-time reduction
  * win rate            share of rows where R_ai > R_ft
plus the 5 worst scenarios by rtw gain.

Usage:
    python scripts/compare_evals.py --ai eval_results/eval_R1_test.csv \
        --baseline eval_results/eval_fixed_time_test.csv --out eval_results/compare_R1_test.md
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.scenario_eval import read_csv  # noqa: E402

KEY = ("split", "scenario_id", "cycles", "sumo_seed", "num_seconds")
AXES = ("split", "regime_actual", "profile", "spatial", "level", "skew", "cycles")
REGIME_ORDER = ("free", "moderate", "heavy", "oversat")


def _rel(a: Optional[float], b: Optional[float], higher_better: bool) -> Optional[float]:
    if a is None or b is None or abs(float(b)) < 1e-12:
        return None
    return (a - b) / abs(b) if higher_better else (b - a) / abs(b)


def join(ai_rows: List[Dict], ft_rows: List[Dict]) -> List[Dict]:
    ft = {tuple(str(r[k]) for k in KEY): r for r in ft_rows}
    out, missing = [], 0
    for r in ai_rows:
        b = ft.get(tuple(str(r[k]) for k in KEY))
        if b is None:
            missing += 1
            continue
        out.append({
            **{k: r.get(k) for k in ("split", "scenario_id", "family", "regime_actual", "rho", "level", "profile",
                                     "spatial", "skew", "cycles", "sumo_seed")},
            "rtw_ai": r["rtw"], "rtw_ft": b["rtw"],
            "rtw_gain": _rel(r["rtw"], b["rtw"], True),
            "wait_ai": r.get("mean_waiting_s"), "wait_ft": b.get("mean_waiting_s"),
            "wait_reduction": _rel(r.get("mean_waiting_s"), b.get("mean_waiting_s"), False),
            "travel_reduction": _rel(r.get("mean_travel_time_s"), b.get("mean_travel_time_s"), False),
            "queue_reduction": _rel(r.get("mean_queue"), b.get("mean_queue"), False),
            "throughput_gain": _rel(r.get("throughput"), b.get("throughput"), True),
            "teleports_ai": r.get("teleports"), "teleports_ft": b.get("teleports"),
            "win": float(r["rtw"] > b["rtw"]),
        })
    if missing:
        print(f"⚠ {missing} AI row(s) without a matching baseline row (key {KEY})")
    return out


def aggregate(rows: List[Dict]) -> Dict:
    def stats(rs):
        def m(key, fn):
            vals = [r[key] for r in rs if r.get(key) is not None]
            return float(fn(vals)) if vals else None
        return {
            "n": len(rs),
            "rtw_gain_mean": m("rtw_gain", np.mean), "rtw_gain_median": m("rtw_gain", np.median),
            "win_rate": m("win", np.mean),
            "wait_reduction_mean": m("wait_reduction", np.mean),
            "wait_reduction_median": m("wait_reduction", np.median),
            "travel_reduction_mean": m("travel_reduction", np.mean),
            "throughput_gain_mean": m("throughput_gain", np.mean),
        }

    res = {"overall": stats(rows)}
    for axis in AXES:
        groups = defaultdict(list)
        for r in rows:
            groups[str(r.get(axis))].append(r)
        keys = sorted(groups, key=lambda k: (REGIME_ORDER.index(k) if k in REGIME_ORDER else 99, k))
        res[f"by_{axis}"] = {k: stats(groups[k]) for k in keys}
    # Per regime: the 5 worst scenarios (mean gain over seeds / cycle sets).
    worst = {}
    for reg, rs in defaultdict(list, {k: [r for r in rows if str(r.get("regime_actual")) == k]
                                      for k in res["by_regime_actual"]}).items():
        per_sc = defaultdict(list)
        for r in rs:
            if r.get("rtw_gain") is not None:
                per_sc[(r["split"], r["scenario_id"])].append(r["rtw_gain"])
        worst[reg] = sorted(({"split": k[0], "scenario_id": k[1], "rtw_gain_mean": float(np.mean(v)), "n": len(v)}
                             for k, v in per_sc.items()), key=lambda x: x["rtw_gain_mean"])[:5]
    res["worst_by_regime"] = worst
    return res


def _pct(v):
    return "—" if v is None else f"{100 * v:+.1f}%"


def to_markdown(agg: Dict, rows: List[Dict], title: str, worst: int = 5) -> str:
    lines = [f"# {title}", ""]
    o = agg["overall"]
    lines += [f"**{o['n']} paired rows** — rtw gain mean {_pct(o['rtw_gain_mean'])}, median "
              f"{_pct(o['rtw_gain_median'])}; win rate {_pct(o['win_rate']).lstrip('+')}; "
              f"waiting-time reduction mean {_pct(o['wait_reduction_mean'])}.", ""]
    header = "| {} | n | rtw gain (mean) | rtw gain (median) | win rate | waiting ↓ (mean) | travel time ↓ | throughput |"
    for axis in AXES:
        groups = agg[f"by_{axis}"]
        if axis != "split" and (len(groups) <= 1 or set(groups) <= {"None"}):
            continue
        lines += [f"## By {axis}", "", header.format(axis), "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for k, s in groups.items():
            lines.append(f"| {k} | {s['n']} | {_pct(s['rtw_gain_mean'])} | {_pct(s['rtw_gain_median'])} | "
                         f"{_pct(s['win_rate']).lstrip('+')} | {_pct(s['wait_reduction_mean'])} | "
                         f"{_pct(s['travel_reduction_mean'])} | {_pct(s['throughput_gain_mean'])} |")
        lines.append("")
    wbr = {k: v for k, v in (agg.get("worst_by_regime") or {}).items() if k != "None" and v}
    if wbr:
        lines += [f"## {worst} worst scenarios per regime (rtw gain, mean over seeds × cycle sets)", "",
                  "| regime | split | scenario | gain | rows |", "|---|---|---|---:|---:|"]
        for reg, items in wbr.items():
            for it in items:
                lines.append(f"| {reg} | {it['split']} | {it['scenario_id']} | {_pct(it['rtw_gain_mean'])} | {it['n']} |")
        lines.append("")
    ranked = sorted([r for r in rows if r["rtw_gain"] is not None], key=lambda r: r["rtw_gain"])[:worst]
    lines += [f"## {worst} worst rows (rtw gain)", "",
              "| split | scenario | cycles | seed | rtw AI | rtw FT | gain | waiting AI / FT (s) |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in ranked:
        w = f"{r['wait_ai']:.1f} / {r['wait_ft']:.1f}" if r["wait_ai"] is not None and r["wait_ft"] is not None else "—"
        lines.append(f"| {r['split']} | {r['scenario_id']} | {r['cycles']} | {r['sumo_seed']} | "
                     f"{r['rtw_ai']:.4f} | {r['rtw_ft']:.4f} | {_pct(r['rtw_gain'])} | {w} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ai", required=True, help="CSV of the policy (eval_mgmq_ppo.py grid mode)")
    ap.add_argument("--baseline", required=True, help="CSV of fixed-time (eval_baseline_reward.py grid mode)")
    ap.add_argument("--out", default=None, help="Markdown report (default: <ai csv>_vs_ft.md)")
    ap.add_argument("--title", default=None)
    args = ap.parse_args(argv)

    rows = join(read_csv(args.ai), read_csv(args.baseline))
    if not rows:
        raise SystemExit("no paired rows")
    agg = aggregate(rows)
    out = args.out or str(Path(args.ai).with_suffix("")) + "_vs_ft.md"
    md = to_markdown(agg, rows, args.title or f"{Path(args.ai).stem} vs fixed-time")
    Path(out).write_text(md, encoding="utf-8")
    Path(out).with_suffix(".json").write_text(json.dumps({"aggregate": agg, "rows": rows}, indent=2, default=float))
    print(md)
    print(f"✓ {out}")
    return agg


if __name__ == "__main__":
    main()
