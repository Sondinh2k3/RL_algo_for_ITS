#!/usr/bin/env python3
"""Build a compact 8-scenario training manifest from a v2 manifest.

Selects 8 high-contrast representative training scenarios covering all traffic
regimes, temporal profiles, and spatial skews:
  1. low        (free, flat, balanced)
  2. moderate   (moderate, balanced)
  3. high       (heavy, flat, balanced)
  4. real_base  (real network demand, or oversat flat/ramp fallback)
  5. bell       (heavy/moderate peak profile: double_peak / am_peak / pm_peak)
  6. shock      (heavy/oversat shock profile)
  7. skew_major (heavy/moderate axis_major spatial skew)
  8. skew_minor (heavy/oversat axis_minor spatial skew)

All non-train splits (``val``, ``test``, ``ood``) are preserved untouched so
offline checkpoint selection and final evaluation remain strictly held-out.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _pick_best(
    pool: List[Dict[str, Any]],
    used_ids: set,
    predicate: Callable[[Dict[str, Any]], bool],
    target_rho: float,
) -> Optional[Dict[str, Any]]:
    cands = [s for s in pool if s["id"] not in used_ids and predicate(s)]
    if not cands:
        return None
    cands.sort(key=lambda s: (abs(float(s.get("rho") or 0.0) - target_rho), str(s["id"])))
    return cands[0]


def build_compact_manifest(manifest_path: Path, output_path: Path) -> List[Dict[str, Any]]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    scenarios = data.get("scenarios") or []
    train_ok = [s for s in scenarios if s.get("split") == "train" and s.get("status") == "ok"]
    other_splits = [s for s in scenarios if s.get("split") != "train"]
    if not train_ok:
        raise ValueError(f"No usable train scenarios in {manifest_path}")

    used_ids: set = set()
    selected: List[Dict[str, Any]] = []

    def add(tag: str, rec: Optional[Dict[str, Any]]) -> None:
        if rec is None:
            return
        entry = dict(rec)
        entry["split"] = "train"
        entry["compact_tag"] = tag
        selected.append(entry)
        used_ids.add(entry["id"])

    # 1. low (free, flat, balanced)
    add("low", _pick_best(
        train_ok, used_ids,
        lambda s: s.get("regime_actual") == "free" and s.get("profile") == "flat" and s.get("spatial") == "balanced",
        target_rho=0.45,
    ) or _pick_best(train_ok, used_ids, lambda s: s.get("regime_actual") == "free", target_rho=0.45))

    # 2. moderate (moderate, balanced)
    add("moderate", _pick_best(
        train_ok, used_ids,
        lambda s: s.get("regime_actual") == "moderate" and s.get("spatial") == "balanced",
        target_rho=0.75,
    ) or _pick_best(train_ok, used_ids, lambda s: s.get("regime_actual") == "moderate", target_rho=0.75))

    # 3. high (heavy, flat, balanced)
    add("high", _pick_best(
        train_ok, used_ids,
        lambda s: s.get("regime_actual") == "heavy" and s.get("profile") == "flat" and s.get("spatial") == "balanced",
        target_rho=0.95,
    ) or _pick_best(train_ok, used_ids, lambda s: s.get("regime_actual") == "heavy", target_rho=0.95))

    # 4. real_base (preferred) or oversat flat/ramp
    base = data.get("base")
    if base and base.get("file"):
        base_entry = dict(base)
        base_entry.setdefault("id", "real_base")
        base_entry.setdefault("status", "ok")
        base_entry.setdefault("profile", "real")
        base_entry.setdefault("spatial", "real")
        add("real_base", base_entry)
    else:
        add("saturated", _pick_best(
            train_ok, used_ids,
            lambda s: s.get("regime_actual") == "oversat" and s.get("profile") in ("flat", "ramp_up"),
            target_rho=1.10,
        ))

    # 5. bell (peak profile, balanced preferred)
    add("bell", _pick_best(
        train_ok, used_ids,
        lambda s: s.get("regime_actual") == "heavy"
        and s.get("profile") in ("double_peak", "am_peak", "pm_peak")
        and s.get("spatial") == "balanced",
        target_rho=0.88,
    ) or _pick_best(
        train_ok, used_ids,
        lambda s: s.get("profile") in ("double_peak", "am_peak", "pm_peak"),
        target_rho=0.88,
    ))

    # 6. shock (heavy/oversat shock, balanced preferred)
    add("shock", _pick_best(
        train_ok, used_ids,
        lambda s: s.get("profile") == "shock"
        and s.get("regime_actual") in ("heavy", "oversat")
        and s.get("spatial") == "balanced",
        target_rho=0.85,
    ) or _pick_best(train_ok, used_ids, lambda s: s.get("profile") == "shock", target_rho=0.85))

    # 7. skew_major (axis_major)
    add("skew_major", _pick_best(
        train_ok, used_ids,
        lambda s: s.get("spatial") == "axis_major" and s.get("regime_actual") in ("heavy", "moderate"),
        target_rho=0.85,
    ) or _pick_best(train_ok, used_ids, lambda s: s.get("spatial") == "axis_major", target_rho=0.85))

    # 8. skew_minor (axis_minor)
    add("skew_minor", _pick_best(
        train_ok, used_ids,
        lambda s: s.get("spatial") == "axis_minor" and s.get("regime_actual") in ("heavy", "oversat"),
        target_rho=0.80,
    ) or _pick_best(train_ok, used_ids, lambda s: s.get("spatial") == "axis_minor", target_rho=0.80))

    out = dict(data)
    out["compact_train_source"] = str(manifest_path.name)
    out["compact_train_count"] = len(selected)
    out["scenarios"] = selected + other_splits
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a compact 8-scenario training manifest from v2 manifest.")
    parser.add_argument("--network", type=str, default="leductho", help="Network name under network/")
    parser.add_argument("--manifest", type=str, default=None, help="Source manifest path")
    parser.add_argument("--output", type=str, default=None, help="Output manifest path")
    args = parser.parse_args()

    net_dir = PROJECT_ROOT / "network" / args.network
    src = Path(args.manifest) if args.manifest else net_dir / "scenarios_v2" / "manifest.json"
    dst = Path(args.output) if args.output else net_dir / "scenarios_v2" / "manifest_compact8.json"

    selected = build_compact_manifest(src, dst)
    print(f"✓ Created {dst} ({len(selected)} compact train scenarios + preserved val/test/ood splits):")
    for i, s in enumerate(selected, 1):
        print(
            f"  {i}. [{s.get('compact_tag'):<10s}] {s['id']:<10s} "
            f"regime={str(s.get('regime_actual')):<8s} rho={float(s.get('rho') or 0):.3f} "
            f"profile={str(s.get('profile')):<11s} spatial={str(s.get('spatial'))}"
        )


if __name__ == "__main__":
    main()
