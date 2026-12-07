"""Shared helpers for the demand tools (scripts/fix_demand_vtypes.py, scripts/check_demand_quality.py,
scripts/build_scenarios.py).

Nothing here touches the RL environment: it only reads/writes SUMO XML and runs
the SUMO binaries (``sumo``, ``duarouter``) as subprocesses.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

if "SUMO_HOME" not in os.environ and Path("/usr/share/sumo").exists():
    os.environ["SUMO_HOME"] = "/usr/share/sumo"
_SUMO_TOOLS = os.path.join(os.environ.get("SUMO_HOME", ""), "tools")
if _SUMO_TOOLS not in sys.path:
    sys.path.append(_SUMO_TOOLS)

import sumolib  # noqa: E402

# SUMO options used by training / eval (scripts/train.py). The quality
# check must simulate under the same conditions as the RL environment.
SIM_OPTS: List[str] = [
    "--step-length", "1",
    "--lateral-resolution", "0.5",
    "--ignore-route-errors",
    "--tls.actuated.jam-threshold", "30",
    "--no-internal-links", "true",
    "--device.rerouting.adaptation-steps", "18",
    "--device.rerouting.adaptation-interval", "10",
]

# vClass of SUMO's built-in vehicle types (used when a distribution references them).
BUILTIN_VTYPES = {
    "DEFAULT_VEHTYPE": "passenger",
    "DEFAULT_BIKETYPE": "bicycle",
    "DEFAULT_PEDTYPE": "pedestrian",
    "DEFAULT_TAXITYPE": "taxi",
    "DEFAULT_RAILTYPE": "rail",
    "DEFAULT_CONTAINERTYPE": "ignoring",
}


# ----------------------------------------------------------------------------
# vTypes
# ----------------------------------------------------------------------------

def read_vtypes(route_file: str) -> Tuple[Dict[str, str], Dict[str, Tuple[List[str], List[float]]]]:
    """Return ``({vtype_id: vClass}, {dist_id: (member_ids, probabilities)})``.

    A vType without ``vClass`` is ``passenger`` (SUMO default). Probabilities are
    returned as written (not normalised).
    """
    root = ET.parse(route_file).getroot()
    vtypes: Dict[str, str] = {}
    dists: Dict[str, Tuple[List[str], List[float]]] = {}
    for el in root.iter("vType"):
        vtypes[el.get("id")] = el.get("vClass", "passenger")
    for el in root.iter("vTypeDistribution"):
        members: List[str] = []
        probs: List[float] = []
        if el.get("vTypes"):
            members = el.get("vTypes").split()
            raw = el.get("probabilities")
            probs = [float(p) for p in raw.split()] if raw else [1.0] * len(members)
        else:  # nested <vType probability=".."/>
            for sub in el.findall("vType"):
                members.append(sub.get("id"))
                probs.append(float(sub.get("probability", 1.0)))
                vtypes[sub.get("id")] = sub.get("vClass", "passenger")
        dists[el.get("id")] = (members, probs)
    return vtypes, dists


def vclass_of(vtype_id: str, vtypes: Dict[str, str]) -> str:
    if vtype_id in vtypes:
        return vtypes[vtype_id]
    if vtype_id in BUILTIN_VTYPES:
        return BUILTIN_VTYPES[vtype_id]
    raise KeyError(f"Unknown vType {vtype_id!r} (not defined and not a SUMO built-in type)")


def strip_elements(xml_file: str, tags: Sequence[str] = ("vType", "vTypeDistribution")) -> int:
    """Remove top-level ``tags`` from a routes file in place; return how many were removed.

    duarouter copies every referenced vType into its output; loading that next to
    the vType file would make SUMO fail with a duplicate-id error.
    """
    text = Path(xml_file).read_text(encoding="utf-8")
    removed = 0
    for tag in tags:
        # self-closing <vType .../> or <vType ...>...</vType>
        pattern = re.compile(
            rf"[ \t]*<{tag}\b[^>]*?(/>|>.*?</{tag}>)[ \t]*\r?\n?", re.DOTALL
        )
        text, n = pattern.subn("", text)
        removed += n
    Path(xml_file).write_text(text, encoding="utf-8")
    return removed


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sumo_version() -> str:
    try:
        out = subprocess.run(
            [sumolib.checkBinary("sumo"), "--version"], capture_output=True, text=True, timeout=30
        ).stdout
        return out.splitlines()[0].strip() if out else "unknown"
    except Exception:
        return "unknown"


# ----------------------------------------------------------------------------
# duarouter
# ----------------------------------------------------------------------------

def run_duarouter(
    net_file: str,
    vtype_file: str,
    trips_file: str,
    out_file: str,
    extra: Optional[Sequence[str]] = None,
) -> Dict[str, int]:
    """Route ``trips_file`` per vClass; drop unroutable trips; strip copied vTypes.

    Returns ``{"routes": n_out, "dropped": n_dropped, "vtypes_stripped": k}``.
    """
    alt_file = f"{out_file}.alt.tmp"  # route alternatives are not needed; removed below
    cmd = [
        sumolib.checkBinary("duarouter"),
        "-n", net_file,
        "-r", f"{vtype_file},{trips_file}",
        "-o", out_file,
        "--alternatives-output", alt_file,
        "--ignore-errors",
        "--no-step-log",
        "--no-warnings", "false",
        *(extra or []),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    try:
        os.remove(alt_file)
    except OSError:
        pass
    if proc.returncode != 0 or not Path(out_file).exists():
        raise RuntimeError(f"duarouter failed ({proc.returncode}):\n{proc.stderr[-4000:]}")
    n_in = sum(1 for _ in ET.parse(trips_file).getroot().iter("trip"))
    stripped = strip_elements(out_file)
    n_out = sum(1 for _ in ET.parse(out_file).getroot().iter("vehicle"))
    return {"trips": n_in, "routes": n_out, "dropped": n_in - n_out, "vtypes_stripped": stripped}


# ----------------------------------------------------------------------------
# Network helpers
# ----------------------------------------------------------------------------

_NET_CACHE: Dict[str, "sumolib.net.Net"] = {}


def read_net(net_file: str):
    key = str(Path(net_file).resolve())
    if key not in _NET_CACHE:
        _NET_CACHE[key] = sumolib.net.readNet(net_file, withInternal=False)
    return _NET_CACHE[key]


def route_exists(net, from_edge: str, to_edge: str, vclass: str, cache: Optional[dict] = None) -> bool:
    """True if ``vclass`` may depart on ``from_edge``, arrive on ``to_edge`` and a path exists."""
    key = (from_edge, to_edge, vclass)
    if cache is not None and key in cache:
        return cache[key]
    ok = False
    try:
        fe, te = net.getEdge(from_edge), net.getEdge(to_edge)
        if fe.allows(vclass) and te.allows(vclass):
            path, _ = net.getShortestPath(fe, te, vClass=vclass)
            ok = path is not None
    except Exception:
        ok = False
    if cache is not None:
        cache[key] = ok
    return ok


# ----------------------------------------------------------------------------
# Quality check (fixed-time run of the original signal programs)
# ----------------------------------------------------------------------------

_WARN_PATTERNS = {
    "not_allowed_depart": re.compile(r"is not allowed to depart"),
    "not_allowed_dest": re.compile(r"is not allowed on destination edge"),
    "no_route": re.compile(r"No route for vehicle"),
    "teleport_collision": re.compile(r"Teleporting vehicle .*collision"),
    "emergency_braking": re.compile(r"performs emergency braking"),
}


def _attr(el, name, cast=float, default=0):
    if el is None or el.get(name) is None:
        return default
    try:
        return cast(el.get(name))
    except ValueError:
        return default


def sumo_output_args(stats_file: str, log_file: str) -> List[str]:
    """SUMO options that make it write the files read by :func:`parse_sumo_outputs`."""
    return ["--statistic-output", stats_file, "--log", log_file, "--duration-log.statistics", "true"]


def parse_sumo_outputs(stats_file: str, log_file: str) -> Dict[str, float]:
    """Counters from a ``--statistic-output`` file and warning counts from a ``--log`` file."""
    root = ET.parse(stats_file).getroot()
    veh = root.find("vehicles")
    tel = root.find("teleports")
    saf = root.find("safety")
    trips = root.find("vehicleTripStatistics")
    bikes = root.find("bikeTripStatistics")
    loaded = _attr(veh, "loaded", int)
    inserted = _attr(veh, "inserted", int)
    out = {
        "loaded": loaded,
        "inserted": inserted,
        "running": _attr(veh, "running", int),
        "backlog": _attr(veh, "waiting", int),
        "arrived": _attr(trips, "count", int) + _attr(bikes, "count", int),
        "insertion_ratio": (inserted / loaded) if loaded else 0.0,
        "teleports_total": _attr(tel, "total", int),
        "jam_teleports": _attr(tel, "jam", int),
        "yield_teleports": _attr(tel, "yield", int),
        "wrong_lane_teleports": _attr(tel, "wrongLane", int),
        "collisions": _attr(saf, "collisions", int),
        "emergency_stops": _attr(saf, "emergencyStops", int),
    }
    # Trip means over motorised + bike trips (SUMO reports bikes separately).
    n_v, n_b = _attr(trips, "count", int), _attr(bikes, "count", int)
    for key, attr in (("mean_waiting_s", "waitingTime"), ("mean_duration_s", "duration"),
                      ("mean_time_loss_s", "timeLoss"), ("mean_depart_delay_s", "departDelay")):
        tot = n_v * _attr(trips, attr, float) + n_b * _attr(bikes, attr, float)
        out[key] = tot / (n_v + n_b) if (n_v + n_b) else 0.0
    counts = {k: 0 for k in _WARN_PATTERNS}
    with open(log_file, encoding="utf-8", errors="replace") as f:
        for line in f:
            for key, pat in _WARN_PATTERNS.items():
                if pat.search(line):
                    counts[key] += 1
    out.update(counts)
    out["not_allowed"] = counts["not_allowed_depart"] + counts["not_allowed_dest"]
    out["not_allowed_or_no_route"] = out["not_allowed"] + counts["no_route"]
    return out


def check_route_file(
    net_file: str,
    route_files: Sequence[str],
    end: int = 3600,
    time_to_teleport: int = 500,
    seed: int = 42,
    extra: Optional[Sequence[str]] = None,
    keep_dir: Optional[str] = None,
) -> Dict[str, float]:
    """Run SUMO headless with the network's own (fixed-time) programs and count problems.

    Returns loaded / inserted / arrived / backlog, teleports by cause, *not allowed*
    and *No route* warnings, collisions and mean waiting time per arrived trip.
    """
    workdir = keep_dir or tempfile.mkdtemp(prefix="demand_check_")
    Path(workdir).mkdir(parents=True, exist_ok=True)
    stats_file = os.path.join(workdir, "statistics.xml")
    log_file = os.path.join(workdir, "sumo.log")
    cmd = [
        sumolib.checkBinary("sumo"),
        "-n", net_file,
        "-r", ",".join(route_files),
        "--begin", "0", "--end", str(int(end)),
        "--time-to-teleport", str(int(time_to_teleport)),
        "--seed", str(int(seed)),
        "--statistic-output", stats_file,
        "--log", log_file,
        "--no-step-log",
        "--duration-log.statistics", "true",
        *SIM_OPTS,
        *(extra or []),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not Path(stats_file).exists():
        raise RuntimeError(f"sumo failed ({proc.returncode}):\n{proc.stderr[-4000:]}")

    out = parse_sumo_outputs(stats_file, log_file)
    if keep_dir is None:
        for p in (stats_file, log_file):
            try:
                os.remove(p)
            except OSError:
                pass
        try:
            os.rmdir(workdir)
        except OSError:
            pass
    return out


def format_table(rows: List[Dict], cols: Iterable[str], title: Optional[str] = None) -> str:
    cols = list(cols)
    cells = [[str(c) for c in cols]]
    for r in rows:
        line = []
        for c in cols:
            v = r.get(c, "")
            line.append(f"{v:.3f}" if isinstance(v, float) else str(v))
        cells.append(line)
    widths = [max(len(row[i]) for row in cells) for i in range(len(cols))]
    out = []
    if title:
        out.append(title)
    for i, row in enumerate(cells):
        out.append("  ".join(s.rjust(w) for s, w in zip(row, widths)))
        if i == 0:
            out.append("  ".join("-" * w for w in widths))
    return "\n".join(out)
