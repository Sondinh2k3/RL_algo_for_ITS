"""Cyclic max-pressure (MP) controller.

Ported from ``src/mp/controller.py`` of github.com/Toan1610/RL_For_ITS (itself
adapted from ``mp.zip``) and re-written for this project's environment:

* Same control mode as the AI and the fixed-time plan: every intersection keeps
  its cycle C_i and its transition (yellow / all-red) phases; at each cycle
  boundary MP re-distributes the green budget ``G_i = C_i − transitions`` over
  the actual green phases in proportion to their pressure.
* Green times are applied directly (``{"green_times": [...]}``), so MP works with
  any ``action_mode`` the environment was built for.
* Structure (movements, phases, detectors, downstream links) is derived from the
  SUMO program and ``.net.xml``: no hand-written per-network table, works for any
  intersection geometry (3/4/5 legs, any lane count, any phase plan).

Pressure (Varaiya 2013; edge-level form as in PressLight / the ported code)::

    x_e           = mean of the edge's E2 measure over the last cycle (window C_i)
    p(l→m)        = x_l − x_m                       movement pressure
    r(l→m)        = links(l→m) / links(l)           lane-share proxy of the turning ratio
    P_k           = Σ_{(l→m) green in k} s · r(l→m) · p(l→m),  clipped at 0
    g_k           = P_k / Σ P · G_i     (linear)   or softmax(P_k / mean P) · G_i (exponential)

then clipped to [min_green, max_green] and re-balanced to sum G_i (integer seconds).
Differences from the ported code: the downstream term is per movement
(``x_m`` of that movement's exit) instead of the turning-ratio-weighted mean over
all exits of ``l``, and the measure is aggregated over the cycle window.

Downstream measure ``x_m`` (``downstream``):

* ``detectors`` (default, deployable): E2 detectors of the downstream signalised
  approach reached from ``m`` within ``search_range_m`` (i.e. the camera of the
  next intersection); exits that leave the monitored network count as 0.
* ``sumo``: occupancy / queue of the first ``downstream_range_m`` metres after
  the exit, read from SUMO (ideal sensing — more information than the AI gets).
* ``none``: x_m = 0 (pure queue-proportional allocation).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from .base import Controller

DEFAULT_SAT_FLOW = 1800.0
VEH_SPACING_M = 7.5  # jam spacing used to turn halting counts into a queue fraction


@dataclass
class MaxPressureConfig:
    cycling: str = "linear"            # linear | exponential
    sat_flow: float = DEFAULT_SAT_FLOW  # veh/h/lane; a constant factor unless it differs per edge
    measure: str = "occupancy"         # occupancy | queue  (E2 history metric, both in [0, 1])
    downstream: str = "detectors"      # detectors | sumo | none
    search_range_m: float = 800.0      # detectors mode: max distance to a downstream detector edge
    downstream_range_m: float = 150.0  # sumo mode: length of the downstream stretch
    max_delta_green: Optional[int] = None  # cap |g_k(t) − g_k(t−1)| per cycle (None = off, as in the paper)
    debug: bool = False

    def __post_init__(self) -> None:
        if self.cycling not in ("linear", "exponential"):
            raise ValueError("cycling must be 'linear' or 'exponential'")
        if self.measure not in ("occupancy", "queue"):
            raise ValueError("measure must be 'occupancy' or 'queue'")
        if self.downstream not in ("detectors", "sumo", "none"):
            raise ValueError("downstream must be 'detectors', 'sumo' or 'none'")


@dataclass
class _TsStructure:
    """Static MP description of one intersection (the network does not change)."""
    phases: List[List[Tuple[str, str]]]          # actual green phase → movements (l, m)
    ratio: Dict[Tuple[str, str], float]          # r(l→m)
    in_detectors: Dict[str, List[str]]           # incoming edge → own E2 detectors
    down_detectors: Dict[str, List[Tuple[str, List[str]]]]  # exit edge → [(ts_id, dets)]
    down_edges: Dict[str, List[Tuple[str, float]]]          # exit edge → [(edge, length)]


def allocate_green(pressures: List[float], total_green: float, cycling: str = "linear") -> List[float]:
    """Split ``total_green`` over the phases in proportion to their pressure (ported core)."""
    n = len(pressures)
    if n == 0:
        return []
    p = [max(0.0, float(x)) for x in pressures]
    s = sum(p)
    if s <= 0:
        return [total_green / n] * n
    if cycling == "linear":
        return [x / s * total_green for x in p]
    mean = s / n
    e = [math.exp(x / mean) for x in p]
    se = sum(e)
    return [v / se * total_green for v in e]


class MaxPressureController(Controller):
    name = "max_pressure"

    def __init__(self, config: Optional[MaxPressureConfig] = None, **kwargs: Any) -> None:
        super().__init__()
        self.config = config or MaxPressureConfig(**kwargs)
        self._structures: Dict[str, _TsStructure] = {}
        self._net = None
        self.last_pressures: Dict[str, List[float]] = {}
        self.last_greens: Dict[str, List[int]] = {}

    # ------------------------------------------------------------------
    # Controller interface
    # ------------------------------------------------------------------

    def on_reset(self, env) -> None:
        super().on_reset(env)
        self.on_episode_start()
        sim = env.simulator
        for ts_id in sim.traffic_signals:
            if ts_id not in self._structures:
                self._structures[ts_id] = self._build_structure(sim, ts_id)
                if self.config.debug:
                    self._print_structure(ts_id)

    def __call__(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        if self.env is None:
            raise RuntimeError("MaxPressureController: on_reset(env) was not called")
        sim = self.env.simulator
        actions: Dict[str, Any] = {}
        for ts_id in obs:
            ts = sim.traffic_signals.get(ts_id)
            st = self._structures.get(ts_id)
            if ts is None or st is None:
                continue
            pressures = self._phase_pressures(sim, ts, st)
            raw = allocate_green(pressures, float(ts.total_green_time), self.config.cycling)
            greens = self._constrain(ts, raw, self.last_greens.get(ts_id))
            actions[ts_id] = {"green_times": greens}
            self.last_pressures[ts_id] = pressures
            self.last_greens[ts_id] = greens
            if self.config.debug:
                print(f"[MP] t={sim.get_sim_time():.0f} {ts_id[:24]} "
                      f"P={[round(x, 1) for x in pressures]} g={[round(g) for g in greens]}")
        return actions

    def on_episode_start(self) -> None:
        self.last_greens.clear()
        self.last_pressures.clear()

    def describe(self) -> Dict[str, Any]:
        return {"controller": self.name, **asdict(self.config)}

    def _constrain(self, ts, raw: List[float], prev: Optional[List[int]]) -> List[int]:
        """Integer greens in [min_green, max_green] summing to the cycle's green budget."""
        from src.environment.drl_algo.traffic_signal import _rebalance_to_total, scale_greens_to_total

        total = int(ts.total_green_time)
        min_g = int(ts.min_green)
        max_g = int(ts.max_green) if ts.max_green and ts.max_green > 0 else None
        greens = scale_greens_to_total(raw, total, min_g, max_g)
        d = self.config.max_delta_green
        if d and prev is not None and len(prev) == len(greens):
            limited = [int(np.clip(g, p - d, p + d)) for g, p in zip(greens, prev)]
            greens = _rebalance_to_total(np.asarray(limited), total, min_g, max_g).astype(int).tolist()
        return greens

    # ------------------------------------------------------------------
    # Pressure
    # ------------------------------------------------------------------

    def _phase_pressures(self, sim, ts, st: _TsStructure) -> List[float]:
        window = float(ts.delta_time)
        x_in: Dict[str, float] = {
            edge: self._detector_measure(ts, dets, window) for edge, dets in st.in_detectors.items()
        }
        x_out_cache: Dict[str, float] = {}

        def x_out(m: str) -> float:
            if m not in x_out_cache:
                x_out_cache[m] = self._downstream_measure(sim, st, m, window)
            return x_out_cache[m]

        sat = float(self.config.sat_flow)
        pressures = []
        for movements in st.phases:
            p = 0.0
            for (l, m) in movements:
                p += sat * st.ratio.get((l, m), 0.0) * (x_in.get(l, 0.0) - x_out(m))
            pressures.append(max(0.0, p))
        return pressures

    def _detector_measure(self, ts, dets: List[str], window: float) -> float:
        """Mean over ``dets`` of the cycle-window mean of the E2 history (fraction in [0, 1])."""
        hist_by_det = ts.detector_history.get(self.config.measure, {})
        vals = []
        for det in dets:
            hist = hist_by_det.get(det)
            if hist:
                vals.append(ts._history_mean(hist, 0.0, window))
        return float(np.mean(vals)) if vals else 0.0

    def _downstream_measure(self, sim, st: _TsStructure, m: str, window: float) -> float:
        mode = self.config.downstream
        if mode == "none":
            return 0.0
        if mode == "detectors":
            vals = []
            for ts_id, dets in st.down_detectors.get(m, []):
                other = sim.traffic_signals.get(ts_id)
                if other is not None:
                    vals.append(self._detector_measure(other, dets, window))
            return float(np.mean(vals)) if vals else 0.0
        # sumo: length-weighted measure over the downstream stretch (instantaneous)
        conn = sim.sumo
        num = den = 0.0
        for edge, length in st.down_edges.get(m, []):
            try:
                if self.config.measure == "occupancy":
                    v = conn.edge.getLastStepOccupancy(edge) / 100.0
                else:
                    lanes = max(1, conn.edge.getLaneNumber(edge))
                    v = conn.edge.getLastStepHaltingNumber(edge) * VEH_SPACING_M / max(length * lanes, 1.0)
            except Exception:
                continue
            num += min(1.0, max(0.0, v)) * length
            den += length
        return num / den if den > 0 else 0.0

    # ------------------------------------------------------------------
    # Structure (built once per intersection)
    # ------------------------------------------------------------------

    def _net_graph(self, sim):
        if self._net is None:
            import sumolib

            self._net = sumolib.net.readNet(sim.net_file, withInternal=False)
        return self._net

    @staticmethod
    def _edge_of_lane(lane_id: str) -> str:
        return lane_id.rsplit("_", 1)[0] if "_" in lane_id else lane_id

    def _build_structure(self, sim, ts_id: str) -> _TsStructure:
        ts = sim.traffic_signals[ts_id]
        links = sim.get_controlled_links(ts_id) or []
        logic = sim.get_traffic_light_program(ts_id)
        states = [getattr(p, "state", "") for p in getattr(logic, "phases", [])]
        green_idx = sim.ts_green_phase_indices.get(ts_id) or [
            i for i, s in enumerate(states) if any(c in s for c in "Gg")
        ]

        # Movements per actual green phase, and lane counts per movement.
        link_count: Dict[Tuple[str, str], int] = {}
        for conns in links:
            for conn in conns or []:
                if len(conn) >= 2 and conn[0] and conn[1]:
                    mv = (self._edge_of_lane(conn[0]), self._edge_of_lane(conn[1]))
                    link_count[mv] = link_count.get(mv, 0) + 1
        phases: List[List[Tuple[str, str]]] = []
        for k in green_idx:
            state = states[k] if 0 <= k < len(states) else ""
            served: Set[Tuple[str, str]] = set()
            for li, c in enumerate(state):
                if c in "Gg" and li < len(links):
                    for conn in links[li] or []:
                        if len(conn) >= 2 and conn[0] and conn[1]:
                            served.add((self._edge_of_lane(conn[0]), self._edge_of_lane(conn[1])))
            phases.append(sorted(served))
        if len(phases) != ts.num_green_phases:
            raise RuntimeError(
                f"[MP] {ts_id}: {len(phases)} green phases in the program, "
                f"TrafficSignal has {ts.num_green_phases}"
            )
        out_total: Dict[str, int] = {}
        for (l, _), n in link_count.items():
            out_total[l] = out_total.get(l, 0) + n
        ratio = {mv: n / out_total[mv[0]] for mv, n in link_count.items() if out_total.get(mv[0])}

        in_edges = sorted({l for (l, _) in link_count})
        exit_edges = sorted({m for (_, m) in link_count})
        in_detectors = self._incoming_detectors(sim, ts_id, ts, in_edges)
        all_in = self._all_incoming_detectors(sim)
        down_detectors: Dict[str, List[Tuple[str, List[str]]]] = {}
        down_edges: Dict[str, List[Tuple[str, float]]] = {}
        for m in exit_edges:
            if self.config.downstream == "detectors":
                down_detectors[m] = self._reach_detectors(sim, ts_id, m, all_in)
            elif self.config.downstream == "sumo":
                down_edges[m] = self._downstream_stretch(sim, m)
        return _TsStructure(phases, ratio, in_detectors, down_detectors, down_edges)

    def _incoming_detectors(self, sim, ts_id: str, ts, in_edges: List[str]) -> Dict[str, List[str]]:
        """Own E2 detectors per incoming edge: intersection_config first, else lane mapping."""
        result: Dict[str, List[str]] = {e: [] for e in in_edges}
        _, inter = sim._load_preprocessing_config()
        cfg = (inter or {}).get(ts_id) or {}
        dmap, dets_by_dir = cfg.get("direction_map") or {}, cfg.get("detectors_by_direction") or {}
        for d, edge in dmap.items():
            if edge in result:
                result[edge] = list((dets_by_dir.get(d) or {}).get("e2", []))
        assigned = {det for dets in result.values() for det in dets}
        if len(assigned) < len(ts.detectors_e2):
            # Fallback: detector lane → its edge, or the first incoming edge downstream of it.
            net = self._net_graph(sim)
            for det in ts.detectors_e2:
                if det in assigned:
                    continue
                edge = self._edge_of_lane(sim.get_detector_lane_id(det))
                target = edge if edge in result else self._first_reached(net, edge, set(result), 3)
                if target:
                    result[target].append(det)
        return result

    def _all_incoming_detectors(self, sim) -> Dict[str, Tuple[str, List[str]]]:
        """Every signalised incoming edge of the network → (ts_id, its E2 detectors)."""
        out: Dict[str, Tuple[str, List[str]]] = {}
        for tid, ts in sim.traffic_signals.items():
            links = sim.get_controlled_links(tid) or []
            in_edges = sorted({self._edge_of_lane(c[0]) for conns in links for c in (conns or []) if c and c[0]})
            for edge, dets in self._incoming_detectors(sim, tid, ts, in_edges).items():
                if dets:
                    out[edge] = (tid, dets)
        return out

    def _reach_detectors(self, sim, ts_id: str, exit_edge: str,
                         all_in: Dict[str, Tuple[str, List[str]]]) -> List[Tuple[str, List[str]]]:
        """Detector-equipped incoming edges of OTHER signals reached from ``exit_edge`` (BFS by distance)."""
        net = self._net_graph(sim)
        if not net.hasEdge(exit_edge):
            return []
        hits: List[Tuple[str, List[str]]] = []
        frontier = [(net.getEdge(exit_edge), 0.0)]
        seen: Set[str] = set()
        while frontier:
            frontier.sort(key=lambda t: t[1])
            edge, dist = frontier.pop(0)
            eid = edge.getID()
            if eid in seen or dist > self.config.search_range_m:
                continue
            seen.add(eid)
            if eid in all_in and all_in[eid][0] != ts_id:
                hits.append(all_in[eid])
                continue  # stop at the first signalised approach on this branch
            if edge.getToNode().getID() == ts_id:
                continue
            for nxt in edge.getOutgoing():
                frontier.append((nxt, dist + edge.getLength()))
        return hits

    def _downstream_stretch(self, sim, exit_edge: str) -> List[Tuple[str, float]]:
        """Edges covering the first ``downstream_range_m`` metres after ``exit_edge``'s start."""
        net = self._net_graph(sim)
        if not net.hasEdge(exit_edge):
            return []
        out: List[Tuple[str, float]] = []
        frontier = [(net.getEdge(exit_edge), 0.0)]
        seen: Set[str] = set()
        while frontier:
            edge, dist = frontier.pop(0)
            if edge.getID() in seen or dist >= self.config.downstream_range_m:
                continue
            seen.add(edge.getID())
            length = float(edge.getLength())
            out.append((edge.getID(), min(length, self.config.downstream_range_m - dist)))
            for nxt in edge.getOutgoing():
                frontier.append((nxt, dist + length))
        return out

    @staticmethod
    def _first_reached(net, start: str, targets: Set[str], depth: int) -> Optional[str]:
        if not net.hasEdge(start):
            return None
        level = [net.getEdge(start)]
        for _ in range(depth):
            nxt = []
            for e in level:
                for o in e.getOutgoing():
                    if o.getID() in targets:
                        return o.getID()
                    nxt.append(o)
            level = nxt
        return None

    def _print_structure(self, ts_id: str) -> None:
        st = self._structures[ts_id]
        print(f"[MP] {ts_id}: {len(st.phases)} green phases")
        for k, mvs in enumerate(st.phases):
            print(f"   phase {k}: {len(mvs)} movements {mvs}")
        for e, dets in st.in_detectors.items():
            print(f"   in  {e}: {dets}")
        for m, hits in st.down_detectors.items():
            print(f"   out {m}: {[(t[:16], d) for t, d in hits]}")
        for m, edges in st.down_edges.items():
            print(f"   out {m}: {len(edges)} edges")
