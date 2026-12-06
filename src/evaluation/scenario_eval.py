"""Per-scenario evaluation shared by training (periodic validation), eval and baseline.

* :func:`run_validation` – called from ``DiagnosticCallback.on_train_result`` every
  ``val_every`` iterations. Each (validation scenario, SUMO seed) pair runs **exactly
  once**: job *j* is assigned to training env-runner ``j mod k`` (they are idle between
  iterations and hold the current weights), which runs it deterministically
  (``explore=False``) at the native cycles, the evaluation warm-up and without
  gridlock truncation, in a dedicated validation env. Seeds: the manifest's
  ``ft_by_seed`` (v2: 2 seeds; v1: the single ``ft_sumo_seed``). Per job
  ``gain = (R_ai − R_ft) / |R_ft|`` with ``R_ft`` of that seed; a scenario's gain is
  the mean over its seeds and ``val_gain_vs_ft_mean`` the mean over **regimes** of
  the mean over the scenarios of each regime (every regime weighs the same).

* :func:`evaluate_grid` – full grid ``scenario × cycle set × SUMO seed`` for
  ``scripts/eval_mgmq_ppo.py`` and ``tools/eval_baseline_reward.py``; both write
  the same CSV columns (:data:`CSV_FIELDS`) so ``tools/compare_evals.py`` can join them.
"""

from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import json
import os
import tempfile
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from src.config.config_loader import REGIMES, resolve_val_seeds

VAL_GAIN_CLIP_DEFAULT = 0.5

BASELINE_ENV_FINGERPRINT_KEYS = (
    "net_file",
    "num_seconds",
    "max_green",
    "min_green",
    "yellow_time",
    "time_to_teleport",
    "additional_sumo_cmd",
    "reward_fn",
    "reward_weights",
    "use_phase_standardizer",
    "action_mode",
    "green_time_step",
    "cycle_config",
    "per_ts_constraints",
    "green_time_norm",
    "aggregation",
    "compat_legacy",
    "init_green",
    "fixed_plan",
    "warmup",
    "warmup_mode",
    "gridlock_truncate",
)

CSV_FIELDS = [
    "policy", "split", "scenario_id", "family", "regime_actual", "rho", "level", "profile", "spatial", "skew", "cycles",
    "sumo_seed", "episode", "num_seconds", "steps", "rtw", "raw_reward", "mean_waiting_s", "mean_queue",
    "throughput", "mean_travel_time_s", "mean_time_loss_s", "trip_waiting_s", "teleports",
    "jam_teleports", "collisions", "insertion_ratio", "backlog", "ft_raw_reward_tw",
]


# ============================================================================
# Episode runner
# ============================================================================

def run_episode(
    env,
    act_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
    sumo_seed: Optional[int] = None,
    scenario_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Run one episode of a ``SumoMultiAgentEnv``; return per-episode metrics.

    ``act_fn(obs_dict) -> action_dict`` (``{}`` for the fixed-time baseline).
    """
    options = {"scenario_id": scenario_id} if scenario_id else None
    obs, info = env.reset(seed=sumo_seed, options=options)
    waits, queues = [], []
    steps, last_info = 0, {}
    while True:
        actions = act_fn(obs) if obs else {}
        obs, _, terms, truncs, info = env.step(actions)
        steps += 1
        sample = next((v for v in info.values() if isinstance(v, dict)), {})
        if "system_mean_waiting_time" in sample:
            waits.append(float(sample["system_mean_waiting_time"]))
        if "system_total_stopped" in sample:
            queues.append(float(sample["system_total_stopped"]))
        last_info = sample
        if truncs.get("__all__") or terms.get("__all__"):
            break
    n_agents = max(len(env.ts_ids), 1)
    sim = env.simulator
    return {
        "steps": steps,
        "rtw": float(env._episode_raw_reward_tw) / max(env.num_seconds, 1) / n_agents,
        "raw_reward": float(env._episode_raw_reward),
        "mean_waiting_s": float(np.mean(waits)) if waits else None,
        "mean_queue": float(np.mean(queues)) if queues else None,
        "throughput": int(last_info.get("system_total_arrived", getattr(sim, "num_arrived_vehicles", 0))),
        "teleports": int(getattr(sim, "num_teleported_vehicles", 0)),
        "cycles": dict(env.get_cycle_times()),
    }


# ============================================================================
# Actions on an RLlib (old API stack) env-runner / policy
# ============================================================================

def _obs_transform(policy) -> Callable[[Any], np.ndarray]:
    """Flatten an env observation the way the RolloutWorker's preprocessor does."""
    from ray.rllib.models.preprocessors import get_preprocessor

    orig = getattr(policy.observation_space, "original_space", None)
    if orig is None:
        return lambda o: o
    pp = get_preprocessor(orig)(orig)
    return pp.transform


def make_policy_act_fn(policy) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """Deterministic (explore=False) batched actions for every agent of a multi-agent obs."""
    from ray.rllib.utils.spaces.space_utils import clip_action, unsquash_action

    transform = _obs_transform(policy)
    normalize = bool(policy.config.get("normalize_actions", False))
    clip = bool(policy.config.get("clip_actions", False))
    space = getattr(policy, "action_space_struct", policy.action_space)

    def act(obs: Dict[str, Any]) -> Dict[str, Any]:
        ids = list(obs)
        if not ids:
            return {}
        batch = np.stack([transform(obs[a]) for a in ids])
        actions, _, _ = policy.compute_actions(batch, explore=False)
        out = {}
        for i, a in enumerate(ids):
            act_i = actions[i]
            if normalize:
                act_i = unsquash_action(act_i, space)
            elif clip:
                act_i = clip_action(act_i, space)
            out[a] = act_i
        return out

    return act


# ============================================================================
# Periodic validation during training (fixed pool, baseline cache, rotating val)
# ============================================================================

def clip_gain(r_ai: Any, r_base: Any, clip_val: Optional[float] = VAL_GAIN_CLIP_DEFAULT) -> Optional[float]:
    """Compute ``(R_ai - R_base) / |R_base|`` clipped to ``[-clip_val, +clip_val]``."""
    if r_ai is None or r_base is None:
        return None
    try:
        a = float(r_ai)
        b = float(r_base)
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(a) and np.isfinite(b)) or abs(b) <= 1e-12:
        return None
    g = (a - b) / abs(b)
    if clip_val is not None and float(clip_val) > 0:
        c = float(clip_val)
        g = float(np.clip(g, -c, c))
    return float(g)


def make_zero_action_act_fn(action_mode: str = "discrete_adjustment", num_phases: int = 8,
                            num_discrete_actions: int = 7) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """Zero-action policy: delta = 0 on every phase (index ``num_discrete_actions // 2``).

    For ``ratio`` / ``cycle_level_continuous``, returns an equal-split ratio vector.
    """
    keep_idx = int(num_discrete_actions) // 2
    if action_mode == "discrete_adjustment":
        zero_vec = np.full(num_phases, keep_idx, dtype=int)
    else:
        zero_vec = np.full(num_phases, 1.0 / max(num_phases, 1), dtype=np.float32)

    def act(obs: Dict[str, Any]) -> Dict[str, Any]:
        return {agent_id: zero_vec.copy() for agent_id in obs}

    return act


def build_val_env_config(env_config: Dict[str, Any], val_pool: List[Dict[str, Any]],
                         scenario_cfg: Dict[str, Any],
                         use_manifest_num_seconds: bool = False) -> Dict[str, Any]:
    """Training env_config → validation env: val pool, native cycles, fixed seed, raw rewards.

    When ``use_manifest_num_seconds=True`` (legacy mode), forces ``num_seconds`` to
    the manifest's ``ft_reward_config.num_seconds``. In rotating/full mode, keeps
    ``env_config['num_seconds']`` so baselines and validation match the training env.
    """
    from src.config import build_cycle_override, load_scenario_manifest

    cfg = dict(env_config)
    if use_manifest_num_seconds:
        ft_sig = load_scenario_manifest(scenario_cfg["manifest"]).get("ft_reward_config") or {}
        if ft_sig.get("num_seconds"):
            cfg["num_seconds"] = int(ft_sig["num_seconds"])
    cfg.update({
        "scenario_pool": val_pool,
        "scenario_cfg": {**scenario_cfg, "sampling": "round_robin", "include_base_prob": 0.0,
                         "base_scenario": None, "sumo_seed_mode": "fixed", "log": False},
        # Same conditions as the fixed-time reference: evaluation warm-up, full episodes.
        "warmup_mode": "eval",
        "gridlock_truncate": {"enabled": False},
        "cycle_config": build_cycle_override(env_config.get("cycle_config"), "native"),
        "normalize_reward": False,
        "normalizer_state_file": None,
        "use_gui": False,
        "render_mode": None,
        "out_csv_name": None,
    })
    return cfg


def assign_scenarios(n_scenarios: int, worker_ids: Sequence[int]) -> Dict[int, List[int]]:
    """Job *j* → ``worker_ids[j mod k]``: every job exactly once."""
    out: Dict[int, List[int]] = {w: [] for w in worker_ids}
    for j in range(n_scenarios):
        out[worker_ids[j % len(worker_ids)]].append(j)
    return out


def validation_jobs(pool: List[Dict[str, Any]], seeds: Optional[Sequence[int]] = None) -> List[Dict[str, Any]]:
    """Legacy job builder: ``[{scenario, seed, ft}]`` using manifest ``ft_by_seed``."""
    jobs = []
    for sc in pool:
        meta = sc.get("meta") or {}
        by_seed = {int(x["seed"]): x.get("rtw") for x in (meta.get("ft_by_seed") or []) if x.get("seed") is not None}
        if not by_seed and meta.get("ft_raw_reward_tw") is not None:
            by_seed = {int(meta.get("ft_sumo_seed") if meta.get("ft_sumo_seed") is not None else 42):
                       meta["ft_raw_reward_tw"]}
        use = [int(s) for s in seeds] if seeds else sorted(by_seed)
        for s in use:
            if s not in by_seed:
                raise ValueError(f"validation seed {s} has no fixed-time reward for scenario {sc['id']}")
            jobs.append({
                "scenario": sc,
                "scenario_id": sc["id"],
                "regime": meta.get("regime_actual") or "unknown",
                "seed": s,
                "ft": by_seed[s],
                "zero": None,
            })
    return jobs


def build_fixed_val_jobs(pool: List[Dict[str, Any]], seeds: Any) -> List[Dict[str, Any]]:
    """Build the fixed validation job pool: ``len(pool) × len(seeds)`` deterministic jobs."""
    seed_list = resolve_val_seeds(seeds)
    jobs: List[Dict[str, Any]] = []
    for sc in pool:
        meta = sc.get("meta") or {}
        regime = meta.get("regime_actual") or "unknown"
        for s in seed_list:
            jobs.append({
                "scenario": sc,
                "scenario_id": sc["id"],
                "regime": regime,
                "seed": int(s),
            })
    return jobs


def extract_baseline_env_fingerprint(val_env_config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract canonical subset of ``val_env_config`` that affects simulation/reward outcomes."""
    fp: Dict[str, Any] = {}
    for key in BASELINE_ENV_FINGERPRINT_KEYS:
        if key not in val_env_config:
            continue
        val = val_env_config[key]
        if key == "net_file" and val is not None:
            fp[key] = Path(str(val)).name
        else:
            fp[key] = val
    return fp


def compute_baseline_cache_key(val_env_config: Dict[str, Any], jobs: List[Dict[str, Any]]) -> str:
    """Deterministic SHA-256 hash of ``(relevant env_config + job list)``."""
    fingerprint = extract_baseline_env_fingerprint(val_env_config)
    canonical_jobs = sorted(
        (
            str(j.get("scenario_id") or j["scenario"]["id"]),
            int(j["seed"]),
            [Path(str(f)).name for f in ((j.get("scenario") or {}).get("files") or [])],
        )
        for j in jobs
    )
    payload = {
        "version": 1,
        "env": fingerprint,
        "jobs": canonical_jobs,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def baseline_cache_path(network_dir: Union[str, Path], cache_key: str) -> Path:
    """Path to the baseline cache JSON file inside ``network/<net>/``."""
    return Path(network_dir) / f"val_baseline_cache_{cache_key[:16]}.json"


def load_baseline_cache(
    cache_path: Path,
    expected_key: str,
    jobs: List[Dict[str, Any]],
) -> Optional[Dict[Tuple[str, int], Dict[str, float]]]:
    """Load and verify cached fixed-time & zero-action baselines; return None on miss/mismatch."""
    if not cache_path.exists():
        return None
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None
    if data.get("cache_key") != expected_key:
        return None
    raw_entries = data.get("baselines")
    if not isinstance(raw_entries, dict):
        return None
    out: Dict[Tuple[str, int], Dict[str, float]] = {}
    for j in jobs:
        sid = str(j.get("scenario_id") or j["scenario"]["id"])
        seed = int(j["seed"])
        entry = raw_entries.get(f"{sid}|{seed}")
        if not isinstance(entry, dict):
            return None
        r_ft = entry.get("r_ft")
        r_zero = entry.get("r_zero")
        if r_ft is None or r_zero is None:
            return None
        if not (np.isfinite(float(r_ft)) and np.isfinite(float(r_zero))):
            return None
        out[(sid, seed)] = {"r_ft": float(r_ft), "r_zero": float(r_zero)}
    return out


def save_baseline_cache(
    cache_path: Path,
    cache_key: str,
    fingerprint: Dict[str, Any],
    baselines: Dict[Tuple[str, int], Dict[str, float]],
) -> None:
    """Atomically save baseline cache JSON."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = {
        f"{sid}|{seed}": {"r_ft": float(v["r_ft"]), "r_zero": float(v["r_zero"])}
        for (sid, seed), v in sorted(baselines.items())
    }
    payload = {
        "version": 1,
        "cache_key": cache_key,
        "created_at": datetime.now().isoformat(),
        "num_jobs": len(serialized),
        "env_fingerprint": fingerprint,
        "baselines": serialized,
    }
    tmp_path = cache_path.with_suffix(cache_path.suffix + f".tmp.{os.getpid()}")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    os.replace(tmp_path, cache_path)


def _run_baseline_subset(
    mine: List[Dict[str, Any]],
    env_config: Dict[str, Any],
    worker_idx: int,
) -> List[Dict[str, Any]]:
    """Run both fixed-time and zero-action baselines on ``mine`` jobs inside one worker."""
    if not mine:
        return []
    from src.environment.rllib_utils import SumoMultiAgentEnv

    ft_cfg = {**env_config, "fixed_ts": True, "worker_index": worker_idx, "vector_index": 0}
    zero_cfg = {**env_config, "fixed_ts": False, "worker_index": worker_idx, "vector_index": 1}
    zero_act = make_zero_action_act_fn(
        action_mode=str(env_config.get("action_mode", "discrete_adjustment")),
    )
    ft_env = SumoMultiAgentEnv(**ft_cfg)
    ft_env.simulator.log_cycles = False
    zero_env = SumoMultiAgentEnv(**zero_cfg)
    zero_env.simulator.log_cycles = False
    rows: List[Dict[str, Any]] = []
    try:
        for job in mine:
            sid = str(job.get("scenario_id") or job["scenario"]["id"])
            seed = int(job["seed"])
            res_ft = run_episode(ft_env, lambda obs: {}, sumo_seed=seed, scenario_id=sid)
            res_zero = run_episode(zero_env, zero_act, sumo_seed=seed, scenario_id=sid)
            rows.append({
                "scenario_id": sid,
                "seed": seed,
                "r_ft": float(res_ft["rtw"]),
                "r_zero": float(res_zero["rtw"]),
            })
    finally:
        try:
            ft_env.close()
        except Exception:
            pass
        try:
            zero_env.close()
        except Exception:
            pass
    return rows


def _baseline_worker_fn(
    jobs: List[Dict[str, Any]],
    env_config: Dict[str, Any],
    assignment: Dict[int, List[int]],
):
    """Function executed on each RLlib env-runner to compute baseline cache entries."""

    def fn(worker):
        idx = int(getattr(worker, "worker_index", 0) or 0)
        mine = [jobs[j] for j in assignment.get(idx, [])]
        return _run_baseline_subset(mine, env_config, idx)

    return fn


def _baseline_process_worker(args: Tuple[List[Dict[str, Any]], Dict[str, Any], int]) -> List[Dict[str, Any]]:
    """Top-level picklable worker for ``ProcessPoolExecutor`` outside Ray."""
    mine, env_config, worker_idx = args
    return _run_baseline_subset(mine, env_config, worker_idx)


def ensure_val_baselines(
    val_env_config: Dict[str, Any],
    jobs: List[Dict[str, Any]],
    network_dir: Union[str, Path],
    algorithm=None,
    workers: Optional[int] = None,
) -> Tuple[Dict[Tuple[str, int], Dict[str, float]], float, bool, Path]:
    """Load cached fixed-time & zero-action baselines, or compute them in parallel and cache.

    Returns ``(baselines_dict, elapsed_seconds, cache_hit, cache_path)``.
    """
    cache_key = compute_baseline_cache_key(val_env_config, jobs)
    cpath = baseline_cache_path(network_dir, cache_key)
    cached = load_baseline_cache(cpath, cache_key, jobs)
    if cached is not None:
        print(f"✓ [val_baseline] Cache hit: {cpath.name} ({len(cached)} jobs)")
        return cached, 0.0, True, cpath

    print(f"⏳ [val_baseline] Cache miss ({cpath.name}); running fixed-time & zero-action on {len(jobs)} jobs...")
    t0 = time.perf_counter()
    rows: List[Dict[str, Any]] = []
    group = None
    if algorithm is not None:
        group = getattr(algorithm, "env_runner_group", None) or getattr(algorithm, "workers", None)

    if group is not None:
        healthy = sorted(group.healthy_env_runner_ids())
        k = min(len(healthy), int(workers or len(healthy) or 0), len(jobs))
        if k == 0:
            fn = _baseline_worker_fn(jobs, val_env_config, assign_scenarios(len(jobs), [0]))
            rows = fn(group.local_env_runner)
        else:
            ids = healthy[:k]
            fn = _baseline_worker_fn(jobs, val_env_config, assign_scenarios(len(jobs), ids))
            results = group.foreach_env_runner(fn, local_env_runner=False, remote_worker_ids=ids)
            rows = [r for res in results for r in (res or [])]
    else:
        n_proc = int(workers or max(1, min(os.cpu_count() or 1, 8)))
        n_proc = min(n_proc, len(jobs))
        if n_proc <= 1:
            rows = _run_baseline_subset(jobs, val_env_config, 0)
        else:
            wids = list(range(n_proc))
            assignment = assign_scenarios(len(jobs), wids)
            tasks = [([jobs[j] for j in assignment[w]], val_env_config, w) for w in wids if assignment[w]]
            with concurrent.futures.ProcessPoolExecutor(max_workers=len(tasks)) as ex:
                for res in ex.map(_baseline_process_worker, tasks):
                    rows.extend(res)

    baselines: Dict[Tuple[str, int], Dict[str, float]] = {}
    for r in rows:
        baselines[(str(r["scenario_id"]), int(r["seed"]))] = {
            "r_ft": float(r["r_ft"]),
            "r_zero": float(r["r_zero"]),
        }
    if len(baselines) != len(jobs):
        raise RuntimeError(f"Baseline computation incomplete: got {len(baselines)}/{len(jobs)} jobs")
    fingerprint = extract_baseline_env_fingerprint(val_env_config)
    save_baseline_cache(cpath, cache_key, fingerprint, baselines)
    elapsed = time.perf_counter() - t0
    print(f"✓ [val_baseline] Saved cache to {cpath} ({len(baselines)} jobs in {elapsed:.1f}s)")
    return baselines, elapsed, False, cpath


def sample_rotating_jobs(
    all_jobs: List[Dict[str, Any]],
    runs_per_eval: int,
    rng_seed: int,
    eval_index: int,
    regimes: Sequence[str] = REGIMES,
) -> List[Dict[str, Any]]:
    """Deterministically draw ``runs_per_eval`` stratified jobs (equal per regime) from ``all_jobs``.

    Reproducible for a given ``(rng_seed, eval_index)``.
    """
    if not all_jobs or runs_per_eval <= 0:
        return []
    if runs_per_eval >= len(all_jobs):
        return list(all_jobs)

    by_regime: Dict[str, List[Dict[str, Any]]] = {}
    for j in all_jobs:
        reg = str(j.get("regime") or ((j.get("scenario") or {}).get("meta") or {}).get("regime_actual") or "unknown")
        by_regime.setdefault(reg, []).append(j)

    ordered_regimes = [r for r in regimes if r in by_regime]
    for r in sorted(by_regime):
        if r not in ordered_regimes:
            ordered_regimes.append(r)

    for r in ordered_regimes:
        by_regime[r].sort(key=lambda j: (str(j.get("scenario_id") or j["scenario"]["id"]), int(j["seed"])))

    n_reg = len(ordered_regimes)
    base_q = runs_per_eval // n_reg
    rem = runs_per_eval % n_reg
    quotas = {r: base_q + (1 if i < rem else 0) for i, r in enumerate(ordered_regimes)}

    # Cap by available jobs and redistribute any shortfall to regimes with spare capacity.
    shortfall = 0
    for r in ordered_regimes:
        cap = len(by_regime[r])
        if quotas[r] > cap:
            shortfall += quotas[r] - cap
            quotas[r] = cap
    while shortfall > 0:
        progressed = False
        for r in ordered_regimes:
            if shortfall <= 0:
                break
            if quotas[r] < len(by_regime[r]):
                quotas[r] += 1
                shortfall -= 1
                progressed = True
        if not progressed:
            break

    rng = np.random.default_rng(np.random.SeedSequence([int(rng_seed), int(eval_index)]))
    selected: List[Dict[str, Any]] = []
    for r in ordered_regimes:
        pool_r = by_regime[r]
        q = quotas[r]
        if q <= 0:
            continue
        idxs = rng.choice(len(pool_r), size=q, replace=False)
        for idx in sorted(int(i) for i in idxs):
            selected.append(pool_r[idx])
    return selected


def _val_worker_fn(
    jobs: List[Dict[str, Any]],
    env_config: Dict[str, Any],
    assignment: Dict[int, List[int]],
    policy_id: str = "default_policy",
    gain_clip: Optional[float] = VAL_GAIN_CLIP_DEFAULT,
):
    """Function executed on each env-runner: run the validation jobs assigned to it."""

    def fn(worker):
        from src.environment.rllib_utils import SumoMultiAgentEnv

        idx = int(getattr(worker, "worker_index", 0) or 0)
        mine = [jobs[j] for j in assignment.get(idx, [])]
        if not mine:
            return []
        env = getattr(worker, "_mgmq_val_env", None)
        if env is None:
            env = SumoMultiAgentEnv(**{**env_config, "worker_index": idx, "vector_index": 0})
            env.simulator.log_cycles = False
            worker._mgmq_val_env = env
        act = make_policy_act_fn(worker.get_policy(policy_id))
        rows = []
        for job in mine:
            sc = job["scenario"]
            sid = str(job.get("scenario_id") or sc["id"])
            seed = int(job["seed"])
            r_ft = job.get("r_ft", job.get("ft"))
            r_zero = job.get("r_zero", job.get("zero"))
            meta = sc.get("meta") or {}
            regime = job.get("regime") or meta.get("regime_actual") or "unknown"
            t0 = time.time()
            res = run_episode(env, act, sumo_seed=seed, scenario_id=sid)
            r_ai = float(res["rtw"])
            gain = clip_gain(r_ai, r_ft, gain_clip)
            gain_vs_zero = clip_gain(r_ai, r_zero, gain_clip)
            rows.append({
                "scenario_id": sid,
                "id": sid,
                "seed": seed,
                "family": sc.get("family"),
                "level": meta.get("level"),
                "level_name": meta.get("level_name"),
                "regime": regime,
                "rho": meta.get("rho"),
                "profile": meta.get("profile"),
                "spatial": meta.get("spatial"),
                "R_ai": r_ai,
                "R_ft": float(r_ft) if r_ft is not None else None,
                "R_zero": float(r_zero) if r_zero is not None else None,
                "rtw": r_ai,
                "ft_raw_reward_tw": float(r_ft) if r_ft is not None else None,
                "gain": gain,
                "gain_vs_zero": gain_vs_zero,
                "teleports": res["teleports"],
                "mean_waiting_s": res["mean_waiting_s"],
                "worker": idx,
                "seconds": time.time() - t0,
            })
        return rows

    return fn


def summarize_val_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute regime-balanced mean gain (vs FT and vs zero-action) and win rate over ``rows``."""
    by_regime: Dict[str, List[float]] = defaultdict(list)
    zero_by_regime: Dict[str, List[float]] = defaultdict(list)
    all_gains: List[float] = []
    all_zero_gains: List[float] = []
    rtws: List[float] = []
    sc_ids = set()

    for r in rows:
        reg = str(r.get("regime") or "unknown")
        sid = r.get("scenario_id") or r.get("id")
        if sid is not None:
            sc_ids.add(str(sid))
        r_ai = r.get("R_ai", r.get("rtw"))
        if r_ai is not None and np.isfinite(float(r_ai)):
            rtws.append(float(r_ai))
        g = r.get("gain")
        if g is not None and np.isfinite(float(g)):
            gf = float(g)
            by_regime[reg].append(gf)
            all_gains.append(gf)
        gz = r.get("gain_vs_zero")
        if gz is not None and np.isfinite(float(gz)):
            gzf = float(gz)
            zero_by_regime[reg].append(gzf)
            all_zero_gains.append(gzf)

    regime_means = {k: float(np.mean(v)) for k, v in by_regime.items() if v}
    regime_win_rates = {k: float(np.mean([x > 0 for x in v])) for k, v in by_regime.items() if v}
    regime_counts = {k: len(v) for k, v in by_regime.items() if v}
    zero_regime_means = {k: float(np.mean(v)) for k, v in zero_by_regime.items() if v}

    return {
        "gain_mean": float(np.mean(list(regime_means.values()))) if regime_means else float("nan"),
        "gain_run_mean": float(np.mean(all_gains)) if all_gains else float("nan"),
        "gain_median": float(np.median(all_gains)) if all_gains else float("nan"),
        "gain_min": float(np.min(all_gains)) if all_gains else float("nan"),
        "win_rate": float(np.mean([g > 0 for g in all_gains])) if all_gains else float("nan"),
        "gain_vs_zero_mean": float(np.mean(list(zero_regime_means.values()))) if zero_regime_means else float("nan"),
        "rtw_mean": float(np.mean(rtws)) if rtws else float("nan"),
        "regime_means": regime_means,
        "regime_win_rates": regime_win_rates,
        "regime_counts": regime_counts,
        "zero_regime_means": zero_regime_means,
        "num_scenarios": len(sc_ids),
        "num_runs": len(rows),
    }


def compute_rolling_val_summary(
    eval_history: Sequence[List[Dict[str, Any]]],
    window: int = 3,
) -> Dict[str, Any]:
    """Pool the last ``window`` eval batches and compute rolling ``selection_score`` & diagnostics."""
    w = max(1, int(window))
    recent = list(eval_history[-w:]) if eval_history else []
    current_rows = recent[-1] if recent else []
    pooled_rows = [r for batch in recent for r in batch]

    cur = summarize_val_rows(current_rows)
    pooled = summarize_val_rows(pooled_rows)

    summary: Dict[str, Any] = {
        "val_rtw_mean": cur["rtw_mean"],
        "val_gain_vs_ft_current": cur["gain_mean"],
        "val_gain_vs_ft_mean": pooled["gain_mean"],
        "val_gain_vs_ft_scenario_mean": pooled["gain_run_mean"],
        "val_gain_vs_ft_median": pooled["gain_median"],
        "val_gain_vs_ft_min": pooled["gain_min"],
        "val_win_rate": pooled["win_rate"],
        "val_win_rate_current": cur["win_rate"],
        "val_gain_vs_zero_action": pooled["gain_vs_zero_mean"],
        "val_gain_vs_zero_action_current": cur["gain_vs_zero_mean"],
        "val_num_scenarios": cur["num_scenarios"],
        "val_num_runs": cur["num_runs"],
        "val_window_runs": pooled["num_runs"],
        "val_window_evals": len(recent),
        "val_window_size": w,
    }
    for reg, v in sorted(pooled["regime_means"].items()):
        summary[f"val_gain/regime={reg}"] = v
        summary[f"val_win_rate/regime={reg}"] = pooled["regime_win_rates"][reg]
        summary[f"val_n/regime={reg}"] = pooled["regime_counts"][reg]
    for reg, v in sorted(cur["regime_means"].items()):
        summary[f"val_gain_current/regime={reg}"] = v
    return summary


def summarize_validation(rows: List[Dict[str, Any]], n_jobs: int) -> Dict[str, Any]:
    """Legacy summary: scenario gain = mean over its seeds; ``val_gain_vs_ft_mean`` = mean over regimes."""
    per_sc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        per_sc[r.get("scenario_id") or r["id"]].append(r)
    sc_gain, sc_regime = {}, {}
    for sid, rs in per_sc.items():
        gs = [r["gain"] for r in rs if r["gain"] is not None]
        if gs:
            sc_gain[sid] = float(np.mean(gs))
            sc_regime[sid] = rs[0].get("regime") or "unknown"
    by_regime: Dict[str, List[float]] = defaultdict(list)
    for sid, g in sc_gain.items():
        by_regime[sc_regime[sid]].append(g)
    regime_means = {k: float(np.mean(v)) for k, v in by_regime.items()}
    gains = list(sc_gain.values())
    summary = {
        "val_rtw_mean": float(np.mean([r.get("R_ai", r["rtw"]) for r in rows])) if rows else float("nan"),
        # Mean over regimes of the per-regime mean (every regime weighs the same).
        "val_gain_vs_ft_mean": float(np.mean(list(regime_means.values()))) if regime_means else float("nan"),
        "val_gain_vs_ft_scenario_mean": float(np.mean(gains)) if gains else float("nan"),
        "val_gain_vs_ft_median": float(np.median(gains)) if gains else float("nan"),
        "val_gain_vs_ft_min": float(np.min(gains)) if gains else float("nan"),
        "val_win_rate": float(np.mean([g > 0 for g in gains])) if gains else float("nan"),
        "val_num_scenarios": len(per_sc),
        "val_num_runs": len(rows),
        "val_complete": float(len(rows) == n_jobs),
    }
    for reg, v in sorted(regime_means.items()):
        summary[f"val_gain/regime={reg}"] = v
        summary[f"val_win_rate/regime={reg}"] = float(np.mean([g > 0 for g in by_regime[reg]]))
        summary[f"val_n/regime={reg}"] = len(by_regime[reg])
    by_level = defaultdict(list)
    for r in rows:
        if r["gain"] is not None and (r.get("level_name") or r.get("rho") is None):
            by_level[r.get("level_name") or f"L{int(round(float(r.get('level') or 1.0) * 100)):03d}"].append(r["gain"])
    for lv, gs in sorted(by_level.items()):
        summary[f"val_gain/level={lv}"] = float(np.mean(gs))
    return summary


def run_validation(algorithm, val_cfg: Dict[str, Any], eval_index: int = 0) -> Dict[str, Any]:
    """Run periodic validation (rotating | full | legacy) with the current policy."""
    mode = str(val_cfg.get("mode") or "legacy")
    group = getattr(algorithm, "env_runner_group", None) or getattr(algorithm, "workers", None)
    healthy = sorted(group.healthy_env_runner_ids()) if group is not None else []

    if mode == "legacy":
        jobs = validation_jobs(val_cfg["pool"], val_cfg.get("seeds"))
        k = min(len(healthy), int(val_cfg.get("workers") or len(healthy) or 0), len(jobs))
        t0 = time.perf_counter()
        if k == 0:
            fn = _val_worker_fn(jobs, val_cfg["env_config"], assign_scenarios(len(jobs), [0]), gain_clip=None)
            rows = fn(group.local_env_runner)
        else:
            ids = healthy[:k]
            fn = _val_worker_fn(jobs, val_cfg["env_config"], assign_scenarios(len(jobs), ids), gain_clip=None)
            results = group.foreach_env_runner(fn, local_env_runner=False, remote_worker_ids=ids)
            rows = [r for res in results for r in (res or [])]
        summary = summarize_validation(rows, len(jobs))
        summary["val_seconds"] = time.perf_counter() - t0
        summary["val_baseline_seconds"] = 0.0
        summary["val_mode"] = "legacy"
        summary["_rows"] = rows
        return summary

    # Rotating or full mode: fixed stratified pool × fixed seeds + cached baselines.
    all_jobs = build_fixed_val_jobs(val_cfg["pool"], val_cfg.get("seeds"))
    baselines = getattr(algorithm, "_mgmq_val_baselines", None)
    baseline_seconds = 0.0
    baseline_cache_hit = True
    if baselines is None:
        baselines, baseline_seconds, baseline_cache_hit, _ = ensure_val_baselines(
            val_cfg["env_config"],
            all_jobs,
            val_cfg["network_dir"],
            algorithm=algorithm,
            workers=val_cfg.get("workers"),
        )
        if algorithm is not None:
            algorithm._mgmq_val_baselines = baselines

    if mode == "rotating":
        jobs = sample_rotating_jobs(
            all_jobs,
            runs_per_eval=int(val_cfg.get("runs_per_eval", 16)),
            rng_seed=int(val_cfg.get("rng_seed", 42)),
            eval_index=int(eval_index),
        )
    elif mode == "full":
        jobs = list(all_jobs)
    else:
        raise ValueError(f"Unknown val mode: {mode!r}")

    enriched_jobs: List[Dict[str, Any]] = []
    for j in jobs:
        sid = str(j["scenario_id"])
        seed = int(j["seed"])
        b = baselines[(sid, seed)]
        enriched_jobs.append({**j, "r_ft": b["r_ft"], "r_zero": b["r_zero"]})

    gain_clip = val_cfg.get("gain_clip", VAL_GAIN_CLIP_DEFAULT)
    k = min(len(healthy), int(val_cfg.get("workers") or len(healthy) or 0), len(enriched_jobs))
    t0 = time.perf_counter()
    if k == 0:
        fn = _val_worker_fn(enriched_jobs, val_cfg["env_config"], assign_scenarios(len(enriched_jobs), [0]),
                            gain_clip=gain_clip)
        rows = fn(group.local_env_runner)
    else:
        ids = healthy[:k]
        fn = _val_worker_fn(enriched_jobs, val_cfg["env_config"], assign_scenarios(len(enriched_jobs), ids),
                            gain_clip=gain_clip)
        results = group.foreach_env_runner(fn, local_env_runner=False, remote_worker_ids=ids)
        rows = [r for res in results for r in (res or [])]
    val_seconds = time.perf_counter() - t0

    cur = summarize_val_rows(rows)
    summary = {
        "val_rtw_mean": cur["rtw_mean"],
        "val_gain_vs_ft_current": cur["gain_mean"],
        "val_gain_vs_ft_mean": cur["gain_mean"],
        "val_gain_vs_ft_scenario_mean": cur["gain_run_mean"],
        "val_gain_vs_ft_median": cur["gain_median"],
        "val_gain_vs_ft_min": cur["gain_min"],
        "val_win_rate": cur["win_rate"],
        "val_gain_vs_zero_action": cur["gain_vs_zero_mean"],
        "val_num_scenarios": cur["num_scenarios"],
        "val_num_runs": len(rows),
        "val_expected_runs": len(enriched_jobs),
        "val_complete": float(len(rows) == len(enriched_jobs)),
        "val_seconds": float(val_seconds),
        "val_baseline_seconds": float(baseline_seconds),
        "val_baseline_cache_hit": float(baseline_cache_hit),
        "val_mode": mode,
        "_rows": rows,
    }
    for reg, v in sorted(cur["regime_means"].items()):
        summary[f"val_gain/regime={reg}"] = v
        summary[f"val_win_rate/regime={reg}"] = cur["regime_win_rates"][reg]
        summary[f"val_n/regime={reg}"] = cur["regime_counts"][reg]
    return summary


# ============================================================================
# Full evaluation grid (eval / baseline scripts)
# ============================================================================

def parse_cycle_grid(spec: Optional[str], base_cycle_cfg: Optional[Dict[str, Any]],
                     ts_ids: Sequence[str]) -> List[Tuple[str, Dict[str, Any]]]:
    """``"native;fixed:120;mixed:90,120,145;per_ts:{json}"`` → ``[(label, cycle_cfg), ...]``.

    ``mixed:C1,C2,...`` assigns the cycles to ``ts_ids`` in order. ``None`` → the
    base cycle config as is (label from its mode).
    """
    from src.config import build_cycle_override

    if not spec:
        cfg = base_cycle_cfg or {"mode": "native"}
        label = cfg.get("mode", "native")
        if label == "fixed":
            label = f"fixed:{cfg.get('default')}"
        elif label == "per_ts":
            label = "per_ts:" + json.dumps(cfg.get("per_ts", {}), sort_keys=True)
        return [(label, cfg)]
    out = []
    for item in [s.strip() for s in spec.split(";") if s.strip()]:
        if item == "native":
            out.append(("native", build_cycle_override(base_cycle_cfg, "native")))
        elif item.startswith("fixed:"):
            c = int(item.split(":", 1)[1])
            out.append((item, build_cycle_override(base_cycle_cfg, "fixed", c)))
        elif item.startswith("mixed:"):
            cs = [int(x) for x in item.split(":", 1)[1].split(",")]
            if len(cs) != len(ts_ids):
                raise ValueError(f"{item}: {len(cs)} cycles for {len(ts_ids)} intersections")
            per_ts = json.dumps({ts: c for ts, c in zip(ts_ids, cs)})
            out.append((item, build_cycle_override(base_cycle_cfg, "per_ts", max(cs), per_ts)))
        elif item.startswith("per_ts:"):
            per_ts = item.split(":", 1)[1]
            d = json.loads(per_ts)
            out.append((item, build_cycle_override(base_cycle_cfg, "per_ts", max(d.values()), per_ts)))
        else:
            raise ValueError(f"unknown cycle-grid item {item!r} (native | fixed:C | mixed:C1,C2,.. | per_ts:JSON)")
    return out


def evaluate_grid(
    base_env_config: Dict[str, Any],
    scenarios: List[Dict[str, Any]],
    scenario_cfg: Dict[str, Any],
    act_fn_factory: Callable[[], Callable[[Dict[str, Any]], Dict[str, Any]]],
    cycle_grid: List[Tuple[str, Dict[str, Any]]],
    sumo_seeds: Sequence[int],
    episodes_per_scenario: int = 1,
    policy_label: str = "ai",
    log: Callable[[str], None] = print,
) -> List[Dict[str, Any]]:
    """Run ``scenario × cycle set × SUMO seed × episode`` and return CSV rows.

    Episode *e* of seed *s* uses SUMO seed ``s + e``. A fresh environment per
    (scenario, cycle set) writes SUMO's statistic output for travel time / teleports.
    """
    from src.environment.rllib_utils import SumoMultiAgentEnv
    from tools.demand_common import parse_sumo_outputs, sumo_output_args

    rows = []
    act = act_fn_factory()
    total = len(scenarios) * len(cycle_grid) * len(sumo_seeds) * episodes_per_scenario
    n = 0
    for sc in scenarios:
        meta = sc.get("meta") or {}
        for label, cyc in cycle_grid:
            for seed in sumo_seeds:
                for ep in range(episodes_per_scenario):
                    n += 1
                    s = int(seed) + ep
                    with tempfile.TemporaryDirectory(prefix="eval_scn_") as tmp:
                        stats, logf = os.path.join(tmp, "statistics.xml"), os.path.join(tmp, "sumo.log")
                        cfg = dict(base_env_config)
                        cfg.update({
                            "scenario_pool": [sc],
                            "scenario_cfg": {**scenario_cfg, "sampling": "uniform", "include_base_prob": 0.0,
                                             "base_scenario": None, "sumo_seed_mode": "random", "log": False},
                            "cycle_config": cyc,
                            "additional_sumo_cmd": (base_env_config.get("additional_sumo_cmd") or "") + " "
                                                   + " ".join(sumo_output_args(stats, logf)),
                            "normalize_reward": False,
                            "normalizer_state_file": None,
                            # Same conditions for AI and fixed-time: evaluation warm-up, full episodes.
                            "warmup_mode": "eval",
                            "gridlock_truncate": {"enabled": False},
                        })
                        env = SumoMultiAgentEnv(**cfg)
                        env.simulator.log_cycles = False
                        t0 = time.time()
                        try:
                            res = run_episode(env, act, sumo_seed=s, scenario_id=sc["id"])
                        finally:
                            env.close()
                        q = parse_sumo_outputs(stats, logf) if Path(stats).exists() else {}
                    row = {
                        "policy": policy_label, "split": meta.get("split"), "scenario_id": sc["id"],
                        "family": sc.get("family"), "regime_actual": meta.get("regime_actual"),
                        "rho": meta.get("rho"), "level": meta.get("level"), "profile": meta.get("profile"),
                        "spatial": meta.get("spatial"), "skew": meta.get("skew"), "cycles": label,
                        "sumo_seed": s, "episode": ep,
                        "num_seconds": int(cfg.get("num_seconds") or 0),
                        "steps": res["steps"], "rtw": res["rtw"], "raw_reward": res["raw_reward"],
                        "mean_waiting_s": res["mean_waiting_s"], "mean_queue": res["mean_queue"],
                        "throughput": q.get("arrived", res["throughput"]),
                        "mean_travel_time_s": q.get("mean_duration_s"),
                        "mean_time_loss_s": q.get("mean_time_loss_s"),
                        "trip_waiting_s": q.get("mean_waiting_s"),
                        "teleports": q.get("teleports_total", res["teleports"]),
                        "jam_teleports": q.get("jam_teleports"), "collisions": q.get("collisions"),
                        "insertion_ratio": q.get("insertion_ratio"), "backlog": q.get("backlog"),
                        "ft_raw_reward_tw": meta.get("ft_raw_reward_tw"),
                    }
                    rows.append(row)
                    log(f"[{n}/{total}] {policy_label} {sc['id']} cycles={label} seed={s}: "
                        f"rtw={row['rtw']:.4f} wait={row['mean_waiting_s'] or float('nan'):.1f}s "
                        f"travel={row['mean_travel_time_s'] or float('nan'):.1f}s "
                        f"teleports={row['teleports']} ({time.time() - t0:.0f}s)")
    return rows


def write_csv(rows: List[Dict[str, Any]], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def read_csv(path: str) -> List[Dict[str, Any]]:
    def conv(v):
        if v in ("", "None"):
            return None
        try:
            f = float(v)
            return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() else f
        except ValueError:
            return v

    with open(path, newline="", encoding="utf-8") as f:
        return [{k: conv(v) for k, v in row.items()} for row in csv.DictReader(f)]


METRICS = ("rtw", "mean_waiting_s", "mean_queue", "throughput", "mean_travel_time_s", "teleports")


def summarize(rows: List[Dict[str, Any]],
              axes: Iterable[str] = ("split", "regime_actual", "profile", "spatial", "level", "skew", "cycles")) -> Dict[str, Any]:
    """Mean of each metric overall and grouped by each axis."""
    def agg(rs):
        out = {"n": len(rs)}
        for m in METRICS:
            vals = [float(r[m]) for r in rs if r.get(m) is not None]
            out[m] = float(np.mean(vals)) if vals else None
        return out

    summary = {"overall": agg(rows)}
    for axis in axes:
        groups = defaultdict(list)
        for r in rows:
            groups[str(r.get(axis))].append(r)
        summary[f"by_{axis}"] = {k: agg(v) for k, v in sorted(groups.items())}
    return summary


def select_scenarios(scenario_cfg: Dict[str, Any], split: str, ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """Pool entries of ``split`` (``val | test | ood | base | all`` or a comma-separated list),
    optionally restricted to ``ids``. ``base`` is the real demand (``real_base``) once."""
    from src.config import load_base_scenario, load_scenario_pool

    pool: List[Dict[str, Any]] = []
    seen = set()
    for sp in [x.strip() for x in str(split).split(",") if x.strip()]:
        if sp == "base":
            b = load_base_scenario(scenario_cfg)
            if b is None:
                raise ValueError("the manifest has no real_base entry")
            b = {**b, "meta": {**(b.get("meta") or {}), "split": "base"}}
            items = [b] if (ids is None or b["id"] in ids) else []
        else:
            items = load_scenario_pool(scenario_cfg, sp, ids=None if ids is None else
                                       [i for i in ids if i != "real_base"] or None)
        for p in items:
            key = (p["meta"].get("split"), p["id"])
            if p["id"] == "real_base" and any(k[1] == "real_base" for k in seen):
                continue  # the real demand is listed in val and test: evaluate it once
            if key not in seen:
                seen.add(key)
                pool.append(p)
    for p in pool:
        p.setdefault("meta", {})
    return pool


def resolve_eval_scenario_cfg(yaml_config: Dict[str, Any], project_root, network_name: str,
                              manifest: Optional[str] = None) -> Dict[str, Any]:
    """Scenario settings for eval: the YAML block (forced enabled), optionally another manifest."""
    import copy

    from src.config import get_scenario_config

    y = copy.deepcopy(yaml_config)
    y.setdefault("network", {})["name"] = network_name
    sc = dict(y["network"].get("scenarios") or {})
    sc["enabled"] = True
    if manifest:
        sc["manifest"] = str(Path(manifest).resolve())
    y["network"]["scenarios"] = sc
    return get_scenario_config(y, Path(project_root))


def add_scenario_eval_args(parser) -> None:
    """CLI options shared by eval_mgmq_ppo.py and eval_baseline_reward.py."""
    g = parser.add_argument_group("scenario grid (multi-scenario evaluation)")
    g.add_argument("--scenario-split", type=str, default=None,
                   help="Split(s) of the scenario manifest (grid mode): val | test | ood | base | all, or a "
                        "comma-separated list. Default grid (v2): test,ood,base")
    g.add_argument("--scenario-ids", type=str, default=None, help="Comma-separated scenario ids (grid mode)")
    g.add_argument("--episodes-per-scenario", type=int, default=1,
                   help="Episodes per (scenario, cycles, seed); episode e uses SUMO seed s+e")
    g.add_argument("--sumo-seeds", type=str, default="42",
                   help="Comma-separated SUMO seeds, e.g. 0,1,2 (v2 default grid: 3 seeds)")
    g.add_argument("--cycle-grid", type=str, default=None,
                   help='Cycle sets separated by ";": native | fixed:C | mixed:C1,C2,.. (ts order) | '
                        'per_ts:{json}. Default: the --cycle-* options / training cycle config. '
                        'v2 default grid: "native;mixed:<one cycle per signal>"')
    g.add_argument("--manifest", type=str, default=None, help="Scenario manifest (default: from the YAML)")
    g.add_argument("--grid-num-seconds", type=int, default=None,
                   help="Episode length in grid mode (default: the manifest's, i.e. that of ft_raw_reward_tw)")
    g.add_argument("--out-prefix", type=str, default=None,
                   help="Output prefix → <prefix>.csv and <prefix>_summary.json (default: eval_results/eval_<tag>)")


def grid_mode_requested(args) -> bool:
    return bool(getattr(args, "scenario_split", None) or getattr(args, "scenario_ids", None))


def run_grid_and_save(
    args, yaml_config, project_root, network_name: str, env_config: Dict[str, Any],
    act_fn_factory, policy_label: str, tag: str, ts_ids: Sequence[str],
) -> Dict[str, Any]:
    """Resolve scenarios / cycle grid / seeds from ``args``, run the grid, write CSV + summary JSON."""
    from src.config import load_scenario_manifest

    scenario_cfg = resolve_eval_scenario_cfg(yaml_config, project_root, network_name, args.manifest)
    # AI and fixed-time rows must have the same episode length to be comparable.
    ft_sig = load_scenario_manifest(scenario_cfg["manifest"]).get("ft_reward_config") or {}
    num_seconds = args.grid_num_seconds or ft_sig.get("num_seconds") or env_config.get("num_seconds")
    env_config = {**env_config, "num_seconds": int(num_seconds)}
    print(f"[grid] episode length: {int(num_seconds)} s")
    ids = [s.strip() for s in args.scenario_ids.split(",")] if args.scenario_ids else None
    split = args.scenario_split or "all"
    scenarios = select_scenarios(scenario_cfg, split, ids)
    cycle_grid = parse_cycle_grid(args.cycle_grid, env_config.get("cycle_config"), ts_ids)
    seeds = [int(s) for s in str(args.sumo_seeds).split(",") if s.strip()]
    print(f"\n[grid] {len(scenarios)} scenario(s) × {len(cycle_grid)} cycle set(s) × {len(seeds)} seed(s) "
          f"× {args.episodes_per_scenario} episode(s) — policy={policy_label}")
    rows = evaluate_grid(env_config, scenarios, scenario_cfg, act_fn_factory, cycle_grid, seeds,
                         args.episodes_per_scenario, policy_label)
    prefix = args.out_prefix or str(Path(project_root) / "eval_results" / f"eval_{tag}")
    write_csv(rows, prefix + ".csv")
    summary = {"policy": policy_label, "tag": tag, "manifest": scenario_cfg["manifest"], "split": split,
               "cycle_grid": [c[0] for c in cycle_grid], "sumo_seeds": seeds,
               "episodes_per_scenario": args.episodes_per_scenario, **summarize(rows)}
    Path(prefix + "_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\n✓ {len(rows)} rows → {prefix}.csv")
    print(f"✓ summary → {prefix}_summary.json")
    ov = summary["overall"]
    print(f"  overall: rtw={ov['rtw']:.4f}  wait={ov['mean_waiting_s'] or float('nan'):.1f}s  "
          f"travel={ov['mean_travel_time_s'] or float('nan'):.1f}s  teleports={ov['teleports'] or 0:.1f}")
    for split_name, s in summary["by_split"].items():
        print(f"  split={split_name:6s} n={s['n']:3d} rtw={s['rtw']:.4f}")
    return summary
