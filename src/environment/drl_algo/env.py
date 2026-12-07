"""Environment for Traffic Signal Control using SimulatorAPI."""

import sys
import json
from pathlib import Path
from typing import Callable, List, Optional, Tuple, Union

import gymnasium as gym
import numpy as np
import pandas as pd

from .observations import DefaultObservationFunction, ObservationFunction


# Add parent directories to path for imports
_src_path = Path(__file__).parent.parent.parent
if str(_src_path) not in sys.path:
    sys.path.insert(0, str(_src_path))

from sim.Sumo_sim import SumoSimulator
from preprocessing.observation_normalizer import ReturnNormalizer


def cycle_group(cycle: float, edges: List[float]) -> int:
    """Bucket index of ``cycle`` given ascending ``edges`` (e.g. [80, 115] → 0/1/2)."""
    return int(sum(1 for e in (edges or []) if cycle >= e))


class SumoEnvironment(gym.Env):
    """SUMO Environment for Traffic Signal Control.

    Class that implements a gym.Env interface for traffic signal control using the SUMO simulator.
    See https://sumo.dlr.de/docs/ for details on SUMO.
    See https://gymnasium.farama.org/ for details on gymnasium.

    Args:
        net_file (str): SUMO .net.xml file
        route_file (str): SUMO .rou.xml file
        out_csv_name (Optional[str]): name of the .csv output with simulation results. If None, no output is generated
        use_gui (bool): Whether to run SUMO simulation with the SUMO GUI
        virtual_display (Optional[Tuple[int,int]]): Resolution of the virtual display for rendering
        begin_time (int): The time step (in seconds) the simulation starts. Default: 0
        num_seconds (int): Number of simulated seconds on SUMO. The duration in seconds of the simulation. Default: 20000
        max_depart_delay (int): Vehicles are discarded if they could not be inserted after max_depart_delay seconds. Default: -1 (no delay)
        waiting_time_memory (int): Number of seconds to remember the waiting time of a vehicle (see https://sumo.dlr.de/pydoc/traci._vehicle.html#VehicleDomain-getAccumulatedWaitingTime). Default: 1000
        time_to_teleport (int): Time in seconds to teleport a vehicle to the end of the edge if it is stuck. Default: -1 (no teleport)
        delta_time (int): DEPRECATED - Now always equals cycle_time. Simulation seconds between actions.
        yellow_time (int): Duration of the yellow phase. Default: 2 seconds
        min_green (int): Minimum green time in a phase. Default: 5 seconds
        max_green (int): Max green time in a phase. Default: 60 seconds. Warning: This parameter is currently ignored!
        enforce_max_green (bool): If true, it enforces the max green time and selects the next green phase when the max green time is reached. Default: False
        single_agent (bool): If true, it behaves like a regular gym.Env. Else, it behaves like a MultiagentEnv (returns dict of observations, rewards, dones, infos).
        reward_fn (str/function/dict/List): String with the name of the reward function used by the agents, a reward function, dictionary with reward functions assigned to individual traffic lights by their keys, or a List of reward functions.
        reward_weights (List[float]/np.ndarray): Weights for linearly combining the reward functions, in case reward_fn is a list. If it is None, the reward returned will be a np.ndarray. Default: None
        observation_class (ObservationFunction): Inherited class which has both the observation function and observation space.
        add_system_info (bool): If true, it computes system metrics (total queue, total waiting time, average speed) in the info dictionary.
        add_per_agent_info (bool): If true, it computes per-agent (per-traffic signal) metrics (average accumulated waiting time, average queue) in the info dictionary.
        sumo_seed (int/string): Random seed for sumo. If 'random' it uses a randomly chosen seed.
        ts_ids (Optional[List[str]]): List of traffic light IDs to be controlled by SUMO-RL. If None, all traffic lights in the simulation are controlled.
        fixed_ts (bool): If true, it will follow the phase configuration in the route_file and ignore the actions given in the :meth:`step` method.
        sumo_warnings (bool): If true, it will print SUMO warnings.
        additional_sumo_cmd (str): Additional SUMO command line arguments.
        render_mode (str): Mode of rendering. Can be 'human' or 'rgb_array'. Default: None
    """

    metadata = {
        "render_modes": ["human", "rgb_array"],
    }

    CONNECTION_LABEL = 0  # For traci multi-client support

    def __init__(
        self,
        net_file: str,
        route_file: str,
        out_csv_name: Optional[str] = None,
        use_gui: bool = False,
        virtual_display: Tuple[int, int] = (3200, 1800),
        begin_time: int = 0,
        num_seconds: int = 20000,
        max_depart_delay: int = -1,
        waiting_time_memory: int = 1000,
        time_to_teleport: int = -1,
        cycle_time: int = 90,
        delta_time: int = None,  # DEPRECATED: Now always equals cycle_time
        yellow_time: int = 3,
        min_green: int = 5,
        max_green: int = 50,
        enforce_max_green: bool = False,
        single_agent: bool = False,
        reward_fn: Union[str, Callable, dict, List] = "diff-waiting-time",
        reward_weights: Optional[List[float]] = None,
        observation_class: type[ObservationFunction] = DefaultObservationFunction,
        add_system_info: bool = True,
        add_per_agent_info: bool = True,
        sumo_seed: Union[str, int] = "random",
        ts_ids: Optional[List[str]] = None,
        fixed_ts: bool = False,
        sumo_warnings: bool = True,
        additional_sumo_cmd: Optional[str] = None,
        render_mode: Optional[str] = None,
        preprocessing_config: Optional[str] = None,
        window_size: int = 1,  # Added for Spatio-Temporal
        use_phase_standardizer: bool = False,  # Enable phase standardization for action translation
        use_neighbor_obs: bool = False,  # Enable neighbor observation for Local GNN
        max_neighbors: int = 4,  # Maximum neighbors (K) for neighbor observation
        normalize_reward: bool = False,  # Enable scale-only return-based reward normalization
        clip_rewards: float = None,  # Clip normalized rewards to [-clip_rewards, clip_rewards]
        reward_norm_gamma: float = 0.99,  # Discount factor for the return RMS (must match PPO gamma)
        normalizer_state_file: Optional[str] = None,  # Path to load normalizer state from (for resume)
        action_mode: str = "ratio",  # "ratio", "cycle_level_continuous", or "discrete_adjustment"
        green_time_step: int = 5,  # Step size for discrete adjustment mode
        cycle_config: Optional[dict] = None,  # Per-intersection cycles (None → every node uses cycle_time)
        per_ts_constraints: Optional[dict] = None,  # {ts_id: {"min_green": .., "max_green": ..}}
        green_time_norm: Optional[float] = None,  # Global green-ratio feature scale (None → max_green)
        aggregation: Optional[dict] = None,  # {"sampling_interval_s": 10}
        compat_legacy: bool = True,  # Reproduce the pre-heterogeneous-cycle behaviour exactly
        init_green: str = "equal",  # "equal" | "native_scaled"
        fixed_plan: Optional[str] = None,  # fixed_ts baseline plan: "native" | "scaled_native"
        worker_index: int = 0,  # RLlib EnvContext.worker_index (seeds the cycle scheduler)
        vector_index: int = 0,  # RLlib EnvContext.vector_index
        cycle_seed: Optional[int] = None,  # Base seed for the cycle scheduler (default: sumo_seed)
        reward_norm_smdp: bool = False,  # Discount the return RMS with γ^(C_i / C_ref)
        cycle_reference: Optional[float] = None,  # C_ref for reward_norm_smdp (default: cycle_config.reference)
        group_reward_norm: bool = False,  # Separate return RMS per cycle group
        cycle_group_edges: Optional[List[float]] = None,  # Cycle-group bucket edges
        scenario_pool: Optional[List[dict]] = None,  # Multi-scenario demand pool (None → route_file)
        scenario_cfg: Optional[dict] = None,  # sampling / include_base_prob / sumo_seed_mode / vtype_files ...
        vtype_files: Optional[List[str]] = None,  # vType files loaded before each scenario (default: scenario_cfg)
        warmup: Optional[dict] = None,  # v2: {enabled, train_s: [lo, hi], eval_s} (native programs before t_w)
        warmup_mode: str = "train",  # "train" (t_w ~ U(train_s)) | "eval" (t_w = eval_s)
        gridlock_truncate: Optional[dict] = None,  # v2: {enabled, no_arrival_s, min_vehicles}
    ) -> None:
        """Initialize the environment."""
        assert render_mode is None or render_mode in self.metadata["render_modes"], "Invalid render mode."
        self.render_mode = render_mode
        self.virtual_display = virtual_display
        self.disp = None

        self._net = net_file
        self._route = route_file
        self.use_gui = use_gui

        if cycle_config is None:
            cycle_config = {"mode": "fixed", "default": int(cycle_time), "reference": int(cycle_time)}
        cycle_config = dict(cycle_config)
        cycle_config.setdefault("default", int(cycle_time))
        cycle_config.setdefault("reference", cycle_config["default"])
        self.cycle_config = cycle_config

        # Global checks apply to a single shared cycle only; per-node feasibility
        # is checked by CycleScheduler / TrafficSignal.
        if cycle_config.get("mode", "fixed") == "fixed":
            fixed_cycle = int(cycle_config["default"])
            assert fixed_cycle > yellow_time, "Cycle time must be at least greater than yellow time."
            assert fixed_cycle > min_green, "Cycle time must be at least greater than min green time."
        assert max_green > min_green, "Max green time must be greater than min green time."
        
        # IMPORTANT: delta_time (time between actions) equals each node's own
        # cycle. self.delta_time / self.cycle_time are kept for compatibility
        # only and hold the reference cycle C_ref, NOT a cycle shared by all agents.
        if delta_time is not None and delta_time != cycle_time:
            print(f"Warning: delta_time ({delta_time}) is ignored. Using cycle_time ({cycle_time}) as time between actions.")

        self.begin_time = begin_time
        self.num_seconds = num_seconds
        self.sim_max_time = begin_time + num_seconds
        self.delta_time = cycle_config["reference"]
        self.cycle_time = cycle_config["reference"]
        self.worker_index = int(worker_index or 0)
        self.vector_index = int(vector_index or 0)
        if cycle_seed is None:
            cycle_seed = int(sumo_seed) if str(sumo_seed).lstrip("-").isdigit() else 0
        self._cycle_seed_base = int(cycle_seed)
        self.max_depart_delay = max_depart_delay  # Max wait time to insert a vehicle
        self.waiting_time_memory = waiting_time_memory  # Number of seconds to remember the waiting time of a vehicle (see https://sumo.dlr.de/pydoc/traci._vehicle.html#VehicleDomain-getAccumulatedWaitingTime)
        self.time_to_teleport = time_to_teleport
        self.min_green = min_green
        self.max_green = max_green
        self.enforce_max_green = enforce_max_green
        self.yellow_time = yellow_time
        self.single_agent = single_agent
        self.reward_fn = reward_fn
        self.reward_weights = reward_weights
        self.sumo_seed = sumo_seed
        self.fixed_ts = fixed_ts
        self.sumo_warnings = sumo_warnings
        self.additional_sumo_cmd = additional_sumo_cmd
        self.add_system_info = add_system_info
        self.add_per_agent_info = add_per_agent_info
        self.preprocessing_config = preprocessing_config
        self.label = str(SumoEnvironment.CONNECTION_LABEL)
        self.window_size = window_size
        SumoEnvironment.CONNECTION_LABEL += 1
        
        # Create simulator instance
        self.simulator = SumoSimulator(
            net_file=self._net,
            route_file=self._route,
            label=self.label,
            use_gui=self.use_gui,
            virtual_display=self.virtual_display,
            begin_time=self.begin_time,
            delta_time=self.cycle_time,  # Use cycle_time as delta_time for TrafficSignal
            yellow_time=self.yellow_time,
            min_green=self.min_green,
            max_green=self.max_green,
            enforce_max_green=self.enforce_max_green,
            sumo_seed=str(self.sumo_seed) if self.sumo_seed != "random" else "random",
            additional_sumo_cmd=self.additional_sumo_cmd.split() if self.additional_sumo_cmd else [],
            sumo_warnings=self.sumo_warnings,
            max_depart_delay=self.max_depart_delay,
            waiting_time_memory=self.waiting_time_memory,
            time_to_teleport=self.time_to_teleport,
            preprocessing_config=self.preprocessing_config,
            window_size=self.window_size,  # Pass window_size to Simulator
            num_seconds=num_seconds,
            reward_fn=self.reward_fn,  # Pass reward function to Simulator
            reward_weights=self.reward_weights,  # Pass reward weights to Simulator
            use_phase_standardizer=use_phase_standardizer,  # Pass phase standardizer flag
            use_neighbor_obs=use_neighbor_obs,  # Pass neighbor observation flag
            max_neighbors=max_neighbors,  # Pass max neighbors
            fixed_ts=self.fixed_ts, # Pass fixed_ts flag to Simulator
            action_mode=action_mode,  # Action mode for TrafficSignal
            green_time_step=green_time_step,  # Step size for discrete adjustment
            cycle_config=self.cycle_config,
            per_ts_constraints=per_ts_constraints,
            green_time_norm=green_time_norm,
            aggregation=aggregation,
            compat_legacy=compat_legacy,
            init_green=init_green,
            fixed_plan=fixed_plan,
            # Distinct but reproducible cycle draws per (seed, worker, vector env).
            cycle_seed=(self._cycle_seed_base, self.worker_index, self.vector_index),
            # Scenario draws use their own RNG stream (seed, worker, vector, "scenario").
            scenario_pool=scenario_pool,
            scenario_cfg=scenario_cfg,
            vtype_files=vtype_files,
            scenario_seed=(self._cycle_seed_base, self.worker_index, self.vector_index),
            worker_index=self.worker_index,
            vector_index=self.vector_index,
            warmup_cfg=warmup,
            warmup_mode=warmup_mode,
            gridlock_cfg=gridlock_truncate,
        )
        self.scenario_group_key = str((scenario_cfg or {}).get("group_key", "none")) if scenario_pool else "none"
        
        # Initialize simulator and get initial state
        initial_state = self.simulator.initialize()
        
        # Get traffic signal IDs from simulator
        # IMPORTANT: Only include signals that have valid TrafficSignal objects
        # (those with E2 detectors). Other signals were skipped during initialization.
        if ts_ids is None:
            # Get only the valid traffic signal IDs (those that have TrafficSignal objects)
            valid_ts_ids = list(self.simulator.traffic_signals.keys())
            if not valid_ts_ids:
                raise RuntimeError(
                    "[SumoEnvironment] No valid traffic signals found! "
                    "Check that E2 detectors are configured in the network."
                )
            self.ts_ids = valid_ts_ids
        else:
            # Filter provided ts_ids to only include valid ones
            valid_ts_ids = [ts for ts in ts_ids if ts in self.simulator.traffic_signals]
            if not valid_ts_ids:
                raise RuntimeError(
                    f"[SumoEnvironment] None of provided ts_ids {ts_ids} have valid TrafficSignal objects!"
                )
            if len(valid_ts_ids) < len(ts_ids):
                skipped = [ts for ts in ts_ids if ts not in valid_ts_ids]
                print(f"[SumoEnv] Warning: Skipped {len(skipped)} invalid ts_ids: {skipped}")
            self.ts_ids = valid_ts_ids
            
        self.observation_class = observation_class

        self.vehicles = dict()
        self.reward_range = (-float("inf"), float("inf"))
        self.episode = 0
        self.metrics = []
        self.out_csv_name = out_csv_name
        self.observations = {ts: None for ts in self.ts_ids}
        self.rewards = {ts: None for ts in self.ts_ids}
        
        # Reward normalization (scale-only return-based, SB3-style).
        self.normalize_reward = normalize_reward
        self.clip_rewards = clip_rewards
        self._normalizer_state_file = normalizer_state_file  # Store path for periodic saving
        self.reward_norm_gamma = reward_norm_gamma
        self.reward_norm_smdp = bool(reward_norm_smdp)
        self.cycle_reference = float(cycle_reference or self.cycle_config["reference"])
        self.group_reward_norm = bool(group_reward_norm)
        self.cycle_group_edges = list(cycle_group_edges or [80, 115])
        self._episode_raw_reward = 0.0
        self._episode_raw_reward_tw = 0.0
        if self.normalize_reward:
            self.reward_normalizer = ReturnNormalizer(
                gamma=reward_norm_gamma,
                clip=clip_rewards,
            )
            if normalizer_state_file:
                try:
                    import json
                    from pathlib import Path
                    state_path = Path(normalizer_state_file)
                    if state_path.exists():
                        with open(state_path, 'r') as f:
                            state = json.load(f)
                        self.reward_normalizer.set_state(state)
                        rms_state = state.get("rms", state)
                        print(
                            f"[SumoEnv] Restored ReturnNormalizer from {state_path}: "
                            f"std={float(rms_state['var'])**0.5:.4f}, "
                            f"count={float(rms_state['count']):.0f}"
                        )
                    else:
                        print(f"[SumoEnv] Normalizer state file not found, starting fresh")
                except Exception as e:
                    print(f"[SumoEnv] Warning: Failed to restore normalizer state: {e}")
            print(
                f"[SumoEnv] Reward normalization: scale-only return RMS "
                f"(gamma={reward_norm_gamma}, clip={clip_rewards})"
            )

    def reset(self, seed: Optional[int] = None, **kwargs):
        """Reset the environment."""
        super().reset(seed=seed, **kwargs)

        # First episode doesn't need close/save
        if self.episode != 0:
            self.close()
            self.save_csv(self.out_csv_name, self.episode)
            # Save normalizer state at end of each episode (for resume training)
            self._save_normalizer_state()
        self.episode += 1
        self.metrics = []

        # Reset simulator with new seed if provided
        if seed is not None:
            self.sumo_seed = seed
            self.simulator.cycle_scheduler.reseed((int(seed), self.worker_index, self.vector_index))
            if self.simulator.scenario_sampler is not None:
                self.simulator.scenario_sampler.reseed((int(seed), self.worker_index, self.vector_index))
            self.simulator.warmup_sampler.reseed((int(seed), self.worker_index, self.vector_index))

        # Reset simulation and get initial observations.
        # options={"scenario_id": ...} forces a scenario of the pool (eval).
        observations = self.simulator.reset(seed=seed, options=kwargs.get("options"))
        self.observations = observations
        
        # Reset metrics
        self.vehicles = dict()
        self.metrics = []

        # Reset episode raw reward accumulator (used by DiagnosticCallback and eval scripts)
        self._episode_raw_reward = 0.0
        self._episode_raw_reward_tw = 0.0

        # Clear per-agent return accumulators so the new episode starts at R=0.
        # The RMS itself is *not* reset — it is meant to track stats across
        # the entire training run.
        if self.normalize_reward and hasattr(self, "reward_normalizer"):
            self.reward_normalizer.reset_returns()
        
        if self.single_agent:
            return observations[self.ts_ids[0]], self._compute_info()
        else:
            return observations, self._compute_info()

    @property
    def sim_step(self) -> float:
        """Return current simulation second on SUMO."""
        return self.simulator.get_sim_step()

    def step(self, action: Union[dict, int]):
        """Apply the action(s) and then step the simulation for delta_time seconds.

        Args:
            action (Union[dict, int]): action(s) to be applied to the environment.
            If single_agent is True, action is an int, otherwise it expects a dict with keys corresponding to traffic signal ids.
        """
        # Convert single agent action to dict if needed
        if self.single_agent:
            actions = {self.ts_ids[0]: action}
        else:
            actions = action

        # No action in fixed timing mode => in fixed time, don't action
        if self.fixed_ts:
            actions = {}

        # Step simulator and get results
        observations, rewards, dones, info = self.simulator.step(actions)
        
        # First, check and fix NaN rewards from simulator
        has_nan = False
        for ts_id, reward in rewards.items():
            if np.isnan(reward) or np.isinf(reward):
                has_nan = True
                rewards[ts_id] = 0.0  # Replace NaN/Inf with 0
        
        # Store raw rewards BEFORE normalization (for logging/monitoring)
        raw_rewards = dict(rewards)  # shallow copy of raw values
        
        # Scale-only return-based normalization (no warmup, no freeze, no
        # mean shift). The ReturnNormalizer accumulates per-agent discounted
        # returns, runs RMS over those returns, and divides each reward by
        # sqrt(var(R)). Network-agnostic by construction.
        cycles = self.simulator.get_cycle_times()
        if self.normalize_reward:
            gammas = groups = None
            if self.reward_norm_smdp:
                gammas = {
                    ts: self.reward_norm_gamma ** (cycles.get(ts, self.cycle_reference) / self.cycle_reference)
                    for ts in rewards
                }
            if self.group_reward_norm:
                if self.scenario_group_key in ("level", "regime"):
                    g = self.simulator.get_scenario_group()
                    groups = {ts: g for ts in rewards}
                else:
                    groups = {ts: cycle_group(cycles.get(ts, self.cycle_reference), self.cycle_group_edges) for ts in rewards}
            rewards = self.reward_normalizer.normalize(rewards, dones=dones, gammas=gammas, groups=groups)
        
        # Update internal state
        self.observations = observations
        self.rewards = rewards
        
        # Add metrics to info
        info.update(self._compute_info())
        
        # Add raw rewards (and the agent's cycle C_i) to info for each agent
        for ts_id in raw_rewards:
            agent_info = {"raw_reward": float(raw_rewards[ts_id])}
            if ts_id in cycles:
                agent_info["cycle_time"] = int(cycles[ts_id])
            if ts_id in info and isinstance(info[ts_id], dict):
                info[ts_id].update(agent_info)
            else:
                info[ts_id] = agent_info
                
        # Robust tracking of episode raw reward internally
        if not hasattr(self, '_episode_raw_reward'):
            self._episode_raw_reward = 0.0
        self._episode_raw_reward += sum(raw_rewards.values())
        # Σ r_i · C_i: comparable across cycle lengths (shorter cycles emit more steps).
        self._episode_raw_reward_tw = getattr(self, "_episode_raw_reward_tw", 0.0) + sum(
            r * cycles.get(ts, self.cycle_reference) for ts, r in raw_rewards.items()
        )
        
        # Episode ends when sim_step >= max_steps
        # No terminal state: the episode ends by time limit or by gridlock truncation,
        # both are truncations (the value is bootstrapped).
        terminated = False
        truncated = dones["__all__"]

        if self.single_agent:
            return observations[self.ts_ids[0]], rewards[self.ts_ids[0]], terminated, truncated, info
        else:
            return observations, rewards, dones, info

    def get_cycle_times(self) -> dict:
        """Cycle length C_i (s) of every intersection for the current episode."""
        return self.simulator.get_cycle_times()

    @property
    def gridlock_truncated(self) -> bool:
        """True when the current episode was cut short by ``gridlock_truncate``."""
        return bool(getattr(self.simulator, "gridlock_truncated", False))

    @property
    def warmup_s(self) -> int:
        """Warm-up length t_w (s) of the current episode."""
        return int(getattr(self.simulator, "current_warmup", 0) or 0)

    def get_current_scenario(self) -> Optional[dict]:
        """Demand scenario of the current episode: ``{id, family, files, meta, sumo_seed, index}``.

        ``None`` when the environment runs a single ``route_file``.
        """
        return self.simulator.get_current_scenario()

    def _compute_info(self):
        """Compute additional information about the environment state."""
        info = {"step": self.simulator.get_sim_step()}
        
        # Get standard metrics from simulator
        metrics = self.simulator.get_metrics()
        info.update(metrics)
        
        # Add custom metrics if needed
        if self.add_system_info:
            info.update(self.simulator.get_system_info())
        if self.add_per_agent_info:
            info.update(self.simulator.get_per_agent_info())
            
        self.metrics.append(info.copy())
        return info

    @property
    def observation_space(self):
        """Return the observation space of a traffic signal.

        Only used in case of single-agent environment.
        """
        return self.simulator.get_observation_space(self.ts_ids[0])

    @property
    def action_space(self):
        """Return the action space of a traffic signal.

        Only used in case of single-agent environment.
        """
        return self.simulator.get_action_space(self.ts_ids[0])

    def observation_spaces(self, ts_id: str):
        """Return the observation space of a traffic signal."""
        return self.simulator.get_observation_space(ts_id)

    def action_spaces(self, ts_id: str) -> gym.spaces.Discrete:
        """Return the action space of a traffic signal."""
        return self.simulator.get_action_space(ts_id)

    def close(self):
        """Close the environment and stop the simulation."""
        if self.simulator is not None:
            self.simulator.close()

    def render(self):
        """Render the environment.
        
        If render_mode is "human", the environment will be rendered in a GUI window.
        If render_mode is "rgb_array", returns an RGB array of the current frame.
        """
        # Rendering is handled by the simulator
        if self.render_mode == "human":
            return  # GUI already rendering
        elif self.render_mode == "rgb_array":
            return self.simulator.get_rgb_array()

    def save_csv(self, out_csv_name, episode):
        """Save metrics of the simulation to a .csv file.

        Args:
            out_csv_name (str): Path to the output .csv file. E.g.: "results/my_results
            episode (int): Episode number to be appended to the output file name.
        """
        if out_csv_name is not None:
            df = pd.DataFrame(self.metrics)
            Path(Path(out_csv_name).parent).mkdir(parents=True, exist_ok=True)
            df.to_csv(out_csv_name + f"_conn{self.label}_ep{episode}" + ".csv", index=False)

    def enable_debug_logging(self, enable: bool = True, level: int = 1, ts_ids: list = None):
        """Enable or disable debug logging (delegates to simulator)."""
        if hasattr(self.simulator, "enable_debug_logging"):
            self.simulator.enable_debug_logging(enable, level, ts_ids)

    def get_normalizer_state(self) -> dict:
        """Get current reward normalizer state for checkpoint saving.
        
        Returns:
            Dictionary containing normalizer state, or None if normalization disabled
        """
        if self.normalize_reward and hasattr(self, 'reward_normalizer'):
            return self.reward_normalizer.get_state()
        return None
    
    def set_normalizer_state(self, state: dict) -> None:
        """Restore reward normalizer state from a checkpoint dict."""
        if self.normalize_reward and hasattr(self, 'reward_normalizer') and state:
            self.reward_normalizer.set_state(state)
            rms = state.get("rms", state)
            print(
                f"[SumoEnv] Restored reward normalizer: "
                f"std={float(rms['var']) ** 0.5:.4f}, count={float(rms['count']):.0f}"
            )

    def _save_normalizer_state(self) -> None:
        """Persist normalizer state (RMS + per-agent return accumulators)."""
        if not self.normalize_reward or not hasattr(self, 'reward_normalizer'):
            return
        if not hasattr(self, '_normalizer_state_file') or not self._normalizer_state_file:
            return

        try:
            import json
            from pathlib import Path
            state_path = Path(self._normalizer_state_file)
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state = self.reward_normalizer.get_state()
            with open(state_path, 'w') as f:
                json.dump(state, f, indent=2)
            if self.episode % 10 == 0:
                rms = state["rms"]
                print(
                    f"[SumoEnv] Saved normalizer state (ep={self.episode}): "
                    f"std={float(rms['var']) ** 0.5:.4f}, count={float(rms['count']):.0f}"
                )
        except Exception as e:
            print(f"[SumoEnv] Warning: Failed to save normalizer state: {e}")