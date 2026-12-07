"""
MGMQ-PPO Evaluation Script.

This script evaluates trained MGMQ-PPO models on traffic signal control.
It loads a checkpoint and runs evaluation episodes, collecting metrics.

IMPORTANT: This script uses the same preprocessing configuration as training
to ensure the policy is applied correctly to the actual network.

Author: Son Dinh
Date: 2025
"""

import sys
import json
import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import torch

import ray
from ray.rllib.algorithms.ppo import PPO
from ray.rllib.models import ModelCatalog

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.environment.rllib_utils import (
    SumoMultiAgentEnv,
    get_network_ts_ids,
    register_sumo_env,
)
from src.models.mgmq_model import MGMQTorchModel, LocalMGMQTorchModel
from src.models.mlp_model import MLPTorchModel
from src.models.masked_multi_categorical import register_masked_multi_categorical
from src.models.masked_dirichlet import register_masked_dirichlet
from src.config import (
    load_model_config,
    get_mgmq_config,
    get_env_config,
    get_reward_config,
    get_network_config,
    is_local_gnn_enabled,
    load_training_config,
    build_cycle_override,
    build_sumo_args,
    get_sumo_config,
    get_warmup_config,
)
from src.evaluation.scenario_eval import add_scenario_eval_args, grid_mode_requested, run_grid_and_save


# Register custom models (same as training) — all three must be registered
# here so Ray RolloutWorker actors can resolve whichever custom_model name
# is baked into the checkpoint.
ModelCatalog.register_custom_model("mgmq_model", MGMQTorchModel)
ModelCatalog.register_custom_model("local_mgmq_model", LocalMGMQTorchModel)
ModelCatalog.register_custom_model("mlp_model", MLPTorchModel)

# Register Masked Multi-Categorical distribution (for discrete_adjustment mode)
register_masked_multi_categorical()
# Register Masked Dirichlet distribution (for cycle_level_continuous mode)
register_masked_dirichlet()











def evaluate_mgmq(
    checkpoint_path: str,
    network_name: str = "grid4x4",
    num_episodes: int = 10,
    use_gui: bool = False,
    render: bool = False,
    output_file: str = None,
    seed: int = 42,
    use_training_config: bool = True,
    config_path: Optional[str] = None,
    cycle_mode: Optional[str] = None,
    cycle_default: Optional[int] = None,
    cycle_per_ts: Optional[str] = None,
    grid_args=None,
):
    """
    Evaluate a trained MGMQ-PPO model.
    
    Args:
        checkpoint_path: Path to checkpoint
        network_name: Network name
        num_episodes: Number of evaluation episodes
        use_gui: Use SUMO GUI
        render: Render environment
        output_file: Output file for results
        seed: Random seed
        use_training_config: Whether to load and use training configuration
        cycle_mode / cycle_default / cycle_per_ts: evaluate at user-chosen
            cycles instead of the training schedule (``cycle_per_ts`` is JSON).
    """
    print("\n" + "="*80)
    print("MGMQ-PPO EVALUATION")
    print("="*80)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Network: {network_name}")
    print(f"Episodes: {num_episodes}")
    print(f"Use Training Config: {use_training_config}")
    print("="*80 + "\n")
    
    # Initialize Ray with memory-efficient settings (same as training)
    if ray.is_initialized():
        ray.shutdown()
    
    ray.init(
        ignore_reinit_error=True,
        object_store_memory=int(500e6),  # 500MB object store
        _memory=int(500e6),  # 500MB for tasks/actors
        include_dashboard=False,  # Disable dashboard to save memory
        _temp_dir=None,
        log_to_driver=True,  # Forward worker stdout/stderr to driver terminal
        logging_level="warning",  # Reduce Ray internal logs
    )
    
    try:
        np.random.seed(seed)
        
        # Convert relative path to absolute path for PyArrow compatibility
        checkpoint_path = str(Path(checkpoint_path).resolve())
        
        # Load training config if available (moved up to infer network name)
        training_config = None
        if use_training_config:
            training_config = load_training_config(checkpoint_path)
            
        # Infer network name from training config if not explicitly provided (default is grid4x4)
        if training_config and "network_name" in training_config and network_name == "grid4x4":
            print(f"✓ Inferred network name from checkpoint: {training_config['network_name']}")
            network_name = training_config["network_name"]

        # Load YAML config for defaults
        yaml_config = load_model_config(config_path)
        yaml_env_cfg = get_env_config(yaml_config)
        yaml_reward_cfg = get_reward_config(yaml_config)
        yaml_mgmq_cfg = get_mgmq_config(yaml_config)
        
        # Get network configuration from YAML
        project_root = Path(__file__).parent.parent
        network_cfg = get_network_config(yaml_config, project_root)
        
        # Override with CLI network name (or inferred name)
        yaml_net_name = yaml_config.get("network", {}).get("name", "grid4x4")
        if network_name != yaml_net_name:
            print(f"⚠ Overriding network paths for {network_name}...")
            override_config = {"network": {"name": network_name}}
            network_cfg = get_network_config(override_config, project_root)
        
        # Use network config from YAML (or CLI override)
        net_file = network_cfg["net_file"]
        route_file = network_cfg["route_file"]
        preprocessing_config = network_cfg["intersection_config"]
        detector_file = network_cfg["detector_file"]
        network_name = network_cfg["network_name"]  # Update network_name from config

        # Validate network files
        if not Path(net_file).exists():
            raise FileNotFoundError(f"Network file not found: {net_file}")
        
        print(f"✓ Network: {network_name}")
        print(f"✓ Network file: {net_file}")
        print(f"✓ Route file: {route_file}")
        
        if preprocessing_config and Path(preprocessing_config).exists():
            print(f"✓ Preprocessing config: {preprocessing_config}")
            print("  (This ensures proper phase/intersection normalization)")
        else:
            preprocessing_config = None
            print("⚠ Warning: No preprocessing config found")
        
        # Get traffic signal IDs
        ts_ids = get_network_ts_ids(network_name)

        # v2: SUMO options, evaluation warm-up and no gridlock truncation (same as the baseline).
        yaml_sumo_cfg = get_sumo_config(yaml_config)
        eval_episode_cfg = {
            "warmup": get_warmup_config(yaml_config),
            "warmup_mode": "eval",
            "gridlock_truncate": {"enabled": False},
        }
        
        # Build environment config - use training config if available
        if training_config and "env_config" in training_config:
            # Use stored env_config from training
            stored_env_config = training_config["env_config"]
            stored_cycle_time = int(
                stored_env_config.get("cycle_time", stored_env_config.get("delta_time", 90))
            )
            # Checkpoints trained before per-intersection cycles have no
            # cycle_config: evaluate them in compat_legacy mode at their cycle.
            stored_cycle_config = stored_env_config.get("cycle_config")
            if stored_cycle_config is None:
                stored_cycle_config = {
                    "mode": "fixed", "default": stored_cycle_time, "reference": stored_cycle_time,
                }
                stored_compat_legacy = True
            else:
                stored_compat_legacy = bool(stored_env_config.get("compat_legacy", False))
            
            # FORCE OVERRIDE PATHS from local environment to fix Cloud vs Local path issues
            # We use network paths from YAML config (already resolved above)
            print(f"⚠ Overriding network paths in config to match local environment...")
            
            # Build additional SUMO command with detector file
            # Match training config (0.5s) and apply strict network settings
            # SUMO options from the YAML `sumo:` block (same builder as training / baseline).
            # Evaluation always uses the CURRENT YAML settings so AI and fixed-time rows
            # are comparable (an R1 checkpoint is re-evaluated under the new settings).
            additional_sumo_cmd = build_sumo_args(yaml_sumo_cfg, detector_file)

            env_config = {
                "net_file": net_file,  # FROM YAML CONFIG
                "route_file": route_file,  # FROM YAML CONFIG
                "use_gui": use_gui,  # Override with current setting
                "virtual_display": None,  # Disable virtual display for local evaluation
                "render_mode": "human" if render else None,
                "num_seconds": int(stored_env_config.get("num_seconds", 8000)),
                "max_green": int(stored_env_config.get("max_green", 90)),
                "min_green": int(stored_env_config.get("min_green", 5)),
                "cycle_time": stored_cycle_time,
                "yellow_time": int(stored_env_config.get("yellow_time", 3)),
                # Force enable teleport for evaluation to prevent permanent deadlocks
                # Training might use -1 (disabled) to punish agents, but eval needs to keep moving
                "time_to_teleport": yaml_sumo_cfg["time_to_teleport"],
                "single_agent": False,
                "window_size": int(stored_env_config.get("window_size", 1)),
                "preprocessing_config": preprocessing_config, # FROM YAML CONFIG
                "additional_sumo_cmd": additional_sumo_cmd, # FROM YAML CONFIG
                "reward_fn": stored_env_config.get("reward_fn", yaml_reward_cfg["reward_fn"]),
                "reward_weights": stored_env_config.get("reward_weights", yaml_reward_cfg["reward_weights"]),
                "use_phase_standardizer": stored_env_config.get("use_phase_standardizer", yaml_env_cfg["use_phase_standardizer"]),
                "use_neighbor_obs": stored_env_config.get("use_neighbor_obs", is_local_gnn_enabled(yaml_config)),
                "max_neighbors": stored_env_config.get("max_neighbors", yaml_mgmq_cfg["max_neighbors"]),
                # EVALUATION: Enable normalization to see what training sees
                # Raw rewards are still available via info["raw_reward"]
                "normalize_reward": stored_env_config.get("normalize_reward", False),
                "clip_rewards": stored_env_config.get("clip_rewards", None),
                "sumo_seed": seed,  # Deterministic seed; overridden per-episode via env.reset(seed=seed+ep)
                # Action mode MUST match training or policy output won't be interpreted correctly
                "action_mode": stored_env_config.get("action_mode", yaml_env_cfg.get("action_mode", "ratio")),
                "green_time_step": stored_env_config.get("green_time_step", yaml_env_cfg.get("green_time_step", 5)),
                # Per-intersection cycles
                "cycle_config": stored_cycle_config,
                "per_ts_constraints": stored_env_config.get("per_ts_constraints", {}),
                "green_time_norm": stored_env_config.get("green_time_norm", None),
                "aggregation": stored_env_config.get("aggregation", {"sampling_interval_s": 10}),
                "compat_legacy": stored_compat_legacy,
                "init_green": stored_env_config.get("init_green", "equal"),
                "reward_norm_smdp": stored_env_config.get("reward_norm_smdp", False),
                "cycle_reference": stored_env_config.get("cycle_reference", None),
                **eval_episode_cfg,
            }
            print("\n✓ Using environment config from training:")
            print(f"  num_seconds: {env_config['num_seconds']}")
            print(f"  cycle_time: {env_config['cycle_time']}")
            print(f"  reward_fn: {env_config['reward_fn']}")
            print(f"  reward_weights: {env_config['reward_weights']}")
            print(f"  window_size: {env_config['window_size']}")
            print(f"  action_mode: {env_config['action_mode']}")
            print(f"  use_phase_standardizer: {env_config['use_phase_standardizer']}")
            print(f"  use_neighbor_obs: {env_config['use_neighbor_obs']}")
        else:
            # Build additional SUMO command with detector file
            # Match training config (0.5s) and apply strict network settings
            # SUMO options from the YAML `sumo:` block (same builder as training / baseline).
            # Evaluation always uses the CURRENT YAML settings so AI and fixed-time rows
            # are comparable (an R1 checkpoint is re-evaluated under the new settings).
            additional_sumo_cmd = build_sumo_args(yaml_sumo_cfg, detector_file)
            
            # Use default config from YAML
            env_config = {
                "net_file": net_file,  # FROM YAML CONFIG
                "route_file": route_file,  # FROM YAML CONFIG
                "use_gui": use_gui,
                "virtual_display": None,
                "render_mode": "human" if render else None,
                "num_seconds": yaml_env_cfg["num_seconds"],
                "max_green": yaml_env_cfg["max_green"],
                "min_green": yaml_env_cfg["min_green"],
                "cycle_time": yaml_env_cfg["cycle_time"],
                "yellow_time": yaml_env_cfg["yellow_time"],
                "time_to_teleport": yaml_sumo_cfg["time_to_teleport"],
                "single_agent": False,
                "window_size": yaml_mgmq_cfg.get("window_size", 1),
                "preprocessing_config": preprocessing_config,
                "additional_sumo_cmd": additional_sumo_cmd,
                "reward_fn": yaml_reward_cfg["reward_fn"],
                "reward_weights": yaml_reward_cfg["reward_weights"],
                "use_phase_standardizer": yaml_env_cfg.get("use_phase_standardizer", True),
                "use_neighbor_obs": is_local_gnn_enabled(yaml_config),
                "max_neighbors": yaml_mgmq_cfg.get("max_neighbors", 4),
                # EVALUATION: Enable normalization to see what training sees
                # Raw rewards are still available via info["raw_reward"]
                "normalize_reward": yaml_env_cfg.get("normalize_reward", False),
                "clip_rewards": yaml_env_cfg.get("clip_rewards", None),
                "sumo_seed": seed,  # Deterministic seed; overridden per-episode via env.reset(seed=seed+ep)
                "action_mode": yaml_env_cfg.get("action_mode", "ratio"),
                "green_time_step": yaml_env_cfg.get("green_time_step", 5),
                # Per-intersection cycles
                "cycle_config": yaml_env_cfg["cycle_config"],
                "per_ts_constraints": yaml_env_cfg["per_ts_constraints"],
                "green_time_norm": yaml_env_cfg["green_time_norm"],
                "aggregation": yaml_env_cfg["aggregation"],
                "compat_legacy": yaml_env_cfg["compat_legacy"],
                "init_green": yaml_env_cfg["init_green"],
                **eval_episode_cfg,
            }
            print("\n✓ Using environment config from YAML defaults")

        env_config["cycle_config"] = build_cycle_override(
            env_config.get("cycle_config"), cycle_mode, cycle_default, cycle_per_ts
        )
        print(f"  cycle_config: mode={env_config['cycle_config'].get('mode')}, "
              f"default={env_config['cycle_config'].get('default')}, "
              f"per_ts={env_config['cycle_config'].get('per_ts', {})}, "
              f"compat_legacy={env_config['compat_legacy']}")
        
        print("")
        
        # Register environment with MultiAgentEnv wrapper
        register_sumo_env(env_config)
        
        # Load algorithm from checkpoint
        print("Loading trained model from checkpoint...")
        try:
            # Try efficient Policy loading first (faster, ignores worker config)
            # This works best if we don't need the full EnvRunner/Worker setup
            # However, compute_single_action expects Policy or Algo. 
            # Let's try full Algo load first, but catch the specific GPU error.
            if torch.cuda.is_available():
                algo = PPO.from_checkpoint(checkpoint_path)
            else:
                # If no GPU, force CPU load by modifying config
                raise RuntimeError("Force CPU fallback")
                
        except Exception as e:
            print(f"⚠ Standard load failed or CPU forced: {e}")
            print("↺ Attempting to reconstruct Algorithm with CPU configuration...")
            
            # Find config file
            checkpoint_dir = Path(checkpoint_path)
            # Checkpoint structure: /path/to/experiment/PPO_.../checkpoint_000000
            params_path = checkpoint_dir.parent / "params.json"
            
            if not params_path.exists():
                print(f"❌ Could not find params.json at {params_path}")
                raise e
            
            with open(params_path, "r") as f:
                config = json.load(f)
            
            # Extract only the essential config we need
            model_config = config.get("model", {})
            
            print("⚠ Building fresh PPOConfig with OLD API stack (ModelV2)...")
            
            from ray.rllib.algorithms.ppo import PPOConfig
            
            # Create a FRESH config - don't use from_dict which brings in problematic values
            algo_config = PPOConfig()
            
            # CRITICAL: Disable new API stack FIRST before anything else
            algo_config.api_stack(
                enable_rl_module_and_learner=False,
                enable_env_runner_and_connector_v2=False
            )
            
            # Set environment
            algo_config.environment(env="sumo_mgmq_v0", env_config=env_config)
            
            # Set resources for CPU
            algo_config.resources(num_gpus=0)
            algo_config.env_runners(num_env_runners=0)
            
            # Set framework
            algo_config.framework(config.get("framework", "torch"))
            
            # Set model config (custom_model is in here)
            algo_config.training(model=model_config)
            
            # For multi-agent: Let RLlib infer policies from environment
            # Just set the policy_mapping_fn. RLlib will create policies based on env.
            algo_config.multi_agent(
                policy_mapping_fn=lambda agent_id, *args, **kwargs: "default_policy",
            )
            
            # CRITICAL FIX: Disable normalize_actions for MaskedSoftmax distribution
            # RLlib's normalize_actions=True (default) applies unsquash_action() which maps
            # model output from [-1,1] to [low, high]. But MaskedSoftmax already outputs
            # valid simplex actions in [0,1] with sum=1 and masked phases=0.
            # With unsquash: 0.0 (masked) → 0.5, sum=1 → sum≈2.5 (both broken!)
            algo_config.normalize_actions = False
            
            # Build the algorithm
            algo = algo_config.build()
            
            # Restore weights from checkpoint
            print(f"  Restoring weights from {checkpoint_path}...")
            algo.restore(checkpoint_path)
            
        print("✓ Model loaded successfully\n")

        # Multi-scenario grid: scenario × cycle set × SUMO seed → CSV + summary JSON.
        if grid_args is not None and grid_mode_requested(grid_args):
            def act_fn_factory():
                return lambda obs: {
                    a: algo.compute_single_action(o, policy_id="default_policy", explore=False)
                    for a, o in obs.items()
                }
            ckpt = Path(checkpoint_path)
            tag = f"{ckpt.parent.parent.name}_{ckpt.name}_{grid_args.scenario_split or 'ids'}"
            return run_grid_and_save(grid_args, yaml_config, project_root, network_name, env_config,
                                     act_fn_factory, "ai", tag, ts_ids)
        
        # Create evaluation environment
        env = SumoMultiAgentEnv(**env_config)
        
        # Evaluation metrics
        episode_rewards = []  # normalized (what training sees)
        episode_raw_rewards = []  # raw (actual traffic performance)
        episode_lengths = []
        episode_waiting_times = []
        episode_avg_speeds = []
        episode_total_halts = []
        per_agent_rewards = {ts_id: [] for ts_id in ts_ids}
        per_agent_raw_rewards = {ts_id: [] for ts_id in ts_ids}
        episode_cycle_times = []
        episode_raw_rewards_tw = []
        
        for ep in range(num_episodes):
            obs, info = env.reset(seed=seed + ep)
            episode_cycle_times.append(env.get_cycle_times())
            done = {"__all__": False}
            total_reward = 0
            total_raw_reward = 0
            agent_rewards = {ts_id: 0 for ts_id in ts_ids}
            agent_raw_rewards = {ts_id: 0 for ts_id in ts_ids}
            step_count = 0
            
            while not done.get("__all__", False):
                # Get actions from policy for all agents
                actions = {}
                if not obs:  # Safety check for empty observation
                    break
                
                for agent_id in obs.keys():
                    action = algo.compute_single_action(
                        obs[agent_id],
                        policy_id="default_policy",

                        explore = False  # Disable exploration for evaluation
                    )
                    actions[agent_id] = action
                    
                    # LOGGING: Monitor action dominance
                    # Only log A0 every 10 steps to reduce clutter
                    if agent_id == ts_ids[0] and step_count % 10 == 0:
                        # Get action_mask from observation for proper analysis
                        obs_dict = obs[agent_id]
                        if isinstance(obs_dict, dict) and "action_mask" in obs_dict:
                            mask = obs_dict["action_mask"]
                            valid_phases = action[mask > 0.5]
                            masked_phases = action[mask < 0.5]
                            print(f"[{agent_id} Step {step_count}] Valid phases: {np.round(valid_phases, 3)} "
                                  f"(sum={valid_phases.sum():.3f}), Masked: {np.round(masked_phases, 3)}")
                        else:
                            print(f"[{agent_id} Step {step_count}] Action: {np.round(action, 3)}")
                        # Check differentiation among valid phases
                        valid_action = action[action > 0.01] if len(action[action > 0.01]) > 0 else action
                        if np.std(valid_action) < 0.03:
                            print(f"    ⚠ Uniform Policy (Std={np.std(valid_action):.4f})")
                        else:
                            print(f"    ✓ Differentiated (Std={np.std(valid_action):.4f}, Max/Min={valid_action.max():.3f}/{valid_action.min():.3f})")

                # Step environment
                obs, rewards, terminateds, truncateds, info = env.step(actions)
                
                # Accumulate normalized rewards (what training sees)
                for agent_id, reward in rewards.items():
                    total_reward += reward
                    if agent_id in agent_rewards:
                        agent_rewards[agent_id] += reward
                
                # Accumulate raw rewards from info dict
                for agent_id in rewards.keys():
                    agent_info = info.get(agent_id, {})
                    if isinstance(agent_info, dict) and "raw_reward" in agent_info:
                        raw_r = agent_info["raw_reward"]
                    else:
                        raw_r = rewards[agent_id]  # fallback if no raw_reward in info
                    total_raw_reward += raw_r
                    if agent_id in agent_raw_rewards:
                        agent_raw_rewards[agent_id] += raw_r
                
                step_count += 1
                
                # Check if episode is done
                done = truncateds
            
            episode_rewards.append(total_reward)
            episode_raw_rewards.append(total_raw_reward)
            episode_lengths.append(step_count)
            episode_raw_rewards_tw.append(
                float(env._episode_raw_reward_tw) / max(env.num_seconds, 1) / max(len(env.ts_ids), 1)
            )
            
            # Store per-agent rewards
            for ts_id in ts_ids:
                if ts_id in agent_rewards:
                    per_agent_rewards[ts_id].append(agent_rewards[ts_id])
                if ts_id in agent_raw_rewards:
                    per_agent_raw_rewards[ts_id].append(agent_raw_rewards[ts_id])
            
            # Get system metrics if available
            sample_info = info.get(ts_ids[0], {}) if ts_ids else {}
            if "system_total_waiting_time" in sample_info:
                episode_waiting_times.append(sample_info["system_total_waiting_time"])
            if "system_mean_speed" in sample_info:
                episode_avg_speeds.append(sample_info["system_mean_speed"])
            if "system_total_stopped" in sample_info:
                episode_total_halts.append(sample_info["system_total_stopped"])
            
            print(f"Episode {ep+1}/{num_episodes}: Raw Reward={total_raw_reward:.2f}, Normalized={total_reward:.2f}, Steps={step_count}")
        
        env.close()
        
        # Calculate statistics
        results = {
            "checkpoint": checkpoint_path,
            "network": network_name,
            "num_episodes": num_episodes,
            "mean_reward": float(np.mean(episode_rewards)),
            "std_reward": float(np.std(episode_rewards)),
            "min_reward": float(np.min(episode_rewards)),
            "max_reward": float(np.max(episode_rewards)),
            "mean_raw_reward": float(np.mean(episode_raw_rewards)),
            "std_raw_reward": float(np.std(episode_raw_rewards)),
            "min_raw_reward": float(np.min(episode_raw_rewards)),
            "max_raw_reward": float(np.max(episode_raw_rewards)),
            "mean_length": float(np.mean(episode_lengths)),
            "episode_rewards": [float(r) for r in episode_rewards],
            "episode_raw_rewards": [float(r) for r in episode_raw_rewards],
            "episode_lengths": [int(l) for l in episode_lengths],
            "raw_reward_time_weighted": float(np.mean(episode_raw_rewards_tw)),
            "episode_raw_rewards_time_weighted": [float(r) for r in episode_raw_rewards_tw],
            "cycle_config": env_config["cycle_config"],
            "compat_legacy": bool(env_config["compat_legacy"]),
            "cycle_times": episode_cycle_times,
        }
        
        # Per-agent statistics
        per_agent_stats = {}
        for ts_id in ts_ids:
            stats = {}
            if per_agent_rewards[ts_id]:
                stats["mean_reward"] = float(np.mean(per_agent_rewards[ts_id]))
                stats["std_reward"] = float(np.std(per_agent_rewards[ts_id]))
            if per_agent_raw_rewards[ts_id]:
                stats["mean_raw_reward"] = float(np.mean(per_agent_raw_rewards[ts_id]))
                stats["std_raw_reward"] = float(np.std(per_agent_raw_rewards[ts_id]))
            if stats:
                per_agent_stats[ts_id] = stats
        results["per_agent_stats"] = per_agent_stats
        
        if episode_waiting_times:
            results["mean_waiting_time"] = float(np.mean(episode_waiting_times))
            results["std_waiting_time"] = float(np.std(episode_waiting_times))
        
        if episode_avg_speeds:
            results["mean_avg_speed"] = float(np.mean(episode_avg_speeds))
            results["std_avg_speed"] = float(np.std(episode_avg_speeds))
        
        if episode_total_halts:
            results["mean_total_halts"] = float(np.mean(episode_total_halts))
            results["std_total_halts"] = float(np.std(episode_total_halts))
        
        print("\n" + "="*80)
        print("EVALUATION RESULTS")
        print("="*80)
        print(f"\n  🎯 RAW Reward (actual traffic performance):")
        print(f"     Mean: {results['mean_raw_reward']:.2f} ± {results['std_raw_reward']:.2f}")
        print(f"     Min/Max: {results['min_raw_reward']:.2f} / {results['max_raw_reward']:.2f}")
        print(f"\n  📊 Normalized Reward (what training sees):")
        print(f"     Mean: {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
        print(f"     Min/Max: {results['min_reward']:.2f} / {results['max_reward']:.2f}")
        print(f"\n  📏 Episode Length: {results['mean_length']:.1f}")
        
        if "mean_waiting_time" in results:
            print(f"  ⏱ Mean Waiting Time: {results['mean_waiting_time']:.2f} ± {results.get('std_waiting_time', 0):.2f}")
        if "mean_avg_speed" in results:
            print(f"  🚗 Mean Average Speed: {results['mean_avg_speed']:.2f} ± {results.get('std_avg_speed', 0):.2f}")
        if "mean_total_halts" in results:
            print(f"  🛑 Mean Total Halts: {results['mean_total_halts']:.2f} ± {results.get('std_total_halts', 0):.2f}")
        
        print("\n  Per-Agent Rewards (raw / normalized):")
        for ts_id, stats in per_agent_stats.items():
            raw_str = f"{stats.get('mean_raw_reward', 0):.2f}" if 'mean_raw_reward' in stats else "N/A"
            norm_str = f"{stats.get('mean_reward', 0):.2f}" if 'mean_reward' in stats else "N/A"
            print(f"    {ts_id}: raw={raw_str}, norm={norm_str}")
        
        print("="*80 + "\n")
        
        # Save results
        if output_file:
            with open(output_file, "w") as f:
                json.dump(results, f, indent=2)
            print(f"✓ Results saved to: {output_file}")
        
        return results
        
    finally:
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate MGMQ-PPO model on traffic signal control"
    )
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to checkpoint directory")
    parser.add_argument("--network", type=str, default="grid4x4",
                        choices=["grid4x4", "4x4loop", "network_test", "zurich", "PhuQuoc", "test", "test1", "osm", "leductho"],
                        help="Network name")
    parser.add_argument("--episodes", type=int, default=10,
                        help="Number of evaluation episodes")
    parser.add_argument("--gui", action="store_true",
                        help="Use SUMO GUI for visualization")
    parser.add_argument("--render", action="store_true",
                        help="Render environment")
    parser.add_argument("--output", type=str, default=None,
                        help="Output file for results (JSON)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--no-training-config", action="store_true",
                        help="Do not load training config, use defaults")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to model_config.yml (default: src/config/model_config.yml)")
    parser.add_argument("--cycle-mode", type=str, default=None,
                        choices=["fixed", "native", "per_ts", "random"],
                        help="Evaluate with this cycle mode instead of the training schedule")
    parser.add_argument("--cycle-default", type=int, default=None,
                        help="Default cycle length (s) for --cycle-mode fixed/per_ts")
    parser.add_argument("--cycle-per-ts", type=str, default=None,
                        help='Per-intersection cycles as JSON, e.g. \'{"A0": 90, "A1": 120}\'')
    add_scenario_eval_args(parser)
    
    args = parser.parse_args()
    
    evaluate_mgmq(
        checkpoint_path=args.checkpoint,
        network_name=args.network,
        num_episodes=args.episodes,
        use_gui=args.gui,
        render=args.render,
        output_file=args.output,
        seed=args.seed,
        use_training_config=not args.no_training_config,
        config_path=args.config,
        cycle_mode=args.cycle_mode,
        cycle_default=args.cycle_default,
        cycle_per_ts=args.cycle_per_ts,
        grid_args=args,
    )
