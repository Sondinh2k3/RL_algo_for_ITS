"""SMDP discount / time-weighted loss in MGMQPPOTorchPolicy (needs Ray + PyTorch)."""

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

pytest.importorskip("torch")
pytest.importorskip("ray.rllib")

import gymnasium as gym  # noqa: E402
from ray.rllib.algorithms.ppo.ppo_torch_policy import PPOTorchPolicy  # noqa: E402
from ray.rllib.evaluation.postprocessing import Postprocessing, compute_advantages  # noqa: E402
from ray.rllib.policy.sample_batch import SampleBatch, concat_samples  # noqa: E402

from src.algorithm.mgmq_ppo import (  # noqa: E402
    CYCLE_GROUP,
    CYCLE_WEIGHT,
    MGMQPPOConfig,
    MGMQPPOTorchPolicy,
)

OBS_SPACE = gym.spaces.Box(0.0, 1.0, shape=(6,), dtype=np.float32)
ACT_SPACE = gym.spaces.MultiDiscrete([7] * 8)


def make_policy(**extra):
    config = (
        MGMQPPOConfig()
        .api_stack(enable_rl_module_and_learner=False, enable_env_runner_and_connector_v2=False)
        .framework("torch")
        .training(train_batch_size=64, minibatch_size=32, num_epochs=1, gamma=0.99, lambda_=0.95,
                  model={"fcnet_hiddens": [16]})
    ).to_dict()
    config.update({"kl_coeff_floor": 0.01, "cycle_reference": 120.0, "cycle_group_edges": [80, 115]})
    config.update(extra)
    return MGMQPPOTorchPolicy(OBS_SPACE, ACT_SPACE, config)


def make_trajectory(policy, n=20, cycle=60, terminated=False, seed=0):
    rng = np.random.default_rng(seed)
    obs = rng.random((n + 1, 6)).astype(np.float32)
    actions, _, extra = policy.compute_actions(obs[:n], explore=True)
    return SampleBatch({
        SampleBatch.OBS: obs[:n],
        SampleBatch.NEXT_OBS: obs[1:],
        SampleBatch.ACTIONS: actions,
        SampleBatch.REWARDS: rng.normal(size=n).astype(np.float32),
        SampleBatch.TERMINATEDS: np.array([False] * (n - 1) + [terminated]),
        SampleBatch.TRUNCATEDS: np.array([False] * (n - 1) + [not terminated]),
        SampleBatch.INFOS: np.array([{"cycle_time": cycle, "raw_reward": 0.0}] * n, dtype=object),
        SampleBatch.EPS_ID: np.zeros(n, dtype=np.int64),
        SampleBatch.AGENT_INDEX: np.zeros(n, dtype=np.int64),
        SampleBatch.T: np.arange(n),
        **extra,
    })


@pytest.mark.parametrize("terminated", [False, True])
def test_flags_off_matches_rllib(terminated):
    policy = make_policy(smdp_discount=False, smdp_scale_lambda=False, time_weighted_loss=False)
    traj = make_trajectory(policy, cycle=60, terminated=terminated)
    ours = policy.postprocess_trajectory(copy.deepcopy(traj))
    ref = PPOTorchPolicy.postprocess_trajectory(policy, copy.deepcopy(traj))
    for key in (Postprocessing.ADVANTAGES, Postprocessing.VALUE_TARGETS):
        np.testing.assert_allclose(ours[key], ref[key], rtol=1e-6, atol=1e-6)
    assert np.all(ours[CYCLE_WEIGHT] == 1.0)
    assert np.all(ours[CYCLE_GROUP] == 0)  # 60 s < 80 s edge


def test_smdp_discount_uses_cycle_ratio():
    policy = make_policy(smdp_discount=True, smdp_scale_lambda=True, time_weighted_loss=True)
    traj = make_trajectory(policy, cycle=60, terminated=True)
    ours = policy.postprocess_trajectory(copy.deepcopy(traj))

    expected = compute_advantages(
        copy.deepcopy(traj), last_r=0.0, gamma=0.99 ** 0.5, lambda_=0.95 ** 0.5,
        use_gae=True, use_critic=True,
    )
    np.testing.assert_allclose(ours[Postprocessing.ADVANTAGES], expected[Postprocessing.ADVANTAGES], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(ours[CYCLE_WEIGHT], 0.5)


def test_dummy_batch_without_infos_gets_columns():
    policy = make_policy(time_weighted_loss=True)
    assert CYCLE_WEIGHT in policy.view_requirements
    assert CYCLE_GROUP in policy.view_requirements


def test_cycle_columns_reach_loss(monkeypatch):
    policy = make_policy(smdp_discount=True, time_weighted_loss=True)
    seen = {}
    orig_loss = MGMQPPOTorchPolicy.loss

    def spy(self, model, dist_class, train_batch):
        seen["keys"] = set(train_batch.keys())
        seen["w"] = train_batch[CYCLE_WEIGHT].detach().cpu().numpy().copy()
        return orig_loss(self, model, dist_class, train_batch)

    monkeypatch.setattr(MGMQPPOTorchPolicy, "loss", spy)
    batch = concat_samples([
        policy.postprocess_trajectory(make_trajectory(policy, n=32, cycle=60, seed=1)),
        policy.postprocess_trajectory(make_trajectory(policy, n=32, cycle=150, seed=2)),
    ])
    stats = policy.learn_on_batch(batch)
    assert {CYCLE_WEIGHT, CYCLE_GROUP} <= seen["keys"]
    assert set(np.round(np.unique(seen["w"]), 3)) <= {0.5, 1.25}
    learner = stats.get("learner_stats", stats)
    assert "cycle_weight_mean" in learner and "cycle_weight_std" in learner
