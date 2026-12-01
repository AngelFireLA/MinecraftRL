import copy
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv

from bed_defense_features import BedDefenseFlatFeaturesExtractor
from fast_ppo import (
    CUDA_GRAPH_BACKEND,
    SB3_BACKEND,
    FastPPO,
    install_fast_rollout_forward,
)

CUDA = torch.cuda.is_available()

BED_OBSERVATION_SPACE = spaces.Dict(
    {
        "grid": spaces.Box(0, 1, (8, 4, 7, 8), np.uint8),
        "state": spaces.Box(-1.0, 1.0, (24,), np.float32),
    }
)
BED_ACTION_SPACE = spaces.MultiDiscrete([9, 9, 3, 2])
BED_POLICY_KWARGS = {
    "features_extractor_class": BedDefenseFlatFeaturesExtractor,
    "net_arch": {"pi": [128, 64], "vf": [128, 64]},
}


class DeterministicVecEnv(VecEnv):
    """Zero-cost environment whose transitions depend only on step and action.

    Identical action sequences therefore produce identical rollouts, so two
    trainers can be compared transition for transition.
    """

    def __init__(self, observation_space, action_space, num_envs=4, episode_length=13):
        super().__init__(num_envs, observation_space, action_space)
        self.episode_length = episode_length
        self.steps = np.zeros(num_envs, dtype=np.int64)
        self.rng = np.random.default_rng(1234)

    def _observation(self):
        if isinstance(self.observation_space, spaces.Dict):
            return {
                "grid": self.rng.integers(0, 2, (self.num_envs, 8, 4, 7, 8), dtype=np.uint8),
                "state": self.rng.uniform(-1, 1, (self.num_envs, 24)).astype(np.float32),
            }
        shape = self.observation_space.shape
        return self.rng.uniform(-1, 1, (self.num_envs, *shape)).astype(np.float32)

    def reset(self):
        self.steps[:] = 0
        return self._observation()

    def step_async(self, actions):
        self.actions = np.asarray(actions)

    def step_wait(self):
        self.steps += 1
        flat_actions = self.actions.reshape(self.num_envs, -1).astype(np.float32)
        rewards = (flat_actions.sum(axis=1) / 10.0 + self.rng.normal(0, 0.1, self.num_envs)).astype(
            np.float32
        )
        dones = self.steps >= self.episode_length
        observation = self._observation()
        infos = [{} for _ in range(self.num_envs)]
        for index in np.flatnonzero(dones):
            terminal = (
                {key: value[index].copy() for key, value in observation.items()}
                if isinstance(observation, dict)
                else observation[index].copy()
            )
            infos[index]["terminal_observation"] = terminal
            # Exercise SB3's truncation bootstrap path on alternate episodes.
            infos[index]["TimeLimit.truncated"] = bool(index % 2)
            self.steps[index] = 0
        return observation, rewards, dones, infos

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [None] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        pass

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        return [None] * self.num_envs

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs


def bed_env(num_envs=4):
    return DeterministicVecEnv(BED_OBSERVATION_SPACE, BED_ACTION_SPACE, num_envs)


def make_pair(make_env, fast_kwargs, **ppo_kwargs):
    """A stock PPO and a FastPPO with identical seeds and initial weights."""
    reference = PPO(env=make_env(), seed=7, device="cpu", **ppo_kwargs)
    candidate = FastPPO(env=make_env(), seed=7, device="cpu", **fast_kwargs, **ppo_kwargs)
    candidate.policy.load_state_dict(reference.policy.state_dict())
    return reference, candidate


def learn_identically(reference, candidate, timesteps):
    """Run learn() for both models from the same global RNG state."""
    for model in (reference, candidate):
        torch.manual_seed(99)
        np.random.seed(99)
        model.learn(total_timesteps=timesteps, progress_bar=False)


def assert_parameters_close(test, reference, candidate, atol, rtol=0.0):
    for (name, expected), actual in zip(
        reference.policy.named_parameters(), candidate.policy.parameters()
    ):
        if atol == 0.0 and rtol == 0.0:
            test.assertTrue(torch.equal(expected, actual), name)
        else:
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol, msg=name)


def assert_adam_state_close(test, reference, candidate, atol, rtol):
    expected_state = reference.policy.optimizer.state_dict()["state"]
    actual_state = candidate.policy.optimizer.state_dict()["state"]
    test.assertEqual(expected_state.keys(), actual_state.keys())
    for index, expected in expected_state.items():
        actual = actual_state[index]
        test.assertEqual(float(expected["step"]), float(actual["step"]))
        test.assertEqual(actual["step"].device.type, "cpu")
        for key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(actual[key], expected[key], atol=atol, rtol=rtol)


class FastRolloutForwardTest(unittest.TestCase):
    def assert_forward_matches_sb3(self, model, observation):
        policy = model.policy
        obs_tensor, _ = policy.obs_to_tensor(observation)
        with torch.no_grad():
            torch.manual_seed(5)
            expected = type(policy).forward(policy, obs_tensor)
            torch.manual_seed(5)
            actual = policy(obs_tensor)
        for left, right in zip(expected, actual):
            self.assertEqual(left.shape, right.shape)
            self.assertEqual(left.dtype, right.dtype)
            self.assertTrue(torch.equal(left, right))

    def test_multidiscrete_dict_policy_is_bit_identical(self) -> None:
        model = FastPPO(
            "MultiInputPolicy", bed_env(), policy_kwargs=BED_POLICY_KWARGS,
            update_device="cpu", device="cpu", seed=3,
        )
        self.assertEqual(model.acceleration_summary()["rollout_inference"], "fast")
        self.assert_forward_matches_sb3(model, bed_env()._observation())

    def test_discrete_box_policy_is_bit_identical(self) -> None:
        env = DeterministicVecEnv(spaces.Box(-1, 1, (6,), np.float32), spaces.Discrete(5))
        model = FastPPO("MlpPolicy", env, update_device="cpu", device="cpu", seed=3)
        self.assert_forward_matches_sb3(model, env._observation())

    def test_deterministic_calls_keep_sb3_forward(self) -> None:
        model = FastPPO(
            "MultiInputPolicy", bed_env(), policy_kwargs=BED_POLICY_KWARGS,
            update_device="cpu", device="cpu",
        )
        obs_tensor, _ = model.policy.obs_to_tensor(bed_env()._observation())
        with torch.no_grad():
            expected = type(model.policy).forward(model.policy, obs_tensor, True)
            actual = model.policy(obs_tensor, deterministic=True)
        self.assertTrue(torch.equal(expected[0], actual[0]))

    def test_gaussian_policies_keep_sb3_forward(self) -> None:
        env = DeterministicVecEnv(
            spaces.Box(-1, 1, (6,), np.float32), spaces.Box(-1, 1, (2,), np.float32)
        )
        model = FastPPO("MlpPolicy", env, update_device="cpu", device="cpu")
        summary = model.acceleration_summary()
        self.assertEqual(summary["rollout_inference"], SB3_BACKEND)
        self.assertIn("not categorical", summary["rollout_inference_detail"])
        self.assertNotIn("forward", model.policy.__dict__)
        with self.assertRaises(ValueError):
            install_fast_rollout_forward(model.policy)

    def test_sb3_mode_leaves_policy_untouched(self) -> None:
        model = FastPPO(
            "MultiInputPolicy", bed_env(), policy_kwargs=BED_POLICY_KWARGS,
            update_device="cpu", rollout_inference="sb3", device="cpu",
        )
        self.assertNotIn("forward", model.policy.__dict__)

    def test_deepcopy_rebinds_fast_forward(self) -> None:
        model = FastPPO(
            "MultiInputPolicy", bed_env(), policy_kwargs=BED_POLICY_KWARGS,
            update_device="cpu", device="cpu",
        )
        clone = copy.deepcopy(model.policy)
        self.assertIs(clone.forward.__self__, clone)

    def test_cpu_training_with_fast_rollouts_is_bit_identical_to_sb3(self) -> None:
        reference, candidate = make_pair(
            bed_env,
            {"update_device": "cpu"},
            policy="MultiInputPolicy",
            n_steps=32,
            batch_size=32,
            n_epochs=2,
            policy_kwargs=BED_POLICY_KWARGS,
        )
        learn_identically(reference, candidate, 3 * 32 * 4)
        assert_parameters_close(self, reference, candidate, atol=0.0)
        for name in ("actions", "values", "log_probs", "rewards"):
            np.testing.assert_array_equal(
                getattr(candidate.rollout_buffer, name),
                getattr(reference.rollout_buffer, name),
            )


class ConfigurationTest(unittest.TestCase):
    def test_auto_falls_back_without_cuda(self) -> None:
        with patch("torch.cuda.is_available", return_value=False):
            model = FastPPO(
                "MultiInputPolicy", bed_env(), policy_kwargs=BED_POLICY_KWARGS,
                device="cpu",
            )
        summary = model.acceleration_summary()
        self.assertEqual(summary["update_backend"], SB3_BACKEND)
        self.assertIn("CUDA is not available", summary["update_backend_detail"])

    def test_explicit_cuda_raises_when_unsupported(self) -> None:
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "CUDA is not available"):
                FastPPO(
                    "MultiInputPolicy", bed_env(), policy_kwargs=BED_POLICY_KWARGS,
                    update_device="cuda", device="cpu",
                )

    def test_rejects_unknown_modes(self) -> None:
        with self.assertRaises(ValueError):
            FastPPO("MlpPolicy", bed_env_box(), update_device="tpu", device="cpu")
        with self.assertRaises(ValueError):
            FastPPO("MlpPolicy", bed_env_box(), rollout_inference="jit", device="cpu")

    def test_options_are_not_saved_and_checkpoints_load_as_ppo(self) -> None:
        model = FastPPO(
            "MultiInputPolicy", bed_env(), policy_kwargs=BED_POLICY_KWARGS,
            update_device="cpu", device="cpu",
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model"
            model.save(path)
            loaded = PPO.load(path, device="cpu")
            for name in ("update_device", "rollout_inference", "_graph_update", "update_backend"):
                self.assertFalse(hasattr(loaded, name), name)
            reloaded = FastPPO.load(path, device="cpu", update_device="cpu")
            self.assertEqual(reloaded.acceleration_summary()["rollout_inference"], "fast")
            self.assertIn("forward", reloaded.policy.__dict__)


def bed_env_box():
    return DeterministicVecEnv(spaces.Box(-1, 1, (6,), np.float32), spaces.MultiDiscrete([3, 2]))


@unittest.skipUnless(CUDA, "CUDA is required for the CUDA-graph update")
class CudaGraphUpdateTest(unittest.TestCase):
    # CPU and CUDA kernels round differently; after several Adam steps the
    # weights still agree far below one learning-rate step (1e-4..3e-4).
    ATOL = 2e-5
    RTOL = 1e-4

    def assert_matches_sb3(self, reference, candidate):
        self.assertEqual(candidate.update_backend, CUDA_GRAPH_BACKEND)
        self.assertEqual(reference._n_updates, candidate._n_updates)
        assert_parameters_close(self, reference, candidate, self.ATOL, self.RTOL)
        assert_adam_state_close(self, reference, candidate, 1e-6, 1e-3)
        expected = reference.logger.name_to_value
        actual = candidate.logger.name_to_value
        for key in (
            "train/policy_gradient_loss",
            "train/value_loss",
            "train/entropy_loss",
            "train/approx_kl",
            "train/clip_fraction",
            "train/loss",
            "train/explained_variance",
            "train/learning_rate",
            "train/clip_range",
        ):
            self.assertAlmostEqual(float(actual[key]), float(expected[key]), delta=1e-4 + 1e-3 * abs(float(expected[key])), msg=key)

    def bed_pair(self, **overrides):
        kwargs = {
            "policy": "MultiInputPolicy",
            "n_steps": 64,
            "batch_size": 64,
            "n_epochs": 3,
            "learning_rate": 3e-4,
            "policy_kwargs": BED_POLICY_KWARGS,
        }
        kwargs.update(overrides)
        return make_pair(bed_env, {"update_device": "cuda"}, **kwargs)

    def test_matches_sb3_over_several_updates(self) -> None:
        reference, candidate = self.bed_pair()
        learn_identically(reference, candidate, 3 * 64 * 4)
        self.assert_matches_sb3(reference, candidate)

    def test_target_kl_early_stop_matches_sb3(self) -> None:
        reference, candidate = self.bed_pair(target_kl=1e-9, n_epochs=5)
        learn_identically(reference, candidate, 2 * 64 * 4)
        # Stops on the second minibatch of each update: one counted epoch each.
        self.assertEqual(reference._n_updates, 2)
        self.assert_matches_sb3(reference, candidate)

    def test_partial_final_minibatch_and_value_clipping(self) -> None:
        reference, candidate = self.bed_pair(
            batch_size=96, clip_range_vf=0.2, ent_coef=0.01
        )
        learn_identically(reference, candidate, 2 * 64 * 4)
        self.assert_matches_sb3(reference, candidate)
        self.assertEqual(
            sorted(candidate._graph_update.graphs), [64, 96]
        )

    def test_discrete_actions_with_box_observations(self) -> None:
        def make_env():
            return DeterministicVecEnv(spaces.Box(-1, 1, (6,), np.float32), spaces.Discrete(5))

        reference, candidate = make_pair(
            make_env, {"update_device": "cuda"}, policy="MlpPolicy",
            n_steps=32, batch_size=32, n_epochs=2,
        )
        learn_identically(reference, candidate, 3 * 32 * 4)
        self.assert_matches_sb3(reference, candidate)

    def test_edits_between_updates_are_respected(self) -> None:
        """Callbacks may change weights, Adam moments and coefficients mid-run."""
        reference, candidate = self.bed_pair()
        learn_identically(reference, candidate, 64 * 4)
        for model in (reference, candidate):
            with torch.no_grad():
                model.policy.action_net.bias.zero_()
                for value in model.policy.optimizer.state[model.policy.action_net.bias].values():
                    if value.dim():
                        value.zero_()
            model.ent_coef = 0.05
            torch.manual_seed(3)
            np.random.seed(3)
            model.learn(total_timesteps=64 * 4, reset_num_timesteps=False, progress_bar=False)
        self.assert_matches_sb3(reference, candidate)

    def test_resumed_checkpoint_continues_like_sb3(self) -> None:
        reference, candidate = self.bed_pair()
        learn_identically(reference, candidate, 64 * 4)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint"
            candidate.save(path)
            resumed_reference = PPO.load(path, env=bed_env(), device="cpu")
            resumed_candidate = FastPPO.load(path, env=bed_env(), device="cpu", update_device="cuda")
        assert_parameters_close(self, resumed_reference, resumed_candidate, atol=0.0)
        for model in (resumed_reference, resumed_candidate):
            torch.manual_seed(4)
            np.random.seed(4)
            model.learn(total_timesteps=64 * 4, reset_num_timesteps=False, progress_bar=False)
        self.assert_matches_sb3(resumed_reference, resumed_candidate)

    def test_failed_update_falls_back_to_identical_sb3_update(self) -> None:
        reference, candidate = make_pair(
            bed_env, {"update_device": "auto"}, policy="MultiInputPolicy",
            n_steps=64, batch_size=64, n_epochs=2, policy_kwargs=BED_POLICY_KWARGS,
        )
        with patch(
            "fast_ppo.CudaGraphPPOUpdate._capture", side_effect=RuntimeError("boom")
        ), self.assertWarnsRegex(RuntimeWarning, "boom"):
            learn_identically(reference, candidate, 64 * 4)
        self.assertEqual(candidate.update_backend, SB3_BACKEND)
        assert_parameters_close(self, reference, candidate, atol=0.0)
        self.assertEqual(reference._n_updates, candidate._n_updates)


if __name__ == "__main__":
    unittest.main()
