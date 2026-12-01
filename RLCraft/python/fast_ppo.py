"""PPO with a faster rollout policy call and an optional CUDA-graph update.

Both paths keep Stable-Baselines3 PPO semantics:

* Rollouts: ``FastPPO`` replaces only the policy call SB3 makes once per vector
  step. Categorical heads are sampled with the same ``torch.multinomial`` calls,
  in the same order and from the same normalized logits as
  ``torch.distributions.Categorical``. Actions, values and log-probabilities are
  therefore bit-identical to SB3 for the same RNG state. The saving comes from
  not constructing distribution objects (and validating their arguments) on
  every step, which dominated the policy call for these small MLPs.

* Updates: with the ``cuda-graph`` backend the epoch/minibatch loop runs on the
  GPU by replaying two captured CUDA graphs per minibatch: forward + loss +
  backward, then gradient clipping + Adam. On a Windows (WDDM) laptop GPU,
  eager PyTorch pays several microseconds of CPU time per kernel launch and SB3
  adds five host syncs per minibatch, so the GPU lost to the CPU before graphs.

  The CPU policy and its Adam state remain the canonical copy. Every
  ``train()`` uploads them, replays the graphs and copies the result back, so
  callbacks that edit weights, optimizer moments or hyperparameters between
  updates, checkpoints, and plain ``PPO.load`` behave exactly as with SB3.
  Minibatch order uses the same ``np.random.permutation`` calls as SB3's
  rollout buffer, and ``target_kl`` early stopping is decided on the host
  before the optimizer step, as in SB3.
"""

from __future__ import annotations

import types
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch as th
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.distributions import (
    CategoricalDistribution,
    MultiCategoricalDistribution,
)
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.utils import explained_variance

UPDATE_DEVICES = ("auto", "cpu", "cuda")
ROLLOUT_INFERENCE_MODES = ("fast", "sb3")
CUDA_GRAPH_BACKEND = "cuda-graph"
SB3_BACKEND = "sb3"

# Indices into the per-minibatch statistics written by the forward graph.
_POLICY_LOSS, _CLIP_FRACTION, _VALUE_LOSS, _ENTROPY_LOSS, _APPROX_KL, _LOSS = range(6)


# --------------------------------------------------------------------------
# Rollout inference
# --------------------------------------------------------------------------


def _categorical_action_dims(policy: ActorCriticPolicy) -> list[int]:
    distribution = policy.action_dist
    if isinstance(distribution, MultiCategoricalDistribution):
        return [int(size) for size in distribution.action_dims]
    return [int(distribution.action_dim)]


def fast_rollout_unsupported_reason(policy: Any) -> str | None:
    """Return why the fast rollout forward cannot replace ``policy.forward``."""
    if not isinstance(policy, ActorCriticPolicy):
        return f"{type(policy).__name__} is not an SB3 ActorCriticPolicy"
    if type(policy).forward is not ActorCriticPolicy.forward:
        return f"{type(policy).__name__} overrides forward()"
    if (
        type(policy)._get_action_dist_from_latent
        is not ActorCriticPolicy._get_action_dist_from_latent
    ):
        return f"{type(policy).__name__} overrides its action distribution"
    if policy.use_sde:
        return "state-dependent exploration is enabled"
    if not isinstance(
        policy.action_dist, (CategoricalDistribution, MultiCategoricalDistribution)
    ):
        return f"{type(policy.action_dist).__name__} actions are not categorical"
    return None


def sample_categorical_heads(
    logits: th.Tensor, action_dims: list[int]
) -> tuple[th.Tensor, th.Tensor]:
    """Sample each categorical head exactly as ``torch.distributions.Categorical``.

    ``Categorical(logits=x)`` stores ``x - x.logsumexp(-1)``, derives ``probs``
    with ``softmax`` and samples with ``multinomial(probs, 1, True)``. Matching
    those calls, in head order, consumes the RNG identically and returns the
    same actions and log-probabilities.
    """
    actions = []
    log_probs = []
    for head_logits in th.split(logits, action_dims, dim=1):
        normalized = head_logits - head_logits.logsumexp(dim=-1, keepdim=True)
        action = th.multinomial(F.softmax(normalized, dim=-1), 1, True)
        actions.append(action)
        log_probs.append(normalized.gather(-1, action))
    return th.cat(actions, dim=1), th.cat(log_probs, dim=1).sum(dim=1)


def _fast_actor_critic_forward(
    self: ActorCriticPolicy, obs: Any, deterministic: bool = False
) -> tuple[th.Tensor, th.Tensor, th.Tensor]:
    """Drop-in replacement for ``ActorCriticPolicy.forward`` with categorical heads."""
    if deterministic:
        return type(self).forward(self, obs, deterministic)
    features = self.extract_features(obs)
    if self.share_features_extractor:
        latent_pi, latent_vf = self.mlp_extractor(features)
    else:
        pi_features, vf_features = features
        latent_pi = self.mlp_extractor.forward_actor(pi_features)
        latent_vf = self.mlp_extractor.forward_critic(vf_features)
    values = self.value_net(latent_vf)
    actions, log_prob = sample_categorical_heads(
        self.action_net(latent_pi), _categorical_action_dims(self)
    )
    actions = actions.reshape((-1, *self.action_space.shape))
    return actions, values, log_prob


def install_fast_rollout_forward(policy: ActorCriticPolicy) -> None:
    """Route ``policy(obs)`` through the fast forward; checkpoints are unaffected.

    The bound method is an instance attribute, so state dicts, ``predict`` and
    ``evaluate_actions`` are untouched, and ``copy.deepcopy`` rebinds it to the
    copy. SB3 calls ``policy(obs)`` only while collecting rollouts.
    """
    reason = fast_rollout_unsupported_reason(policy)
    if reason is not None:
        raise ValueError(f"fast rollout inference is unavailable: {reason}")
    policy.forward = types.MethodType(_fast_actor_critic_forward, policy)


# --------------------------------------------------------------------------
# CUDA-graph PPO update
# --------------------------------------------------------------------------


def cuda_graph_update_unsupported_reason(model: PPO) -> str | None:
    """Return why the CUDA-graph update cannot reproduce ``PPO.train`` here."""
    if not th.cuda.is_available():
        return "CUDA is not available"
    if th.device(model.device).type != "cpu":
        return f"the model already runs on {model.device}"
    policy = model.policy
    if not isinstance(policy, ActorCriticPolicy):
        return f"{type(policy).__name__} is not an SB3 ActorCriticPolicy"
    if type(policy).evaluate_actions is not ActorCriticPolicy.evaluate_actions:
        return f"{type(policy).__name__} overrides evaluate_actions()"
    if model.use_sde:
        return "state-dependent exploration is enabled"
    if not isinstance(model.action_space, (spaces.Discrete, spaces.MultiDiscrete)):
        return f"{type(model.action_space).__name__} action spaces are not supported"
    optimizer = policy.optimizer
    if type(optimizer) is not th.optim.Adam:
        return f"{type(optimizer).__name__} optimizers are not supported"
    if len(optimizer.param_groups) != 1:
        return "the optimizer has more than one parameter group"
    group = optimizer.param_groups[0]
    if group.get("amsgrad") or group.get("differentiable"):
        return "AMSGrad/differentiable Adam is not supported"
    return None


@dataclass
class _MinibatchGraphs:
    index: th.Tensor
    forward_backward: th.cuda.CUDAGraph
    optimizer_step: th.cuda.CUDAGraph


class CudaGraphPPOUpdate:
    """Owns the GPU learner copy, static rollout tensors and captured graphs."""

    def __init__(self, model: PPO, device: th.device | str = "cuda") -> None:
        self.device = th.device(device)
        cpu_policy = model.policy
        self.cpu_policy = cpu_policy
        # Weight initialization draws from the CPU RNG that rollout sampling
        # uses; the learner's initial weights are overwritten anyway.
        with th.random.fork_rng(devices=[]):
            self.learner = model.policy_class(
                model.observation_space,
                model.action_space,
                model.lr_schedule,
                **model.policy_kwargs,
            ).to(self.device)
        cpu_names = [name for name, _ in cpu_policy.named_parameters()]
        learner_names = [name for name, _ in self.learner.named_parameters()]
        if cpu_names != learner_names:
            raise RuntimeError("the GPU learner does not match the policy parameters")
        for cpu_parameter, gpu_parameter in zip(
            cpu_policy.parameters(), self.learner.parameters()
        ):
            if cpu_parameter.shape != gpu_parameter.shape:
                raise RuntimeError("the GPU learner does not match the policy shapes")
        self.cpu_parameters = list(cpu_policy.parameters())
        self.gpu_parameters = list(self.learner.parameters())

        group = cpu_policy.optimizer.param_groups[0]
        # A tensor learning rate lets SB3's schedule change it between captured
        # replays. Adam requires capturable=True for graph capture; the fused
        # kernel updates every parameter in one launch (about 13% faster
        # updates here than the multi-tensor implementation).
        self.optimizer = th.optim.Adam(
            self.gpu_parameters,
            lr=th.tensor(float(group["lr"]), device=self.device),
            betas=tuple(group["betas"]),
            eps=group["eps"],
            weight_decay=group["weight_decay"],
            maximize=group.get("maximize", False),
            fused=True,
            capturable=True,
        )
        self.optimizer_signature = self._optimizer_signature(cpu_policy.optimizer)
        self.signature: tuple[Any, ...] | None = None
        self.graphs: dict[int, _MinibatchGraphs] = {}

        # Static device scalars: the graphs read these, so schedules and
        # callbacks can change coefficients between updates without recapture.
        self.clip_range = self._device_scalar()
        self.clip_range_vf = self._device_scalar()
        self.ent_coef = self._device_scalar()
        self.vf_coef = self._device_scalar()
        self.minibatch_stats = th.zeros(6, device=self.device)
        self.stat_sums = th.zeros(4, device=self.device)
        self.epoch_kl_sum = self._device_scalar()

    def _device_scalar(self) -> th.Tensor:
        return th.zeros((), device=self.device)

    @staticmethod
    def _optimizer_signature(optimizer: th.optim.Optimizer) -> tuple[Any, ...]:
        group = optimizer.param_groups[0]
        return (
            tuple(group["betas"]),
            group["eps"],
            group["weight_decay"],
            group.get("maximize", False),
        )

    # -- static data -------------------------------------------------------

    def _signature(self, model: PPO) -> tuple[Any, ...]:
        buffer = model.rollout_buffer
        observations = buffer.observations
        if isinstance(observations, dict):
            observation_shapes = tuple(
                (key, value.shape) for key, value in sorted(observations.items())
            )
        else:
            observation_shapes = (("", observations.shape),)
        return (
            buffer.buffer_size,
            buffer.n_envs,
            observation_shapes,
            buffer.actions.shape,
            int(model.batch_size),
            bool(model.normalize_advantage),
            model.clip_range_vf is None,
            float(model.max_grad_norm),
        )

    def _allocate(self, model: PPO) -> None:
        buffer = model.rollout_buffer
        total = buffer.buffer_size * buffer.n_envs
        self.total = total

        def flat(array: np.ndarray) -> th.Tensor:
            trailing = array.shape[2:]
            return th.zeros((total, *trailing), dtype=th.float32, device=self.device)

        observations = buffer.observations
        self.dict_observations = isinstance(observations, dict)
        if self.dict_observations:
            self.observations = {key: flat(value) for key, value in observations.items()}
        else:
            self.observations = {"": flat(observations)}
        self.actions = flat(buffer.actions)
        self.old_values = th.zeros(total, device=self.device)
        self.old_log_prob = th.zeros(total, device=self.device)
        self.advantages = th.zeros(total, device=self.device)
        self.returns = th.zeros(total, device=self.device)
        self.permutation = th.zeros(total, dtype=th.long, device=self.device)

    def _upload_rollout(self, model: PPO) -> None:
        """Copy the rollout in SB3's swap-and-flatten (environment-major) order."""
        buffer = model.rollout_buffer
        steps, envs = buffer.buffer_size, buffer.n_envs

        def upload(target: th.Tensor, source: np.ndarray) -> None:
            trailing = target.shape[1:]
            staged = th.from_numpy(np.ascontiguousarray(source)).to(self.device)
            target.view(envs, steps, *trailing).copy_(
                staged.reshape(steps, envs, *trailing).transpose(0, 1)
            )

        observations = buffer.observations
        if self.dict_observations:
            for key, target in self.observations.items():
                upload(target, observations[key])
        else:
            upload(self.observations[""], observations)
        upload(self.actions, buffer.actions)
        upload(self.old_values, buffer.values)
        upload(self.old_log_prob, buffer.log_probs)
        upload(self.advantages, buffer.advantages)
        upload(self.returns, buffer.returns)

    # -- canonical CPU state <-> GPU learner -------------------------------

    @staticmethod
    def _scalar_dtype() -> th.dtype:
        # torch.optim.Adam stores CPU ``step`` with this dtype.
        return th.float64 if th.get_default_dtype() == th.float64 else th.float32

    @th.no_grad()
    def _upload_policy_state(self, model: PPO) -> None:
        cpu_optimizer = model.policy.optimizer
        for cpu_parameter, gpu_parameter in zip(self.cpu_parameters, self.gpu_parameters):
            gpu_parameter.copy_(cpu_parameter)
            gpu_state = self.optimizer.state[gpu_parameter]
            cpu_state = cpu_optimizer.state.get(cpu_parameter)
            if cpu_state:
                gpu_state["step"].copy_(th.as_tensor(cpu_state["step"]))
                gpu_state["exp_avg"].copy_(cpu_state["exp_avg"])
                gpu_state["exp_avg_sq"].copy_(cpu_state["exp_avg_sq"])
            else:
                gpu_state["step"].zero_()
                gpu_state["exp_avg"].zero_()
                gpu_state["exp_avg_sq"].zero_()
            if gpu_parameter.grad is not None:
                gpu_parameter.grad.zero_()
        self.optimizer.param_groups[0]["lr"].fill_(
            float(cpu_optimizer.param_groups[0]["lr"])
        )

    @th.no_grad()
    def _download_policy_state(self, model: PPO) -> None:
        cpu_optimizer = model.policy.optimizer
        for cpu_parameter, gpu_parameter in zip(self.cpu_parameters, self.gpu_parameters):
            cpu_parameter.copy_(gpu_parameter)
            gpu_state = self.optimizer.state[gpu_parameter]
            cpu_state = cpu_optimizer.state[cpu_parameter]
            if not cpu_state:
                cpu_state["exp_avg"] = th.zeros_like(
                    cpu_parameter, memory_format=th.preserve_format
                )
                cpu_state["exp_avg_sq"] = th.zeros_like(
                    cpu_parameter, memory_format=th.preserve_format
                )
            if not th.is_tensor(cpu_state.get("step")):
                # Fresh state, or a pre-tensor checkpoint that stored a float.
                cpu_state["step"] = th.tensor(0.0, dtype=self._scalar_dtype())
            cpu_state["step"].copy_(gpu_state["step"])
            cpu_state["exp_avg"].copy_(gpu_state["exp_avg"])
            cpu_state["exp_avg_sq"].copy_(gpu_state["exp_avg_sq"])

    # -- graph capture -----------------------------------------------------

    def _forward_backward(self, model: PPO, index: th.Tensor) -> None:
        """One SB3 PPO minibatch up to ``loss.backward()``; mirrors ``PPO.train``."""
        if self.dict_observations:
            observations: Any = {
                key: value.index_select(0, index)
                for key, value in self.observations.items()
            }
        else:
            observations = self.observations[""].index_select(0, index)
        actions = self.actions.index_select(0, index)
        if isinstance(model.action_space, spaces.Discrete):
            actions = actions.long().flatten()
        old_values = self.old_values.index_select(0, index)
        old_log_prob = self.old_log_prob.index_select(0, index)
        advantages = self.advantages.index_select(0, index)
        returns = self.returns.index_select(0, index)

        values, log_prob, entropy = self.learner.evaluate_actions(observations, actions)
        values = values.flatten()
        if model.normalize_advantage and len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        ratio = th.exp(log_prob - old_log_prob)
        policy_loss_1 = advantages * ratio
        policy_loss_2 = advantages * th.clamp(
            ratio, 1 - self.clip_range, 1 + self.clip_range
        )
        policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()
        clip_fraction = th.mean((th.abs(ratio - 1) > self.clip_range).float())
        if model.clip_range_vf is None:
            values_pred = values
        else:
            values_pred = old_values + th.clamp(
                values - old_values, -self.clip_range_vf, self.clip_range_vf
            )
        value_loss = F.mse_loss(returns, values_pred)
        if entropy is None:
            entropy_loss = -th.mean(-log_prob)
        else:
            entropy_loss = -th.mean(entropy)
        loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss
        with th.no_grad():
            log_ratio = log_prob - old_log_prob
            approx_kl = th.mean((th.exp(log_ratio) - 1) - log_ratio)
        loss.backward()
        with th.no_grad():
            stats = th.stack(
                [policy_loss, clip_fraction, value_loss, entropy_loss, approx_kl, loss]
            ).detach()
            self.minibatch_stats.copy_(stats)
            self.stat_sums.add_(stats[:4])
            self.epoch_kl_sum.add_(approx_kl)
        # SB3's distribution keeps the last logits, and with them this autograd
        # graph, alive. A warmup graph surviving into capture would make the
        # captured backward accumulate gradients on the wrong stream.
        self.learner.action_dist.distribution = None

    def _optimizer_step(self, model: PPO) -> None:
        th.nn.utils.clip_grad_norm_(self.gpu_parameters, model.max_grad_norm)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=False)

    def _capture(self, model: PPO) -> None:
        total, batch_size = self.total, int(model.batch_size)
        sizes = {min(batch_size, total)}
        if total % batch_size:
            sizes.add(total % batch_size)
        distribution_class = th.distributions.Distribution
        previous_validation = distribution_class._validate_args
        # Argument validation synchronizes with the host, which capture forbids.
        # Replays run no Python, so the setting only matters while capturing.
        distribution_class.set_default_validate_args(False)
        self.learner.set_training_mode(True)
        try:
            indices = {size: th.arange(size, device=self.device) for size in sizes}
            side_stream = th.cuda.Stream()
            side_stream.wait_stream(th.cuda.current_stream())
            with th.cuda.stream(side_stream):
                for _ in range(3):
                    for index in indices.values():
                        self._forward_backward(model, index)
                        self._optimizer_step(model)
            th.cuda.current_stream().wait_stream(side_stream)
            self.optimizer.zero_grad(set_to_none=False)
            self.graphs = {}
            for size, index in indices.items():
                forward_backward = th.cuda.CUDAGraph()
                with th.cuda.graph(forward_backward):
                    self._forward_backward(model, index)
                optimizer_step = th.cuda.CUDAGraph()
                with th.cuda.graph(optimizer_step):
                    self._optimizer_step(model)
                self.graphs[size] = _MinibatchGraphs(
                    index, forward_backward, optimizer_step
                )
        finally:
            distribution_class.set_default_validate_args(previous_validation)
        th.cuda.synchronize(self.device)

    # -- public ------------------------------------------------------------

    def matches(self, model: PPO) -> bool:
        """True while the policy object and Adam hyperparameters are unchanged."""
        return (
            self.cpu_policy is model.policy
            and self.optimizer_signature
            == self._optimizer_signature(model.policy.optimizer)
        )

    def train(self, model: PPO) -> None:
        """Run ``PPO.train`` for the current rollout buffer on the GPU."""
        policy = model.policy
        policy.set_training_mode(True)
        model._update_learning_rate(policy.optimizer)
        clip_range = model.clip_range(model._current_progress_remaining)
        clip_range_vf = None
        if model.clip_range_vf is not None:
            clip_range_vf = model.clip_range_vf(model._current_progress_remaining)

        signature = self._signature(model)
        if signature != self.signature:
            self._allocate(model)
            self._capture(model)
            self.signature = signature

        self._upload_rollout(model)
        self._upload_policy_state(model)
        self.clip_range.fill_(float(clip_range))
        self.clip_range_vf.fill_(float(clip_range_vf) if clip_range_vf is not None else 0.0)
        self.ent_coef.fill_(float(model.ent_coef))
        self.vf_coef.fill_(float(model.vf_coef))
        self.stat_sums.zero_()

        total, batch_size = self.total, int(model.batch_size)
        minibatches = 0
        epoch_minibatches = 0
        continue_training = True
        for epoch in range(model.n_epochs):
            # SB3's rollout buffer draws one permutation per epoch from NumPy's
            # global RNG; drawing it here keeps the minibatch order identical.
            self.permutation.copy_(th.from_numpy(np.random.permutation(total)))
            self.epoch_kl_sum.zero_()
            epoch_minibatches = 0
            start = 0
            while start < total:
                graphs = self.graphs[min(batch_size, total - start)]
                graphs.index.copy_(self.permutation[start : start + batch_size])
                graphs.forward_backward.replay()
                minibatches += 1
                epoch_minibatches += 1
                if model.target_kl is not None:
                    approx_kl_div = np.float32(
                        self.minibatch_stats[_APPROX_KL].item()
                    )
                    if approx_kl_div > 1.5 * model.target_kl:
                        continue_training = False
                        if model.verbose >= 1:
                            print(
                                f"Early stopping at step {epoch} due to reaching "
                                f"max kl: {approx_kl_div:.2f}"
                            )
                        break
                graphs.optimizer_step.replay()
                start += batch_size
            model._n_updates += 1
            if not continue_training:
                break

        self._download_policy_state(model)
        sums = self.stat_sums.tolist()
        last = self.minibatch_stats.tolist()
        approx_kl_mean = self.epoch_kl_sum.item() / max(epoch_minibatches, 1)
        buffer = model.rollout_buffer
        explained_var = explained_variance(
            buffer.values.flatten(), buffer.returns.flatten()
        )

        logger = model.logger
        logger.record("train/entropy_loss", sums[_ENTROPY_LOSS] / minibatches)
        logger.record("train/policy_gradient_loss", sums[_POLICY_LOSS] / minibatches)
        logger.record("train/value_loss", sums[_VALUE_LOSS] / minibatches)
        logger.record("train/approx_kl", approx_kl_mean)
        logger.record("train/clip_fraction", sums[_CLIP_FRACTION] / minibatches)
        logger.record("train/loss", last[_LOSS])
        logger.record("train/explained_variance", explained_var)
        if hasattr(policy, "log_std"):
            logger.record("train/std", th.exp(policy.log_std).mean().item())
        logger.record("train/n_updates", model._n_updates, exclude="tensorboard")
        logger.record("train/clip_range", clip_range)
        if clip_range_vf is not None:
            logger.record("train/clip_range_vf", clip_range_vf)


# --------------------------------------------------------------------------
# Algorithm
# --------------------------------------------------------------------------


class FastPPO(PPO):
    """SB3 PPO with the fast rollout forward and optional CUDA-graph updates.

    ``rollout_inference``: ``"fast"`` (default) or ``"sb3"``.
    ``update_device``: ``"auto"`` uses the CUDA-graph update when CUDA is
    available and the model and policy are supported, otherwise SB3's update;
    ``"cuda"`` requires the CUDA-graph update; ``"cpu"`` always uses SB3's.

    Neither option is saved: checkpoints remain ordinary SB3 PPO checkpoints.
    """

    def __init__(
        self,
        *args: Any,
        update_device: str = "auto",
        rollout_inference: str = "fast",
        **kwargs: Any,
    ) -> None:
        self.update_device = update_device
        self.rollout_inference = rollout_inference
        self._graph_update: CudaGraphPPOUpdate | None = None
        self.update_backend = SB3_BACKEND
        self.update_backend_reason = "not initialized"
        self.rollout_inference_backend = SB3_BACKEND
        self.rollout_inference_reason = "not initialized"
        super().__init__(*args, **kwargs)

    def _excluded_save_params(self) -> list[str]:
        return [
            *super()._excluded_save_params(),
            "update_device",
            "rollout_inference",
            "_graph_update",
            "update_backend",
            "update_backend_reason",
            "rollout_inference_backend",
            "rollout_inference_reason",
        ]

    def _setup_model(self) -> None:
        if self.update_device not in UPDATE_DEVICES:
            raise ValueError(f"update_device must be one of {UPDATE_DEVICES}")
        if self.rollout_inference not in ROLLOUT_INFERENCE_MODES:
            raise ValueError(
                f"rollout_inference must be one of {ROLLOUT_INFERENCE_MODES}"
            )
        super()._setup_model()
        self._graph_update = None
        self._configure_rollout_inference()
        self._configure_update_backend()

    def _configure_rollout_inference(self) -> None:
        if self.rollout_inference == "sb3":
            self.rollout_inference_backend = SB3_BACKEND
            self.rollout_inference_reason = "requested"
            return
        reason = fast_rollout_unsupported_reason(self.policy)
        if reason is None:
            install_fast_rollout_forward(self.policy)
            self.rollout_inference_backend = "fast"
            self.rollout_inference_reason = "categorical heads sampled without distribution objects"
        else:
            self.rollout_inference_backend = SB3_BACKEND
            self.rollout_inference_reason = reason

    def _configure_update_backend(self) -> None:
        if self.update_device == "cpu":
            self.update_backend = SB3_BACKEND
            self.update_backend_reason = "requested"
            return
        reason = cuda_graph_update_unsupported_reason(self)
        if reason is None:
            self.update_backend = CUDA_GRAPH_BACKEND
            self.update_backend_reason = th.cuda.get_device_name(0)
        elif self.update_device == "cuda":
            raise ValueError(f"the CUDA-graph PPO update is unavailable: {reason}")
        else:
            self.update_backend = SB3_BACKEND
            self.update_backend_reason = reason

    def acceleration_summary(self) -> dict[str, str]:
        return {
            "rollout_inference": self.rollout_inference_backend,
            "rollout_inference_detail": self.rollout_inference_reason,
            "update_backend": self.update_backend,
            "update_backend_detail": self.update_backend_reason,
        }

    def train(self) -> None:
        if self.update_backend != CUDA_GRAPH_BACKEND:
            super().train()
            return
        # The CPU policy is written only after a complete GPU update. Restoring
        # the update counter and NumPy's RNG makes a fallback replay this
        # update exactly as SB3 would have run it.
        n_updates = self._n_updates
        numpy_rng_state = np.random.get_state()
        try:
            if self._graph_update is None or not self._graph_update.matches(self):
                self._graph_update = CudaGraphPPOUpdate(self)
            self._graph_update.train(self)
        except (RuntimeError, ValueError) as error:
            if self.update_device == "cuda":
                raise
            self._n_updates = n_updates
            np.random.set_state(numpy_rng_state)
            warnings.warn(
                f"CUDA-graph PPO update failed ({error}); using the SB3 update",
                RuntimeWarning,
                stacklevel=2,
            )
            self._graph_update = None
            self.update_backend = SB3_BACKEND
            self.update_backend_reason = f"CUDA-graph update failed: {error}"
            super().train()


__all__ = [
    "CUDA_GRAPH_BACKEND",
    "CudaGraphPPOUpdate",
    "FastPPO",
    "ROLLOUT_INFERENCE_MODES",
    "SB3_BACKEND",
    "UPDATE_DEVICES",
    "cuda_graph_update_unsupported_reason",
    "fast_rollout_unsupported_reason",
    "install_fast_rollout_forward",
    "sample_categorical_heads",
]
