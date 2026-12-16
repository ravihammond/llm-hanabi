"""Recurrent HDR targets and frozen-policy regularization for shared PPO."""

import jax
import jax.numpy as jnp

from rl.metrics.training import policy_totals
from rl.training.algorithms.ppo import (
    PolicyBatch,
    clipped_surrogate,
    clipped_value_errors,
    generalized_advantages,
    optimize_epochs,
)
from rl.training.hdr.ippo_hdr_recurrent_rollout import (
    bootstrap_value,
    build_environment_step,
)


def build_loss_function(config, network, frozen, metrics):
    """Bind the recurrent objective and its selected diagnostics.

    Args:
        config: Loss weights and clipping settings.
        network: Actor-critic shared by the trainable and frozen policies.
        frozen: Behavioral cloning reference weights.
        metrics: Diagnostics chosen before tracing the optimizer.

    Returns:
        Differentiable objective for a batch of complete recurrent sequences.
    """

    # This recurrent variant learns from all lanes, including idle players.
    def objective(params, batch, epoch_key):
        """Evaluate clipped PPO with the original frozen-policy KL penalty.

        Args:
            params: Current actor and critic weights.
            batch: Shuffled sequences with their initial recurrent memory.
            epoch_key: Unused because training replays the sampled actions.

        Returns:
            Scalar loss and compact contributions to the period report.
        """
        # Replaying both policies from the same memory keeps the KL comparable.
        del epoch_key
        trajectory = batch.trajectory
        inputs = (trajectory.obs, trajectory.done, trajectory.avail_actions)
        _, policy, values = network.apply(params, batch.hidden, inputs)
        errors = clipped_value_errors(
            trajectory.value, values, batch.targets, config.clip_eps
        )
        critic = 0.5 * errors.mean()

        # Recurrent HDR normalizes across all lanes and averages the signed
        # objective over those same lanes, preserving its original mask.
        log_ratio = policy.log_prob(trajectory.action) - trajectory.log_prob
        ratio = jnp.exp(log_ratio)
        raw = batch.advantages
        advantages = (raw - raw.mean()) / (raw.std() + 1e-8)
        actor = (-clipped_surrogate(ratio, advantages, config.clip_eps)).mean()

        # An optional measurement can request a term whose loss weight is zero.
        entropy = divergence = 0.0
        if config.ent_coef or metrics.needs_entropy:
            entropy = policy.entropy().mean()
        if config.bc_policy_kl_weight or metrics.needs_kl:
            _, reference, _ = network.apply(frozen, batch.hidden, inputs)
            divergence = reference.kl_divergence(policy).mean()
        ppo = actor + config.vf_coef * critic - config.ent_coef * entropy
        weight = config.bc_policy_kl_weight
        loss = ppo * (1.0 - weight) + weight * divergence

        return loss, policy_totals(
            metrics.names,
            jnp.ones_like(ratio, dtype=bool),
            values.size,
            ratio,
            log_ratio,
            config.clip_eps,
            actor_count=ratio.size,
            total_loss=loss,
            policy_loss=actor,
            value_loss=critic,
            entropy=entropy,
            kl_loss=divergence,
        )

    return objective


def build_update_step(config, env, network, metrics, ppo):
    """Bind one recurrent rollout and optimization update.

    Args:
        config: Recurrent training settings.
        env: Batched training environment.
        network: Actor-critic module.
        metrics: Training diagnostics chosen before compilation.
        ppo: Dimensions and target settings shared with other PPO trainers.

    Returns:
        A pure function advancing the learner by one rollout.
    """
    # The transition function is shared by every update within the experiment.
    env_step = build_environment_step(config, env, metrics)

    def train_iteration(state, frozen):
        """Sample games, construct advantages and improve the recurrent policy.

        Args:
            state: Current learner, games, recurrent memory and key.
            frozen: Behavioral cloning reference for KL regularization.

        Returns:
            Updated runner state and numerical training diagnostics.
        """
        # Every player finishes together. Each recorded reset therefore marks
        # the preceding global terminal, with the last flag in the final state.
        initial_hidden = state.hidden
        state, trajectory = jax.lax.scan(env_step, state, None, config.num_steps)
        final_value = bootstrap_value(config, env, state)
        advantages = generalized_advantages(ppo, trajectory, final_value, state.done)
        targets = advantages + trajectory.value

        # Retain PPO's original split and keep reporting data out of shuffling.
        rng, _ = jax.random.split(state.rng)
        batch = PolicyBatch(
            initial_hidden, trajectory._replace(info={}), advantages, None, targets
        )
        objective = build_loss_function(config, network, frozen, metrics)
        actor, rng, losses = optimize_epochs(ppo, state.actor, rng, batch, objective)

        # Recurrent HDR uses raw game rewards throughout its rollout.
        totals = metrics.reduce(losses, trajectory.info)
        return state._replace(actor=actor, rng=rng), totals

    return train_iteration
