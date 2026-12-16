"""Shared PPO objective and recurrent optimization for IPPO, OBL and HDR."""

from typing import Any, NamedTuple

import distrax
import jax
import jax.numpy as jnp

from rl.constraints.adaptive import normalize_and_combine_actor_advantages
from rl.envs.rollout import batchify
from rl.metrics.training import policy_totals
from rl.training.environment import game_state


class PolicyBatch(NamedTuple):
    """One aligned set of recurrent sequences, behavior actions and learning targets."""

    hidden: Any
    trajectory: Any
    advantages: jax.Array
    costs: jax.Array | None
    targets: jax.Array


def generalized_advantages(config, trajectory, last_value, last_done):
    """Compute generalized advantages from one trajectory and its final value.

    Args:
        config: Discount and trace decay settings.
        trajectory: Rewards, old value predictions and pre-transition done flags.
        last_value: Value at the end of the sequence.
        last_done: Terminal flags following the final actions.

    Returns:
        Advantages aligned with the original time-major rollout.
    """
    # A boundary recorded before a move belongs to the preceding move's target.
    discount = config["GAMMA"]
    decay = discount * config["GAE_LAMBDA"]

    def backward(carry, transition):
        """Extend an advantage by the previous turn in the same episode.

        Args:
            carry: Later advantage, value prediction and terminal flags.
            transition: Earlier reward, value prediction and terminal flags.

        Returns:
            Updated reverse-scan state and this turn's advantage.
        """
        # Stop both bootstrap and trace propagation at the end of each game.
        advantage, next_value, next_done = carry
        reward, value, done = transition
        delta = reward + discount * next_value * (1 - next_done) - value
        advantage = delta + decay * (1 - next_done) * advantage
        return (advantage, value, done), advantage

    initial = (jnp.zeros_like(last_value), last_value, last_done)
    turns = (trajectory.reward, trajectory.value, trajectory.done)
    _, advantages = jax.lax.scan(backward, initial, turns, reverse=True, unroll=16)
    return advantages


def compute_targets(
    config: Any,
    env: Any,
    train_state: Any,
    last_env_state: Any,
    last_observations: Any,
    last_done: jax.Array,
    last_hidden: Any,
    trajectory: Any,
) -> jax.Array:
    """Compute TD-lambda targets from one real or fictitious rollout.

    Args:
        config: Discount and rollout settings.
        env: Raw Hanabi environment.
        train_state: Policy parameters, optimizer state, and application function.
        last_env_state: Environment state at the end of the collected rollout.
        last_observations: Final per-agent observations used for value bootstrapping.
        last_done: Final done flags used for value bootstrapping.
        last_hidden: Final actor recurrent carry used for value bootstrapping.
        trajectory: Stored observations, actions, values, masks, and diagnostics.

    Returns:
        TD-lambda value targets matching the trajectory layout.
    """
    # Bootstrap the final value before scanning the stored transitions backward.
    authority = game_state(last_env_state)
    last_observations = batchify(last_observations, env.agents, config["NUM_ACTORS"])
    hands = authority.player_hands
    hands = hands.swapaxes(0, 1).reshape((config["NUM_ACTORS"], -1))
    available = jax.vmap(env.get_legal_moves)(authority)
    available = jax.lax.stop_gradient(
        batchify(available, env.agents, config["NUM_ACTORS"])
    )
    _, _, last_value = train_state.apply_fn(
        train_state.params,
        last_hidden,
        (
            last_observations[None],
            hands[None],
            last_done[None],
            available[None],
        ),
    )
    advantages = generalized_advantages(
        config, trajectory, last_value.squeeze(), last_done
    )
    return advantages + trajectory.value


def clipped_value_errors(previous, values, targets, clip):
    """Compare clipped and unconstrained predictions before critic masking.

    Args:
        previous: Value predictions from the behavior policy.
        values: Updated predictions for the same observations.
        targets: Bootstrapped value targets.
        clip: Maximum permitted change in the clipped prediction.

    Returns:
        The larger squared error for each prediction.
    """
    # Keep the old prediction at the center of the permitted interval.
    clipped = previous + (values - previous).clip(-clip, clip)
    return jnp.maximum(jnp.square(values - targets), jnp.square(clipped - targets))


def clipped_surrogate(ratio, advantages, clip):
    """Apply PPO's conservative clipping to each normalized advantage.

    Args:
        ratio: Probability ratio between the current and behavior policy.
        advantages: Advantages after the workflow's normalization and costs.
        clip: Maximum change for the clipped probability ratio.

    Returns:
        Per-action contributions before masking and averaging.
    """
    # The sign of each advantage determines which alternative is conservative.
    clipped = jnp.clip(ratio, 1.0 - clip, 1.0 + clip) * advantages
    return jnp.minimum(ratio * advantages, clipped)


def policy_objective(
    config, metrics, multiplier, batch, logits, values, frozen_logits=None
):
    """Evaluate one PPO objective and reduce the requested minibatch diagnostics.

    Args:
        config: PPO clipping, masking and objective coefficients.
        metrics: Diagnostics chosen before tracing.
        multiplier: Current penalty for normalized constraint advantages.
        batch: Aligned actions, behavior predictions and learning targets.
        logits: Current policy logits with illegal actions already masked.
        values: Current critic predictions.
        frozen_logits: Fixed cloning policy logits for standard HDR.

    Returns:
        Differentiable loss and the selected weighted contributions.
    """
    # Only genuine choices contribute to policy gradients. An acting-only OBL
    # critic uses those same rows while other critics learn from every seat.
    trajectory = batch.trajectory
    actors = trajectory.avail_actions.sum(axis=-1) > 1
    actor_count = actors.sum()
    critics = actors if config["ACTING_PLAYER_ONLY"] else jnp.ones_like(actors)
    critic_count = actor_count if config["ACTING_PLAYER_ONLY"] else actors.size

    # An idle minibatch has zero actor loss. Keep the true decision count
    # for reporting and guard only the divisors used by the optimizer.
    actor_divisor = jnp.maximum(actor_count, 1)
    critic_divisor = actor_divisor if config["ACTING_PLAYER_ONLY"] else actors.size
    clip = config["CLIP_EPS"]
    errors = clipped_value_errors(trajectory.value, values, batch.targets, clip)
    critic = 0.5 * (critics * errors).sum() / critic_divisor

    # Compare the new policy to the behavior policy on exactly the sampled actions.
    policy = distrax.Categorical(logits)
    log_ratio = policy.log_prob(trajectory.action) - trajectory.log_prob
    ratio = jnp.exp(log_ratio)
    advantages = normalize_and_combine_actor_advantages(
        batch.advantages, actors, batch.costs, multiplier, config
    )
    actor = -(actors * clipped_surrogate(ratio, advantages, clip)).sum() / actor_divisor

    # Standard HDR adds a divergence from the frozen cloning policy to PPO.
    entropy = 0.0
    if config["ENT_COEF"] or metrics.needs_entropy:
        entropy = (actors * policy.entropy()).sum() / actor_divisor
    total = actor + config["VF_COEF"] * critic - config["ENT_COEF"] * entropy
    divergence = None
    if frozen_logits is not None:
        kl = distrax.Categorical(frozen_logits).kl_divergence(policy)
        divergence = (actors * kl).sum() / actor_divisor
        total = config["KL_COEF"] * divergence + (1 - config["KL_COEF"]) * total

    return total, policy_totals(
        metrics.names,
        actors,
        critic_count,
        ratio,
        log_ratio,
        clip,
        actor_count=actor_count,
        total_loss=total,
        policy_loss=actor,
        value_loss=critic,
        entropy=entropy,
        kl_loss=divergence,
    )


def recurrent_minibatches(batch, key, num_actors, num_minibatches):
    """Shuffle actor lanes while keeping every recurrent sequence intact.

    Args:
        batch: Time-major rollout tensors and their initial recurrent carries.
        key: Epoch key for a single shared permutation.
        num_actors: Total lanes across all players and games on this device.
        num_minibatches: Number of equally sized groups to process in order.

    Returns:
        The aligned batch with minibatch index as its leading axis.
    """
    # A single permutation pairs each sequence with its own initial hidden state.
    order = jax.random.permutation(key, num_actors)

    def shuffle(values):
        """Group one array's actor lanes by minibatch.

        Args:
            values: Array with actor lanes on the second axis.

        Returns:
            The same values with minibatch first and time or layer second.
        """
        # Retain all trailing feature dimensions, including scalar targets.
        shuffled = jnp.take(values, order, axis=1)
        shape = (values.shape[0], num_minibatches, -1, *values.shape[2:])
        return shuffled.reshape(shape).swapaxes(0, 1)

    return jax.tree.map(shuffle, batch)


def optimize_epochs(config, model, key, batch, objective):
    """Apply one model's updates over complete recurrent sequences.

    Args:
        config: Training dimensions and number of optimization epochs.
        model: Model weights, optimizer state and update rule.
        key: Random stream after the rollout.
        batch: Fixed training sequences and initial recurrent carries.
        objective: Loss over candidate parameters, minibatch and epoch key.

    Returns:
        Updated model, next random key and selected minibatch totals.
    """
    # Each model supplies its own differentiable objective to the same optimizer.
    gradient = jax.value_and_grad(objective, has_aux=True)

    def epoch(carry, unused):
        """Shuffle the sequences once before visiting each minibatch.

        Args:
            carry: Current model and random key.
            unused: No input sequence is needed for the epoch scan.

        Returns:
            Next model and key with this epoch's selected contributions.
        """
        # Belief training uses this same key for all minibatches in the epoch.
        del unused
        current, rng = carry
        rng, epoch_key = jax.random.split(rng)
        batches = recurrent_minibatches(
            batch, epoch_key, config["NUM_ACTORS"], config["NUM_MINIBATCHES"]
        )

        def update(state, sequences):
            """Differentiate and update the model once.

            Args:
                state: Weights and optimizer state before this minibatch.
                sequences: Aligned recurrent sequences for this update.

            Returns:
                New model state and the selected totals.
            """
            # Compute the diagnostic terms alongside the one forward pass.
            (_, totals), grads = gradient(state.params, sequences, epoch_key)
            return state.apply_gradients(grads=grads), totals

        current, totals = jax.lax.scan(update, current, batches)
        return (current, rng), totals

    (model, key), totals = jax.lax.scan(
        epoch, (model, key), None, config["UPDATE_EPOCHS"]
    )
    return model, key, totals


def optimize_policy(config, metrics, actor, key, controller, batch, frozen=None):
    """Fit one actor and critic, optionally regularized by a frozen policy.

    Args:
        config: Optimization and PPO settings.
        metrics: Selected diagnostic reductions.
        actor: Actor and critic parameters and optimizer state.
        key: Random stream after collecting the trajectory.
        controller: Current adaptive constraint state.
        batch: Policy sequences and targets.
        frozen: Frozen cloning weights for standard HDR.

    Returns:
        Updated actor, next key and selected totals.
    """
    # The frozen partner is only needed for the HDR penalty or its diagnostic.
    use_partner = frozen is not None and (config["KL_COEF"] or metrics.needs_kl)

    def objective(params, sequences, epoch_key):
        """Replay a minibatch on the candidate actor and optional frozen partner.

        Args:
            params: Candidate parameters being differentiated.
            sequences: Shuffled minibatch.
            epoch_key: Unused because replay conditions on the recorded actions.

        Returns:
            PPO loss and selected statistics from this forward pass.
        """
        # Both networks start from the same carry and see the same legal moves.
        del epoch_key
        trajectory = sequences.trajectory
        inputs = (
            trajectory.obs,
            trajectory.hand,
            trajectory.done,
            trajectory.avail_actions,
        )
        _, logits, values = actor.apply_fn(params, sequences.hidden, inputs)
        reference = None
        if use_partner:
            _, reference, _ = actor.apply_fn(
                jax.lax.stop_gradient(frozen), sequences.hidden, inputs
            )
        return policy_objective(
            config,
            metrics,
            controller.lagrange_multiplier,
            sequences,
            logits,
            values,
            reference,
        )

    return optimize_epochs(config, actor, key, batch, objective)
