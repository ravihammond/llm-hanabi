"""Compiled rollout collection and network updates for OBL training."""

from __future__ import annotations

from functools import partial
from typing import Any

import distrax
import jax
import jax.numpy as jnp
import optax

from rl.constraints.adaptive import (
    ADAPTIVE_CONSTRAINT_MODE,
    compute_training_cost_advantages,
    normalize_and_combine_actor_advantages,
    update_adaptive_constraints_from_rollout,
)
from rl.models.networks import sample_hand_from_belief_learned
from rl.training.production_step import ProductionStepControl
from rl.envs.rollout import batchify, unbatchify
from rl.training.training_types import CollectedTrajectory, TrainingContext, TrainingTrajectory
from rl.training.training_metrics import log_convention_metrics, log_global_metrics


def _env_step(
    context: TrainingContext, runner_state: Any, predetermined_action: jax.Array
) -> tuple[Any, Any]:
    """Run one production step with no authority-axis override.

    Args:
        context: Static environment, networks, and training configuration.
        runner_state: Current network, environment, recurrent, controller, and RNG carry.
        predetermined_action: Per-actor override IDs; negative entries sample the policy.

    Returns:
        Updated runner state and transition from the production step.
    """

    # Set only actor overrides, then delegate authority stepping to the production boundary.

    control = ProductionStepControl(
        action_override=predetermined_action,
        authority_action_override=jnp.full(
            (context.config["NUM_ENVS"],), -1, dtype=jnp.int32
        ),
    )
    return context.production_step(runner_state, control)


def _collect_trajectory(
    context: TrainingContext, runner_state: Any
) -> CollectedTrajectory:
    """Collect one configured on-policy trajectory.

    Args:
        context: Static environment, networks, and training configuration.
        runner_state: Current network, environment, recurrent, controller, and RNG carry.

    Returns:
        Collected trajectory with its final runner state and initial recurrent carries.
    """

    # Retain the initial recurrent carries before scanning policy-selected actions.

    config = context.config
    actor_hidden, belief_hidden = runner_state[-4], runner_state[-3]
    actions = -jnp.ones((config["NUM_STEPS"], config["NUM_ACTORS"]), dtype=int)
    runner_state, trajectory = jax.lax.scan(
        partial(_env_step, context), runner_state, actions, config["NUM_STEPS"]
    )
    return CollectedTrajectory(runner_state, trajectory, actor_hidden, belief_hidden)


def _gae_step(
    context: TrainingContext, carry: Any, transition: Any
) -> tuple[Any, jax.Array]:
    """Accumulate one reverse generalized-advantage step.

    Args:
        context: Static environment, networks, and training configuration.
        carry: Accumulated advantage, next value, and next done mask.
        transition: One stored transition encountered in the reverse scan.

    Returns:
        Updated reverse-scan carry and this transition's generalized advantage.
    """

    # Form the temporal-difference residual before adding the discounted remaining advantage.

    gae, next_value, next_done = carry
    delta = (
        transition.reward
        + context.config["GAMMA"] * next_value * (1 - next_done)
        - transition.value
    )
    gae = (
        delta
        + context.config["GAMMA"] * context.config["GAE_LAMBDA"] * (1 - next_done) * gae
    )
    return (gae, transition.value, transition.done), gae


def _compute_targets(
    context: TrainingContext,
    train_state: Any,
    last_env_state: Any,
    last_observations: Any,
    last_done: jax.Array,
    last_hidden: Any,
    trajectory: Any,
) -> jax.Array:
    """Compute TD-lambda targets from one real or fictitious rollout.

    Args:
        context: Static environment, networks, and training configuration.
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

    env, config = context.env, context.config
    last_observations = batchify(last_observations, env.agents, config["NUM_ACTORS"])
    hands = last_env_state.env_state.env_state.player_hands
    hands = hands.swapaxes(0, 1).reshape((config["NUM_ACTORS"], -1))
    available = jax.vmap(env.get_legal_moves)(last_env_state.env_state.env_state)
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
    initial = (jnp.zeros_like(last_value.squeeze()), last_value.squeeze(), last_done)
    _, advantages = jax.lax.scan(
        partial(_gae_step, context), initial, trajectory, reverse=True, unroll=16
    )
    return advantages + trajectory.value


def _other_hands(hands: jax.Array, actor_index: int) -> jax.Array:
    """Return every other hand from one player's rotated viewpoint.

    Args:
        hands: Batched physical hands in environment seat order.
        actor_index: Seat whose viewpoint places its own hand first.

    Returns:
        Flattened other-player hands in the requesting player's rotated order.
    """

    # Rotate the acting seat to the front, then flatten the remaining visible hands.

    rotated = jnp.roll(hands, -actor_index, axis=1)
    return rotated[:, 1:].reshape((rotated.shape[0], -1))


def _sample_fict_state_and_obs(
    context: TrainingContext,
    belief_state: Any,
    trajectory: Any,
    rng: jax.Array,
) -> tuple[Any, Any, Any]:
    """Sample one belief-compatible physical state and observation batch.

    Args:
        context: Static environment, networks, and training configuration.
        belief_state: Belief-model parameters, optimizer state, and application function.
        trajectory: Stored observations, actions, values, masks, and diagnostics.
        rng: Random key owned by this sampling or shuffling operation.

    Returns:
        Sampled environment state, corresponding observations, and belief diagnostics.
    """

    # Sample physical hands before replacing the corresponding observation slice.

    config, env = context.config, context.env
    raw_state = trajectory.env_state.env_state.env_state
    acting_player = jax.vmap(lambda row: jnp.nonzero(row, size=1)[0][0])(
        raw_state.cur_player_idx
    )
    if config.get("CONV_BELIEF_INJECTION", False):
        raise NotImplementedError(
            "Convention-aware belief marginalisation is unavailable"
        )
    fict_raw, metrics = sample_hand_from_belief_learned(
        belief_state,
        rng,
        raw_state,
        trajectory.encoded_state,
        trajectory.obs,
        acting_player,
        raw_state.card_knowledge,
    )
    fict_logged = trajectory.env_state.env_state.replace(env_state=fict_raw)
    fict_state = trajectory.env_state.replace(env_state=fict_logged)
    hands = fict_state.env_state.env_state.player_hands
    hands = hands.reshape(hands.shape[:2] + (-1,))
    other_hands = jnp.stack(
        [_other_hands(hands, index) for index in range(env.num_agents)]
    )
    observations = trajectory.obs.reshape(other_hands.shape[:2] + (-1,))
    observations = observations.at[:, :, : other_hands.shape[-1]].set(other_hands)
    observations = unbatchify(
        observations, env.agents, config["NUM_ENVS"], env.num_agents
    )
    return fict_state, observations, metrics


def _run_fict_rollout(
    context: TrainingContext,
    train_state: Any,
    belief_state: Any,
    runner_state: Any,
    actions: jax.Array,
) -> tuple[Any, Any]:
    """Run one time-indexed k-step fictitious trajectory.

    Args:
        context: Static environment, networks, and training configuration.
        train_state: Policy parameters, optimizer state, and application function.
        belief_state: Belief-model parameters, optimizer state, and application function.
        runner_state: Current network, environment, recurrent, controller, and RNG carry.
        actions: Time-indexed policy overrides for the rollout scan.

    Returns:
        Final fictitious runner fields and the collected trajectory.
    """

    # Attach the fixed network states for the scan and remove them from its returned carry.

    runner_state = (train_state, belief_state) + runner_state
    runner_state, trajectory = jax.lax.scan(
        partial(_env_step, context), runner_state, actions, context.config["k"]
    )
    return runner_state[2:], trajectory


def _fictitious_trajectory(
    context: TrainingContext,
    collected: CollectedTrajectory,
) -> tuple[Any, Any, Any]:
    """Sample and execute all time-indexed OBL fictitious rollouts.

    Args:
        context: Static environment, networks, and training configuration.
        collected: Collected rollout, final runner state, and initial recurrent carries.

    Returns:
        Fictitious runner state, trajectory, and belief diagnostics.
    """

    # Split sampling keys before rollout keys, keeping one fictitious path per time step.

    config = context.config
    runner = collected.runner_state
    train_state, belief_state = runner[:2]
    controller_state, rng = runner[-2:]
    rng, sample_key = jax.random.split(rng)
    sample_keys = jax.random.split(sample_key, config["NUM_STEPS"])
    fict_states, fict_observations, metrics = jax.vmap(
        partial(_sample_fict_state_and_obs, context, belief_state), (0, 0)
    )(collected.trajectory, sample_keys)
    trajectory = collected.trajectory
    rng, rollout_key = jax.random.split(rng)
    rollout_keys = jax.random.split(rollout_key, config["NUM_STEPS"])
    belief_hidden = jax.tree.map(
        lambda value: jnp.zeros((config["NUM_STEPS"],) + value.shape),
        runner[-3],
    )
    controllers = jax.tree.map(
        lambda value: jnp.broadcast_to(value, (config["NUM_STEPS"],) + value.shape),
        controller_state,
    )
    fict_runner = (
        fict_states,
        trajectory.prev_action,
        fict_observations,
        trajectory.done,
        trajectory.hidden_state,
        belief_hidden,
        controllers,
        rollout_keys,
    )
    actions = -jnp.ones(
        (config["NUM_STEPS"], config["k"], config["NUM_ACTORS"]), dtype=int
    )
    actions = actions.at[:, 0].set(trajectory.action)
    fict_runner, fict_trajectory = jax.vmap(
        partial(_run_fict_rollout, context), (None, None, 0, 0)
    )(train_state, belief_state, fict_runner, actions)
    return fict_runner, fict_trajectory, metrics


def _dummy_belief_metrics() -> dict[str, jax.Array]:
    """Return neutral belief diagnostics for non-OBL update paths.

    Returns:
        Neutral belief diagnostics for non-OBL update paths.
    """

    # Supply neutral diagnostics so ordinary policy updates keep the metric structure.

    return {
        "valid_percentage_hands": jnp.ones(1),
        "entropy_legal": jnp.zeros(1),
        "entropy_count": jnp.zeros(1),
    }


def _choose_trajectory(
    context: TrainingContext,
    collected: CollectedTrajectory,
) -> tuple[Any, jax.Array, jax.Array, Any]:
    """Choose real or OBL-fictitious data and compute value targets.

    Args:
        context: Static environment, networks, and training configuration.
        collected: Collected rollout, final runner state, and initial recurrent carries.

    Returns:
        Selected trajectory, value targets, advantages, and belief diagnostics.
    """

    # Select the configured rollout path and derive targets from that same trajectory.

    config = context.config
    runner = collected.runner_state
    train_state = runner[0]
    if config["TRAIN_POLICY"] and config["OBL"]:
        fict_runner, fict_trajectory, metrics = _fictitious_trajectory(
            context, collected
        )
        targets = jax.vmap(
            partial(_compute_targets, context, train_state), (0, 0, 0, 0, 0)
        )(
            fict_runner[0],
            fict_runner[2],
            fict_runner[3],
            fict_runner[4],
            fict_trajectory,
        )
        trajectory = jax.tree.map(lambda value: value[:, 0], fict_trajectory)
        targets = targets[:, 0]
        return trajectory, targets, targets - trajectory.value, metrics
    if config["TRAIN_POLICY"]:
        targets = _compute_targets(
            context,
            train_state,
            runner[2],
            runner[4],
            runner[5],
            runner[6],
            collected.trajectory,
        )
        return (
            collected.trajectory,
            targets,
            targets - collected.trajectory.value,
            _dummy_belief_metrics(),
        )
    zeros = jnp.zeros_like(collected.trajectory.value)
    return collected.trajectory, zeros, zeros, _dummy_belief_metrics()


def _prepare_training_trajectory(
    context: TrainingContext,
    collected: CollectedTrajectory,
    process_id: jax.Array,
) -> TrainingTrajectory:
    """Project rollout rewards, controller state, targets, and costs.

    Args:
        context: Static environment, networks, and training configuration.
        collected: Collected rollout, final runner state, and initial recurrent carries.
        process_id: Device identifier used by host logging callbacks.

    Returns:
        Training trajectory carrying targets, costs, controller state, diagnostics, and
        reward streams.
    """

    # Read rollout rewards before advancing feedback and constructing learning targets.

    trajectory = collected.trajectory
    if context.shaping_mode != ADAPTIVE_CONSTRAINT_MODE:
        callback = partial(
            log_convention_metrics, conventions=context.legacy_convention_names
        )
        jax.experimental.io_callback(callback, None, trajectory.info, process_id)
    env_reward = trajectory.info["env_reward"].mean()
    convention_reward = (
        jnp.asarray(0.0, dtype=jnp.float32)
        if context.h_group_route
        else trajectory.info["convention_reward"].mean()
    )
    controller = collected.runner_state[-2]
    controller, constraint_metrics = update_adaptive_constraints_from_rollout(
        controller,
        trajectory.info,
        trajectory.done,
        context.config,
    )
    trajectory, targets, advantages, belief_metrics = _choose_trajectory(
        context, collected
    )
    costs = compute_training_cost_advantages(
        trajectory.info,
        trajectory.done,
        advantages,
        context.config,
        gamma=context.config["GAMMA"],
        gae_lambda=context.config["GAE_LAMBDA"],
    )
    return TrainingTrajectory(
        trajectory,
        targets,
        advantages,
        costs,
        belief_metrics,
        controller,
        constraint_metrics,
        env_reward,
        convention_reward,
    )


def _critic_loss(
    context: TrainingContext,
    trajectory: Any,
    value: jax.Array,
    targets: jax.Array,
    actor_mask: jax.Array,
) -> jax.Array:
    """Return the clipped PPO value loss.

    Args:
        context: Static environment, networks, and training configuration.
        trajectory: Stored observations, actions, values, masks, and diagnostics.
        value: Current critic predictions for the stored observations.
        targets: Bootstrapped value targets for the stored rollout.
        actor_mask: Mask selecting actors that had a real action choice.

    Returns:
        The clipped PPO value loss.
    """

    # Select participating critic rows before comparing clipped and unclipped value errors.

    critic_mask = jnp.ones_like(actor_mask)
    if context.config["ACTING_PLAYER_ONLY"]:
        critic_mask *= actor_mask
    clipped = trajectory.value + (value - trajectory.value).clip(
        -context.config["CLIP_EPS"], context.config["CLIP_EPS"]
    )
    losses = jnp.maximum(jnp.square(value - targets), jnp.square(clipped - targets))
    return 0.5 * (critic_mask * losses).sum() / critic_mask.sum()


def _actor_loss(
    context: TrainingContext,
    trajectory: Any,
    logits: jax.Array,
    advantages: jax.Array,
    cost_advantages: jax.Array,
    controller_state: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return clipped actor loss, entropy, clip fraction, and mean ratio.

    Args:
        context: Static environment, networks, and training configuration.
        trajectory: Stored observations, actions, values, masks, and diagnostics.
        logits: Current policy logits after legal-action masking.
        advantages: Reward advantages for the stored rollout.
        cost_advantages: Discounted violation costs for the stored rollout.
        controller_state: Multiplier and feedback history used by the actor loss.

    Returns:
        Clipped actor loss, entropy, clip fraction, and mean ratio.
    """

    # Combine reward and cost advantages before clipping the policy probability ratio.

    actor_mask = 1 < trajectory.avail_actions.sum(axis=-1)
    policy = distrax.Categorical(logits)
    ratio = jnp.exp(policy.log_prob(trajectory.action) - trajectory.log_prob)
    combined = normalize_and_combine_actor_advantages(
        advantages,
        actor_mask,
        cost_advantages,
        controller_state.lagrange_multiplier,
        context.config,
    )
    clipped = (
        jnp.clip(
            ratio,
            1.0 - context.config["CLIP_EPS"],
            1.0 + context.config["CLIP_EPS"],
        )
        * combined
    )
    loss = -(actor_mask * jnp.minimum(ratio * combined, clipped)).sum()
    loss /= actor_mask.sum()
    entropy = (actor_mask * policy.entropy()).sum() / actor_mask.sum()
    clip_fraction = (
        actor_mask * (jnp.abs(ratio - 1) > context.config["CLIP_EPS"])
    ).sum() / actor_mask.sum()
    return loss, entropy, clip_fraction, ratio.mean()


def _convention_masking_loss(
    trajectory: Any, logits: jax.Array, actor_mask: jax.Array
) -> jax.Array:
    """Return legacy policy mass placed outside convention masks.

    Args:
        trajectory: Stored observations, actions, values, masks, and diagnostics.
        logits: Current policy logits after legal-action masking.
        actor_mask: Mask selecting actors that had a real action choice.

    Returns:
        Legacy policy mass placed outside convention masks.
    """

    # Measure policy mass outside the stored convention mask for participating actors.

    probability = jax.nn.softmax(logits, axis=-1)
    outside = (probability * (1.0 - trajectory.conv_action_idxs)).sum(axis=-1)
    return (actor_mask * outside).sum() / (actor_mask.sum() + 1e-8)


def _policy_objective(
    context: TrainingContext,
    train_state: Any,
    initial_hidden: Any,
    trajectory: Any,
    advantages: jax.Array,
    cost_advantages: jax.Array,
    targets: jax.Array,
    controller_state: Any,
    params: Any,
) -> tuple[jax.Array, tuple[Any, ...]]:
    """Compute the actor-critic objective and diagnostics.

    Args:
        context: Static environment, networks, and training configuration.
        train_state: Policy parameters, optimizer state, and application function.
        initial_hidden: Recurrent carry at the beginning of the training sequence.
        trajectory: Stored observations, actions, values, masks, and diagnostics.
        advantages: Reward advantages for the stored rollout.
        cost_advantages: Discounted violation costs for the stored rollout.
        targets: Bootstrapped value targets for the stored rollout.
        controller_state: Multiplier and feedback history used by the actor loss.
        params: Candidate network parameters being differentiated.

    Returns:
        Total actor-critic loss and its diagnostic metrics.
    """

    # Evaluate the policy once, then combine critic, actor, entropy, and optional mask losses.

    _, logits, value = train_state.apply_fn(
        params,
        initial_hidden,
        (trajectory.obs, trajectory.hand, trajectory.done, trajectory.avail_actions),
    )
    actor_mask = 1 < trajectory.avail_actions.sum(axis=-1)
    value_loss = _critic_loss(context, trajectory, value, targets, actor_mask)
    actor_loss, entropy, clip_fraction, ratio = _actor_loss(
        context, trajectory, logits, advantages, cost_advantages, controller_state
    )
    total = (
        actor_loss
        + context.config["VF_COEF"] * value_loss
        - context.config["ENT_COEF"] * entropy
    )
    metrics: tuple[Any, ...] = (
        value_loss,
        actor_loss,
        entropy,
        clip_fraction,
        ratio,
    )
    if not context.h_group_route:
        masking = _convention_masking_loss(trajectory, logits, actor_mask)
        total += context.config.get("CONV_ACTION_MASKING_COEF", 0.0) * masking
        metrics += (masking,)
    return total, metrics


def _belief_objective(
    context: TrainingContext,
    belief_state: Any,
    rng: jax.Array,
    initial_hidden: Any,
    trajectory: Any,
    params: Any,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
    """Compute legal-card and count belief-model losses.

    Args:
        context: Static environment, networks, and training configuration.
        belief_state: Belief-model parameters, optimizer state, and application function.
        rng: Random key owned by this sampling or shuffling operation.
        initial_hidden: Recurrent carry at the beginning of the training sequence.
        trajectory: Stored observations, actions, values, masks, and diagnostics.
        params: Candidate network parameters being differentiated.

    Returns:
        Legal-card loss together with legal entropy and count loss.
    """

    # Predict card identities before weighting the legal-card and count losses.

    (_, _), (count_logits, legal_logits) = belief_state.apply_fn(
        params,
        (rng, initial_hidden),
        (
            trajectory.obs,
            trajectory.done,
            trajectory.hand,
            trajectory.hand_plus_deck,
            trajectory.card_knowledge,
        ),
    )
    hand = trajectory.hand.reshape(
        trajectory.hand.shape[:2] + (context.env.hand_size, -1)
    )
    if context.h_group_route:
        weights = jnp.ones(trajectory.done.shape)
    else:
        applies = trajectory.info["convention_applies"]
        weights = 1 - applies + applies * context.config["CONV_WEIGHT"]
    weights = weights[..., jnp.newaxis]
    count_loss = jnp.mean(
        optax.losses.softmax_cross_entropy(count_logits, hand) * weights
    )
    legal_loss = jnp.mean(
        optax.losses.softmax_cross_entropy(legal_logits, hand) * weights
    )
    legal_entropy = jnp.mean(distrax.Categorical(legal_logits).entropy())
    return legal_loss, (legal_entropy, count_loss)


def _update_minibatch(
    context: TrainingContext,
    controller_state: Any,
    belief_rng: jax.Array,
    train_states: Any,
    batch: Any,
) -> tuple[Any, Any]:
    """Apply one actor-critic and belief-model minibatch update.

    Args:
        context: Static environment, networks, and training configuration.
        controller_state: Multiplier and feedback history used by the actor loss.
        belief_rng: Random key supplied to the belief-model objective.
        train_states: Policy and belief-model training states.
        batch: Aligned recurrent carries, trajectory, advantages, costs, and targets.

    Returns:
        Updated actor and belief states together with their losses.
    """

    # Apply policy gradients first, then the optional belief-model gradients.

    train_state, belief_state = train_states
    actor_hidden, belief_hidden, trajectory, advantages, costs, targets = batch
    if context.config["TRAIN_POLICY"]:
        objective = partial(
            _policy_objective,
            context,
            train_state,
            actor_hidden,
            trajectory,
            advantages,
            costs,
            targets,
            controller_state,
        )
        actor_loss, gradients = jax.value_and_grad(objective, has_aux=True)(
            train_state.params
        )
        train_state = train_state.apply_gradients(grads=gradients)
    else:
        actor_loss = (0, (0, 0, 0, 0, 0, 0))
    if context.config["TRAIN_BELIEF_MODEL"]:
        objective = partial(
            _belief_objective,
            context,
            belief_state,
            belief_rng,
            belief_hidden,
            trajectory,
        )
        belief_loss, gradients = jax.value_and_grad(objective, has_aux=True)(
            belief_state.params
        )
        belief_state = belief_state.apply_gradients(grads=gradients)
    else:
        belief_loss = (0, (0, 0))
    return (train_state, belief_state), (actor_loss, belief_loss)


def _minibatches(context: TrainingContext, batch: Any, rng: jax.Array) -> Any:
    """Shuffle actor lanes and reshape one epoch into minibatches.

    Args:
        context: Static environment, networks, and training configuration.
        batch: Aligned recurrent carries, trajectory, advantages, costs, and targets.
        rng: Random key owned by this sampling or shuffling operation.

    Returns:
        Shuffled trajectory tree with minibatch and time axes in the established order.
    """

    # Shuffle actor lanes together so all trajectory tensors remain aligned.

    permutation = jax.random.permutation(rng, context.config["NUM_ACTORS"])
    shuffled = jax.tree.map(lambda value: jnp.take(value, permutation, axis=1), batch)
    count = context.config["NUM_MINIBATCHES"]
    return jax.tree.map(
        lambda value: jnp.swapaxes(
            jnp.reshape(
                value,
                [value.shape[0], count, -1] + list(value.shape[2:]),
            ),
            1,
            0,
        ),
        shuffled,
    )


def _update_epoch(
    context: TrainingContext,
    controller_state: Any,
    update_state: Any,
    unused: Any,
) -> tuple[Any, Any]:
    """Shuffle and apply every minibatch in one PPO epoch.

    Args:
        context: Static environment, networks, and training configuration.
        controller_state: Multiplier and feedback history used by the actor loss.
        update_state: Network states, rollout tensors, recurrent carries, and RNG carry.
        unused: Unused scan input retained to preserve the transformed call signature.

    Returns:
        Updated epoch state and minibatch losses.
    """

    # Split one epoch key, prepare its minibatches, then scan updates in their existing order.

    del unused
    (
        train_state,
        belief_state,
        actor_hidden,
        belief_hidden,
        trajectory,
        advantages,
        costs,
        targets,
        rng,
    ) = update_state
    rng, epoch_key = jax.random.split(rng)
    batch = _minibatches(
        context,
        (actor_hidden, belief_hidden, trajectory, advantages, costs, targets),
        epoch_key,
    )
    states, losses = jax.lax.scan(
        partial(_update_minibatch, context, controller_state, epoch_key),
        (train_state, belief_state),
        batch,
    )
    next_state = (
        *states,
        actor_hidden,
        belief_hidden,
        trajectory,
        advantages,
        costs,
        targets,
        rng,
    )
    return next_state, losses


def _summarize_metrics(
    context: TrainingContext,
    training: TrainingTrajectory,
    losses: Any,
    belief_losses: Any,
) -> dict[str, Any]:
    """Build one compact metric tree from the completed update.

    Args:
        context: Static environment, networks, and training configuration.
        training: Prepared trajectory, targets, costs, controller, and reward metrics.
        losses: Actor-critic losses and diagnostics from every minibatch.
        belief_losses: Belief-model losses and diagnostics from every minibatch.

    Returns:
        Metric tree summarizing the completed update.
    """

    # Summarize completed episodes before attaching controller and averaged loss metrics.

    trajectory = training.trajectory
    metric = jax.tree.map(lambda value: value[-1].mean(), trajectory.info)
    episode_mask = trajectory.info["returned_episode"].astype(jnp.float32)
    completed = episode_mask.sum()
    returns = trajectory.info["returned_episode_returns"] * episode_mask
    metric["episode_return_mean"] = jnp.where(
        completed > 0.0, returns.sum() / (completed + 1e-8), 0.0
    )
    metric["episodes_completed"] = completed
    metric.update(training.constraint_metrics)
    losses = jax.tree.map(lambda value: value.mean(), losses)
    belief_losses = jax.tree.map(lambda value: value.mean(), belief_losses)
    belief_metrics = jax.tree.map(lambda value: value.mean(), training.belief_metrics)
    metric["loss"] = {
        "total_loss": losses[0],
        "value_loss": losses[1][0],
        "loss_actor": losses[1][1],
        "entropy": losses[1][2],
        "clip_frac": losses[1][3],
        "ratio": losses[1][4],
        "valid_percentage_hands": belief_metrics["valid_percentage_hands"],
        "entropy_learned_BM": belief_metrics["entropy_legal"],
        "entropy_count_BM": belief_metrics["entropy_count"],
        "loss_belief_model": belief_losses[0],
        "entropy_belief_model": belief_losses[1][0],
        "loss_count": belief_losses[1][1],
    }
    if not context.h_group_route:
        metric["loss"]["conv_action_masking_loss"] = losses[1][5]
    return metric


def _optimize_trajectory(
    context: TrainingContext,
    collected: CollectedTrajectory,
    training: TrainingTrajectory,
) -> tuple[Any, Any, Any]:
    """Optimize one prepared trajectory using the existing epoch scan.

    Args:
        context: Static training dependencies and optimizer configuration.
        collected: Original rollout and its initial recurrent carries.
        training: Prepared targets, advantages, and constraint controller state.

    Returns:
        Final epoch state, policy losses, and belief-model losses.
    """
    # Assemble the same epoch carry before scanning the existing update function.
    runner = collected.runner_state
    update_state = (
        runner[0],
        runner[1],
        collected.actor_hidden,
        collected.belief_hidden,
        training.trajectory,
        training.advantages,
        training.cost_advantages,
        training.targets,
        runner[-1],
    )
    update_state, (losses, belief_losses) = jax.lax.scan(
        partial(_update_epoch, context, training.controller_state),
        update_state,
        None,
        context.config["UPDATE_EPOCHS"],
    )
    return update_state, losses, belief_losses


def _update_step(
    context: TrainingContext,
    process_id: jax.Array,
    update_runner_state: Any,
    unused: Any,
) -> tuple[Any, None]:
    """Collect one rollout, optimize networks, and publish update metrics.

    Args:
        context: Static environment, networks, and training configuration.
        process_id: Device identifier used by host logging callbacks.
        update_runner_state: Runner carry paired with the completed update count.
        unused: Unused scan input retained to preserve the transformed call signature.

    Returns:
        Updated runner and step count, together with the scan's unused output.
    """

    # Preserve rollout, target preparation, optimization, and logging order.
    del unused
    runner_state, update_steps = update_runner_state
    collected = _collect_trajectory(context, runner_state)
    training = _prepare_training_trajectory(context, collected, process_id)
    runner = collected.runner_state
    update_state, losses, belief_losses = _optimize_trajectory(
        context, collected, training
    )
    metric = _summarize_metrics(context, training, losses, belief_losses)
    jax.experimental.io_callback(
        log_global_metrics,
        None,
        metric,
        update_steps,
        training.env_reward,
        training.convention_reward,
        process_id,
    )
    next_runner = (
        update_state[0],
        update_state[1],
        runner[2],
        runner[3],
        runner[4],
        runner[5],
        runner[6],
        runner[7],
        training.controller_state,
        update_state[-1],
    )
    return (next_runner, update_steps + 1), None


def update_agents(
    context: TrainingContext, update_state: Any, process_id: jax.Array
) -> Any:
    """Run the configured number of compiled inner-loop updates.

    Args:
        context: Static environment, networks, and training configuration.
        update_state: Network states, rollout tensors, recurrent carries, and RNG carry.
        process_id: Device identifier used by host logging callbacks.

    Returns:
        Final update state after the configured inner updates.
    """

    # Carry the existing update state through the configured number of inner-loop scans.

    update_state, _ = jax.lax.scan(
        partial(_update_step, context, process_id),
        update_state,
        None,
        context.config["NUM_UPDATES_PER_INNER_LOOP"],
    )
    return update_state
