"""Sample the acting hand and bootstrap OBL targets on fictitious trajectories."""

from functools import partial
from typing import Any, Callable

import jax
import jax.numpy as jnp

from rl.envs.rollout import unbatchify
from rl.metrics.belief import sample_metrics
from rl.models.networks import sample_hand_from_belief_learned
from rl.training.algorithms.ppo import compute_targets
from rl.training.environment import fixed_penalty
from rl.training.training_types import CollectedTrajectory, RunnerState, TrainingContext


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
        belief_state: Belief model, optimizer state and weights.
        trajectory: Stored observations, actions, values, masks, and diagnostics.
        rng: Random key owned by this sampling or shuffling operation.

    Returns:
        Sampled environment state, corresponding observations, and belief diagnostics.
    """
    # Sample physical hands before replacing the corresponding observation slice.
    config, env = context.config, context.env
    raw_state = trajectory.env_state
    acting_player = jnp.argmax(raw_state.cur_player_idx, axis=-1)
    fict_raw, sample = sample_hand_from_belief_learned(
        belief_state,
        rng,
        raw_state,
        trajectory.encoded_state,
        trajectory.obs,
        acting_player,
        raw_state.card_knowledge,
    )
    hands = fict_raw.player_hands
    hands = hands.reshape(hands.shape[:2] + (-1,))
    other_hands = jnp.stack(
        [_other_hands(hands, index) for index in range(env.num_agents)]
    )
    observations = trajectory.obs.reshape(other_hands.shape[:2] + (-1,))
    observations = observations.at[:, :, : other_hands.shape[-1]].set(other_hands)
    observations = unbatchify(
        observations, env.agents, config["NUM_ENVS"], env.num_agents
    )
    return fict_raw, observations, sample_metrics(context.metrics.names, *sample)


def _run_fict_rollout(
    step: Callable,
    train_state: Any,
    belief_state: Any,
    runner_state: Any,
    actions: jax.Array,
) -> tuple[Any, Any]:
    """Run one time-indexed k-step fictitious trajectory.

    Args:
        step: Fictitious step using the raw game without any tracker.
        train_state: Policy parameters, optimizer state, and application function.
        belief_state: Belief model, optimizer state and weights.
        runner_state: Current model, games, memory, controller and key.
        actions: Time-indexed policy overrides for the rollout scan.

    Returns:
        Final fictitious runner fields and the collected trajectory.
    """
    # Share the fixed networks across all imagined games.
    runner_state = RunnerState(train_state, belief_state, *runner_state)
    runner_state, trajectory = jax.lax.scan(step, runner_state, actions)
    return runner_state[2:], trajectory


def _fictitious_trajectory(
    context: TrainingContext,
    collected: CollectedTrajectory,
    step: Callable,
) -> tuple[Any, Any, Any]:
    """Sample and execute all time-indexed OBL fictitious rollouts.

    Args:
        context: Static environment, networks, and training configuration.
        collected: Collected rollout, final runner state, and initial recurrent carries.
        step: Fictitious step using the raw game without any tracker.

    Returns:
        Fictitious runner state, trajectory, and belief diagnostics.
    """
    # Each turn gets one sample key and one independent rollout key.
    config = context.config
    runner = collected.runner_state
    train_state, belief_state = runner.actor, runner.belief
    controller_state, rng = runner.controller, runner.key
    rng, sample_key = jax.random.split(rng)
    sample_keys = jax.random.split(sample_key, config["NUM_STEPS"])
    fict_states, fict_observations, metrics = jax.vmap(
        partial(_sample_fict_state_and_obs, context, belief_state), (0, 0)
    )(collected.trajectory, sample_keys)
    trajectory = collected.trajectory
    _, rollout_key = jax.random.split(rng)
    rollout_keys = jax.random.split(rollout_key, config["NUM_STEPS"])
    belief_hidden = jax.tree.map(
        lambda value: jnp.zeros((config["NUM_STEPS"],) + value.shape),
        runner.belief_hidden,
    )
    controllers = jax.tree.map(
        lambda value: jnp.broadcast_to(value, (config["NUM_STEPS"],) + value.shape),
        controller_state,
    )
    fict_runner = (
        fict_states,
        trajectory.action,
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
        partial(_run_fict_rollout, step), (None, None, 0, 0)
    )(train_state, belief_state, fict_runner, actions)
    return fict_runner, fict_trajectory, metrics


def fictitious_targets(context, collected, step):
    """Replay each chosen action on one sampled hand to form OBL targets.

    Args:
        context: Static game, model and rollout settings.
        collected: The original on-policy trajectory and its final state.
        step: Game step that applies the real action to a fictitious hand.

    Returns:
        The first imagined turn, its bootstrapped targets and sample diagnostics.
    """
    # The real tracker already judged this action. Keep any fixed team penalty
    # exactly once, even when a sampled hand changes the physical outcome.
    runner, trajectory, metrics = _fictitious_trajectory(context, collected, step)
    real = collected.trajectory
    if fixed_penalty(context.config) is not None:
        adjustment = real.reward - real.info["env_reward"]
        trajectory = trajectory._replace(
            reward=trajectory.reward.at[:, 0].add(adjustment)
        )

    # Bootstrap each k-step trajectory and retain only the real decision's target.
    compute = partial(
        compute_targets, context.config, context.env, collected.runner_state.actor
    )
    targets = jax.vmap(compute)(runner[0], runner[2], runner[3], runner[4], trajectory)
    first = jax.tree.map(lambda value: value[:, 0], trajectory)
    return first._replace(info=real.info), targets[:, 0], metrics
