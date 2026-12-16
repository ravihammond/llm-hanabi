"""Collect real games and optimize an IPPO policy, OBL policy or belief model."""

from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import optax

from rl.constraints.adaptive import (
    compute_training_cost_advantages,
    update_adaptive_constraints_from_rollout,
)
from rl.training.algorithms.ppo import (
    PolicyBatch,
    compute_targets,
    optimize_epochs,
    optimize_policy,
)
from rl.training.production_step import ProductionStepControl
from rl.training.training_types import (
    CollectedTrajectory,
    TrainingContext,
    TrainingTrajectory,
)


def _env_step(
    context: TrainingContext, runner_state: Any, predetermined_action: jax.Array
) -> tuple[Any, Any]:
    """Run one production step with no authority-axis override.

    Args:
        context: Static environment, networks, and training configuration.
        runner_state: Current model, games, memory, controller and key.
        predetermined_action: Action IDs or negative entries to sample.

    Returns:
        Updated runner state and transition from the production step.
    """
    # Use policy actions except when OBL replays a recorded move.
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
        runner_state: Current model, games, memory, controller and key.

    Returns:
        Collected trajectory with its final runner state and initial recurrent carries.
    """
    # Retain the initial recurrent carries before scanning policy-selected actions.
    config = context.config
    actor_hidden, belief_hidden = runner_state.actor_hidden, runner_state.belief_hidden
    runner_state, trajectory = jax.lax.scan(
        context.production_step, runner_state, None, config["NUM_STEPS"]
    )
    return CollectedTrajectory(runner_state, trajectory, actor_hidden, belief_hidden)


def training_advantages(config, trajectory, targets):
    """Align reward advantages and any constraint costs before shuffling.

    Args:
        config: Training settings for discounting and constraint handling.
        trajectory: Policy actions with the original real-game feedback.
        targets: Bootstrapped value targets for the chosen trajectory.

    Returns:
        Reward advantages and optional cost advantages on matching actor rows.
    """
    # The controller and the actor both use the decisions from the real games.
    advantages = targets - trajectory.value
    costs = compute_training_cost_advantages(
        trajectory.info,
        trajectory.done,
        advantages,
        config,
        gamma=config["GAMMA"],
        gae_lambda=config["GAE_LAMBDA"],
    )
    return advantages, costs


def _prepare_training_trajectory(
    context: TrainingContext,
    collected: CollectedTrajectory,
) -> TrainingTrajectory:
    """Prepare targets and controller feedback from the collected games.

    Args:
        context: Static environment, networks, and training configuration.
        collected: Collected rollout, final runner state, and initial recurrent carries.

    Returns:
        The training examples, learning targets and updated controller feedback.
    """
    # Update feedback on the original real games before constructing targets.
    config = context.config
    trajectory = collected.trajectory
    controller = collected.runner_state.controller
    controller, constraint_metrics = update_adaptive_constraints_from_rollout(
        controller,
        trajectory.info,
        trajectory.done,
        config,
    )

    # Belief learning uses the observed hands and never needs policy targets.
    if not config["TRAIN_POLICY"]:
        return TrainingTrajectory(
            trajectory, None, None, None, {}, controller, constraint_metrics
        )

    # Use the same policy gradient on real IPPO or imagined OBL targets.
    if context.fictitious_step is None:
        runner = collected.runner_state
        targets = compute_targets(
            config,
            context.env,
            runner.actor,
            runner.game,
            runner.observations,
            runner.done,
            runner.actor_hidden,
            trajectory,
        )
        belief_metrics = {}
    else:
        from rl.training.algorithms.obl import fictitious_targets

        step = partial(
            _env_step, context._replace(production_step=context.fictitious_step)
        )
        trajectory, targets, belief_metrics = fictitious_targets(
            context, collected, step
        )

    advantages, costs = training_advantages(config, trajectory, targets)
    return TrainingTrajectory(
        trajectory,
        targets,
        advantages,
        costs,
        belief_metrics,
        controller,
        constraint_metrics,
    )


def _belief_objective(
    context: TrainingContext,
    belief_state: Any,
    params: Any,
    batch: Any,
    rng: jax.Array,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Fit a belief model on the legal card identities in each observed hand.

    Args:
        context: Static environment, networks, and training configuration.
        belief_state: Belief model, optimizer state and weights.
        params: Candidate network parameters being differentiated.
        batch: Recurrent belief carries and their matching observations.
        rng: Random key owned by this epoch.

    Returns:
        Legal-card loss and the selected minibatch totals.
    """

    from rl.metrics.belief import training_totals

    # Reuse the supervised legal-card predictions for every selected diagnostic.
    initial_hidden, trajectory = batch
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
    legal_loss = jnp.mean(optax.losses.softmax_cross_entropy(legal_logits, hand))
    return legal_loss, training_totals(
        context.metrics.names, legal_loss, hand, count_logits, legal_logits
    )


def _optimize_trajectory(context, collected, training):
    """Optimize the selected network on the prepared sequences.

    Args:
        context: Static networks, game and experiment settings.
        collected: Original rollout with the two initial recurrent carries.
        training: Chosen targets, costs and controller state.

    Returns:
        Actor and belief states, next random key and selected minibatch totals.
    """
    # Leave the full game states and convention feedback outside the shuffle.
    runner = collected.runner_state
    actor, belief = runner.actor, runner.belief
    trajectory = training.trajectory._replace(
        info=None, env_state=None, hidden_state=None, encoded_state=None, reward=None
    )

    # Only one optimizer advances. Each model replays its own starting carry.
    if context.config["TRAIN_POLICY"]:
        batch = PolicyBatch(
            collected.actor_hidden,
            trajectory,
            training.advantages,
            training.cost_advantages,
            training.targets,
        )
        actor, key, totals = optimize_policy(
            context.config,
            context.metrics,
            actor,
            runner.key,
            training.controller_state,
            batch,
            context.frozen_policy,
        )
    else:
        batch = (collected.belief_hidden, trajectory)
        objective = partial(_belief_objective, context, belief)
        belief, key, totals = optimize_epochs(
            context.config, belief, runner.key, batch, objective
        )

    return actor, belief, key, totals


def train_iteration(context, state):
    """Collect experience and optimise the selected network once.

    Args:
        context: Static training dependencies.
        state: Current runner and completed updates.

    Returns:
        Updated state and compact contributions to the next report.
    """
    # The real rollout owns the environment and recurrent state. OBL can
    # replace its learning targets without changing which games we measure.
    runner, completed = state
    collected = _collect_trajectory(context, runner)
    training = _prepare_training_trajectory(context, collected)
    actor, belief, key, losses = _optimize_trajectory(context, collected, training)

    # Only the learned weights, controller and key change during optimisation.
    runner = collected.runner_state._replace(
        actor=actor, belief=belief, controller=training.controller_state, key=key
    )
    return (runner, completed + 1), context.metrics.reduce(
        losses,
        collected.trajectory.info,
        training.constraint_metrics,
        training.belief_metrics,
    )
