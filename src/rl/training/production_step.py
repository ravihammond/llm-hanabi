"""Reusable JAX production step for policy and belief-model training."""

from __future__ import annotations

from typing import Any, Callable, NamedTuple

import distrax
import jax
import jax.numpy as jnp

from rl.envs.rollout import batchify
from rl.training.environment import (
    acting_players,
    fixed_penalty,
    game_state,
    step_environment,
)
from rl.training.training_types import RunnerState


class Transition(NamedTuple):
    """One production rollout transition on the flattened actor axis."""

    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    hand: jnp.ndarray
    info: Any
    avail_actions: jnp.ndarray
    env_state: Any
    hidden_state: Any
    encoded_state: jnp.ndarray | None
    hand_plus_deck: jnp.ndarray | None
    card_knowledge: jnp.ndarray | None


class ProductionStepControl(NamedTuple):
    """Runtime action overrides that preserve one executable identity."""

    action_override: jnp.ndarray
    authority_action_override: jnp.ndarray


class _StepContext(NamedTuple):
    """Static production-step dependencies captured outside JAX dataflow."""

    env: Any
    metrics: Any
    retain_environment: bool
    train_belief: bool
    h_group_runtime: Any | None
    fixed_lambda: float | None
    belief_encode_method: Callable[..., Any] | None
    num_actors: int
    num_envs: int


class _BoundaryInputs(NamedTuple):
    """Actor- and lane-aligned facts prepared once before policy selection."""

    available_actions: jnp.ndarray
    actor_observations: jnp.ndarray
    flattened_hands: jnp.ndarray
    hand_plus_deck: jnp.ndarray | None
    actor_card_knowledge: jnp.ndarray | None
    acting: tuple[jnp.ndarray, jnp.ndarray]


class _PolicyOutputs(NamedTuple):
    """Actor outputs for the selected game-legal actions."""

    next_hidden_state: Any
    action: jnp.ndarray
    value: jnp.ndarray
    log_probability: jnp.ndarray
    rng: jnp.ndarray


def _validate_control(
    control: ProductionStepControl, num_actors: int, num_envs: int
) -> None:
    """Reject action overrides that would change the compiled schema.

    Args:
        control: Optional actor and authority overrides for a replayed turn.
        num_actors: Number of flattened actor lanes.
        num_envs: Number of batched game environments.
    """

    # Check shapes and integer dtypes before overrides enter transformed code.

    if control.action_override.shape != (num_actors,) or not jnp.issubdtype(
        control.action_override.dtype, jnp.integer
    ):
        raise ValueError("action override violates its fixed actor schema")
    if control.authority_action_override.shape != (num_envs,) or not jnp.issubdtype(
        control.authority_action_override.dtype, jnp.integer
    ):
        raise ValueError("authority action override violates its fixed lane schema")


def _prepare_boundary(
    context: _StepContext, env_state: Any, observations: Any
) -> _BoundaryInputs:
    """Prepare shared legal, physical, and acting-player boundary facts.

    Args:
        context: Static environment topology and production-step dependencies.
        env_state: Environment and convention state before the real transition.
        observations: Current observations grouped by agent.

    Returns:
        Boundary facts containing legal actions, physical state, observations, and
        acting-player coordinates.
    """

    # Read legal and physical facts once, retaining roster-major actor order.

    env = context.env
    authority = game_state(env_state)
    available_by_agent = jax.vmap(env.get_legal_moves)(authority)
    available_actions = jax.lax.stop_gradient(
        batchify(available_by_agent, env.agents, context.num_actors)
    )
    actor_observations = batchify(observations, env.agents, context.num_actors)
    hands = authority.player_hands
    actor_hands = hands.swapaxes(0, 1).reshape((context.num_actors, hands.shape[2], -1))
    # Only a belief-model update consumes the hidden-card targets.
    hand_plus_deck = actor_knowledge = None
    if context.train_belief:
        deck = authority.deck
        deck_counts = deck.reshape(context.num_envs, deck.shape[1], -1).sum(axis=1)
        hand_plus_deck = actor_hands.sum(axis=1) + jnp.tile(
            deck_counts, (env.num_agents, 1)
        )
        knowledge = authority.card_knowledge
        actor_knowledge = knowledge.swapaxes(0, 1).reshape(
            (context.num_actors,) + knowledge.shape[2:]
        )
    return _BoundaryInputs(
        available_actions,
        actor_observations,
        actor_hands.reshape((context.num_actors, -1)),
        hand_plus_deck,
        actor_knowledge,
        acting_players(authority),
    )


def _apply_action_overrides(
    context: _StepContext,
    boundary: _BoundaryInputs,
    control: ProductionStepControl,
    sampled: jnp.ndarray,
) -> jnp.ndarray:
    """Apply authority overrides before actor overrides to sampled actions.

    Args:
        context: Static environment topology and dependencies.
        boundary: Prepared acting-player indices and legal-action facts.
        control: Actor- and authority-axis action overrides.
        sampled: Actions sampled by the unchanged policy distribution.

    Returns:
        Selected actions on the flattened actor axis.
    """
    # Project each authority override onto its acting actor before combining it.
    authority_override = (
        jnp.full(
            (context.num_actors,),
            -1,
            dtype=control.authority_action_override.dtype,
        )
        .at[boundary.acting[1]]
        .set(control.authority_action_override)
    )
    effective_override = jnp.where(
        authority_override == -1, control.action_override, authority_override
    )
    return jnp.where(effective_override == -1, sampled, effective_override)


def _select_actions(
    context: _StepContext,
    train_state: Any,
    hidden_state: Any,
    done: jnp.ndarray,
    boundary: _BoundaryInputs,
    control: ProductionStepControl | None,
    rng: jnp.ndarray,
) -> _PolicyOutputs:
    """Run policy inference and apply actor- and authority-axis overrides.

    Args:
        context: Static environment topology and production-step dependencies.
        train_state: Policy parameters, inference function, and optimizer state.
        hidden_state: Policy recurrent carry before the current observations.
        done: Actor reset flags supplied to recurrent inference.
        boundary: Prepared physical facts, legal actions, and acting-player indices.
        control: Optional actor and authority overrides for a replayed turn.
        rng: Current runtime key, split in the existing production order.

    Returns:
        Policy outputs containing actions, values, log probabilities, recurrent carry,
        and the next key.
    """

    # Run the existing policy, split its sampling key, and then apply overrides.

    policy_input = (
        boundary.actor_observations[None],
        boundary.flattened_hands[None],
        done[None],
        boundary.available_actions[None],
    )
    next_hidden, logits, value = train_state.apply_fn(
        train_state.params, hidden_state, policy_input
    )
    policy = distrax.Categorical(logits.squeeze())
    rng, policy_key = jax.random.split(rng)
    sampled = policy.sample(seed=policy_key)
    action = (
        sampled
        if control is None
        else _apply_action_overrides(context, boundary, control, sampled)
    )
    return _PolicyOutputs(
        next_hidden,
        action,
        value.squeeze(),
        policy.log_prob(action),
        rng,
    )


def _encode_beliefs(
    context: _StepContext,
    belief_train_state: Any,
    belief_hidden_state: Any,
    boundary: _BoundaryInputs,
    done: jnp.ndarray,
) -> tuple[Any, jnp.ndarray]:
    """Advance the configured belief-model encoder.

    Args:
        context: Static environment topology and production-step dependencies.
        belief_train_state: Belief-model parameters and encoding function.
        belief_hidden_state: Belief-model recurrent carry before this turn.
        boundary: Prepared physical facts, legal actions, and acting-player indices.
        done: Actor reset flags supplied to recurrent inference.

    Returns:
        Updated belief carry and encoded features from the configured encoder.
    """

    # Select the configured encoder without changing its parameters or carry.

    if not context.retain_environment:
        return belief_hidden_state, None
    return belief_train_state.apply_fn(
        belief_train_state.params,
        belief_hidden_state,
        boundary.actor_observations,
        done,
        method=context.belief_encode_method,
    )


def _record_transition(
    context, runner_state, boundary, policy, encoded_state, reward, info
):
    """Store learning inputs and only the extra state needed for OBL.

    Args:
        context: Training modes selected at setup.
        runner_state: Network and game states before the turn.
        boundary: Physical features and legal actions.
        policy: Action, log probability and predicted value.
        encoded_state: Optional belief features for resampling.
        reward: Team reward for the learning objective.
        info: Raw game scores and optional acting-player feedback.

    Returns:
        The real or imagined transition in actor order.
    """
    env_state, _, _, done, hidden_state = runner_state[2:7]
    # OBL resamples the physical cards. The tracker stays with the real games.
    return Transition(
        done,
        policy.action,
        policy.value,
        reward,
        policy.log_probability,
        boundary.actor_observations,
        boundary.flattened_hands,
        info,
        boundary.available_actions,
        game_state(env_state) if context.retain_environment else None,
        hidden_state if context.retain_environment else None,
        encoded_state,
        boundary.hand_plus_deck,
        boundary.actor_card_knowledge,
    )


def _production_step(
    context: _StepContext,
    runner_state: Any,
    control: ProductionStepControl | None,
) -> tuple[Any, Transition]:
    """Advance one rollout turn through policy, authority, and HSM.

    Args:
        context: Static environment topology and production-step dependencies.
        runner_state: Original production runner tuple and its runtime RNG.
        control: Optional actor and authority overrides for a replayed turn.

    Returns:
        Next runner state and the collected transition.
    """

    # Read the original runner tuple and execute each production phase in order.

    if control is not None:
        _validate_control(control, context.num_actors, context.num_envs)
    train_state, belief_train_state, env_state, _, observations = runner_state[:5]
    done, hidden_state, belief_hidden_state, controller_state, rng = runner_state[5:]
    boundary = _prepare_boundary(context, env_state, observations)
    policy = _select_actions(
        context, train_state, hidden_state, done, boundary, control, rng
    )
    next_belief_hidden, encoded_state = _encode_beliefs(
        context, belief_train_state, belief_hidden_state, boundary, done
    )
    observations, next_env_state, reward, next_done, info, rng = step_environment(
        context.env,
        context.h_group_runtime,
        env_state,
        policy.action,
        boundary.available_actions,
        policy.rng,
        context.fixed_lambda,
        boundary.acting,
        metrics=context.metrics,
    )
    transition = _record_transition(
        context, runner_state, boundary, policy, encoded_state, reward, info
    )
    next_runner_state = RunnerState(
        train_state,
        belief_train_state,
        next_env_state,
        policy.action,
        observations,
        next_done,
        policy.next_hidden_state,
        next_belief_hidden,
        controller_state,
        rng,
    )
    return next_runner_state, transition


def make_production_step(
    env: Any,
    config: Any,
    *,
    h_group_runtime: Any | None,
    metrics: Any | None = None,
    belief_encode_method: Callable[..., Any] | None,
) -> Callable[[Any, ProductionStepControl], tuple[Any, Transition]]:
    """Build one JAX-transformable production step for a static topology.

    Args:
        env: Physical Hanabi environment for the selected workflow.
        metrics: Selected game measurements, omitted on imagined turns.
        config: Resolved static training configuration.
        h_group_runtime: Canonical HSM runtime, or None for plain training.
        belief_encode_method: Optional Flax method selecting belief encoding.

    Returns:
        Production-step callable bound to the static training context.
    """

    # Capture static dependencies once; the returned function carries only runtime data.

    context = _StepContext(
        env,
        metrics,
        config["TRAIN_POLICY"] and config["OBL"] and belief_encode_method is not None,
        config["TRAIN_BELIEF_MODEL"],
        h_group_runtime,
        fixed_penalty(config),
        belief_encode_method,
        int(config["NUM_ACTORS"]),
        int(config["NUM_ENVS"]),
    )

    def production_step(
        runner_state: Any, control: ProductionStepControl | None
    ) -> tuple[Any, Transition]:
        """Advance one complete production turn.

        Args:
            runner_state: Original production runner tuple and its runtime RNG.
            control: Optional actor and authority overrides for a replayed turn.

        Returns:
            Next runner state and the collected transition.
        """

        # Delegate the complete turn without adding a transformation or state wrapper.

        return _production_step(context, runner_state, control)

    return production_step
