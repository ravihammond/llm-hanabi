"""Reusable JAX production step for policy and belief-model training."""

from __future__ import annotations

from functools import partial
from typing import Any, Callable, NamedTuple

import distrax
import jax
import jax.numpy as jnp

from rl.envs.rollout import batchify, unbatchify
from rl.game.authority_state import normalize_authority


class Transition(NamedTuple):
    """One production rollout transition on the flattened actor axis."""

    done: jnp.ndarray
    action: jnp.ndarray
    prev_action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    hand: jnp.ndarray
    info: Any
    avail_actions: jnp.ndarray
    env_state: Any
    hidden_state: Any
    encoded_state: jnp.ndarray
    hand_plus_deck: jnp.ndarray
    card_knowledge: jnp.ndarray
    conv_action_idxs: jnp.ndarray | None


class ProductionStepControl(NamedTuple):
    """Runtime action overrides that preserve one executable identity."""

    action_override: jnp.ndarray
    authority_action_override: jnp.ndarray


class _StepContext(NamedTuple):
    """Static production-step dependencies captured outside JAX dataflow."""

    env: Any
    config: Any
    h_group_runtime: Any | None
    verifier: Any
    belief_encode_method: Callable[..., Any] | None
    rollout_lambda_fn: Callable[[Any], jnp.ndarray]
    num_actors: int
    num_envs: int


class _BoundaryInputs(NamedTuple):
    """Actor- and lane-aligned facts prepared once before policy selection."""

    authority_state: Any
    available_by_agent: Any
    available_actions: jnp.ndarray
    actor_observations: jnp.ndarray
    flattened_hands: jnp.ndarray
    hand_plus_deck: jnp.ndarray
    actor_card_knowledge: jnp.ndarray
    acting_roster_player: jnp.ndarray
    acting_actor_index: jnp.ndarray


class _PolicyOutputs(NamedTuple):
    """Policy results plus environment-shaped selected actions."""

    next_hidden_state: Any
    action: jnp.ndarray
    value: jnp.ndarray
    log_probability: jnp.ndarray
    environment_actions: Any
    rng: jnp.ndarray


class _AuthorityOutputs(NamedTuple):
    """One real batched environment transition and its updated RNG."""

    observations: Any
    logged_state: Any
    rewards: Any
    dones: Any
    info: Any
    rng: jnp.ndarray


def _validate_control(
    control: ProductionStepControl, num_actors: int, num_envs: int
) -> None:
    """Reject action overrides that would change the compiled schema.

    Args:
        control: Actor- and authority-axis action overrides for this turn.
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
    authority = env_state.env_state.env_state
    available_by_agent = jax.vmap(env.get_legal_moves)(authority)
    if context.h_group_runtime is None:
        get_available_actions = partial(
            context.verifier.get_available_actions,
            env.agents,
            masks=context.config["CONV_PI_INJECTION"],
        )
        available_by_agent = jax.vmap(get_available_actions, (0, 0))(
            authority, available_by_agent
        )
    available_actions = jax.lax.stop_gradient(
        batchify(available_by_agent, env.agents, context.num_actors)
    )
    actor_observations = batchify(observations, env.agents, context.num_actors)
    hands = authority.player_hands
    actor_hands = hands.swapaxes(0, 1).reshape((context.num_actors, hands.shape[2], -1))
    deck = authority.deck
    actor_deck = jnp.stack([deck] * env.num_agents).reshape(
        (context.num_actors, deck.shape[1], -1)
    )
    knowledge = authority.card_knowledge
    actor_knowledge = knowledge.swapaxes(0, 1).reshape(
        (context.num_actors,) + knowledge.shape[2:]
    )
    actor_seat = jnp.argmax(authority.cur_player_idx, axis=-1)
    acting_roster = jnp.take_along_axis(
        authority.seat_order, actor_seat[:, None], axis=1
    )[:, 0].astype(jnp.int32)
    acting_actor = acting_roster * context.num_envs + jnp.arange(
        context.num_envs, dtype=jnp.int32
    )
    return _BoundaryInputs(
        authority,
        available_by_agent,
        available_actions,
        actor_observations,
        actor_hands.reshape((context.num_actors, -1)),
        actor_hands.sum(axis=1) + actor_deck.sum(axis=1),
        actor_knowledge,
        acting_roster,
        acting_actor,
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
        .at[boundary.acting_actor_index]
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
    control: ProductionStepControl,
    rng: jnp.ndarray,
) -> _PolicyOutputs:
    """Run policy inference and apply actor- and authority-axis overrides.

    Args:
        context: Static environment topology and production-step dependencies.
        train_state: Policy parameters, inference function, and optimizer state.
        hidden_state: Policy recurrent carry before the current observations.
        done: Actor reset flags supplied to recurrent inference.
        boundary: Prepared physical facts, legal actions, and acting-player indices.
        control: Actor- and authority-axis action overrides for this turn.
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
    action = _apply_action_overrides(context, boundary, control, sampled)
    environment_actions = unbatchify(
        action,
        context.env.agents,
        context.num_envs,
        context.env.num_agents,
    )
    environment_actions = jax.tree.map(
        lambda item: item.squeeze(-1), environment_actions
    )
    return _PolicyOutputs(
        next_hidden,
        action,
        value.squeeze(),
        policy.log_prob(action),
        environment_actions,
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

    kwargs = (
        {}
        if context.belief_encode_method is None
        else {"method": context.belief_encode_method}
    )
    return belief_train_state.apply_fn(
        belief_train_state.params,
        belief_hidden_state,
        boundary.actor_observations,
        done,
        **kwargs,
    )


def _step_authority(
    context: _StepContext,
    env_state: Any,
    environment_actions: Any,
    controller_state: Any,
    rng: jnp.ndarray,
) -> _AuthorityOutputs:
    """Step every real environment lane once outside HSM classification.

    Args:
        context: Static environment topology and production-step dependencies.
        env_state: Environment and convention state before the real transition.
        environment_actions: Selected actions grouped by environment agent.
        controller_state: Constraint controller state for the rollout multiplier.
        rng: Current runtime key, split in the existing production order.

    Returns:
        Authority-step results together with the next random key.
    """

    # Split the environment stream after action sampling and step every real lane.

    rng, environment_key = jax.random.split(rng)
    environment_keys = jax.random.split(environment_key, context.num_envs)
    logged_state = (
        env_state.env_state if context.h_group_runtime is not None else env_state
    )
    results = jax.vmap(context.env.step, in_axes=(0, 0, 0, None))(
        environment_keys,
        logged_state,
        environment_actions,
        context.rollout_lambda_fn(controller_state),
    )
    result = _AuthorityOutputs(*results, rng)
    if context.h_group_runtime is not None:
        # The environment may have reset completed games. Keep both reset and
        # continuing lanes on the initializer's explicit authority signature.
        logged = result.logged_state
        logged = logged.replace(env_state=normalize_authority(logged.env_state))
        result = result._replace(logged_state=logged)
    return result


def _advance_h_group(
    context: _StepContext,
    env_state: Any,
    boundary: _BoundaryInputs,
    policy: _PolicyOutputs,
    authority: _AuthorityOutputs,
) -> tuple[Any, Any]:
    """Advance one batched HSM state and add acting-player metrics.

    Args:
        context: Static environment topology and production-step dependencies.
        env_state: Environment and convention state before the real transition.
        boundary: Prepared physical facts, legal actions, and acting-player indices.
        policy: Policy outputs and RNG after action selection.
        authority: Completed real environment transition and advanced RNG.

    Returns:
        Logged authority state and info, updated with HSM feedback when enabled.
    """

    # Advance the selected real action once and project its acting-player feedback.

    if context.h_group_runtime is None:
        return authority.logged_state, authority.info
    selected = policy.action[boundary.acting_actor_index].astype(jnp.int32)
    legal = boundary.available_actions[boundary.acting_actor_index, selected].astype(
        jnp.bool_
    )
    update = context.h_group_runtime.step_selected(
        env_state.hsm_state,
        boundary.authority_state,
        authority.logged_state.env_state,
        selected,
        legal,
        authority.dones["__all__"],
    )
    next_state = env_state.replace(
        env_state=authority.logged_state, hsm_state=update.next_state
    )
    info = {
        **authority.info,
        "env_reward": jnp.stack(
            [authority.rewards[agent] for agent in context.env.agents], axis=1
        ),
        **context.h_group_runtime.project_acting_metrics(
            update, boundary.acting_roster_player
        ),
    }
    return next_state, info


def _flatten_info(context: _StepContext, info_by_agent: Any) -> Any:
    """Project lane/agent information onto the flattened actor axis.

    Args:
        context: Static environment topology and production-step dependencies.
        info_by_agent: Environment and convention feedback before actor flattening.

    Returns:
        Information tree projected onto the established actor axis.
    """

    # Keep canonical and legacy metric structures while flattening their actor axes.

    def flatten(value: jnp.ndarray) -> jnp.ndarray:
        """Flatten lane and agent dimensions into the existing actor order.

        Args:
            value: Lane- and agent-aligned metric array.

        Returns:
            Array with lane and agent axes flattened into actor order.
        """

        # Place roster players before environments, retaining all trailing metric dimensions.
        return value.swapaxes(0, 1).reshape((context.num_actors,) + value.shape[2:])

    if context.h_group_runtime is not None:
        return jax.tree.map(flatten, info_by_agent)
    all_info = info_by_agent["all_info"]
    return {
        **jax.tree.map(
            flatten,
            {key: value for key, value in info_by_agent.items() if key != "all_info"},
        ),
        "all_info": jax.tree.map(
            lambda value: value.swapaxes(0, 1).reshape(
                (context.num_actors, value.shape[-1])
            ),
            all_info,
        ),
    }


def _convention_actions(
    context: _StepContext, boundary: _BoundaryInputs
) -> jnp.ndarray | None:
    """Return legacy loss masks, absent from the canonical HSM route.

    Args:
        context: Static environment topology and production-step dependencies.
        boundary: Prepared physical facts, legal actions, and acting-player indices.

    Returns:
        Legacy convention-action loss mask, or None on the canonical HSM path.
    """

    # Leave HSM loss masks absent and retain the legacy verifier mask path.

    if context.h_group_runtime is not None:
        return None
    get_actions = partial(
        context.verifier.get_available_actions,
        context.env.agents,
        masks=context.config["CONV_ACTION_LOSS_MASKS"],
    )
    actions = jax.vmap(get_actions, (0, 0))(
        boundary.authority_state, boundary.available_by_agent
    )
    return batchify(actions, context.env.agents, context.num_actors).squeeze()


def _assemble_transition(
    context: _StepContext,
    runner_state: Any,
    boundary: _BoundaryInputs,
    policy: _PolicyOutputs,
    authority: _AuthorityOutputs,
    encoded_state: jnp.ndarray,
) -> tuple[Any, jnp.ndarray, Transition]:
    """Attach convention feedback and assemble the unchanged rollout record.

    Args:
        context: Static environment topology and dependencies.
        runner_state: Original runner tuple from before the environment step.
        boundary: Legal actions and physical facts from before the transition.
        policy: Selected actions, policy values, and next recurrent carry.
        authority: Real environment transition and its advanced RNG.
        encoded_state: Belief encoding associated with the pre-step observations.

    Returns:
        Next environment state, actor reset flags, and the original transition.
    """
    # Advance conventions once, then keep each recorded field on its original axis.
    (
        _,
        _,
        env_state,
        previous_action,
        _,
        done,
        hidden_state,
        _,
        _,
        _,
    ) = runner_state
    next_env_state, info_by_agent = _advance_h_group(
        context, env_state, boundary, policy, authority
    )
    reward = batchify(
        authority.rewards, context.env.agents, context.num_actors
    ).squeeze()
    next_done = batchify(
        authority.dones, context.env.agents, context.num_actors
    ).squeeze()
    transition = Transition(
        done,
        policy.action,
        previous_action,
        policy.value,
        reward,
        policy.log_probability,
        boundary.actor_observations,
        boundary.flattened_hands,
        _flatten_info(context, info_by_agent),
        boundary.available_actions,
        env_state,
        hidden_state,
        encoded_state,
        boundary.hand_plus_deck,
        boundary.actor_card_knowledge,
        _convention_actions(context, boundary),
    )
    return next_env_state, next_done, transition


def _production_step(
    context: _StepContext,
    runner_state: Any,
    control: ProductionStepControl,
) -> tuple[Any, Transition]:
    """Advance one rollout turn through policy, authority, and HSM.

    Args:
        context: Static environment topology and production-step dependencies.
        runner_state: Original production runner tuple and its runtime RNG.
        control: Actor- and authority-axis action overrides for this turn.

    Returns:
        Next runner state and the collected transition.
    """

    # Read the original runner tuple and execute each production phase in order.

    _validate_control(control, context.num_actors, context.num_envs)
    (
        train_state,
        belief_train_state,
        env_state,
        previous_action,
        observations,
        done,
        hidden_state,
        belief_hidden_state,
        controller_state,
        rng,
    ) = runner_state
    boundary = _prepare_boundary(context, env_state, observations)
    policy = _select_actions(
        context, train_state, hidden_state, done, boundary, control, rng
    )
    next_belief_hidden, encoded_state = _encode_beliefs(
        context, belief_train_state, belief_hidden_state, boundary, done
    )
    authority = _step_authority(
        context, env_state, policy.environment_actions, controller_state, policy.rng
    )
    next_env_state, next_done, transition = _assemble_transition(
        context,
        runner_state,
        boundary,
        policy,
        authority,
        encoded_state,
    )
    next_runner_state = (
        train_state,
        belief_train_state,
        next_env_state,
        policy.action,
        authority.observations,
        next_done,
        policy.next_hidden_state,
        next_belief_hidden,
        controller_state,
        authority.rng,
    )
    return next_runner_state, transition


def make_production_step(
    env: Any,
    config: Any,
    *,
    h_group_runtime: Any | None,
    verifier: Any,
    belief_encode_method: Callable[..., Any] | None,
    rollout_lambda_fn: Callable[[Any], jnp.ndarray] = lambda state: jnp.asarray(
        0.0, dtype=jnp.float32
    ),
) -> Callable[[Any, ProductionStepControl], tuple[Any, Transition]]:
    """Build one JAX-transformable production step for a static topology.

    Args:
        env: Environment wrapper for the selected production workflow.
        config: Resolved static training configuration.
        h_group_runtime: Canonical HSM runtime, or None for the legacy route.
        verifier: Legacy convention verifier used only outside the HSM route.
        belief_encode_method: Optional Flax method selecting belief encoding.
        rollout_lambda_fn: Function reading the constraint multiplier from its state.

    Returns:
        Production-step callable bound to the static training context.
    """

    # Capture static dependencies once; the returned function carries only runtime data.

    context = _StepContext(
        env,
        config,
        h_group_runtime,
        verifier,
        belief_encode_method,
        rollout_lambda_fn,
        int(config["NUM_ACTORS"]),
        int(config["NUM_ENVS"]),
    )

    def production_step(
        runner_state: Any, control: ProductionStepControl
    ) -> tuple[Any, Transition]:
        """Advance one complete production turn.

        Args:
            runner_state: Original production runner tuple and its runtime RNG.
            control: Actor- and authority-axis action overrides for this turn.

        Returns:
            Next runner state and the collected transition.
        """

        # Delegate the complete turn without adding a transformation or state wrapper.

        return _production_step(context, runner_state, control)

    return production_step
