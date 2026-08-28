"""Reusable JAX production step for policy and belief-model training."""

from __future__ import annotations

from functools import partial
from typing import Any, Callable, NamedTuple

import distrax
import jax
import jax.numpy as jnp

from .rollout import batchify, unbatchify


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
    """Reject action overrides that would change the compiled schema."""

    if control.action_override.shape != (num_actors,) or not jnp.issubdtype(
        control.action_override.dtype, jnp.integer
    ):
        raise ValueError("action override violates its fixed actor schema")
    if control.authority_action_override.shape != (
        num_envs,
    ) or not jnp.issubdtype(control.authority_action_override.dtype, jnp.integer):
        raise ValueError("authority action override violates its fixed lane schema")


def _prepare_boundary(
    context: _StepContext, env_state: Any, observations: Any
) -> _BoundaryInputs:
    """Prepare shared legal, physical, and acting-player boundary facts."""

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
    actor_hands = hands.swapaxes(0, 1).reshape(
        (context.num_actors, hands.shape[2], -1)
    )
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


def _select_actions(
    context: _StepContext,
    train_state: Any,
    hidden_state: Any,
    done: jnp.ndarray,
    boundary: _BoundaryInputs,
    control: ProductionStepControl,
    rng: jnp.ndarray,
) -> _PolicyOutputs:
    """Run policy inference and apply actor- and authority-axis overrides."""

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
    action = jnp.where(effective_override == -1, sampled, effective_override)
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
    """Advance the configured belief-model encoder."""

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
    """Step every real environment lane once outside HSM classification."""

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
    return _AuthorityOutputs(*results, rng)


def _advance_h_group(
    context: _StepContext,
    env_state: Any,
    boundary: _BoundaryInputs,
    policy: _PolicyOutputs,
    authority: _AuthorityOutputs,
) -> tuple[Any, Any]:
    """Advance one batched HSM state and add acting-player metrics."""

    if context.h_group_runtime is None:
        return authority.logged_state, authority.info
    selected = policy.action[boundary.acting_actor_index].astype(jnp.int32)
    legal = boundary.available_actions[
        boundary.acting_actor_index, selected
    ].astype(jnp.bool_)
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
    """Project lane/agent information onto the flattened actor axis."""

    def flatten(value: jnp.ndarray) -> jnp.ndarray:
        return value.swapaxes(0, 1).reshape(
            (context.num_actors,) + value.shape[2:]
        )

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
    """Return legacy loss masks, absent from the canonical HSM route."""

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


def _production_step(
    context: _StepContext,
    runner_state: Any,
    control: ProductionStepControl,
) -> tuple[Any, Transition]:
    """Advance one rollout turn through policy, authority, and HSM."""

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
    """Build one JAX-transformable production step for a static topology."""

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
        """Advance one complete production turn."""

        return _production_step(context, runner_state, control)

    return production_step
