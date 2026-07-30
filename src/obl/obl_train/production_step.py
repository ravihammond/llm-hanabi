"""Reusable JAX production step shared by training and profiling."""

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
    conv_action_idxs: jnp.ndarray


class ProductionStepControl(NamedTuple):
    """Runtime controls that do not participate in executable identity.

    Attributes:
        action_override: Actor-axis Canonical Action IDs, with ``-1`` selecting
            the policy action.
        authority_action_override: Environment-axis Canonical Action IDs
            applied to each lane's current acting roster player. ``-1`` leaves
            the actor-axis choice unchanged.
        evaluate_hsm: Runtime scalar selecting HSM work for the whole
            environment batch. Training uses true; one-game profiler traversal
            uses false until the target turn.
    """

    action_override: jnp.ndarray
    authority_action_override: jnp.ndarray
    evaluate_hsm: jnp.ndarray


def make_production_step(
    env: Any,
    config: Any,
    *,
    h_group_route: bool,
    verifier: Any,
    belief_encode_method: Callable[..., Any] | None,
    rollout_lambda_fn: Callable[[Any], jnp.ndarray] = lambda state: jnp.asarray(
        0.0,
        dtype=jnp.float32,
    ),
) -> Callable[[Any, ProductionStepControl], tuple[Any, Transition]]:
    """Build the production policy, belief, Hanabi, and HSM step.

    Static environment and configuration objects are captured once. All
    per-turn choices, including preset actions and whether this turn evaluates
    the HSM, remain array inputs so one lowered executable can be reused.

    Args:
        env: Batched JAXMARL-compatible production environment.
        config: Resolved training-shaped configuration.
        h_group_route: Whether the canonical HSM wrapper owns classification.
        verifier: Legacy verifier, unused by the canonical HSM route.
        belief_encode_method: Optional Flax method selector for belief encoding.
        rollout_lambda_fn: Constraint-controller projection for this rollout.

    Returns:
        A JAX-transformable ``(runner_state, control)`` step callable.
    """

    num_actors = int(config["NUM_ACTORS"])
    num_envs = int(config["NUM_ENVS"])

    def production_step(
        runner_state: Any,
        control: ProductionStepControl,
    ) -> tuple[Any, Transition]:
        """Advance one rollout turn through the complete production path."""

        if control.action_override.shape != (num_actors,) or not jnp.issubdtype(
            control.action_override.dtype,
            jnp.integer,
        ):
            raise ValueError("action override violates its fixed actor schema")
        if control.authority_action_override.shape != (num_envs,) or not jnp.issubdtype(
            control.authority_action_override.dtype,
            jnp.integer,
        ):
            raise ValueError("authority action override violates its fixed lane schema")
        if control.evaluate_hsm.shape != () or control.evaluate_hsm.dtype != jnp.dtype(
            jnp.bool_
        ):
            raise ValueError("HSM evaluation control must be a Boolean scalar")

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

        authority_state = env_state.env_state.env_state
        available_by_agent = jax.vmap(env.get_legal_moves)(authority_state)
        if not h_group_route:
            get_available_actions = partial(
                verifier.get_available_actions,
                env.agents,
                masks=config["CONV_PI_INJECTION"],
            )
            available_by_agent = jax.vmap(get_available_actions, (0, 0))(
                authority_state,
                available_by_agent,
            )

        available_actions = jax.lax.stop_gradient(
            batchify(available_by_agent, env.agents, num_actors)
        )
        actor_observations = batchify(observations, env.agents, num_actors)
        hands = authority_state.player_hands
        actor_hands = hands.swapaxes(0, 1).reshape((num_actors, hands.shape[2], -1))
        deck = authority_state.deck
        actor_deck = jnp.stack([deck] * env.num_agents).reshape(
            (num_actors, deck.shape[1], -1)
        )
        hand_plus_deck = actor_hands.sum(axis=1) + actor_deck.sum(axis=1)
        flattened_hands = actor_hands.reshape((num_actors, -1))
        card_knowledge = authority_state.card_knowledge
        actor_card_knowledge = card_knowledge.swapaxes(0, 1).reshape(
            (num_actors,) + card_knowledge.shape[2:]
        )

        policy_input = (
            actor_observations[None],
            flattened_hands[None],
            done[None],
            available_actions[None],
        )
        next_hidden_state, action_logits, value = train_state.apply_fn(
            train_state.params,
            hidden_state,
            policy_input,
        )
        action_logits = action_logits.squeeze()
        value = value.squeeze()
        policy = distrax.Categorical(action_logits)
        rng, policy_key = jax.random.split(rng)
        sampled_action = policy.sample(seed=policy_key)
        actor_seat = jnp.argmax(
            authority_state.cur_player_idx,
            axis=-1,
        )
        acting_roster_player = jnp.take_along_axis(
            authority_state.seat_order,
            actor_seat[:, None],
            axis=1,
        )[:, 0].astype(jnp.int32)
        acting_actor_index = acting_roster_player * num_envs + jnp.arange(
            num_envs, dtype=jnp.int32
        )
        authority_override = (
            jnp.full(
                (num_actors,),
                -1,
                dtype=control.authority_action_override.dtype,
            )
            .at[acting_actor_index]
            .set(control.authority_action_override)
        )
        effective_override = jnp.where(
            authority_override == -1,
            control.action_override,
            authority_override,
        )
        action = jnp.where(
            effective_override == -1,
            sampled_action,
            effective_override,
        )
        log_probability = policy.log_prob(action)
        environment_actions = unbatchify(
            action,
            env.agents,
            num_envs,
            env.num_agents,
        )
        environment_actions = jax.tree.map(
            lambda value: value.squeeze(-1),
            environment_actions,
        )

        belief_kwargs = (
            {} if belief_encode_method is None else {"method": belief_encode_method}
        )
        next_belief_hidden_state, encoded_state = belief_train_state.apply_fn(
            belief_train_state.params,
            belief_hidden_state,
            actor_observations,
            done,
            **belief_kwargs,
        )

        rng, environment_key = jax.random.split(rng)
        environment_keys = jax.random.split(environment_key, num_envs)
        rollout_lambda = rollout_lambda_fn(controller_state)
        if h_group_route:
            acting_action = action[acting_actor_index].astype(jnp.int32)
            acting_action_in_range = (acting_action >= 0) & (
                acting_action < available_actions.shape[-1] - 1
            )
            safe_acting_action = jnp.clip(
                acting_action,
                0,
                available_actions.shape[-1] - 1,
            )
            acting_action_legal = acting_action_in_range & (
                available_actions[
                    acting_actor_index,
                    safe_acting_action,
                ].astype(jnp.bool_)
            )
            # The vmapped HSM branch is batch-atomic. Production policy actions
            # are legal by construction; invalid forced actions select the
            # no-HSM branch for every lane so no per-lane ``cond`` is batched
            # into eager work from both branches.
            evaluate_hsm_batch = control.evaluate_hsm & jnp.all(acting_action_legal)

            def step_batch(evaluate_hsm: bool):
                def step_lane(key, state, lane_action):
                    return env.step(
                        key,
                        state,
                        lane_action,
                        rollout_lambda,
                        evaluate_hsm=evaluate_hsm,
                    )

                if num_envs == 1:
                    lane_result = step_lane(
                        environment_keys[0],
                        jax.tree.map(lambda value: value[0], env_state),
                        jax.tree.map(lambda value: value[0], environment_actions),
                    )
                    return jax.tree.map(
                        lambda value: jnp.expand_dims(value, axis=0),
                        lane_result,
                    )
                return jax.vmap(step_lane)(
                    environment_keys,
                    env_state,
                    environment_actions,
                )

            (
                next_observations,
                next_env_state,
                reward_by_agent,
                next_done_by_agent,
                info_by_agent,
            ) = jax.lax.cond(
                evaluate_hsm_batch,
                lambda _: step_batch(True),
                lambda _: step_batch(False),
                operand=None,
            )
        else:
            (
                next_observations,
                next_env_state,
                reward_by_agent,
                next_done_by_agent,
                info_by_agent,
            ) = jax.vmap(env.step, in_axes=(0, 0, 0, None))(
                environment_keys,
                env_state,
                environment_actions,
                rollout_lambda,
            )

        reward = batchify(reward_by_agent, env.agents, num_actors).squeeze()
        next_done = batchify(
            next_done_by_agent,
            env.agents,
            num_actors,
        ).squeeze()
        if h_group_route:
            info = jax.tree.map(
                lambda value: value.swapaxes(0, 1).reshape(
                    (num_actors,) + value.shape[2:]
                ),
                info_by_agent,
            )
        else:
            all_info = info_by_agent["all_info"]
            info = {
                **jax.tree.map(
                    lambda value: value.swapaxes(0, 1).reshape(
                        (num_actors,) + value.shape[2:]
                    ),
                    {
                        key: value
                        for key, value in info_by_agent.items()
                        if key != "all_info"
                    },
                ),
                "all_info": jax.tree.map(
                    lambda value: value.swapaxes(0, 1).reshape(
                        (num_actors, value.shape[-1])
                    ),
                    all_info,
                ),
            }

        available_by_agent = jax.vmap(env.get_legal_moves)(authority_state)
        if h_group_route:
            convention_actions = jax.tree.map(
                jnp.zeros_like,
                available_by_agent,
            )
        else:
            get_convention_actions = partial(
                verifier.get_available_actions,
                env.agents,
                masks=config["CONV_ACTION_LOSS_MASKS"],
            )
            convention_actions = jax.vmap(get_convention_actions, (0, 0))(
                authority_state,
                available_by_agent,
            )
        actor_convention_actions = batchify(
            convention_actions,
            env.agents,
            num_actors,
        ).squeeze()

        transition = Transition(
            done=done,
            action=action,
            prev_action=previous_action,
            value=value,
            reward=reward,
            log_prob=log_probability,
            obs=actor_observations,
            hand=flattened_hands,
            info=info,
            avail_actions=available_actions,
            env_state=env_state,
            hidden_state=hidden_state,
            encoded_state=encoded_state,
            hand_plus_deck=hand_plus_deck,
            card_knowledge=actor_card_knowledge,
            conv_action_idxs=actor_convention_actions,
        )
        next_runner_state = (
            train_state,
            belief_train_state,
            next_env_state,
            action,
            next_observations,
            next_done,
            next_hidden_state,
            next_belief_hidden_state,
            controller_state,
            rng,
        )
        return next_runner_state, transition

    return production_step
