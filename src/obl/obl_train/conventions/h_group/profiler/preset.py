"""Own authority-checked preset replay and boundary preparation."""

from __future__ import annotations

from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import jaxmarl

from llm_hanabi.game_seed import keys_from_game_seed_range, runtime_key_from_game_seed

from ..replay import CanonicalReplay, HGroupLaneState
from .configuration import ProfileConfig


class ReplayMetrics(NamedTuple):
    """Raw-authority status for each bounded preset action."""

    step_executed: jnp.ndarray
    authority_action_legal: jnp.ndarray
    returned_episode: jnp.ndarray


class ProfileStepState(NamedTuple):
    """Raw authority and canonical archive state during preset replay.

    Attributes:
        authority_state: Current real Game Authority state after the preset prefix.
        hsm_lane: Canonical replay lane advanced by the same accepted actions.
        rng: JAX PRNG key reserved for the next authority step.
        active: Scalar flag that no earlier preset action terminated the game.
        replay_valid: Scalar conjunction of preset legality and replay success.
    """

    authority_state: Any
    hsm_lane: HGroupLaneState
    rng: jnp.ndarray
    active: jnp.ndarray
    replay_valid: jnp.ndarray


def initialize_profile_environment(
    config: ProfileConfig,
) -> tuple[Any, CanonicalReplay, ProfileStepState]:
    """Initialize one raw Hanabi authority and canonical archive lane."""

    authority = jaxmarl.make("hanabi", num_agents=config.num_players)
    hsm = CanonicalReplay()
    reset_key = keys_from_game_seed_range(config.game_seed, 1)[0]
    _, authority_state = authority.reset(reset_key)
    hsm_lane = hsm.initialize_from_authority(
        generation_id=hsm.generation_id(reset_key),
        authority_state=authority_state,
    )
    state = ProfileStepState(
        authority_state=authority_state,
        hsm_lane=hsm_lane,
        rng=runtime_key_from_game_seed(config.game_seed),
        active=jnp.asarray(True, dtype=jnp.bool_),
        replay_valid=jnp.asarray(True, dtype=jnp.bool_),
    )
    return authority, hsm, state


def acting_legal_actions(
    environment: Any,
    authority_state: Any,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return the acting Roster Player and authority-legal action mask.

    Returns:
        The acting Roster Player index and its one-dimensional Boolean mask in
        authority action-space order.
    """

    actor_seat = jnp.argmax(authority_state.cur_player_idx).astype(jnp.int8)
    acting_roster_player = authority_state.seat_order[actor_seat].astype(jnp.int8)
    legal_moves = environment.get_legal_moves(authority_state)
    legal_by_agent = jnp.stack(
        [legal_moves[agent_id] for agent_id in environment.agents]
    )
    return acting_roster_player, legal_by_agent[acting_roster_player].astype(jnp.bool_)


def make_replay_scan(
    environment: Any,
    replay: CanonicalReplay,
) -> Callable[[ProfileStepState, jnp.ndarray], tuple[ProfileStepState, Any]]:
    """Build the canonical raw-authority preset replay scan.

    The returned operation consumes a one-dimensional Canonical Action ID array
    and threads raw authority plus HSM Archive State through one ``lax.scan``.
    An illegal action or an action after a terminal boundary makes the remaining
    scan elements inert so no rejected suffix can enter the archive.
    """

    def replay_one(
        state: ProfileStepState,
        action_id: jnp.ndarray,
    ) -> tuple[ProfileStepState, ReplayMetrics]:
        """Apply one accepted preset action to authority and archive state."""

        _, acting_legal = acting_legal_actions(
            environment,
            state.authority_state,
        )
        # NOOP is the final authority action and cannot be an accepted Canonical
        # Transition. Clipping keeps traced indexing in bounds without making an
        # invalid ID legal.
        action_in_range = (action_id >= 0) & (action_id < acting_legal.shape[0] - 1)
        safe_action_id = jnp.clip(action_id, 0, acting_legal.shape[0] - 1)
        authority_action_legal = action_in_range & acting_legal[safe_action_id]
        accepted = state.active & authority_action_legal

        def advance(
            current: ProfileStepState,
        ) -> tuple[ProfileStepState, ReplayMetrics]:
            """Advance both state owners after authority accepts the action."""

            actions = {
                agent_id: action_id.astype(jnp.int32) for agent_id in environment.agents
            }
            next_rng, environment_key = jax.random.split(current.rng)
            _, next_authority_state, _, done, _ = environment.step_env(
                environment_key,
                current.authority_state,
                actions,
            )
            next_lane = replay.advance(
                current.hsm_lane,
                selected_action_id=action_id,
            )
            returned_episode = done["__all__"]
            next_state = ProfileStepState(
                authority_state=next_authority_state,
                hsm_lane=next_lane,
                rng=next_rng,
                active=~returned_episode,
                replay_valid=current.replay_valid,
            )
            return next_state, ReplayMetrics(
                step_executed=jnp.asarray(True, dtype=jnp.bool_),
                authority_action_legal=jnp.asarray(True, dtype=jnp.bool_),
                returned_episode=returned_episode,
            )

        def skip(
            current: ProfileStepState,
        ) -> tuple[ProfileStepState, ReplayMetrics]:
            """Reject this action and keep every later scan element inert."""

            # Once inactive, the scan preserves the first rejection while
            # reporting later padded iterations as inert rather than illegal.
            next_state = current._replace(
                active=jnp.asarray(False, dtype=jnp.bool_),
                replay_valid=jnp.asarray(False, dtype=jnp.bool_),
            )
            metrics = ReplayMetrics(
                step_executed=jnp.asarray(False, dtype=jnp.bool_),
                authority_action_legal=(~current.active) | authority_action_legal,
                returned_episode=jnp.asarray(False, dtype=jnp.bool_),
            )
            return next_state, metrics

        return jax.lax.cond(
            accepted,
            advance,
            skip,
            state,
        )

    def replay_scan(
        state: ProfileStepState,
        action_ids: jnp.ndarray,
    ) -> tuple[ProfileStepState, Any]:
        """Replay the fixed-length action vector in one compiled scan."""

        return jax.lax.scan(replay_one, state, action_ids)

    return replay_scan
