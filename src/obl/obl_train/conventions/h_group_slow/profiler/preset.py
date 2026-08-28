"""Own authority-checked preset replay and boundary preparation."""

from __future__ import annotations

from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import jaxmarl

from llm_hanabi.game_seed import keys_from_game_seed_range, runtime_key_from_game_seed

from ..replay import CanonicalReplay, HGroupLaneState
from .boundary_catalogue import BoundaryCatalogueInspectionConfig
from .transition import accept_transition


class ReplayMetrics(NamedTuple):
    """Raw-authority status for each bounded preset action."""

    step_executed: jnp.ndarray
    authority_action_legal: jnp.ndarray
    returned_episode: jnp.ndarray
    transition_valid: jnp.ndarray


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
    config: BoundaryCatalogueInspectionConfig,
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

        def attempt(
            accepted_action: jnp.ndarray,
        ) -> tuple[ProfileStepState, ReplayMetrics]:
            """Attempt one transition while the preset scan remains active."""

            result = accept_transition(
                environment,
                replay,
                authority_state=state.authority_state,
                hsm_lane=state.hsm_lane,
                rng=state.rng,
                action_id=accepted_action,
            )
            evidence = result.evidence
            transition_valid = evidence.accepted & evidence.archive_consistent
            next_state = ProfileStepState(
                authority_state=result.authority_state,
                hsm_lane=result.hsm_lane,
                rng=result.rng,
                active=evidence.accepted & ~evidence.returned_episode,
                replay_valid=state.replay_valid & transition_valid,
            )
            metrics = ReplayMetrics(
                step_executed=evidence.accepted,
                authority_action_legal=evidence.authority_action_legal,
                returned_episode=evidence.accepted & evidence.returned_episode,
                transition_valid=transition_valid,
            )
            return next_state, metrics

        def preserve_inactive(
            _action: jnp.ndarray,
        ) -> tuple[ProfileStepState, ReplayMetrics]:
            """Preserve all state owners after rejection or terminal completion."""

            inert = jnp.asarray(False, dtype=jnp.bool_)
            metrics = ReplayMetrics(
                step_executed=inert,
                authority_action_legal=~inert,
                returned_episode=inert,
                transition_valid=~inert,
            )
            return state, metrics

        return jax.lax.cond(
            state.active,
            attempt,
            preserve_inactive,
            action_id,
        )

    def replay_scan(
        state: ProfileStepState,
        action_ids: jnp.ndarray,
    ) -> tuple[ProfileStepState, Any]:
        """Replay the fixed-length action vector in one compiled scan."""

        return jax.lax.scan(replay_one, state, action_ids)

    return replay_scan
