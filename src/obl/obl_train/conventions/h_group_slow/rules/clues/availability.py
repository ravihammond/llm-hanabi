"""Classify sibling clue availability needed by selected Early Game.

This is the canonical owner of the scalar direct-clue dependency. It consumes
the already prepared observer domains and relationship state without creating
another action classifier, physical plan, or exact traversal.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from ...replay.limits import MAX_CARDS
from ...replay.preparation import PreparedReplayBoundary
from ...replay.projection import HSMEvaluationRequest
from ...replay.state import CardZone
from ..relationships.obligations import (
    effective_gotten,
    unresolved_finesse_owner_mask,
)
from ..relationships.ownership import create_play_connections
from ..relationships.schema import Obligations
from .context import prepare_clue_context
from .direct_play import direct_play_meaning


def direct_qualifying_clue_remains(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    obligations: Obligations,
) -> jnp.ndarray:
    """Retain direct Play/Save clue availability for selected discards.

    Selected-action compilation deliberately materializes only the accepted
    action's exact license rows. Early Game is the one current-action rule that
    also needs a scalar fact about sibling authority-legal clues. This reducer
    derives Play, Play Connection, and focused Save candidates from the same
    prepared observer-relative boundary. It neither compiles a profiler
    catalogue nor consults hidden archive identities.

    Args:
        boundary: Canonically prepared observer-relative Replay Boundary.
        request: Authority legality and evaluation coordinate.
        obligations: Durable Prompt/Finesse obligation rows used for effective
            gotten state and blocked-owner projection.

    Returns:
        Whether an authority-legal, non-Tempo qualifying clue remains.
    """

    replay = boundary.replay
    target_boundary = request.target_boundary.astype(jnp.int32)
    actor = boundary.actor.astype(jnp.int32)
    hand_size = boundary.hand_size.astype(jnp.int32)
    clue_start = 2 * hand_size
    effectively_gotten = effective_gotten(
        replay.literal_gotten_before[target_boundary],
        obligation_valid=obligations.valid,
        obligation_kind=obligations.kind,
        obligation_candidate_card_ids=obligations.candidate_card_ids,
        obligation_current_candidate_index=obligations.current_candidate_index,
    )
    blocked_finesse_owner = unresolved_finesse_owner_mask(
        obligations.valid,
        obligations.kind,
        obligations.owner_player,
    )

    def include_clue(action_id: jnp.ndarray, qualifying_found: jnp.ndarray):
        """Reduce one structurally possible clue without retaining an action axis."""

        contexts = jax.vmap(
            lambda candidate_id, active: prepare_clue_context(
                boundary,
                target_boundary=request.target_boundary,
                noop_action_id=request.noop_action_id,
                source_boundary=target_boundary,
                action_id=candidate_id,
                giver=actor,
                active=active,
                already_gotten_by_card=effectively_gotten,
                effective_identity_domains=jnp.zeros(
                    (MAX_CARDS,), dtype=jnp.uint32
                ),
            )
        )(action_id[None], boundary.active[None])
        authority_legal = (
            contexts.valid
            & (replay.information_tokens[target_boundary] > 0)
            & jnp.any(contexts.touched, axis=1)
        )
        focus_identity = jnp.argmax(
            (
                contexts.outer_focus_post_clue_identity_domain[:, None]
                & contexts.identity_bits
            )
            != 0,
            axis=1,
        )
        relationships = create_play_connections(
            source_boundary=request.target_boundary,
            action_id=contexts.action_id,
            focus_identity=focus_identity.astype(jnp.int32),
            focus_card_id=contexts.focus_card_id,
            giver=actor,
            recipient=contexts.recipient,
            num_players=replay.num_players,
            fireworks=replay.fireworks[target_boundary],
            hand_card_ids=replay.hand_card_ids[target_boundary],
            card_in_hand=replay.card_zone[target_boundary] == int(CardZone.HAND),
            card_owner=replay.card_owner_seat[target_boundary],
            card_slot=replay.card_slot[target_boundary],
            already_gotten_by_card=effectively_gotten,
            prompt_candidate_gotten_by_card=(
                replay.literal_gotten_before[target_boundary]
            ),
            prompt_identity_domains=(
                boundary.actors.literal_owner_identity_domains[target_boundary]
            ),
            finesse_identity_domains=contexts.source_identity_domains[0],
            blocked_finesse_owner=blocked_finesse_owner,
        )
        direct_play = direct_play_meaning(
            ready=jnp.take_along_axis(
                contexts.identity_ready, focus_identity[:, None], axis=1
            )[:, 0],
            waiting=relationships.waiting_play,
        )
        direct_meaning = (
            direct_play.play
            | jnp.take_along_axis(
                contexts.identity_five_save, focus_identity[:, None], axis=1
            )[:, 0]
            | jnp.take_along_axis(
                contexts.identity_two_save, focus_identity[:, None], axis=1
            )[:, 0]
            | jnp.take_along_axis(
                contexts.identity_critical_save, focus_identity[:, None], axis=1
            )[:, 0]
        )
        has_new_touch = jnp.any(contexts.newly_touched, axis=1)
        tempo = direct_play.ready & ~has_new_touch & ~direct_play.waiting
        qualifying = (
            authority_legal
            & (contexts.focus_slot >= 0)
            & direct_meaning
            & ~tempo
        )
        return qualifying_found | qualifying[0]

    return lax.fori_loop(
        clue_start,
        request.noop_action_id.astype(jnp.int32),
        include_clue,
        jnp.asarray(False),
    )
