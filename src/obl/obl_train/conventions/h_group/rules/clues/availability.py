"""Classify sibling clue availability needed by selected Early Game.

This is the canonical owner of the scalar direct-clue dependency. It consumes
the already prepared observer domains and relationship state without creating
another action classifier, physical plan, or exact traversal.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ...replay.limits import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_HAND_SIZE,
    NUM_IDENTITIES,
)
from ...replay.preparation import PreparedReplayBoundary
from ...replay.projection import HSMEvaluationRequest
from ..evidence import ActionClassification
from ..meaning import EvidenceFlag
from ..relationships.availability import direct_clue_connector_found
from ..relationships.connections import effective_gotten
from ..relationships.state import Obligations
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
    action_axis = jnp.arange(MAX_ACTIONS, dtype=jnp.int32)
    hand_size = boundary.hand_size.astype(jnp.int32)
    clue_start = 2 * hand_size
    clue_valid = (
        request.legal_action_mask
        & (action_axis >= clue_start)
        & (action_axis < request.noop_action_id.astype(jnp.int32))
        & boundary.active
    )
    effectively_gotten = effective_gotten(
        replay.literal_gotten_before[target_boundary],
        obligation_valid=obligations.valid,
        obligation_kind=obligations.kind,
        obligation_candidate_card_ids=obligations.candidate_card_ids,
        obligation_current_candidate_index=obligations.current_candidate_index,
    )
    contexts = jax.vmap(
        lambda action_id, active: prepare_clue_context(
            boundary,
            target_boundary=request.target_boundary,
            noop_action_id=request.noop_action_id,
            source_boundary=target_boundary,
            action_id=action_id,
            giver=actor,
            active=active,
            already_gotten_by_card=effectively_gotten,
            effective_identity_domains=jnp.zeros(
                (MAX_CARDS,), dtype=jnp.uint32
            ),
        )
    )(action_axis, clue_valid)
    clue_valid = contexts.valid
    recipient = contexts.recipient
    focus_slot = contexts.focus_slot
    focus_identity = jnp.argmax(
        (
            contexts.outer_focus_post_clue_identity_domain[:, None]
            & contexts.identity_bits
        )
        != 0,
        axis=1,
    )
    focus_color = focus_identity // 5
    focus_rank = focus_identity % 5
    fireworks = replay.fireworks[target_boundary]
    focus_ready = jnp.take_along_axis(
        contexts.identity_ready, focus_identity[:, None], axis=1
    )[:, 0]
    visible_hands = contexts.visible_card_ids[0]
    visible_valid = visible_hands >= 0
    visible_gotten = contexts.visible_already_gotten[0]
    observer_domains = replay.observer_identity_mask_by_boundary[target_boundary, actor]
    identity_bits = contexts.identity_bits[0]

    prerequisite_rank = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    prerequisite_needed = (
        prerequisite_rank[None, :] >= fireworks[focus_color, None]
    ) & (prerequisite_rank[None, :] < focus_rank[:, None])
    prerequisite_identity = focus_color[:, None] * 5 + prerequisite_rank[None, :]
    prerequisite_bits = identity_bits[
        jnp.clip(prerequisite_identity, 0, NUM_IDENTITIES - 1)
    ]
    connector_found = direct_clue_connector_found(
        boundary,
        obligations,
        actor=actor,
        recipient=recipient,
        prerequisite_bits=prerequisite_bits,
        visible_hands=visible_hands,
        visible_valid=visible_valid,
        visible_gotten=visible_gotten,
        observer_domains=observer_domains,
    )
    waiting_play = jnp.any(prerequisite_needed, axis=1) & jnp.all(
        ~prerequisite_needed | connector_found,
        axis=1,
    )
    direct_play = direct_play_meaning(ready=focus_ready, waiting=waiting_play)
    five_save = jnp.take_along_axis(
        contexts.identity_five_save, focus_identity[:, None], axis=1
    )[:, 0]
    two_save = jnp.take_along_axis(
        contexts.identity_two_save, focus_identity[:, None], axis=1
    )[:, 0]
    critical_save = jnp.take_along_axis(
        contexts.identity_critical_save, focus_identity[:, None], axis=1
    )[:, 0]
    has_new_touch = jnp.any(contexts.newly_touched, axis=1)
    direct_meaning = (
        direct_play.play | five_save | two_save | critical_save
    )
    tempo = direct_play.ready & ~has_new_touch & ~direct_play.waiting
    qualifying = clue_valid & (focus_slot >= 0) & direct_meaning & ~tempo
    return jnp.any(qualifying)


def qualifying_clue_remains(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    classification: ActionClassification,
    obligations: Obligations,
) -> jnp.ndarray:
    """Return the durable non-Tempo clue dependency for Early Game.

    Args:
        boundary: Prepared observer-relative current boundary.
        request: Authority legality and action coordinate.
        classification: Already projected clue-family rows and evidence.
        obligations: Relationship-owned obligations used by direct sibling clue
            availability.

    Returns:
        Whether an already projected or authority-legal direct sibling clue has
        a non-Tempo Play/Save meaning. This scalar is compiled before exact
        Play/Discard solving and contains no hidden physical identity.
    """

    clue_meaning = jnp.any(classification.focused_meaning_mask, axis=1)
    tempo = classification.semantic_evidence_mask[:, int(EvidenceFlag.TEMPO)]
    retained = jnp.any(classification.final_follow_mask & clue_meaning & ~tempo)
    return retained | direct_qualifying_clue_remains(
        boundary,
        request,
        obligations,
    )
