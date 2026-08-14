"""Classify sibling clue availability needed by selected Early Game.

This is the canonical owner of the scalar direct-clue dependency. It consumes
the already prepared observer domains and relationship state without creating
another action classifier, physical plan, or exact traversal.
"""

from __future__ import annotations

import jax.numpy as jnp

from ..canonical import (
    canonical_focused_save_meanings,
    canonical_two_save_visible_copy_eligibility,
    canonical_visible_copy_matches,
)
from ...replay.limits import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from ...replay.hand_geometry import select_chop_slot, select_focus_slot
from ...replay.preparation import PreparedReplayBoundary
from ...replay.projection import HSMEvaluationRequest
from ..evidence import ActionClassification
from ..meaning import EvidenceFlag
from ..relationships.availability import direct_clue_connector_found
from ..relationships.connections import effective_gotten
from ..relationships.state import Obligations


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
    color_span = 5 * (replay.num_players.astype(jnp.int32) - 1)
    clue_valid = (
        request.legal_action_mask
        & (action_axis >= clue_start)
        & (action_axis < request.noop_action_id.astype(jnp.int32))
        & boundary.active
    )
    is_color = action_axis < clue_start + color_span
    clue_local = jnp.where(
        is_color,
        action_axis - clue_start,
        action_axis - clue_start - color_span,
    )
    recipient = (actor + clue_local // 5 + 1) % replay.num_players.astype(jnp.int32)
    clue_value = clue_local % 5

    hands = replay.hand_card_ids[target_boundary, recipient]
    hand_valid = hands >= 0
    safe_hands = jnp.clip(hands, 0, MAX_CARDS - 1)
    observer_domains = replay.observer_identity_mask_by_boundary[target_boundary, actor]
    hand_domains = observer_domains[safe_hands]
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    possible_identity = (hand_domains[:, :, None] & identity_bits[None, None, :]) != 0
    identities = jnp.argmax(possible_identity, axis=2).astype(jnp.int32)
    attributes = jnp.where(
        is_color[:, None],
        identities // 5,
        identities % 5,
    )
    touched = hand_valid & (attributes == clue_value[:, None]) & clue_valid[:, None]

    effectively_gotten = effective_gotten(
        replay.literal_gotten_before[target_boundary],
        obligation_valid=obligations.valid,
        obligation_kind=obligations.kind,
        obligation_candidate_card_ids=obligations.candidate_card_ids,
        obligation_current_candidate_index=obligations.current_candidate_index,
    )
    already_gotten = effectively_gotten[safe_hands] & hand_valid
    focus_slot = select_focus_slot(
        touched,
        already_gotten,
        hand_valid,
        boundary.hand_size,
    )
    safe_focus_slot = jnp.clip(focus_slot, 0, MAX_HAND_SIZE - 1)
    focus_identity = jnp.take_along_axis(
        identities,
        safe_focus_slot[:, None],
        axis=1,
    )[:, 0]
    focus_card = jnp.take_along_axis(
        hands,
        safe_focus_slot[:, None],
        axis=1,
    )[:, 0]
    focus_color = focus_identity // 5
    focus_rank = focus_identity % 5
    fireworks = replay.fireworks[target_boundary]
    focus_ready = fireworks[focus_color] == focus_rank

    chop_slot = select_chop_slot(hand_valid, already_gotten)
    focus_on_chop = (focus_slot == chop_slot) & (chop_slot < boundary.hand_size)
    copies_left = jnp.asarray(
        STANDARD_IDENTITY_COPY_COUNTS,
        dtype=jnp.int16,
    ) - replay.discard_counts[target_boundary].astype(jnp.int16)
    focus_critical = copies_left[focus_identity] == 1
    focus_trash = boundary.trash_identity_membership[focus_identity]

    visible_hands = replay.hand_card_ids[target_boundary]
    visible_valid = visible_hands >= 0
    visible_safe = jnp.clip(visible_hands, 0, MAX_CARDS - 1)
    visible_domains = observer_domains[visible_safe]
    visible_to_actor = visible_valid & (
        jnp.arange(MAX_PLAYERS, dtype=jnp.int32)[:, None] != actor
    )
    focus_bits = identity_bits[focus_identity]
    matching_visible = canonical_visible_copy_matches(
        visible_to_giver=visible_to_actor[None, :, :],
        visible_identity_domains=visible_domains[None, :, :],
        visible_card_ids=visible_hands[None, :, :],
        identity_bits=focus_bits,
        focus_card_id=focus_card,
        focus_can_be_identity=jnp.ones_like(focus_card, dtype=jnp.bool_),
    )
    visible_gotten = effectively_gotten[visible_safe] & visible_valid
    two_save_eligible = canonical_two_save_visible_copy_eligibility(
        matching_visible,
        visible_hands,
        visible_gotten,
    )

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
    saves = canonical_focused_save_meanings(
        focus_on_chop=focus_on_chop,
        clue_is_color=is_color,
        clue_value=clue_value,
        focus_rank=focus_rank,
        focus_ready=focus_ready,
        focus_critical=focus_critical,
        focus_trash=focus_trash,
        focus_firework_rank=fireworks[focus_color],
        two_save_visible_copy_eligible=two_save_eligible,
        clue_matches_focus=jnp.where(
            is_color,
            focus_color == clue_value,
            focus_rank == clue_value,
        ),
    )
    has_new_touch = jnp.any(touched & ~already_gotten, axis=1)
    direct_meaning = (
        focus_ready
        | waiting_play
        | saves.five_save
        | saves.two_save
        | saves.critical_save
    )
    tempo = focus_ready & ~has_new_touch & ~waiting_play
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
