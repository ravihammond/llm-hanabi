"""Compile physical and relationship-based Play/Discard Action Licenses."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp
from jax import lax

from ..canonical import canonical_save_principle
from ...projections.semantic import HSMResult
from ...replay.limits import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    MAX_TRANSITIONS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from ...replay.preparation import PreparedReplayBoundary
from ...replay.projection import HSMEvaluationRequest
from ...solver.capacities import license_contribution_count
from ..meaning import Classifier, EvidenceFlag, FocusedMeaning

if TYPE_CHECKING:
    pass
from ...solver.vocabulary import (
    KnowledgeFrameKind,
    LicenseKind,
)

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_RANK_ZERO_IDENTITY_MASK = sum(1 << identity for identity in range(0, 25, 5))
_FRAME_KIND_COUNT = len(KnowledgeFrameKind)
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.uint8)
_LICENSE_CONTRIBUTION_COUNT = license_contribution_count(MAX_HAND_SIZE)
_MAX_PLAY_PREREQUISITES = MAX_HAND_SIZE
_MAX_HISTORICAL_FOCUS_LANES = 5
_PHYSICAL_SEMANTIC_VARIANT_COUNT = MAX_PLAYERS + 1
from ...solver.license_opportunities import (
    CORRELATED_DUPLICATE_PREDICATE_COUNT,
    ActionLicenseOpportunities,
    CorrelatedGoodTouchDuplicateOpportunities,
    RootActionLicenseOpportunities,
)
from ..clues.physical import compile_guarded_clue_license_opportunities
from ..relationships.licenses import response_license_source_values
from ..relationships.projection import HistoricalSemanticReplay


def _compile_physical_license_rows(
    domain,
    save_principle_by_identity,
    identity_bits,
    rule_follow,
    override_active,
    opportunity_action_id,
    follow_domain,
    violation_domain,
    rule_violation,
    focus_card,
    side_new,
    hand,
    side_good_touch_masks,
    focus_good_touch_domain,
    side_bad_touch_masks,
    slot_axis,
    active,
    focus_bad_touch_domain,
    correlated_duplicate_valid,
    correlated_new_card_ids,
    correlated_gotten_card_ids,
    correlated_identity_masks,
):
    """Build ordinary and correlated Good Touch physical license rows."""

    save_principle_domain = domain & jnp.bitwise_or.reduce(
        jnp.where(save_principle_by_identity, identity_bits, jnp.uint32(0))
    )
    rule_override = jnp.zeros(rule_follow.shape, dtype=jnp.bool_)
    rule_override = rule_override.at[
        int(Classifier.FOCUSED_CLUE), opportunity_action_id
    ].set(override_active)
    rule_override = rule_override.at[
        int(Classifier.SAVE_PRINCIPLE), opportunity_action_id
    ].set(override_active)
    follow_predicate = jnp.zeros_like(rule_override, dtype=jnp.uint32)
    violation_predicate = jnp.zeros_like(rule_override, dtype=jnp.uint32)
    follow_predicate = follow_predicate.at[
        int(Classifier.FOCUSED_CLUE), opportunity_action_id
    ].set(jnp.where(override_active, follow_domain, jnp.uint32(0)))
    follow_predicate = follow_predicate.at[
        int(Classifier.SAVE_PRINCIPLE), opportunity_action_id
    ].set(jnp.where(override_active, save_principle_domain, jnp.uint32(0)))
    violation_predicate = violation_predicate.at[
        int(Classifier.FOCUSED_CLUE), opportunity_action_id
    ].set(jnp.where(override_active, violation_domain, jnp.uint32(0)))
    follow_valid = jnp.where(rule_override, follow_predicate != 0, rule_follow)
    violation_valid = jnp.where(rule_override, violation_predicate != 0, rule_violation)
    valid = (
        jnp.zeros((_LICENSE_CONTRIBUTION_COUNT,) + follow_valid.shape, dtype=jnp.bool_)
        .at[0]
        .set(follow_valid)
        .at[1]
        .set(violation_valid)
    )
    physical_predicate_count = (
        jnp.zeros(valid.shape, dtype=jnp.int32)
        .at[0]
        .set(rule_override & (follow_predicate != 0))
        .at[1]
        .set(rule_override & (violation_predicate != 0))
    )
    physical_card_ids = jnp.full(valid.shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int32)
    physical_card_ids = physical_card_ids.at[0, :, :, 0].set(
        jnp.where(rule_override, focus_card, -1)
    )
    physical_card_ids = physical_card_ids.at[1, :, :, 0].set(
        jnp.where(rule_override, focus_card, -1)
    )
    physical_identity_masks = jnp.zeros(
        valid.shape + (MAX_HAND_SIZE,), dtype=jnp.uint32
    )
    physical_identity_masks = physical_identity_masks.at[0, :, :, 0].set(
        follow_predicate
    )
    physical_identity_masks = physical_identity_masks.at[1, :, :, 0].set(
        violation_predicate
    )
    side_count = jnp.sum(side_new, dtype=jnp.int32)
    side_positions = jnp.cumsum(side_new.astype(jnp.int32))
    follow_clause_card_ids = (
        jnp.full((MAX_HAND_SIZE,), -1, dtype=jnp.int32)
        .at[0]
        .set(focus_card)
        .at[jnp.where(side_new, side_positions, MAX_HAND_SIZE)]
        .set(hand, mode="drop")
    )
    follow_clause_identity_masks = (
        jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.uint32)
        .at[0]
        .set(focus_good_touch_domain)
        .at[jnp.where(side_new, side_positions, MAX_HAND_SIZE)]
        .set(side_good_touch_masks, mode="drop")
    )
    every_side_has_good_identity = jnp.all(~side_new | (side_good_touch_masks != 0))
    good_touch_clause_valid = (
        jnp.zeros((_LICENSE_CONTRIBUTION_COUNT,), dtype=jnp.bool_)
        .at[0]
        .set(active & (focus_good_touch_domain != 0) & every_side_has_good_identity)
        .at[1]
        .set(active & (focus_bad_touch_domain != 0))
        .at[2 + slot_axis]
        .set(
            active
            & side_new
            & (focus_good_touch_domain != 0)
            & (side_bad_touch_masks != 0)
        )
    )
    good_touch_predicate_count = (
        jnp.zeros((_LICENSE_CONTRIBUTION_COUNT,), dtype=jnp.int32)
        .at[0]
        .set(1 + side_count)
        .at[1]
        .set(1)
        .at[2 + slot_axis]
        .set(2)
    )
    good_touch_card_ids = jnp.full(
        (_LICENSE_CONTRIBUTION_COUNT, MAX_HAND_SIZE), -1, dtype=jnp.int32
    )
    good_touch_card_ids = good_touch_card_ids.at[0].set(follow_clause_card_ids)
    good_touch_card_ids = good_touch_card_ids.at[1, 0].set(focus_card)
    good_touch_card_ids = good_touch_card_ids.at[2 + slot_axis, 0].set(focus_card)
    good_touch_card_ids = good_touch_card_ids.at[2 + slot_axis, 1].set(hand)
    good_touch_identity_masks = jnp.zeros(
        (_LICENSE_CONTRIBUTION_COUNT, MAX_HAND_SIZE), dtype=jnp.uint32
    )
    good_touch_identity_masks = good_touch_identity_masks.at[0].set(
        follow_clause_identity_masks
    )
    good_touch_identity_masks = good_touch_identity_masks.at[1, 0].set(
        focus_bad_touch_domain
    )
    good_touch_identity_masks = good_touch_identity_masks.at[2 + slot_axis, 0].set(
        focus_good_touch_domain
    )
    good_touch_identity_masks = good_touch_identity_masks.at[2 + slot_axis, 1].set(
        side_bad_touch_masks
    )
    good_touch_classifier = int(Classifier.GOOD_TOUCH)
    valid = valid.at[:, good_touch_classifier, opportunity_action_id].set(
        jnp.where(
            override_active,
            good_touch_clause_valid,
            valid[:, good_touch_classifier, opportunity_action_id],
        )
    )
    physical_predicate_count = physical_predicate_count.at[
        :, good_touch_classifier, opportunity_action_id
    ].set(
        jnp.where(
            override_active,
            jnp.where(good_touch_clause_valid, good_touch_predicate_count, 0),
            physical_predicate_count[:, good_touch_classifier, opportunity_action_id],
        )
    )
    physical_card_ids = physical_card_ids.at[
        :, good_touch_classifier, opportunity_action_id
    ].set(
        jnp.where(
            override_active & good_touch_clause_valid[:, None],
            good_touch_card_ids,
            physical_card_ids[:, good_touch_classifier, opportunity_action_id],
        )
    )
    physical_identity_masks = physical_identity_masks.at[
        :, good_touch_classifier, opportunity_action_id
    ].set(
        jnp.where(
            override_active & good_touch_clause_valid[:, None],
            good_touch_identity_masks,
            physical_identity_masks[:, good_touch_classifier, opportunity_action_id],
        )
    )
    duplicate_shape = (CORRELATED_DUPLICATE_PREDICATE_COUNT, follow_valid.shape[1])
    duplicate_clause_valid = override_active & correlated_duplicate_valid
    good_touch_duplicate_valid = (
        jnp.zeros(duplicate_shape, dtype=jnp.bool_)
        .at[:, opportunity_action_id]
        .set(duplicate_clause_valid)
    )
    good_touch_duplicate_new_card_id = (
        jnp.full(duplicate_shape, -1, dtype=jnp.int32)
        .at[:, opportunity_action_id]
        .set(jnp.where(duplicate_clause_valid, correlated_new_card_ids, -1))
    )
    good_touch_duplicate_gotten_card_id = (
        jnp.full(duplicate_shape, -1, dtype=jnp.int32)
        .at[:, opportunity_action_id]
        .set(jnp.where(duplicate_clause_valid, correlated_gotten_card_ids, -1))
    )
    good_touch_duplicate_identity_mask = (
        jnp.zeros(duplicate_shape, dtype=jnp.uint32)
        .at[:, opportunity_action_id]
        .set(
            jnp.where(duplicate_clause_valid, correlated_identity_masks, jnp.uint32(0))
        )
    )
    return (
        valid,
        physical_predicate_count,
        physical_card_ids,
        physical_identity_masks,
        follow_valid,
        good_touch_duplicate_valid,
        good_touch_duplicate_new_card_id,
        good_touch_duplicate_gotten_card_id,
        good_touch_duplicate_identity_mask,
    )


def _attach_response_dependencies(
    archive,
    request,
    result,
    acting_player,
    response_action_ids,
    classification,
    ready_source_by_card,
    retained_action_id,
    safe_retained_action,
    valid,
    follow_valid,
    physical_predicate_count,
    physical_card_ids,
    physical_identity_masks,
    clue_physical_semantics,
    guarded_clue_licenses,
    focused_meaning_valid,
    focused_meaning_physical_card_id,
    focused_meaning_identity_mask,
    good_touch_duplicate_valid,
    good_touch_duplicate_new_card_id,
    good_touch_duplicate_gotten_card_id,
    good_touch_duplicate_identity_mask,
) -> RootActionLicenseOpportunities:
    """Attach chronological response Sources and waiting-play fallbacks."""

    response_source_transition = response_license_source_values(
        archive=archive,
        request=request,
        result=result,
        semantic_actor=acting_player,
        connection_source_values=result.play_connections.source_transition_index,
        obligation_source_values=result.obligations.source_transition_index,
        missing_value=MAX_TRANSITIONS,
        action_ids=response_action_ids,
    ).astype(jnp.int16)
    focused_play = classification.focused_meaning_mask[:, int(FocusedMeaning.PLAY)]
    connection_action_ids = jnp.nonzero(
        focused_play, size=result.play_connections.valid.size, fill_value=0
    )[0]
    connection_axis = jnp.arange(result.play_connections.valid.size, dtype=jnp.int32)
    current_connection = (
        result.play_connections.valid
        & (result.play_connections.source_transition_index == request.target_boundary)
        & (connection_axis < jnp.sum(focused_play, dtype=jnp.int32))
    )
    prerequisite_axis = jnp.arange(
        result.play_connections.prerequisite_card_ids.shape[1], dtype=jnp.int32
    )
    prerequisite_valid = current_connection[:, None] & (
        prerequisite_axis[None, :] < result.play_connections.prerequisite_count[:, None]
    )
    prerequisite_cards = jnp.clip(
        result.play_connections.prerequisite_card_ids, 0, MAX_CARDS - 1
    )
    prerequisite_sources = ready_source_by_card[prerequisite_cards]
    every_prerequisite_has_source = jnp.all(
        ~prerequisite_valid | (prerequisite_sources >= 0), axis=1
    )
    connection_dependency_count = jnp.where(
        current_connection
        & (result.play_connections.prerequisite_count > 0)
        & every_prerequisite_has_source,
        result.play_connections.prerequisite_count,
        0,
    ).astype(jnp.int32)
    connection_dependencies = jnp.where(
        prerequisite_valid & every_prerequisite_has_source[:, None],
        prerequisite_sources,
        jnp.int16(-1),
    )[:, :_MAX_PLAY_PREREQUISITES]
    if retained_action_id is None:
        dependency_actions = jnp.where(
            current_connection, connection_action_ids, MAX_ACTIONS
        )
        opportunity_action_count = MAX_ACTIONS
        waiting_play = classification.semantic_evidence_mask[
            :, int(EvidenceFlag.PLAY_WAITING)
        ]
    else:
        selected_connection = current_connection & (
            connection_action_ids == safe_retained_action
        )
        dependency_actions = jnp.where(selected_connection, 0, 1)
        opportunity_action_count = 1
        waiting_play = lax.dynamic_index_in_dim(
            classification.semantic_evidence_mask[:, int(EvidenceFlag.PLAY_WAITING)],
            safe_retained_action,
            axis=0,
            keepdims=True,
        )
    action_dependency_count = (
        jnp.zeros((opportunity_action_count,), dtype=jnp.int32)
        .at[dependency_actions]
        .set(connection_dependency_count, mode="drop")
    )
    action_dependencies = (
        jnp.full(
            (opportunity_action_count, _MAX_PLAY_PREREQUISITES), -1, dtype=jnp.int16
        )
        .at[dependency_actions]
        .set(connection_dependencies, mode="drop")
    )
    dependent_waiting = waiting_play & (action_dependency_count > 0)
    source_transition_index = jnp.broadcast_to(
        response_source_transition[None, :, :], valid.shape
    )
    source_transition_index = source_transition_index.at[
        0, int(Classifier.FOCUSED_CLUE)
    ].set(
        jnp.where(
            dependent_waiting,
            jnp.int16(-1),
            source_transition_index[0, int(Classifier.FOCUSED_CLUE)],
        )
    )
    required_source_count = jnp.zeros(valid.shape, dtype=jnp.int32)
    required_source_count = required_source_count.at[
        0, int(Classifier.FOCUSED_CLUE)
    ].set(jnp.where(dependent_waiting, action_dependency_count, 0))
    required_source_count = required_source_count.at[
        3, int(Classifier.FOCUSED_CLUE)
    ].set(jnp.where(dependent_waiting, action_dependency_count, 0))
    required_source_transition_indices = jnp.full(
        valid.shape + (_MAX_PLAY_PREREQUISITES,), -1, dtype=jnp.int16
    )
    required_dependencies = jnp.where(
        dependent_waiting[:, None], action_dependencies, jnp.int16(-1)
    )
    required_source_transition_indices = required_source_transition_indices.at[
        0, int(Classifier.FOCUSED_CLUE)
    ].set(required_dependencies)
    required_source_transition_indices = required_source_transition_indices.at[
        3, int(Classifier.FOCUSED_CLUE)
    ].set(required_dependencies)
    fallback_violation = dependent_waiting & follow_valid[int(Classifier.FOCUSED_CLUE)]
    valid = valid.at[2, int(Classifier.FOCUSED_CLUE)].set(fallback_violation)
    valid = valid.at[3, int(Classifier.FOCUSED_CLUE)].set(fallback_violation)
    positive = valid.at[3, int(Classifier.FOCUSED_CLUE)].set(False)
    source_transition_index = source_transition_index.at[
        2:4, int(Classifier.FOCUSED_CLUE)
    ].set(jnp.int16(-1))
    physical_predicate_count = physical_predicate_count.at[
        2, int(Classifier.FOCUSED_CLUE)
    ].set(
        jnp.where(
            fallback_violation,
            physical_predicate_count[0, int(Classifier.FOCUSED_CLUE)],
            0,
        )
    )
    physical_predicate_count = physical_predicate_count.at[
        3, int(Classifier.FOCUSED_CLUE)
    ].set(
        jnp.where(
            fallback_violation,
            physical_predicate_count[0, int(Classifier.FOCUSED_CLUE)],
            0,
        )
    )
    physical_card_ids = physical_card_ids.at[2, int(Classifier.FOCUSED_CLUE)].set(
        jnp.where(
            fallback_violation[:, None],
            physical_card_ids[0, int(Classifier.FOCUSED_CLUE)],
            -1,
        )
    )
    physical_card_ids = physical_card_ids.at[3, int(Classifier.FOCUSED_CLUE)].set(
        jnp.where(
            fallback_violation[:, None],
            physical_card_ids[0, int(Classifier.FOCUSED_CLUE)],
            -1,
        )
    )
    physical_identity_masks = physical_identity_masks.at[
        2, int(Classifier.FOCUSED_CLUE)
    ].set(
        jnp.where(
            fallback_violation[:, None],
            physical_identity_masks[0, int(Classifier.FOCUSED_CLUE)],
            jnp.uint32(0),
        )
    )
    physical_identity_masks = physical_identity_masks.at[
        3, int(Classifier.FOCUSED_CLUE)
    ].set(
        jnp.where(
            fallback_violation[:, None],
            physical_identity_masks[0, int(Classifier.FOCUSED_CLUE)],
            jnp.uint32(0),
        )
    )
    reference_padding = jnp.full(valid.shape, -1, dtype=jnp.int32)
    return RootActionLicenseOpportunities(
        ordinary=ActionLicenseOpportunities(
            valid=valid,
            positive=positive,
            kind=jnp.broadcast_to(
                jnp.asarray(
                    (int(LicenseKind.FOLLOW),)
                    + (int(LicenseKind.VIOLATION),) * (_LICENSE_CONTRIBUTION_COUNT - 1),
                    dtype=jnp.uint8,
                )[:, None, None],
                valid.shape,
            ),
            decision_id=reference_padding,
            guard_id=reference_padding,
            source_transition_index=source_transition_index,
            required_source_count=required_source_count,
            required_source_transition_indices=required_source_transition_indices,
            physical_predicate_count=physical_predicate_count,
            physical_card_ids=physical_card_ids,
            physical_identity_masks=physical_identity_masks,
            physical_predicate_set_count=jnp.zeros(valid.shape, dtype=jnp.int32),
            physical_predicate_set_handle=jnp.full(
                valid.shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int32
            ),
            physical_predicate_set_expected=jnp.ones(
                valid.shape + (MAX_HAND_SIZE,), dtype=jnp.bool_
            ),
            focused_meaning_valid=focused_meaning_valid,
            focused_meaning_physical_card_id=focused_meaning_physical_card_id,
            focused_meaning_identity_mask=focused_meaning_identity_mask,
        ),
        correlated_good_touch_duplicates=CorrelatedGoodTouchDuplicateOpportunities(
            valid=good_touch_duplicate_valid,
            new_card_id=good_touch_duplicate_new_card_id,
            gotten_card_id=good_touch_duplicate_gotten_card_id,
            identity_mask=good_touch_duplicate_identity_mask,
        ),
        clue_physical_semantics=clue_physical_semantics,
        guarded_clue_licenses=guarded_clue_licenses,
    )


from .clue_license_context import prepare_historical_clue_license_context


def compile_action_license_opportunities(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    result: HSMResult,
    acting_player: jnp.ndarray,
    historical_replay: HistoricalSemanticReplay,
    *,
    retained_action_id: jnp.ndarray | None = None,
) -> RootActionLicenseOpportunities:
    """Compile exact action licenses for one semantic root.

    The selected outer observer determines the surviving physical domains, but
    the historical actor interprets the action in each such world. Ordinary
    projected rule rows and hindsight physical predicates are emitted through
    this one canonical compiler.
    """
    archive = boundary.replay
    context = prepare_historical_clue_license_context(
        boundary, request, result, acting_player, historical_replay
    )
    action_id = context.action_id
    active = context.active
    already_gotten_by_card = context.already_gotten_by_card
    classification = context.classification
    clue_physical_semantics = context.clue_physical_semantics
    correlated_duplicate_valid = context.correlated_duplicate_valid
    correlated_gotten_card_ids = context.correlated_gotten_card_ids
    correlated_identity_masks = context.correlated_identity_masks
    correlated_new_card_ids = context.correlated_new_card_ids
    critical_save = context.critical_save
    domain = context.domain
    five_save = context.five_save
    focus_bad_touch_domain = context.focus_bad_touch_domain
    focus_card = context.focus_card
    focus_good_touch_domain = context.focus_good_touch_domain
    focus_on_chop = context.focus_on_chop
    focus_slot = context.focus_slot
    follow_domain = context.follow_domain
    hand = context.hand
    identity_bits = context.identity_bits
    known_trash = context.known_trash
    newly_touched = context.newly_touched
    peer_meaning = context.peer_meaning
    ready = context.ready
    ready_source_by_card = context.ready_source_by_card
    recipient_has_known_trash = context.recipient_has_known_trash
    safe_action = context.safe_action
    safe_focus_card = context.safe_focus_card
    side_bad_touch_masks = context.side_bad_touch_masks
    side_good_touch_masks = context.side_good_touch_masks
    side_new = context.side_new
    slot_axis = context.slot_axis
    two_save = context.two_save
    violation_domain = context.violation_domain
    waiting_play = context.waiting_play
    safe_retained_action = jnp.asarray(0, dtype=jnp.int32)
    if retained_action_id is None:
        rule_follow = classification.rule_follow_mask
        rule_violation = classification.rule_violation_mask
        focused_meaning_valid = classification.focused_meaning_mask
        opportunity_action_id = safe_action
        override_active = active
        response_action_ids = None
    else:
        safe_retained_action = jnp.clip(retained_action_id, 0, MAX_ACTIONS - 1)
        rule_follow = lax.dynamic_index_in_dim(
            classification.rule_follow_mask, safe_retained_action, axis=1, keepdims=True
        )
        rule_violation = lax.dynamic_index_in_dim(
            classification.rule_violation_mask,
            safe_retained_action,
            axis=1,
            keepdims=True,
        )
        focused_meaning_valid = lax.dynamic_index_in_dim(
            classification.focused_meaning_mask,
            safe_retained_action,
            axis=0,
            keepdims=True,
        )
        opportunity_action_id = jnp.asarray(0, dtype=jnp.int32)
        override_active = active & (safe_retained_action == safe_action)
        response_action_ids = jnp.reshape(safe_retained_action, (1,))
    focused_meaning_domains = jnp.stack(
        (
            domain
            & jnp.bitwise_or.reduce(
                jnp.where(ready | waiting_play, identity_bits, jnp.uint32(0))
            ),
            domain
            & jnp.bitwise_or.reduce(jnp.where(five_save, identity_bits, jnp.uint32(0))),
            domain
            & jnp.bitwise_or.reduce(jnp.where(two_save, identity_bits, jnp.uint32(0))),
            domain
            & jnp.bitwise_or.reduce(
                jnp.where(critical_save, identity_bits, jnp.uint32(0))
            ),
        )
    )
    focused_meaning_physical_card_id = jnp.full(
        focused_meaning_valid.shape, -1, dtype=jnp.int32
    )
    focused_meaning_identity_mask = jnp.zeros(
        focused_meaning_valid.shape, dtype=jnp.uint32
    )
    focused_meaning_valid = focused_meaning_valid.at[opportunity_action_id].set(
        jnp.where(
            override_active,
            focused_meaning_domains != 0,
            focused_meaning_valid[opportunity_action_id],
        )
    )
    focused_meaning_physical_card_id = focused_meaning_physical_card_id.at[
        opportunity_action_id
    ].set(jnp.where(override_active & (focused_meaning_domains != 0), focus_card, -1))
    focused_meaning_identity_mask = focused_meaning_identity_mask.at[
        opportunity_action_id
    ].set(jnp.where(override_active, focused_meaning_domains, jnp.uint32(0)))
    focus_newly_gotten = jnp.any(newly_touched & (hand == focus_card))
    focus_already_gotten = already_gotten_by_card[safe_focus_card]
    focus_known_trash = known_trash[jnp.clip(focus_slot, 0, MAX_HAND_SIZE - 1)]
    focus_bad_touch_by_identity = focus_bad_touch_domain & identity_bits != 0
    save_principle_by_identity = canonical_save_principle(
        clue_valid=active,
        focus_on_chop=focus_on_chop,
        focus_newly_gotten=focus_newly_gotten,
        focus_bad_touch=focus_bad_touch_by_identity,
        focus_already_gotten=focus_already_gotten,
        focus_known_trash=focus_known_trash,
        recipient_has_known_trash=recipient_has_known_trash,
        protective_meaning=peer_meaning,
    )
    guarded_save_principle_by_identity = canonical_save_principle(
        clue_valid=active,
        focus_on_chop=focus_on_chop,
        focus_newly_gotten=focus_newly_gotten,
        focus_bad_touch=focus_bad_touch_by_identity,
        focus_already_gotten=focus_already_gotten,
        focus_known_trash=focus_known_trash,
        recipient_has_known_trash=recipient_has_known_trash,
        protective_meaning=jnp.ones_like(peer_meaning, dtype=jnp.bool_),
    )
    guarded_save_principle_by_lane = jnp.any(
        (
            clue_physical_semantics.focus_identity_mask[:, None]
            & identity_bits[None, :]
            != 0
        )
        & guarded_save_principle_by_identity[None, :],
        axis=1,
    )
    clue_physical_semantics = clue_physical_semantics.replace(
        save_principle_valid=clue_physical_semantics.set_opportunities.set_valid.reshape(
            _MAX_HISTORICAL_FOCUS_LANES, _PHYSICAL_SEMANTIC_VARIANT_COUNT
        )
        & guarded_save_principle_by_lane[:, None]
    )
    guarded_clue_licenses = compile_guarded_clue_license_opportunities(
        clue_semantics=clue_physical_semantics,
        action_id=action_id,
        save_principle_by_lane=guarded_save_principle_by_lane,
    )
    (
        valid,
        physical_predicate_count,
        physical_card_ids,
        physical_identity_masks,
        follow_valid,
        good_touch_duplicate_valid,
        good_touch_duplicate_new_card_id,
        good_touch_duplicate_gotten_card_id,
        good_touch_duplicate_identity_mask,
    ) = _compile_physical_license_rows(
        domain,
        save_principle_by_identity,
        identity_bits,
        rule_follow,
        override_active,
        opportunity_action_id,
        follow_domain,
        violation_domain,
        rule_violation,
        focus_card,
        side_new,
        hand,
        side_good_touch_masks,
        focus_good_touch_domain,
        side_bad_touch_masks,
        slot_axis,
        active,
        focus_bad_touch_domain,
        correlated_duplicate_valid,
        correlated_new_card_ids,
        correlated_gotten_card_ids,
        correlated_identity_masks,
    )
    return _attach_response_dependencies(
        archive,
        request,
        result,
        acting_player,
        response_action_ids,
        classification,
        ready_source_by_card,
        retained_action_id,
        safe_retained_action,
        valid,
        follow_valid,
        physical_predicate_count,
        physical_card_ids,
        physical_identity_masks,
        clue_physical_semantics,
        guarded_clue_licenses,
        focused_meaning_valid,
        focused_meaning_physical_card_id,
        focused_meaning_identity_mask,
        good_touch_duplicate_valid,
        good_touch_duplicate_new_card_id,
        good_touch_duplicate_gotten_card_id,
        good_touch_duplicate_identity_mask,
    )
