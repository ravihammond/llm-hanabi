"""Prompt and Finesse response-license source projection."""

from __future__ import annotations

import jax.numpy as jnp
from jax import lax

from ...replay.limits import MAX_ACTIONS, MAX_CARDS, MAX_HAND_SIZE, MAX_TRANSITIONS
from ...solver.license_opportunities import (
    ActionLicenseOpportunities,
    CorrelatedGoodTouchDuplicateOpportunities,
    RootActionLicenseOpportunities,
)
from ...solver.vocabulary import LicenseKind
from ..meaning import NUM_CLASSIFIERS, Classifier, EvidenceFlag, FocusedMeaning
from .state import ObligationKind


def response_license_source_values(
    *,
    archive,
    request,
    result,
    semantic_actor,
    connection_source_values,
    obligation_source_values,
    missing_value,
    action_ids: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Return the unique source value for the requested classifier/actions."""

    action_axis = (
        jnp.arange(MAX_ACTIONS, dtype=jnp.int32)
        if action_ids is None
        else action_ids.astype(jnp.int32)
    )
    selected_play_slot = action_axis - archive.hand_size.astype(jnp.int32)
    selected_is_play = (selected_play_slot >= 0) & (
        selected_play_slot < archive.hand_size.astype(jnp.int32)
    )
    selected_action_card = archive.hand_card_ids[
        request.target_boundary,
        semantic_actor,
        jnp.clip(selected_play_slot, 0, MAX_HAND_SIZE - 1),
    ]
    connection_support = (
        selected_is_play[:, None]
        & result.play_connections.valid[None, :]
        & (connection_source_values[None, :] >= 0)
        & (
            result.play_connections.focus_card_id[None, :]
            == selected_action_card[:, None]
        )
    )
    candidate_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    obligation_candidate_valid = (
        candidate_axis[None, :] < result.obligations.candidate_count[:, None]
    )
    obligation_support = (
        selected_is_play[:, None]
        & result.obligations.valid[None, :]
        & (obligation_source_values[None, :] >= 0)
        & jnp.any(
            obligation_candidate_valid[None, :, :]
            & (
                result.obligations.candidate_card_ids[None, :, :]
                == selected_action_card[:, None, None]
            ),
            axis=2,
        )
    )
    prompt_support = obligation_support & (
        result.obligations.kind[None, :] == int(ObligationKind.PROMPT)
    )
    finesse_support = obligation_support & (
        result.obligations.kind[None, :] == int(ObligationKind.FINESSE)
    )
    response_support = jnp.stack(
        (
            connection_support,
            prompt_support,
            finesse_support,
        )
    )
    response_source_values = jnp.stack(
        (
            jnp.broadcast_to(connection_source_values, connection_support.shape),
            jnp.broadcast_to(obligation_source_values, prompt_support.shape),
            jnp.broadcast_to(obligation_source_values, finesse_support.shape),
        )
    )
    response_support_count = jnp.sum(response_support, axis=2, dtype=jnp.int32)
    response_source_value = jnp.min(
        jnp.where(response_support, response_source_values, missing_value),
        axis=2,
    )
    unique_source = jnp.where(
        response_support_count == 1,
        response_source_value,
        -1,
    )
    dense = jnp.full(
        (NUM_CLASSIFIERS, action_axis.shape[0]),
        -1,
        dtype=unique_source.dtype,
    )
    dense = dense.at[int(Classifier.PLAY_RESPONSE)].set(unique_source[0])
    dense = dense.at[int(Classifier.PROMPT_RESPONSE)].set(unique_source[1])
    return dense.at[int(Classifier.FINESSE_RESPONSE)].set(unique_source[2])


def _response_dependency_rows(
    archive,
    request,
    result,
    acting_player,
    response_action_ids,
    classification,
    ready_source_by_card,
    retained_action_id,
    safe_retained_action,
):
    """Project unique response Sources and ordered prerequisite dependencies.

    Args:
        archive: Observer replay projection containing current stable hands.
        request: Evaluation boundary and authority legality coordinate.
        result: Durable relationship result containing connections/obligations.
        acting_player: Semantic actor whose response sources are selected.
        response_action_ids: Optional compact action coordinates.
        classification: Clue classification containing waiting-Play evidence.
        ready_source_by_card: Chronological ready Source indexed by Stable Card.
        retained_action_id: Selected Canonical Action ID, or ``None`` for all.
        safe_retained_action: In-range selected action used for array indexing.

    Returns:
        Response Source transitions, per-action dependency counts and rows, and
        the mask of waiting Plays whose ordered prerequisites all own Sources.
        Their fixed shapes follow the supplied action axis and
        ``MAX_HAND_SIZE`` prerequisite axis. Missing dependencies remain ``-1``
        and cannot activate a relationship; no hidden identity is inspected.
    """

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
    dependency_count = jnp.where(
        current_connection
        & (result.play_connections.prerequisite_count > 0)
        & every_prerequisite_has_source,
        result.play_connections.prerequisite_count,
        0,
    ).astype(jnp.int32)
    dependencies = jnp.where(
        prerequisite_valid & every_prerequisite_has_source[:, None],
        prerequisite_sources,
        jnp.int16(-1),
    )[:, :MAX_HAND_SIZE]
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
        .set(dependency_count, mode="drop")
    )
    action_dependencies = (
        jnp.full((opportunity_action_count, MAX_HAND_SIZE), -1, dtype=jnp.int16)
        .at[dependency_actions]
        .set(dependencies, mode="drop")
    )
    dependent_waiting = waiting_play & (action_dependency_count > 0)
    return (
        response_source_transition,
        action_dependency_count,
        action_dependencies,
        dependent_waiting,
    )


def _attach_waiting_fallback_rows(
    valid,
    follow_valid,
    physical_predicate_count,
    physical_card_ids,
    physical_identity_masks,
    dependent_waiting,
):
    """Add source-dependent waiting-Play assertion/retraction alternatives."""

    fallback_violation = dependent_waiting & follow_valid[int(Classifier.FOCUSED_CLUE)]
    valid = valid.at[2, int(Classifier.FOCUSED_CLUE)].set(fallback_violation)
    valid = valid.at[3, int(Classifier.FOCUSED_CLUE)].set(fallback_violation)
    positive = valid.at[3, int(Classifier.FOCUSED_CLUE)].set(False)
    for contribution in (2, 3):
        physical_predicate_count = physical_predicate_count.at[
            contribution, int(Classifier.FOCUSED_CLUE)
        ].set(
            jnp.where(
                fallback_violation,
                physical_predicate_count[0, int(Classifier.FOCUSED_CLUE)],
                0,
            )
        )
        physical_card_ids = physical_card_ids.at[
            contribution, int(Classifier.FOCUSED_CLUE)
        ].set(
            jnp.where(
                fallback_violation[:, None],
                physical_card_ids[0, int(Classifier.FOCUSED_CLUE)],
                -1,
            )
        )
        physical_identity_masks = physical_identity_masks.at[
            contribution, int(Classifier.FOCUSED_CLUE)
        ].set(
            jnp.where(
                fallback_violation[:, None],
                physical_identity_masks[0, int(Classifier.FOCUSED_CLUE)],
                jnp.uint32(0),
            )
        )
    return (
        valid,
        positive,
        physical_predicate_count,
        physical_card_ids,
        physical_identity_masks,
    )


def attach_response_dependencies(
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
    """Attach relationship-owned response Sources and retraction behavior.

    All inputs are fixed-shape clue-license opportunities or durable
    relationship facts. Prompt/Finesse ownership, response-source selection,
    readiness, waiting fallback, and retraction are resolved here; the clue
    compiler only supplies its physical and meaning rows.

    Args:
        archive: Observer-relative replay arrays and stable current hands.
        request: Target/evidence boundaries and authority action coordinate.
        result: Durable Play Connections and Prompt/Finesse obligations.
        acting_player: Scalar historical actor whose response is compiled.
        response_action_ids: Optional compact Canonical Action axis.
        classification: Clue-family classification and waiting evidence.
        ready_source_by_card: Ready-Play Source transition per Stable Card.
        retained_action_id: Optional selected Canonical Action ID.
        safe_retained_action: In-range selected action used only for indexing.
        valid: Ordinary license validity ``[contribution, classifier, action]``.
        follow_valid: Follow rows ``[classifier, action]`` before dependencies.
        physical_predicate_count: Predicate arity for each ordinary row.
        physical_card_ids: Stable Card predicate operands with padded final axis.
        physical_identity_masks: Identity predicate operands matching card IDs.
        clue_physical_semantics: Clue-owned guarded physical opportunities.
        guarded_clue_licenses: Clue-owned guarded license opportunities.
        focused_meaning_valid: Focused meanings by action and meaning kind.
        focused_meaning_physical_card_id: Stable Card backing each meaning.
        focused_meaning_identity_mask: Identity support for each meaning.
        good_touch_duplicate_valid: Correlated duplicate-row validity.
        good_touch_duplicate_new_card_id: New-card side of duplicate rows.
        good_touch_duplicate_gotten_card_id: Gotten-card side of duplicate rows.
        good_touch_duplicate_identity_mask: Shared identity guard per duplicate.

    Returns:
        Fixed-capacity root opportunities with relationship Sources, ordered
        prerequisites, waiting fallback, and retraction rows installed. Missing
        Sources remain ``-1``; invalid rows and masks remain canonical padding.
        The transformation reads no hidden identity and does not mutate inputs.
    """

    (
        response_source_transition,
        action_dependency_count,
        action_dependencies,
        dependent_waiting,
    ) = _response_dependency_rows(
        archive,
        request,
        result,
        acting_player,
        response_action_ids,
        classification,
        ready_source_by_card,
        retained_action_id,
        safe_retained_action,
    )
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
        valid.shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int16
    )
    required_dependencies = jnp.where(
        dependent_waiting[:, None], action_dependencies, jnp.int16(-1)
    )
    for contribution in (0, 3):
        required_source_transition_indices = required_source_transition_indices.at[
            contribution, int(Classifier.FOCUSED_CLUE)
        ].set(required_dependencies)
    (
        valid,
        positive,
        physical_predicate_count,
        physical_card_ids,
        physical_identity_masks,
    ) = _attach_waiting_fallback_rows(
        valid,
        follow_valid,
        physical_predicate_count,
        physical_card_ids,
        physical_identity_masks,
        dependent_waiting,
    )
    source_transition_index = source_transition_index.at[
        2:4, int(Classifier.FOCUSED_CLUE)
    ].set(jnp.int16(-1))
    reference_padding = jnp.full(valid.shape, -1, dtype=jnp.int32)
    return RootActionLicenseOpportunities(
        ordinary=ActionLicenseOpportunities(
            valid=valid,
            positive=positive,
            kind=jnp.broadcast_to(
                jnp.asarray(
                    (int(LicenseKind.FOLLOW),)
                    + (int(LicenseKind.VIOLATION),) * (valid.shape[0] - 1),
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
