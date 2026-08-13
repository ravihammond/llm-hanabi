"""Expand conditionally ready Play Connections under symbolic guards."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from jax import lax

from ...projections.semantic import HSMResult
from ...replay.hand_geometry import select_focus_slot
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
from ..evidence import ActionClassification
from ..meaning import NUM_CLASSIFIERS, FocusedMeaning

if TYPE_CHECKING:
    pass
from ...solver.executable import GuardedTemporalConstraintProgram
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
from ...projections.row_packing import append_valid_rows
from ..clues.post_clue import compile_post_clue_projection
from .guarded import ConditionalEffectiveGeometry, GuardedResultSemanticReferences
from .projection import HistoricalSemanticReplay, representative_identity


def append_conditional_ready_focus_connections(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    historical_replay: HistoricalSemanticReplay | None,
    result: HSMResult,
    references: GuardedResultSemanticReferences,
    conditions: ConditionalEffectiveGeometry,
) -> tuple[HSMResult, GuardedResultSemanticReferences]:
    """Fork a later Ready-Play focus around surviving guarded obligations.

    A guarded Prompt or Finesse candidate is an invisible clue only in worlds
    where its owning semantic package survives.  This materializer keeps the
    ordinary focus row for the false branch and appends the Ready-Play row
    selected when one such candidate is already gotten.  Both rows reuse the
    originating physical predicate set with opposite polarity.

    The general waiting-Play path is compiled by the canonical clue compiler;
    this helper handles the no-prerequisite focus fork without reconstructing
    Prompt or Finesse ownership.
    """

    archive = boundary.replay
    if historical_replay is None:
        return result, references

    condition_valid = conditions.valid
    candidate_card = conditions.candidate_card_id
    condition_set_id = conditions.predicate_set_id
    condition_source_transition = conditions.source_transition

    action_axis = jnp.arange(MAX_ACTIONS, dtype=jnp.int32)
    hand_size = archive.hand_size.astype(jnp.int32)
    clue_start = 2 * hand_size
    color_span = 5 * (archive.num_players.astype(jnp.int32) - 1)
    clue_valid = (
        request.legal_action_mask
        & (action_axis >= clue_start)
        & (action_axis < request.noop_action_id.astype(jnp.int32))
        & ~archive.terminal[request.target_boundary]
    )
    is_color = action_axis < clue_start + color_span
    clue_local = jnp.where(
        is_color,
        action_axis - clue_start,
        action_axis - clue_start - color_span,
    )
    recipient_offset = clue_local // 5 + 1
    recipient = (
        archive.current_player[request.target_boundary].astype(jnp.int32)
        + recipient_offset
    ) % archive.num_players.astype(jnp.int32)
    clue_value = clue_local % 5
    cards = archive.hand_card_ids[request.target_boundary, recipient]
    card_valid = cards >= 0
    safe_cards = jnp.clip(cards, 0, MAX_CARDS - 1)
    identities = representative_identity(archive, safe_cards)
    attributes = jnp.where(is_color[:, None], identities // 5, identities % 5)
    touched = card_valid & (attributes == clue_value[:, None]) & clue_valid[:, None]
    literal_or_unconditional_gotten = historical_replay.timeline.already_gotten_before[
        request.target_boundary
    ]
    conditional_card_in_action_hand = candidate_card[:, None, None] == cards[None, :, :]
    gotten_by_slot = (
        literal_or_unconditional_gotten[safe_cards][None, :, :]
        | conditional_card_in_action_hand
    ) & card_valid[None, :, :]
    focus_slot = select_focus_slot(
        touched[None, :, :],
        gotten_by_slot,
        card_valid[None, :, :],
        archive.hand_size,
    )
    safe_focus_slot = jnp.clip(focus_slot, 0, MAX_HAND_SIZE - 1)
    focus_card = jnp.take_along_axis(
        jnp.broadcast_to(cards[None, :, :], gotten_by_slot.shape),
        safe_focus_slot[..., None],
        axis=2,
    )[..., 0]
    focus_identity = jnp.take_along_axis(
        jnp.broadcast_to(identities[None, :, :], gotten_by_slot.shape),
        safe_focus_slot[..., None],
        axis=2,
    )[..., 0]
    ready = (
        archive.fireworks[
            request.target_boundary,
            focus_identity // 5,
        ]
        == focus_identity % 5
    )

    baseline_play = (
        clue_valid
        & result.action_classification.focused_meaning_mask[:, int(FocusedMeaning.PLAY)]
    )
    baseline_connection_row_by_action = jnp.cumsum(baseline_play.astype(jnp.int32)) - 1
    safe_baseline_connection = jnp.clip(
        baseline_connection_row_by_action,
        0,
        result.play_connections.valid.size - 1,
    )
    baseline_focus = result.play_connections.focus_card_id[safe_baseline_connection]
    changed_focus = (~baseline_play[None, :]) | (focus_card != baseline_focus[None, :])
    alternative_valid = (
        condition_valid[:, None] & clue_valid[None, :] & ready & changed_focus
    )

    connection_capacity = result.play_connections.valid.size
    existing_connection_count = jnp.sum(
        result.play_connections.valid,
        dtype=jnp.int32,
    )
    alternative_count = jnp.sum(alternative_valid, dtype=jnp.int32)
    predicate_width = references.connections.predicate_set_ids.shape[1]
    negative_reference = alternative_valid & baseline_play[None, :]
    negative_match = (
        negative_reference[:, :, None]
        & (
            baseline_connection_row_by_action[None, :, None]
            == jnp.arange(connection_capacity, dtype=jnp.int32)[None, None, :]
        )
    ).reshape(-1, connection_capacity)
    negative_count = jnp.sum(negative_match, axis=0, dtype=jnp.int32)
    predicate_sets_fit = jnp.all(
        references.connections.predicate_set_count + negative_count <= predicate_width
    )
    within_capacity = (
        conditions.within_capacity
        & (existing_connection_count + alternative_count <= connection_capacity)
        & predicate_sets_fit
    )

    packed_alternative = jnp.nonzero(
        alternative_valid.reshape(-1),
        size=connection_capacity,
        fill_value=0,
    )[0]
    alternative_axis = jnp.arange(connection_capacity, dtype=jnp.int32)
    append_valid = within_capacity & (alternative_axis < alternative_count)
    selected_obligation = packed_alternative // MAX_ACTIONS
    selected_action = packed_alternative % MAX_ACTIONS
    selected_focus = focus_card[selected_obligation, selected_action]
    selected_identity = focus_identity[selected_obligation, selected_action]
    append_row = existing_connection_count + alternative_axis
    provenance_id = (
        request.target_boundary.astype(jnp.int32) * MAX_ACTIONS + selected_action
    ).astype(jnp.int16)
    connections = result.play_connections.replace(
        valid=result.play_connections.valid.at[append_row].set(
            append_valid,
            mode="drop",
        ),
        source_transition_index=(
            result.play_connections.source_transition_index.at[append_row].set(
                jnp.where(append_valid, request.target_boundary, -1).astype(jnp.int16),
                mode="drop",
            )
        ),
        available_from_boundary=(
            result.play_connections.available_from_boundary.at[append_row].set(
                jnp.where(append_valid, request.target_boundary + 1, -1).astype(
                    jnp.int16
                ),
                mode="drop",
            )
        ),
        provenance_id=result.play_connections.provenance_id.at[append_row].set(
            jnp.where(append_valid, provenance_id, -1),
            mode="drop",
        ),
        focus_card_id=result.play_connections.focus_card_id.at[append_row].set(
            jnp.where(append_valid, selected_focus, -1).astype(jnp.int8),
            mode="drop",
        ),
        focus_identity_mask=(
            result.play_connections.focus_identity_mask.at[append_row].set(
                jnp.where(
                    append_valid,
                    jnp.left_shift(
                        jnp.uint32(1),
                        selected_identity.astype(jnp.uint32),
                    ),
                    jnp.uint32(0),
                ),
                mode="drop",
            )
        ),
        prerequisite_count=result.play_connections.prerequisite_count.at[
            append_row
        ].set(jnp.int8(0), mode="drop"),
        prerequisite_card_ids=result.play_connections.prerequisite_card_ids.at[
            append_row
        ].set(jnp.int8(-1), mode="drop"),
        prerequisite_identity_masks=(
            result.play_connections.prerequisite_identity_masks.at[append_row].set(
                jnp.uint32(0),
                mode="drop",
            )
        ),
    )

    connection_set_count = references.connections.predicate_set_count.at[
        append_row
    ].set(append_valid.astype(jnp.int32), mode="drop")
    connection_set_ids = references.connections.predicate_set_ids.at[append_row, 0].set(
        jnp.where(
            append_valid,
            condition_set_id[selected_obligation],
            -1,
        ),
        mode="drop",
    )
    connection_set_expected = references.connections.predicate_set_expected
    connection_predicate_source = references.connections.predicate_source_transition.at[
        append_row, 0
    ].set(
        jnp.where(
            append_valid,
            condition_source_transition[selected_obligation],
            -1,
        ).astype(jnp.int16),
        mode="drop",
    )

    negative_rank = jnp.cumsum(negative_match.astype(jnp.int32), axis=0) - 1
    negative_rows, negative_connections = jnp.nonzero(
        negative_match,
        size=connection_capacity * predicate_width,
        fill_value=0,
    )
    negative_axis = jnp.arange(connection_capacity * predicate_width)
    negative_total = jnp.sum(negative_match, dtype=jnp.int32)
    negative_valid = within_capacity & (negative_axis < negative_total)
    negative_obligation = negative_rows // MAX_ACTIONS
    negative_slot = (
        references.connections.predicate_set_count[negative_connections]
        + negative_rank[negative_rows, negative_connections]
    )
    connection_set_ids = connection_set_ids.at[
        jnp.where(negative_valid, negative_connections, connection_capacity),
        jnp.where(negative_valid, negative_slot, predicate_width),
    ].set(
        jnp.where(
            negative_valid,
            condition_set_id[negative_obligation],
            -1,
        ),
        mode="drop",
    )
    connection_set_expected = connection_set_expected.at[
        jnp.where(negative_valid, negative_connections, connection_capacity),
        jnp.where(negative_valid, negative_slot, predicate_width),
    ].set(False, mode="drop")
    connection_predicate_source = connection_predicate_source.at[
        jnp.where(negative_valid, negative_connections, connection_capacity),
        jnp.where(negative_valid, negative_slot, predicate_width),
    ].set(
        jnp.where(
            negative_valid,
            condition_source_transition[negative_obligation],
            -1,
        ).astype(jnp.int16),
        mode="drop",
    )
    connection_set_count = connection_set_count + jnp.where(
        within_capacity,
        negative_count,
        0,
    )
    capacity = result.capacity_diagnostics.replace(
        within_proven_capacity=(
            result.capacity_diagnostics.within_proven_capacity & within_capacity
        ),
        connection_count=(existing_connection_count + alternative_count).astype(
            jnp.int8
        ),
    )
    return (
        result.replace(
            play_connections=connections,
            capacity_diagnostics=capacity,
        ),
        references.replace(
            connections=references.connections.replace(
                predicate_set_count=connection_set_count,
                predicate_set_ids=connection_set_ids,
                predicate_set_expected=connection_set_expected,
                predicate_source_transition=connection_predicate_source,
            ),
        ),
    )


def _conditional_clue_classifications(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    historical_replay: HistoricalSemanticReplay,
    result: HSMResult,
    conditions: ConditionalEffectiveGeometry,
) -> ActionClassification:
    """Reproject clue rules under each canonical conditional gotten lane."""

    target_boundary = request.target_boundary

    def project_condition(
        condition: tuple[
            jnp.ndarray,
            jnp.ndarray,
            jnp.ndarray,
            jnp.ndarray,
            jnp.ndarray,
        ],
    ) -> ActionClassification:
        """Project clue classifications for one conditional gotten lane."""

        valid, obligation_row, candidate_card, candidate_mask, owner = condition
        safe_card = jnp.clip(candidate_card, 0, MAX_CARDS - 1)
        safe_owner = jnp.clip(owner, 0, MAX_PLAYERS - 1)

        def project(_: None) -> ActionClassification:
            """Apply one valid condition to a private historical replay copy."""

            timeline = historical_replay.timeline
            gotten = timeline.already_gotten_before.at[
                target_boundary,
                safe_card,
            ].set(True)
            effective_identity = timeline.effective_identity_mask_before.at[
                target_boundary,
                safe_card,
            ].set(
                timeline.effective_identity_mask_before[
                    target_boundary,
                    safe_card,
                ]
                | candidate_mask
            )
            blocked_owner = timeline.blocked_finesse_owner_before.at[
                target_boundary,
                safe_owner,
            ].set(True)
            conditional_obligation = jax.tree.map(
                lambda values: jnp.zeros_like(values).at[0].set(values[obligation_row]),
                result.obligations,
            )
            conditional_obligation = conditional_obligation.replace(
                valid=conditional_obligation.valid.at[0].set(True)
            )
            obligations = append_valid_rows(
                historical_replay.result.obligations,
                conditional_obligation,
            )
            conditional_replay = historical_replay.replace(
                result=historical_replay.result.replace(obligations=obligations),
                timeline=timeline.replace(
                    already_gotten_before=gotten,
                    effective_identity_mask_before=effective_identity,
                    blocked_finesse_owner_before=blocked_owner,
                ),
            )
            return compile_post_clue_projection(
                boundary,
                request,
                result,
                conditional_replay,
            ).action_classification

        return lax.cond(
            valid,
            project,
            lambda _: result.action_classification,
            operand=None,
        )

    return jax.vmap(project_condition)(
        (
            conditions.valid,
            conditions.obligation_row,
            conditions.candidate_card_id,
            conditions.candidate_identity_mask,
            conditions.owner_player,
        )
    )


def append_conditional_geometry_action_licenses(
    program: GuardedTemporalConstraintProgram,
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    historical_replay: HistoricalSemanticReplay | None,
    result: HSMResult,
    conditions: ConditionalEffectiveGeometry,
    source_by_transition: jnp.ndarray,
) -> tuple[
    GuardedTemporalConstraintProgram,
    ActionClassification,
    jnp.ndarray,
]:
    """Apply conditional clue-geometry deltas to every classifier license.

    Ordinary licenses remain the false/source-inactive branch. When a guarded
    obligation survives, negative delta rows retract meanings that no longer
    hold and positive rows assert newly valid meanings. Both use the same
    physical predicate set and owning Source as the relationship projection.
    """

    archive = boundary.replay
    if historical_replay is None:
        alternative = jax.tree.map(
            lambda value: jnp.broadcast_to(
                value,
                (conditions.valid.size,) + value.shape,
            ),
            result.action_classification,
        )
        return program, alternative, jnp.asarray(True, dtype=jnp.bool_)

    alternative = _conditional_clue_classifications(
        boundary,
        request,
        historical_replay,
        result,
        conditions,
    )
    baseline = result.action_classification
    baseline_by_kind = jnp.stack(
        (baseline.rule_follow_mask, baseline.rule_violation_mask),
        axis=0,
    )
    alternative_by_kind = jnp.stack(
        (alternative.rule_follow_mask, alternative.rule_violation_mask),
        axis=1,
    )
    kind_count = 2
    condition_count = conditions.valid.size
    action_axis = jnp.arange(MAX_ACTIONS, dtype=jnp.int32)
    clue_action = (
        request.legal_action_mask
        & (action_axis >= 2 * archive.hand_size.astype(jnp.int32))
        & (action_axis < request.noop_action_id.astype(jnp.int32))
    )
    delta_shape = (condition_count, kind_count, NUM_CLASSIFIERS, MAX_ACTIONS)
    baseline_by_kind = jnp.broadcast_to(
        baseline_by_kind[None, ...],
        delta_shape,
    )
    delta_valid = (
        conditions.valid[:, None, None, None]
        & clue_action[None, None, None, :]
        & (alternative_by_kind != baseline_by_kind)
    )
    delta_count = jnp.sum(delta_valid, dtype=jnp.int32)
    licenses = program.action_licenses
    existing_count = jnp.sum(licenses.valid, dtype=jnp.int32)
    capacity = licenses.valid.size
    within_capacity = conditions.within_capacity & (
        existing_count + delta_count <= capacity
    )
    opportunity_count = delta_valid.size
    packed_delta = jnp.nonzero(
        delta_valid.reshape(-1),
        size=opportunity_count,
        fill_value=0,
    )[0]
    delta_axis = jnp.arange(opportunity_count, dtype=jnp.int32)
    append_valid = within_capacity & (delta_axis < delta_count)
    append_row = existing_count + delta_axis

    action_ids = jnp.broadcast_to(
        action_axis[None, None, None, :],
        delta_shape,
    ).reshape(-1)
    classifier_ids = jnp.broadcast_to(
        jnp.arange(NUM_CLASSIFIERS, dtype=jnp.int32)[None, None, :, None],
        delta_shape,
    ).reshape(-1)
    kind_values = jnp.broadcast_to(
        jnp.asarray(
            (int(LicenseKind.FOLLOW), int(LicenseKind.VIOLATION)),
            dtype=jnp.uint8,
        )[None, :, None, None],
        delta_shape,
    ).reshape(-1)
    condition_ids = jnp.broadcast_to(
        jnp.arange(condition_count, dtype=jnp.int32)[:, None, None, None],
        delta_shape,
    ).reshape(-1)
    selected_condition = condition_ids[packed_delta]
    selected_source_transition = conditions.source_transition[selected_condition]
    safe_source_transition = jnp.clip(
        selected_source_transition,
        0,
        MAX_TRANSITIONS - 1,
    )
    selected_source_id = source_by_transition[safe_source_transition]
    selected_set_id = conditions.predicate_set_id[selected_condition]
    selected_positive = alternative_by_kind.reshape(-1)[packed_delta]

    licenses = licenses.replace(
        count=jnp.where(
            within_capacity,
            existing_count + delta_count,
            existing_count,
        ),
        valid=licenses.valid.at[append_row].set(append_valid, mode="drop"),
        positive=licenses.positive.at[append_row].set(
            jnp.where(append_valid, selected_positive, False),
            mode="drop",
        ),
        root_boundary=licenses.root_boundary.at[append_row].set(
            jnp.where(append_valid, request.target_boundary, -1).astype(jnp.int16),
            mode="drop",
        ),
        action_id=licenses.action_id.at[append_row].set(
            jnp.where(append_valid, action_ids[packed_delta], -1).astype(jnp.int8),
            mode="drop",
        ),
        classifier_id=licenses.classifier_id.at[append_row].set(
            jnp.where(
                append_valid,
                classifier_ids[packed_delta],
                -1,
            ).astype(jnp.int8),
            mode="drop",
        ),
        decision_id=licenses.decision_id.at[append_row].set(-1, mode="drop"),
        guard_id=licenses.guard_id.at[append_row].set(-1, mode="drop"),
        source_id=licenses.source_id.at[append_row].set(
            jnp.where(append_valid, selected_source_id, -1),
            mode="drop",
        ),
        required_source_count=licenses.required_source_count.at[append_row].set(
            0,
            mode="drop",
        ),
        required_source_ids=licenses.required_source_ids.at[append_row].set(
            -1,
            mode="drop",
        ),
        physical_predicate_count=licenses.physical_predicate_count.at[append_row].set(
            0, mode="drop"
        ),
        physical_card_ids=licenses.physical_card_ids.at[append_row].set(
            -1,
            mode="drop",
        ),
        physical_identity_masks=licenses.physical_identity_masks.at[append_row].set(
            jnp.uint32(0), mode="drop"
        ),
        physical_predicate_set_count=licenses.physical_predicate_set_count.at[
            append_row
        ].set(append_valid.astype(jnp.int32), mode="drop"),
        physical_predicate_set_ids=licenses.physical_predicate_set_ids.at[
            append_row,
            0,
        ].set(jnp.where(append_valid, selected_set_id, -1), mode="drop"),
        physical_predicate_set_expected=(
            licenses.physical_predicate_set_expected.at[append_row].set(
                True,
                mode="drop",
            )
        ),
        formula_id=licenses.formula_id.at[append_row].set(-1, mode="drop"),
        formula_expected=licenses.formula_expected.at[append_row].set(
            True,
            mode="drop",
        ),
        kind=licenses.kind.at[append_row].set(
            jnp.where(append_valid, kind_values[packed_delta], 0).astype(jnp.uint8),
            mode="drop",
        ),
    )
    return program.replace(action_licenses=licenses), alternative, within_capacity
