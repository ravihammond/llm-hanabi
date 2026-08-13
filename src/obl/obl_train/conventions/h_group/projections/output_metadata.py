"""Build semantic output rule and subject metadata rows."""

from __future__ import annotations

import jax.numpy as jnp

from ..rules.meaning import (
    HSMApplicationMeaning,
    HSMApplicationRule,
    HSMApplicationSubjectKind,
)
from ..solver.license_opportunities import ROOT_PHYSICAL_SEMANTIC_SET_COUNT
from ..solver.vocabulary import OutputKind


def _output_subject_kinds(
    result,
    classification,
    side_contribution_masks,
    note_masks,
    guarded_output_valid,
):
    """Label card-relative and action-relative output subjects."""

    card_sizes = (
        side_contribution_masks.size,
        note_masks.size,
        result.play_connections.focus_identity_mask.size,
        result.play_connections.prerequisite_identity_masks.size,
        result.obligations.focus_identity_mask.size,
        result.obligations.candidate_identity_masks.size,
    )
    action_sizes = (
        classification.focused_meaning_mask.size,
        classification.semantic_evidence_mask.size,
        guarded_output_valid.size,
    )
    return jnp.concatenate(
        tuple(
            jnp.full(
                size,
                int(HSMApplicationSubjectKind.STABLE_CARD),
                dtype=jnp.uint8,
            )
            for size in card_sizes
        )
        + tuple(
            jnp.full(
                size,
                int(HSMApplicationSubjectKind.CANONICAL_ACTION),
                dtype=jnp.uint8,
            )
            for size in action_sizes
        )
    )


def build_output_semantic_metadata(
    request,
    result,
    classification,
    focused_meaning_valid,
    focused_meaning_identity_mask,
    focused_meaning_source_transition,
    note_masks,
    note_fields,
    note_slots,
    note_output_valid,
    side_contribution_source_transition,
    side_contribution_valid,
    side_contribution_masks,
    side_note_slots,
    note_source_transitions,
    connection_rows,
    prerequisite_rows,
    connection_focus_valid,
    prerequisite_output_valid,
    obligation_rows,
    candidate_rows,
    obligation_focus_valid,
    candidate_output_valid,
    focused_actions,
    focused_fields,
    evidence_actions,
    evidence_fields,
    guarded_output_valid,
    guarded_action_id,
    guarded_output_is_meaning,
    guarded_output_kind,
    guarded_output_auxiliary,
    guarded_output_identity_mask,
):
    """Build rule, meaning, subject, and physical output metadata."""

    output_valid_opportunities = jnp.concatenate(
        (
            side_contribution_valid.reshape(-1),
            note_output_valid.reshape(-1),
            connection_focus_valid,
            prerequisite_output_valid.reshape(-1),
            obligation_focus_valid,
            candidate_output_valid.reshape(-1),
            focused_meaning_valid.reshape(-1),
            classification.semantic_evidence_mask.reshape(-1),
            guarded_output_valid.reshape(-1),
        )
    )
    output_kind_opportunities = jnp.concatenate(
        (
            jnp.full(
                side_contribution_masks.size, int(OutputKind.CARD_NOTE), dtype=jnp.uint8
            ),
            jnp.full(note_masks.size, int(OutputKind.CARD_NOTE), dtype=jnp.uint8),
            jnp.full(
                result.play_connections.focus_identity_mask.size,
                int(OutputKind.PLAY_CONNECTION),
                dtype=jnp.uint8,
            ),
            jnp.full(
                result.play_connections.prerequisite_identity_masks.size,
                int(OutputKind.PLAY_CONNECTION),
                dtype=jnp.uint8,
            ),
            jnp.full(
                result.obligations.focus_identity_mask.size,
                int(OutputKind.OBLIGATION),
                dtype=jnp.uint8,
            ),
            jnp.full(
                result.obligations.candidate_identity_masks.size,
                int(OutputKind.OBLIGATION),
                dtype=jnp.uint8,
            ),
            jnp.full(
                classification.focused_meaning_mask.size,
                int(OutputKind.FOCUSED_MEANING),
                dtype=jnp.uint8,
            ),
            jnp.full(
                classification.semantic_evidence_mask.size,
                int(OutputKind.SEMANTIC_EVIDENCE),
                dtype=jnp.uint8,
            ),
            jnp.broadcast_to(guarded_output_kind, guarded_output_valid.shape).reshape(
                -1
            ),
        )
    )
    output_target_opportunities = jnp.concatenate(
        (
            side_note_slots.reshape(-1),
            note_slots.reshape(-1),
            jnp.arange(result.play_connections.valid.size, dtype=jnp.int32),
            connection_rows.reshape(-1),
            jnp.arange(result.obligations.valid.size, dtype=jnp.int32),
            obligation_rows.reshape(-1),
            focused_actions.reshape(-1),
            evidence_actions.reshape(-1),
            jnp.full(guarded_output_valid.size, guarded_action_id, dtype=jnp.int32),
        )
    )
    output_auxiliary_opportunities = jnp.concatenate(
        (
            jnp.full(side_contribution_masks.size, 8, dtype=jnp.int32),
            note_fields.reshape(-1),
            jnp.zeros(result.play_connections.valid.size, dtype=jnp.int32),
            (prerequisite_rows + 1).reshape(-1),
            jnp.zeros(result.obligations.valid.size, dtype=jnp.int32),
            (candidate_rows + 1).reshape(-1),
            focused_fields.reshape(-1),
            evidence_fields.reshape(-1),
            guarded_output_auxiliary.reshape(-1),
        )
    )
    output_mask_opportunities = jnp.concatenate(
        (
            side_contribution_masks.reshape(-1),
            note_masks.reshape(-1),
            result.play_connections.focus_identity_mask,
            result.play_connections.prerequisite_identity_masks.reshape(-1),
            result.obligations.focus_identity_mask,
            result.obligations.candidate_identity_masks.reshape(-1),
            focused_meaning_identity_mask.reshape(-1),
            jnp.zeros(classification.semantic_evidence_mask.size, dtype=jnp.uint32),
            guarded_output_identity_mask.reshape(-1),
        )
    ).astype(jnp.uint32)
    output_source_transition_opportunities = jnp.concatenate(
        (
            side_contribution_source_transition.astype(jnp.int16).reshape(-1),
            note_source_transitions.reshape(-1),
            result.play_connections.source_transition_index,
            jnp.broadcast_to(
                result.play_connections.source_transition_index[:, None],
                result.play_connections.prerequisite_identity_masks.shape,
            ).reshape(-1),
            result.obligations.source_transition_index,
            jnp.broadcast_to(
                result.obligations.source_transition_index[:, None],
                result.obligations.candidate_identity_masks.shape,
            ).reshape(-1),
            focused_meaning_source_transition.reshape(-1),
            jnp.full(classification.semantic_evidence_mask.size, -1, dtype=jnp.int16),
            jnp.full(
                guarded_output_valid.size, request.target_boundary, dtype=jnp.int16
            ),
        )
    )
    output_rule_opportunities = jnp.concatenate(
        (
            jnp.full(
                side_contribution_masks.size,
                int(HSMApplicationRule.CARD_NOTE),
                dtype=jnp.int16,
            ),
            jnp.full(
                note_masks.size, int(HSMApplicationRule.CARD_NOTE), dtype=jnp.int16
            ),
            jnp.full(
                result.play_connections.focus_identity_mask.size,
                int(HSMApplicationRule.PLAY_CONNECTION),
                dtype=jnp.int16,
            ),
            jnp.full(
                result.play_connections.prerequisite_identity_masks.size,
                int(HSMApplicationRule.PLAY_CONNECTION),
                dtype=jnp.int16,
            ),
            jnp.full(
                result.obligations.focus_identity_mask.size,
                int(HSMApplicationRule.CONNECTION_OBLIGATION),
                dtype=jnp.int16,
            ),
            jnp.full(
                result.obligations.candidate_identity_masks.size,
                int(HSMApplicationRule.CONNECTION_OBLIGATION),
                dtype=jnp.int16,
            ),
            jnp.full(
                classification.focused_meaning_mask.size,
                int(HSMApplicationRule.FOCUSED_ACTION_MEANING),
                dtype=jnp.int16,
            ),
            jnp.full(
                classification.semantic_evidence_mask.size,
                int(HSMApplicationRule.ACTION_SEMANTIC_EVIDENCE),
                dtype=jnp.int16,
            ),
            jnp.where(
                guarded_output_is_meaning,
                int(HSMApplicationRule.FOCUSED_ACTION_MEANING),
                int(HSMApplicationRule.ACTION_SEMANTIC_EVIDENCE),
            )
            .astype(jnp.int16)
            .repeat(ROOT_PHYSICAL_SEMANTIC_SET_COUNT, axis=0)
            .reshape(-1),
        )
    )
    output_meaning_opportunities = jnp.concatenate(
        (
            jnp.full(
                side_contribution_masks.size,
                int(HSMApplicationMeaning.GOOD_TOUCH_NOTE),
                dtype=jnp.int16,
            ),
            (note_fields.reshape(-1) + int(HSMApplicationMeaning.PLAY_NOTE)).astype(
                jnp.int16
            ),
            jnp.full(
                result.play_connections.focus_identity_mask.size,
                int(HSMApplicationMeaning.CONNECTION_FOCUS),
                dtype=jnp.int16,
            ),
            jnp.full(
                result.play_connections.prerequisite_identity_masks.size,
                int(HSMApplicationMeaning.CONNECTION_PREREQUISITE),
                dtype=jnp.int16,
            ),
            jnp.full(
                result.obligations.focus_identity_mask.size,
                int(HSMApplicationMeaning.OBLIGATION_FOCUS),
                dtype=jnp.int16,
            ),
            jnp.full(
                result.obligations.candidate_identity_masks.size,
                int(HSMApplicationMeaning.OBLIGATION_CANDIDATE),
                dtype=jnp.int16,
            ),
            (
                focused_fields.reshape(-1) + int(HSMApplicationMeaning.FOCUSED_PLAY)
            ).astype(jnp.int16),
            (
                evidence_fields.reshape(-1) + int(HSMApplicationMeaning.EVIDENCE_TEMPO)
            ).astype(jnp.int16),
            jnp.where(
                guarded_output_is_meaning,
                guarded_output_auxiliary + int(HSMApplicationMeaning.FOCUSED_PLAY),
                guarded_output_auxiliary + int(HSMApplicationMeaning.EVIDENCE_TEMPO),
            )
            .astype(jnp.int16)
            .reshape(-1),
        )
    )
    output_subject_kind_opportunities = _output_subject_kinds(
        result,
        classification,
        side_contribution_masks,
        note_masks,
        guarded_output_valid,
    )
    return (
        output_valid_opportunities,
        output_kind_opportunities,
        output_target_opportunities,
        output_auxiliary_opportunities,
        output_mask_opportunities,
        output_source_transition_opportunities,
        output_rule_opportunities,
        output_meaning_opportunities,
        output_subject_kind_opportunities,
    )
