"""Build and pack semantic output contributions for exact solving.

Chronological notes, guarded meanings, relationship payloads, Sources, formulas,
and physical predicates are combined into one bounded output table."""

from __future__ import annotations


from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp


from ..replay.projection import (
    HSMEvaluationRequest,
    ObserverReplayProjection,
)


from ..replay.limits import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    MAX_TRANSITIONS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)


from ..rules.meaning import (
    NUM_FOCUSED_MEANINGS,
    Classifier,
    EvidenceFlag,
    FocusedMeaning,
    HSMApplicationMeaning,
    HSMApplicationRule,
    HSMApplicationSubjectKind,
)

from .semantic import (
    HSMResult,
    empty_hsm_result,
)

from ..solver.capacities import license_contribution_count

if TYPE_CHECKING:
    from ..solver.capacities import RuntimeShape
from ..solver.program import (
    DecisionKind,
    KnowledgeFrameKind,
    OutputKind,
    ProgressState,
    WitnessKind,
)


from ..solver.work import (
    DEFAULT_COMPLETED_STATE_CAPACITY,
    DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
)


from ..solver.catalogue import (
    solve_exact_catalogue_program,
    solve_exact_selected_program,
)

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_RANK_ZERO_IDENTITY_MASK = sum(1 << identity for identity in range(0, 25, 5))
_FRAME_KIND_COUNT = len(KnowledgeFrameKind)
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.uint8)
_LICENSE_CONTRIBUTION_COUNT = license_contribution_count(MAX_HAND_SIZE)
_MAX_PLAY_PREREQUISITES = MAX_HAND_SIZE
_MAX_HISTORICAL_FOCUS_LANES = 5
_PHYSICAL_SEMANTIC_VARIANT_COUNT = MAX_PLAYERS + 1
from ..history.card_notes import project_observer_card_notes
from ..history.source_projection import empty_historical_semantic_timeline
from .work import (
    merge_knowledge_work_diagnostics,
    scheduler_knowledge_work_counts,
)
from ..solver.action_licenses import compact_action_licenses
from ..solver.license_opportunities import (
    ROOT_PHYSICAL_SEMANTIC_SET_COUNT,
    TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT,
)
from ..rules.relationships.conditional import (
    append_conditional_geometry_action_licenses,
    append_conditional_ready_focus_connections,
)
from ..rules.relationships.guarded import (
    append_guarded_finesse_relationships,
    conditional_effective_geometry,
    mask_invalid_projected_rows,
)
from ..rules.relationships.projection import (
    HistoricalSemanticReplay,
    historical_side_good_touch_identity_masks,
    pad_profile_decision_axis,
)
from ..solver.knowledge_plan import (
    CompiledMultiRootSemantics,
    knowledge_frame_id,
)
from ..solver.source_formulas import attach_source_linked_predicate_formulas


def prepare_output_semantic_context(
    compiled,
    archive,
    request,
    result,
    historical_replay,
    disabled_source_transitions,
    classification,
    safe_target_root_id,
    guarded_result_references,
    source_axis,
    source_by_transition,
    result_connection_to_typed,
):
    """Prepare chronological note and guarded-meaning output coordinates."""

    historical_timeline = (
        historical_replay.timeline
        if historical_replay is not None
        else empty_historical_semantic_timeline(archive)
    )
    if historical_replay is not None:
        result = result.replace(
            card_notes=project_observer_card_notes(
                archive,
                request,
                result.card_notes,
                disabled_source_transitions,
                historical_replay,
            )
        )
    note_masks = jnp.stack(
        (
            result.card_notes.play_identity_mask,
            result.card_notes.ready_play_identity_mask,
            result.card_notes.waiting_play_identity_mask,
            result.card_notes.five_save_identity_mask,
            result.card_notes.two_save_identity_mask,
            result.card_notes.critical_save_identity_mask,
            result.card_notes.prompt_identity_mask,
            result.card_notes.finesse_identity_mask,
            result.card_notes.good_touch_identity_mask,
        )
    )
    note_fields, note_slots = jnp.indices(note_masks.shape, dtype=jnp.int32)
    note_output_valid = result.card_notes.valid[None, :] & (note_masks != 0)
    safe_note_cards = jnp.clip(result.card_notes.stable_card_id, 0, MAX_CARDS - 1)
    side_good_touch_contributions = historical_side_good_touch_identity_masks(
        archive,
        request.target_boundary,
        result.card_notes,
        disabled_source_transitions,
        historical_timeline,
    )
    historical_source_count = side_good_touch_contributions.shape[0]
    source_axis = jnp.arange(historical_source_count, dtype=jnp.int16)
    side_contribution_source_transition = jnp.min(
        jnp.where(
            side_good_touch_contributions != 0,
            source_axis[:, None],
            jnp.int16(historical_source_count),
        ),
        axis=0,
    )
    side_contribution_valid = (
        side_contribution_source_transition < historical_source_count
    )
    safe_side_source = jnp.clip(
        side_contribution_source_transition, 0, historical_source_count - 1
    )
    side_contribution_masks = jnp.take_along_axis(
        side_good_touch_contributions, safe_side_source[None, :], axis=0
    )[0]
    side_note_slots = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    side_contribution_cards = result.card_notes.stable_card_id
    side_contribution_source_ids = source_by_transition[safe_side_source]
    side_contribution_provenance_ids = safe_side_source.astype(
        jnp.int32
    ) * MAX_CARDS + jnp.clip(side_contribution_cards, 0, MAX_CARDS - 1)
    note_source_transitions = jnp.full(note_masks.shape, -1, dtype=jnp.int16)
    note_source_ids = jnp.full(note_masks.shape, -1, dtype=jnp.int32)
    note_provenance_ids = jnp.full(note_masks.shape, -1, dtype=jnp.int32)
    note_physical_cards = jnp.broadcast_to(
        result.card_notes.stable_card_id[None, :], note_masks.shape
    )
    note_slot_by_card = (
        jnp.full((MAX_CARDS,), MAX_HAND_SIZE, dtype=jnp.int32)
        .at[jnp.where(result.card_notes.valid, safe_note_cards, MAX_CARDS)]
        .set(jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32), mode="drop")
    )
    focused_meaning_note_field = jnp.asarray((0, 3, 4, 5), dtype=jnp.int32)
    connection_rows, prerequisite_rows = jnp.indices(
        result.play_connections.prerequisite_identity_masks.shape, dtype=jnp.int32
    )
    connection_focus_valid = result.play_connections.valid & (
        result.play_connections.focus_identity_mask != 0
    )
    prerequisite_output_valid = (
        result.play_connections.valid[:, None]
        & (prerequisite_rows < result.play_connections.prerequisite_count[:, None])
        & (result.play_connections.prerequisite_identity_masks != 0)
    )
    obligation_rows, candidate_rows = jnp.indices(
        result.obligations.candidate_identity_masks.shape, dtype=jnp.int32
    )
    obligation_focus_valid = result.obligations.valid & (
        result.obligations.focus_identity_mask != 0
    )
    candidate_output_valid = (
        result.obligations.valid[:, None]
        & (candidate_rows < result.obligations.candidate_count[:, None])
        & (result.obligations.candidate_identity_masks != 0)
    )
    focused_actions, focused_fields = jnp.indices(
        classification.focused_meaning_mask.shape, dtype=jnp.int32
    )
    evidence_actions, evidence_fields = jnp.indices(
        classification.semantic_evidence_mask.shape, dtype=jnp.int32
    )
    target_guarded_semantics = jax.tree.map(
        lambda value: value[safe_target_root_id], compiled.clue_physical_semantics
    )
    guarded_set_valid = target_guarded_semantics.predicate_set_id.reshape(-1) >= 0
    guarded_set_axis = jnp.arange(ROOT_PHYSICAL_SEMANTIC_SET_COUNT, dtype=jnp.int32)
    guarded_lane = guarded_set_axis // _PHYSICAL_SEMANTIC_VARIANT_COUNT
    guarded_variant = guarded_set_axis % _PHYSICAL_SEMANTIC_VARIANT_COUNT
    guarded_finesse = jnp.concatenate(
        (
            target_guarded_semantics.finesse_valid,
            jnp.zeros((_MAX_HISTORICAL_FOCUS_LANES, 1), dtype=jnp.bool_),
        ),
        axis=1,
    ).reshape(-1)
    guarded_two_save = (
        guarded_variant == TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT
    ) & jnp.repeat(
        target_guarded_semantics.two_save_valid, _PHYSICAL_SEMANTIC_VARIANT_COUNT
    )
    guarded_save_principle = target_guarded_semantics.save_principle_valid.reshape(-1)
    guarded_output_slot = jnp.arange(4, dtype=jnp.int32)
    guarded_output_valid = guarded_set_valid[:, None] & jnp.stack(
        (
            guarded_finesse | guarded_two_save,
            guarded_finesse,
            guarded_finesse,
            guarded_save_principle,
        ),
        axis=1,
    )
    guarded_action_id = archive.transition_action_id[
        request.target_boundary.astype(jnp.int32)
    ].astype(jnp.int32)
    guarded_output_is_meaning = guarded_output_slot[None, :] == 0
    guarded_output_kind = jnp.where(
        guarded_output_is_meaning,
        int(OutputKind.FOCUSED_MEANING),
        int(OutputKind.SEMANTIC_EVIDENCE),
    ).astype(jnp.uint8)
    guarded_output_auxiliary = jnp.where(
        guarded_output_is_meaning,
        jnp.where(
            guarded_finesse[:, None],
            int(FocusedMeaning.PLAY),
            int(FocusedMeaning.TWO_SAVE),
        ),
        jnp.where(
            guarded_output_slot[None, :] == 1,
            int(EvidenceFlag.PLAY_WAITING),
            jnp.where(
                guarded_output_slot[None, :] == 2,
                int(EvidenceFlag.PLAY_FINESSE),
                int(EvidenceFlag.SAVE_PRINCIPLE_APPLIED),
            ),
        ),
    ).astype(jnp.int32)
    guarded_output_identity_mask = jnp.where(
        guarded_output_is_meaning,
        target_guarded_semantics.focus_identity_mask[guarded_lane, None],
        jnp.uint32(0),
    )
    guarded_output_set_id = jnp.broadcast_to(
        target_guarded_semantics.predicate_set_id.reshape(-1)[:, None],
        guarded_output_valid.shape,
    )
    guarded_connection_match = (
        guarded_set_valid[:, None, None]
        & (
            guarded_result_references.connections.predicate_set_ids[None, :, :]
            == target_guarded_semantics.predicate_set_id.reshape(-1)[:, None, None]
        )
        & guarded_result_references.connections.predicate_set_expected[None, :, :]
        & (
            jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)[None, None, :]
            < guarded_result_references.connections.predicate_set_count[None, :, None]
        )
        & (result_connection_to_typed[None, :, None] >= 0)
    )
    guarded_connection_match_count = jnp.sum(
        guarded_connection_match, axis=(1, 2), dtype=jnp.int32
    )
    guarded_typed_connection_id = jnp.max(
        jnp.where(
            guarded_connection_match, result_connection_to_typed[None, :, None], -1
        ),
        axis=(1, 2),
    )
    guarded_output_connection_id = jnp.broadcast_to(
        jnp.where(
            guarded_finesse & (guarded_connection_match_count == 1),
            guarded_typed_connection_id,
            -1,
        )[:, None],
        guarded_output_valid.shape,
    )
    return (
        result,
        note_masks,
        note_fields,
        note_slots,
        note_output_valid,
        side_contribution_source_transition,
        side_contribution_valid,
        side_contribution_masks,
        side_note_slots,
        side_contribution_cards,
        side_contribution_source_ids,
        side_contribution_provenance_ids,
        note_source_transitions,
        note_source_ids,
        note_provenance_ids,
        note_physical_cards,
        note_slot_by_card,
        focused_meaning_note_field,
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
        target_guarded_semantics,
        guarded_output_valid,
        guarded_action_id,
        guarded_output_is_meaning,
        guarded_output_kind,
        guarded_output_auxiliary,
        guarded_output_identity_mask,
        guarded_output_set_id,
        guarded_output_connection_id,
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
    output_subject_kind_opportunities = jnp.concatenate(
        (
            jnp.full(
                side_contribution_masks.size,
                int(HSMApplicationSubjectKind.STABLE_CARD),
                dtype=jnp.uint8,
            ),
            jnp.full(
                note_masks.size,
                int(HSMApplicationSubjectKind.STABLE_CARD),
                dtype=jnp.uint8,
            ),
            jnp.full(
                result.play_connections.focus_identity_mask.size,
                int(HSMApplicationSubjectKind.STABLE_CARD),
                dtype=jnp.uint8,
            ),
            jnp.full(
                result.play_connections.prerequisite_identity_masks.size,
                int(HSMApplicationSubjectKind.STABLE_CARD),
                dtype=jnp.uint8,
            ),
            jnp.full(
                result.obligations.focus_identity_mask.size,
                int(HSMApplicationSubjectKind.STABLE_CARD),
                dtype=jnp.uint8,
            ),
            jnp.full(
                result.obligations.candidate_identity_masks.size,
                int(HSMApplicationSubjectKind.STABLE_CARD),
                dtype=jnp.uint8,
            ),
            jnp.full(
                classification.focused_meaning_mask.size,
                int(HSMApplicationSubjectKind.CANONICAL_ACTION),
                dtype=jnp.uint8,
            ),
            jnp.full(
                classification.semantic_evidence_mask.size,
                int(HSMApplicationSubjectKind.CANONICAL_ACTION),
                dtype=jnp.uint8,
            ),
            jnp.full(
                guarded_output_valid.size,
                int(HSMApplicationSubjectKind.CANONICAL_ACTION),
                dtype=jnp.uint8,
            ),
        )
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


def build_output_semantic_references(
    archive,
    request,
    result,
    classification,
    guarded_result_references,
    focused_meaning_physical_card_id,
    focused_meaning_provenance_id,
    connection_source_ids,
    obligation_source_ids,
    connection_guard_ids,
    obligation_guard_ids,
    action_guard_ids,
    result_connection_to_typed,
    result_obligation_to_typed,
    note_masks,
    note_slots,
    side_contribution_masks,
    side_contribution_cards,
    side_contribution_source_ids,
    side_contribution_provenance_ids,
    note_source_ids,
    note_provenance_ids,
    note_physical_cards,
    focused_actions,
    evidence_actions,
    target_guarded_semantics,
    guarded_output_valid,
    guarded_action_id,
    guarded_output_is_meaning,
    guarded_output_set_id,
    guarded_output_connection_id,
    output_source_transition_opportunities,
):
    """Build Source, guard, formula, and relationship output references."""

    output_subject_opportunities = jnp.concatenate(
        (
            side_contribution_cards.astype(jnp.int16).reshape(-1),
            result.card_notes.stable_card_id[note_slots].reshape(-1),
            result.play_connections.focus_card_id,
            result.play_connections.prerequisite_card_ids.reshape(-1),
            result.obligations.focus_card_id,
            result.obligations.candidate_card_ids.reshape(-1),
            focused_actions.astype(jnp.int16).reshape(-1),
            evidence_actions.astype(jnp.int16).reshape(-1),
            jnp.full(guarded_output_valid.size, guarded_action_id, dtype=jnp.int16),
        )
    )
    output_physical_card_opportunities = jnp.concatenate(
        (
            jnp.full(side_contribution_masks.size, -1, dtype=jnp.int16),
            note_physical_cards.reshape(-1),
            result.play_connections.focus_card_id,
            result.play_connections.prerequisite_card_ids.reshape(-1),
            result.obligations.focus_card_id,
            result.obligations.candidate_card_ids.reshape(-1),
            focused_meaning_physical_card_id.astype(jnp.int16).reshape(-1),
            jnp.full(classification.semantic_evidence_mask.size, -1, dtype=jnp.int16),
            jnp.broadcast_to(
                jnp.where(
                    guarded_output_is_meaning,
                    target_guarded_semantics.focus_card_id,
                    -1,
                ),
                guarded_output_valid.shape,
            )
            .astype(jnp.int16)
            .reshape(-1),
        )
    )
    output_provenance_opportunities = jnp.concatenate(
        (
            side_contribution_provenance_ids.reshape(-1),
            note_provenance_ids.reshape(-1),
            result.play_connections.provenance_id,
            jnp.broadcast_to(
                result.play_connections.provenance_id[:, None],
                result.play_connections.prerequisite_identity_masks.shape,
            ).reshape(-1),
            result.obligations.provenance_id,
            jnp.broadcast_to(
                result.obligations.provenance_id[:, None],
                result.obligations.candidate_identity_masks.shape,
            ).reshape(-1),
            focused_meaning_provenance_id.reshape(-1),
            jnp.full(classification.semantic_evidence_mask.size, -1, dtype=jnp.int32),
            jnp.full(
                guarded_output_valid.size,
                request.target_boundary.astype(jnp.int32) * MAX_ACTIONS
                + guarded_action_id,
                dtype=jnp.int32,
            ),
        )
    )
    output_source_opportunities = jnp.concatenate(
        (
            side_contribution_source_ids.reshape(-1),
            note_source_ids.reshape(-1),
            connection_source_ids,
            jnp.broadcast_to(
                connection_source_ids[:, None],
                result.play_connections.prerequisite_identity_masks.shape,
            ).reshape(-1),
            obligation_source_ids,
            jnp.broadcast_to(
                obligation_source_ids[:, None],
                result.obligations.candidate_identity_masks.shape,
            ).reshape(-1),
            jnp.full(classification.focused_meaning_mask.size, -1, dtype=jnp.int32),
            jnp.full(classification.semantic_evidence_mask.size, -1, dtype=jnp.int32),
            jnp.full(guarded_output_valid.size, -1, dtype=jnp.int32),
        )
    )
    output_guard_opportunities = jnp.concatenate(
        (
            jnp.full(side_contribution_masks.size, -1, dtype=jnp.int32),
            jnp.full(note_masks.size, -1, dtype=jnp.int32),
            connection_guard_ids,
            jnp.broadcast_to(
                connection_guard_ids[:, None],
                result.play_connections.prerequisite_identity_masks.shape,
            ).reshape(-1),
            obligation_guard_ids,
            jnp.broadcast_to(
                obligation_guard_ids[:, None],
                result.obligations.candidate_identity_masks.shape,
            ).reshape(-1),
            jnp.broadcast_to(
                action_guard_ids[:, None], classification.focused_meaning_mask.shape
            ).reshape(-1),
            jnp.broadcast_to(
                action_guard_ids[:, None], classification.semantic_evidence_mask.shape
            ).reshape(-1),
            jnp.full(guarded_output_valid.size, -1, dtype=jnp.int32),
        )
    )
    output_connection_opportunities = jnp.concatenate(
        (
            jnp.full(side_contribution_masks.size, -1, dtype=jnp.int32),
            jnp.full(note_masks.size, -1, dtype=jnp.int32),
            result_connection_to_typed,
            jnp.broadcast_to(
                result_connection_to_typed[:, None],
                result.play_connections.prerequisite_identity_masks.shape,
            ).reshape(-1),
            result_obligation_to_typed,
            jnp.broadcast_to(
                result_obligation_to_typed[:, None],
                result.obligations.candidate_identity_masks.shape,
            ).reshape(-1),
            jnp.full(classification.focused_meaning_mask.size, -1, dtype=jnp.int32),
            jnp.full(classification.semantic_evidence_mask.size, -1, dtype=jnp.int32),
            guarded_output_connection_id.reshape(-1),
        )
    )
    output_predicate_set_count_opportunities = jnp.concatenate(
        (
            jnp.zeros(side_contribution_masks.size, dtype=jnp.int32),
            jnp.zeros(note_masks.size, dtype=jnp.int32),
            guarded_result_references.connections.predicate_set_count,
            jnp.broadcast_to(
                guarded_result_references.connections.predicate_set_count[:, None],
                result.play_connections.prerequisite_identity_masks.shape,
            ).reshape(-1),
            guarded_result_references.obligations.predicate_set_count,
            jnp.broadcast_to(
                guarded_result_references.obligations.predicate_set_count[:, None],
                result.obligations.candidate_identity_masks.shape,
            ).reshape(-1),
            jnp.zeros(classification.focused_meaning_mask.size, dtype=jnp.int32),
            jnp.zeros(classification.semantic_evidence_mask.size, dtype=jnp.int32),
            guarded_output_valid.reshape(-1).astype(jnp.int32),
        )
    )
    empty_output_predicate_sets = jnp.full(
        (side_contribution_masks.size + note_masks.size, MAX_HAND_SIZE),
        -1,
        dtype=jnp.int32,
    )
    guarded_output_predicate_sets = (
        jnp.full((guarded_output_valid.size, MAX_HAND_SIZE), -1, dtype=jnp.int32)
        .at[:, 0]
        .set(guarded_output_set_id.reshape(-1))
    )
    output_predicate_set_id_opportunities = jnp.concatenate(
        (
            empty_output_predicate_sets,
            guarded_result_references.connections.predicate_set_ids,
            jnp.broadcast_to(
                guarded_result_references.connections.predicate_set_ids[:, None, :],
                result.play_connections.prerequisite_identity_masks.shape
                + (MAX_HAND_SIZE,),
            ).reshape(-1, MAX_HAND_SIZE),
            guarded_result_references.obligations.predicate_set_ids,
            jnp.broadcast_to(
                guarded_result_references.obligations.predicate_set_ids[:, None, :],
                result.obligations.candidate_identity_masks.shape + (MAX_HAND_SIZE,),
            ).reshape(-1, MAX_HAND_SIZE),
            jnp.full(
                (
                    classification.focused_meaning_mask.size
                    + classification.semantic_evidence_mask.size,
                    MAX_HAND_SIZE,
                ),
                -1,
                dtype=jnp.int32,
            ),
            guarded_output_predicate_sets,
        )
    )
    output_predicate_set_expected_opportunities = jnp.concatenate(
        (
            jnp.ones(empty_output_predicate_sets.shape, dtype=jnp.bool_),
            guarded_result_references.connections.predicate_set_expected,
            jnp.broadcast_to(
                guarded_result_references.connections.predicate_set_expected[
                    :, None, :
                ],
                result.play_connections.prerequisite_identity_masks.shape
                + (MAX_HAND_SIZE,),
            ).reshape(-1, MAX_HAND_SIZE),
            guarded_result_references.obligations.predicate_set_expected,
            jnp.broadcast_to(
                guarded_result_references.obligations.predicate_set_expected[
                    :, None, :
                ],
                result.obligations.candidate_identity_masks.shape + (MAX_HAND_SIZE,),
            ).reshape(-1, MAX_HAND_SIZE),
            jnp.ones(
                (
                    classification.focused_meaning_mask.size
                    + classification.semantic_evidence_mask.size
                    + guarded_output_valid.size,
                    MAX_HAND_SIZE,
                ),
                dtype=jnp.bool_,
            ),
        )
    )
    output_formula_id_opportunities = jnp.concatenate(
        (
            jnp.full(
                side_contribution_masks.size + note_masks.size, -1, dtype=jnp.int32
            ),
            guarded_result_references.connections.formula_id,
            jnp.broadcast_to(
                guarded_result_references.connections.formula_id[:, None],
                result.play_connections.prerequisite_identity_masks.shape,
            ).reshape(-1),
            guarded_result_references.obligations.formula_id,
            jnp.broadcast_to(
                guarded_result_references.obligations.formula_id[:, None],
                result.obligations.candidate_identity_masks.shape,
            ).reshape(-1),
            jnp.full(
                classification.focused_meaning_mask.size
                + classification.semantic_evidence_mask.size
                + guarded_output_valid.size,
                -1,
                dtype=jnp.int32,
            ),
        )
    )
    output_formula_expected_opportunities = jnp.concatenate(
        (
            jnp.ones(side_contribution_masks.size + note_masks.size, dtype=jnp.bool_),
            guarded_result_references.connections.formula_expected,
            jnp.broadcast_to(
                guarded_result_references.connections.formula_expected[:, None],
                result.play_connections.prerequisite_identity_masks.shape,
            ).reshape(-1),
            guarded_result_references.obligations.formula_expected,
            jnp.broadcast_to(
                guarded_result_references.obligations.formula_expected[:, None],
                result.obligations.candidate_identity_masks.shape,
            ).reshape(-1),
            jnp.ones(
                classification.focused_meaning_mask.size
                + classification.semantic_evidence_mask.size
                + guarded_output_valid.size,
                dtype=jnp.bool_,
            ),
        )
    )
    safe_output_source_transitions = jnp.clip(
        output_source_transition_opportunities, 0, MAX_TRANSITIONS - 1
    )
    output_historical_actor_opportunities = jnp.where(
        output_source_transition_opportunities >= 0,
        archive.transition_actor[safe_output_source_transitions],
        -1,
    ).astype(jnp.int8)
    return (
        output_subject_opportunities,
        output_physical_card_opportunities,
        output_provenance_opportunities,
        output_source_opportunities,
        output_guard_opportunities,
        output_connection_opportunities,
        output_predicate_set_count_opportunities,
        output_predicate_set_id_opportunities,
        output_predicate_set_expected_opportunities,
        output_formula_id_opportunities,
        output_formula_expected_opportunities,
        output_historical_actor_opportunities,
    )


def pack_output_contribution_rows(
    archive,
    request,
    program,
    hindsight_target,
    identity_decision_count,
    output_valid_opportunities,
    output_kind_opportunities,
    output_target_opportunities,
    output_auxiliary_opportunities,
    output_mask_opportunities,
    output_source_transition_opportunities,
    output_rule_opportunities,
    output_meaning_opportunities,
    output_subject_kind_opportunities,
    output_subject_opportunities,
    output_physical_card_opportunities,
    output_provenance_opportunities,
    output_source_opportunities,
    output_guard_opportunities,
    output_connection_opportunities,
    output_predicate_set_count_opportunities,
    output_predicate_set_id_opportunities,
    output_predicate_set_expected_opportunities,
    output_formula_id_opportunities,
    output_formula_expected_opportunities,
    output_historical_actor_opportunities,
):
    """Pack valid semantic outputs into the bounded contribution table."""

    output_capacity = program.output_contributions.valid.size
    output_count = jnp.sum(output_valid_opportunities, dtype=jnp.int32)
    packed_output_ids = jnp.nonzero(
        output_valid_opportunities, size=output_capacity, fill_value=0
    )[0]
    output_axis = jnp.arange(output_capacity, dtype=jnp.int32)
    output_valid = output_axis < output_count
    packed_output_connection_ids = output_connection_opportunities[packed_output_ids]
    packed_output_predicate_set_counts = output_predicate_set_count_opportunities[
        packed_output_ids
    ]
    packed_output_predicate_set_ids = output_predicate_set_id_opportunities[
        packed_output_ids
    ]
    packed_output_predicate_set_expected = output_predicate_set_expected_opportunities[
        packed_output_ids
    ]
    packed_output_formula_ids = output_formula_id_opportunities[packed_output_ids]
    packed_output_formula_expected = output_formula_expected_opportunities[
        packed_output_ids
    ]
    packed_output_kinds = output_kind_opportunities[packed_output_ids]
    packed_output_source_transitions = output_source_transition_opportunities[
        packed_output_ids
    ]
    current_package_payload = (
        packed_output_source_transitions == request.target_boundary
    ) & (
        (packed_output_kinds == int(OutputKind.PLAY_CONNECTION))
        | (packed_output_kinds == int(OutputKind.OBLIGATION))
    )
    package_payload = current_package_payload | (packed_output_connection_ids >= 0)
    outputs = program.output_contributions.replace(
        count=output_count,
        valid=output_valid,
        positive=output_valid,
        kind=jnp.where(
            output_valid, output_kind_opportunities[packed_output_ids], 0
        ).astype(jnp.uint8),
        target_index=jnp.where(
            output_valid, output_target_opportunities[packed_output_ids], -1
        ),
        auxiliary_index=jnp.where(
            output_valid, output_auxiliary_opportunities[packed_output_ids], -1
        ),
        identity_mask=jnp.where(
            output_valid, output_mask_opportunities[packed_output_ids], jnp.uint32(0)
        ).astype(jnp.uint32),
        physical_card_id=jnp.where(
            output_valid & ~package_payload,
            output_physical_card_opportunities[packed_output_ids],
            -1,
        ).astype(jnp.int32),
        connection_id=jnp.where(output_valid, packed_output_connection_ids, -1).astype(
            jnp.int32
        ),
        physical_predicate_set_count=jnp.where(
            output_valid, packed_output_predicate_set_counts, 0
        ).astype(jnp.int32),
        physical_predicate_set_ids=jnp.where(
            output_valid[:, None], packed_output_predicate_set_ids, -1
        ).astype(jnp.int32),
        physical_predicate_set_expected=jnp.where(
            output_valid[:, None], packed_output_predicate_set_expected, True
        ),
        formula_id=jnp.where(output_valid, packed_output_formula_ids, -1).astype(
            jnp.int32
        ),
        formula_expected=jnp.where(output_valid, packed_output_formula_expected, True),
        identity_decision_id=jnp.where(
            output_valid
            & ~package_payload
            & ~(
                hindsight_target
                & (
                    output_source_transition_opportunities[packed_output_ids]
                    == request.target_boundary
                )
            )
            & (output_physical_card_opportunities[packed_output_ids] >= 0)
            & (
                output_physical_card_opportunities[packed_output_ids]
                < identity_decision_count
            ),
            output_physical_card_opportunities[packed_output_ids],
            -1,
        ).astype(jnp.int32),
        guard_id=jnp.where(
            output_valid, output_guard_opportunities[packed_output_ids], -1
        ).astype(jnp.int32),
        source_id=jnp.where(
            output_valid, output_source_opportunities[packed_output_ids], -1
        ),
        application_provenance_id=jnp.where(
            output_valid, output_provenance_opportunities[packed_output_ids], -1
        ),
        source_transition_index=jnp.where(
            output_valid, output_source_transition_opportunities[packed_output_ids], -1
        ).astype(jnp.int16),
        historical_actor=jnp.where(
            output_valid, output_historical_actor_opportunities[packed_output_ids], -1
        ).astype(jnp.int8),
        outer_observer=jnp.where(output_valid, archive.perspective_player, -1).astype(
            jnp.int8
        ),
        application_rule_id=jnp.where(
            output_valid, output_rule_opportunities[packed_output_ids], -1
        ).astype(jnp.int16),
        application_meaning_id=jnp.where(
            output_valid, output_meaning_opportunities[packed_output_ids], -1
        ).astype(jnp.int16),
        application_subject_kind=jnp.where(
            output_valid, output_subject_kind_opportunities[packed_output_ids], 0
        ).astype(jnp.uint8),
        application_subject_id=jnp.where(
            output_valid, output_subject_opportunities[packed_output_ids], -1
        ).astype(jnp.int16),
    )
    return output_capacity, output_count, output_valid, outputs
