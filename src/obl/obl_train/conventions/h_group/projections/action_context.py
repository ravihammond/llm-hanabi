"""Prepare action-local context, compact licenses, and project the exact solve.

These phases bracket row construction: they establish boundary-scoped semantic
coordinates, reduce license width for the selected workflow, and translate the
one exact solve into the workflow-neutral semantic result."""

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


def prepare_action_semantic_context(
    compiled,
    archive,
    request,
    result,
    historical_replay,
    disabled_source_transitions,
    catalogue_actions,
    selected_license_capacity,
    selected_physical_predicate_width,
):
    """Prepare boundary-scoped roots, sources, guards, and focused meanings."""

    program = compiled.program
    represented_decision_count = program.decisions.count.astype(jnp.int32)
    represented_query_count = program.knowledge_queries.count
    acting_player = archive.current_player[request.target_boundary]
    exact_frame_id = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        archive.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    classification = result.action_classification
    target_root_matches = compiled.roots.valid & (
        compiled.roots.root_boundary == request.target_boundary
    )
    target_root_id = jnp.min(
        jnp.where(
            target_root_matches,
            jnp.arange(compiled.roots.valid.size, dtype=jnp.int32),
            compiled.roots.valid.size,
        )
    )
    safe_target_root_id = jnp.clip(target_root_id, 0, compiled.roots.valid.size - 1)
    focused_meaning_action_ids = compiled.root_focused_meaning_action_id[
        safe_target_root_id
    ].astype(jnp.int32)
    safe_focused_meaning_action_ids = jnp.clip(
        focused_meaning_action_ids, 0, MAX_ACTIONS - 1
    )
    target_root_exists = target_root_id < compiled.roots.valid.size
    guarded_relationship_root = compiled.roots.valid & (
        compiled.roots.root_boundary <= request.target_boundary
    )
    result, guarded_result_references = append_guarded_finesse_relationships(
        result,
        compiled.clue_physical_semantics,
        guarded_relationship_root,
        compiled.roots.root_boundary,
    )
    conditional_geometry = conditional_effective_geometry(
        archive, request, result, guarded_result_references, disabled_source_transitions
    )
    result, guarded_result_references = append_conditional_ready_focus_connections(
        archive,
        request,
        historical_replay,
        result,
        guarded_result_references,
        conditional_geometry,
    )
    classification = result.action_classification
    focused_meaning_valid = (
        jnp.zeros_like(classification.focused_meaning_mask)
        .at[safe_focused_meaning_action_ids]
        .max(
            compiled.root_focused_meaning_valid[safe_target_root_id]
            & target_root_exists,
            mode="drop",
        )
    )
    focused_meaning_physical_card_id = (
        jnp.full(classification.focused_meaning_mask.shape, -1, dtype=jnp.int32)
        .at[safe_focused_meaning_action_ids]
        .set(
            compiled.root_focused_meaning_physical_card_id[safe_target_root_id],
            mode="drop",
        )
    )
    focused_meaning_identity_mask = (
        jnp.zeros(classification.focused_meaning_mask.shape, dtype=jnp.uint32)
        .at[safe_focused_meaning_action_ids]
        .set(
            compiled.root_focused_meaning_identity_mask[safe_target_root_id],
            mode="drop",
        )
    )
    hindsight_target = request.target_boundary < request.evidence_boundary
    focused_meaning_source_transition = jnp.where(
        hindsight_target & focused_meaning_valid,
        request.target_boundary,
        jnp.asarray(-1, dtype=jnp.int16),
    )
    focused_meaning_provenance_id = jnp.where(
        hindsight_target & focused_meaning_valid,
        request.target_boundary.astype(jnp.int32) * MAX_ACTIONS
        + jnp.arange(MAX_ACTIONS, dtype=jnp.int32)[:, None],
        -1,
    )
    source_capacity = program.sources.valid.size
    source_axis = jnp.arange(source_capacity, dtype=jnp.int32)
    source_valid = program.sources.valid
    source_transition_indices = program.sources.source_transition_index
    safe_source_transitions = jnp.clip(
        source_transition_indices, 0, MAX_TRANSITIONS - 1
    )
    source_disabled = (
        source_valid
        & ~program.sources.literal
        & (source_transition_indices >= 0)
        & disabled_source_transitions[safe_source_transitions]
    )
    source_by_transition = (
        jnp.full((MAX_TRANSITIONS,), -1, dtype=jnp.int32)
        .at[jnp.where(source_valid, source_transition_indices, MAX_TRANSITIONS)]
        .set(source_axis, mode="drop")
    )
    program, conditional_classification, conditional_geometry_licenses_fit = (
        append_conditional_geometry_action_licenses(
            program,
            archive,
            request,
            historical_replay,
            result,
            conditional_geometry,
            source_by_transition,
        )
    )
    result = result.replace(
        capacity_diagnostics=result.capacity_diagnostics.replace(
            within_proven_capacity=result.capacity_diagnostics.within_proven_capacity
            & conditional_geometry_licenses_fit
        )
    )
    program, guarded_result_references, predicate_formulas_within_capacity = (
        attach_source_linked_predicate_formulas(
            program, request, result, guarded_result_references, source_by_transition
        )
    )
    decisions = program.decisions
    identity_decision_count = jnp.sum(
        decisions.valid & (decisions.kind == int(DecisionKind.IDENTITY)),
        dtype=jnp.int32,
    )
    sources = program.sources.replace(
        available_from_boundary=jnp.where(
            source_disabled,
            request.target_boundary + jnp.int16(1),
            program.sources.available_from_boundary,
        ).astype(jnp.int16)
    )
    target_license_rows = program.action_licenses.valid & (
        program.action_licenses.root_boundary == request.target_boundary
    )
    compact_selected_action = not catalogue_actions
    licenses = compact_action_licenses(
        program.action_licenses,
        target_license_rows,
        capacity=selected_license_capacity if compact_selected_action else None,
        physical_predicate_width=(
            selected_physical_predicate_width if compact_selected_action else None
        ),
    )
    safe_connection_sources = jnp.clip(
        result.play_connections.source_transition_index, 0, MAX_TRANSITIONS - 1
    )
    connection_source_ids = jnp.where(
        result.play_connections.source_transition_index >= 0,
        source_by_transition[safe_connection_sources],
        -1,
    )
    safe_obligation_sources = jnp.clip(
        result.obligations.source_transition_index, 0, MAX_TRANSITIONS - 1
    )
    obligation_source_ids = jnp.where(
        result.obligations.source_transition_index >= 0,
        source_by_transition[safe_obligation_sources],
        -1,
    )
    roots = compiled.roots
    safe_connection_actions = jnp.clip(
        roots.accepted_action_id[safe_connection_sources].astype(jnp.int32),
        0,
        MAX_ACTIONS - 1,
    )
    historical_connection_guard_ids = roots.clue_guard_id[
        safe_connection_sources, safe_connection_actions
    ]
    current_connection = result.play_connections.valid & (
        result.play_connections.source_transition_index == request.target_boundary
    )
    connection_guard_ids = jnp.where(
        current_connection,
        -1,
        jnp.where(
            (result.play_connections.source_transition_index >= 0)
            & (
                result.play_connections.source_transition_index
                < request.target_boundary
            ),
            historical_connection_guard_ids,
            -1,
        ),
    )
    connection_guard_ids = jnp.where(
        (guarded_result_references.connections.predicate_set_count > 0)
        | (guarded_result_references.connections.formula_id >= 0),
        -1,
        connection_guard_ids,
    )
    safe_obligation_actions = jnp.clip(
        roots.accepted_action_id[safe_obligation_sources].astype(jnp.int32),
        0,
        MAX_ACTIONS - 1,
    )
    historical_obligation_guard_ids = roots.clue_guard_id[
        safe_obligation_sources, safe_obligation_actions
    ]
    obligation_connection_match = (
        result.obligations.valid[:, None]
        & result.play_connections.valid[None, :]
        & (
            result.obligations.source_transition_index[:, None]
            == result.play_connections.source_transition_index[None, :]
        )
        & (
            result.obligations.provenance_id[:, None]
            == result.play_connections.provenance_id[None, :]
        )
        & (
            result.obligations.focus_card_id[:, None]
            == result.play_connections.focus_card_id[None, :]
        )
        & (
            result.obligations.focus_identity_mask[:, None]
            == result.play_connections.focus_identity_mask[None, :]
        )
    )
    current_obligation = jnp.any(
        obligation_connection_match & current_connection[None, :], axis=1
    )
    matched_connection = jnp.argmax(obligation_connection_match, axis=1)
    current_obligation_guard_ids = connection_guard_ids[matched_connection]
    obligation_guard_ids = jnp.where(
        current_obligation,
        current_obligation_guard_ids,
        jnp.where(
            (result.obligations.source_transition_index >= 0)
            & (result.obligations.source_transition_index < request.target_boundary),
            historical_obligation_guard_ids,
            -1,
        ),
    )
    obligation_guard_ids = jnp.where(
        (guarded_result_references.obligations.predicate_set_count > 0)
        | (guarded_result_references.obligations.formula_id >= 0),
        -1,
        obligation_guard_ids,
    )
    return (
        program,
        represented_decision_count,
        represented_query_count,
        acting_player,
        exact_frame_id,
        classification,
        safe_target_root_id,
        result,
        guarded_result_references,
        focused_meaning_valid,
        focused_meaning_physical_card_id,
        focused_meaning_identity_mask,
        hindsight_target,
        focused_meaning_source_transition,
        focused_meaning_provenance_id,
        source_axis,
        source_by_transition,
        predicate_formulas_within_capacity,
        decisions,
        identity_decision_count,
        sources,
        target_license_rows,
        compact_selected_action,
        licenses,
        connection_source_ids,
        obligation_source_ids,
        connection_guard_ids,
        obligation_connection_match,
        obligation_guard_ids,
    )


def compact_projected_action_licenses(
    compiled,
    request,
    result,
    selected_action_id,
    selected_license_capacity,
    selected_physical_predicate_width,
    merge_cache_capacity,
    knowledge_cache_capacity,
    knowledge_queries_enabled,
    program,
    represented_query_count,
    acting_player,
    exact_frame_id,
    classification,
    hindsight_target,
    predicate_formulas_within_capacity,
    decisions,
    sources,
    target_license_rows,
    compact_selected_action,
    licenses,
    typed_relations_within_capacity,
):
    """Compact action licenses onto the selected or catalogue action axis."""

    license_capacity = licenses.valid.shape[0]
    license_count = licenses.count
    if compact_selected_action:
        if selected_action_id is None:
            raise ValueError("selected aggregation requires one Canonical Action ID")
        selected_license_valid = licenses.valid & (
            licenses.action_id == selected_action_id
        )
        raw_selected_license_valid = target_license_rows & (
            compiled.program.action_licenses.action_id == selected_action_id
        )
        raw_selected_license_count = jnp.sum(
            raw_selected_license_valid, dtype=jnp.int32
        )
        if (
            selected_license_capacity is None
            or selected_physical_predicate_width is None
        ):
            raise ValueError("selected aggregation requires static license bounds")
        selected_licenses = compact_action_licenses(
            licenses,
            selected_license_valid,
            capacity=selected_license_capacity,
            physical_predicate_width=selected_physical_predicate_width,
        )
        selected_license_count = selected_licenses.count
        exact_program = program.replace(
            decisions=decisions, action_licenses=selected_licenses, sources=sources
        )
        exact = solve_exact_selected_program(
            exact_program,
            frame_id=exact_frame_id,
            selected_action_id=selected_action_id,
            merge_cache_capacity=merge_cache_capacity,
            knowledge_cache_capacity=knowledge_cache_capacity,
            knowledge_queries_enabled=knowledge_queries_enabled,
        )
        safe_selected_action = jnp.clip(selected_action_id, 0, MAX_ACTIONS - 1)
        selected_rule_follow = (
            jnp.zeros_like(classification.rule_follow_mask)
            .at[:, safe_selected_action]
            .set(exact.rule_follow_mask)
        )
        selected_rule_violation = (
            jnp.zeros_like(classification.rule_violation_mask)
            .at[:, safe_selected_action]
            .set(exact.rule_violation_mask)
        )
        selected_final_follow = (
            jnp.zeros_like(classification.final_follow_mask)
            .at[safe_selected_action]
            .set(exact.final_follow)
        )
        selected_final_violation = (
            jnp.zeros_like(classification.final_violation_mask)
            .at[safe_selected_action]
            .set(exact.final_violation)
        )
        selected_classification = classification.replace(
            available=classification.available | hindsight_target,
            rule_follow_mask=selected_rule_follow,
            rule_violation_mask=selected_rule_violation,
            final_follow_mask=selected_final_follow,
            final_violation_mask=selected_final_violation,
            focused_meaning_mask=jnp.zeros_like(classification.focused_meaning_mask),
            semantic_evidence_mask=jnp.zeros_like(
                classification.semantic_evidence_mask
            ),
        )
        solver_diagnostics = result.solver_diagnostics.replace(
            retained_interpretation_count=exact.retained_interpretation_count,
            decision_count=exact.decision_count,
            propagation_count=exact.propagation_count,
            exact_knowledge_query_count=represented_query_count,
            completed_branch_count=exact.scheduler.completed_branch_count,
            reused_residual_count=exact.scheduler.reused_residual_count,
            distinct_guard_reuse_count=exact.scheduler.distinct_guard_reuse_count,
            cache_miss_count=exact.scheduler.cache_miss_count,
            cache_fallback_count=exact.scheduler.cache_fallback_count,
            selected_exact_solver_invocation_count=jnp.asarray(1, dtype=jnp.int32),
            decision_choice_attempt_count=exact.scheduler.choice_attempt_count,
            immediately_inconsistent_choice_count=exact.scheduler.immediately_inconsistent_choice_count,
            semantic_cell_attempt_count=exact.scheduler.semantic_cell_attempt_count,
            semantic_cell_verified_count=exact.scheduler.semantic_cell_verified_count,
            search_decision_mask=pad_profile_decision_axis(
                exact.scheduler.search_decision_mask
            ),
            per_decision_choice_attempt_count=pad_profile_decision_axis(
                exact.scheduler.decision_choice_attempt_count
            ),
            per_decision_feasible_child_count=pad_profile_decision_axis(
                exact.scheduler.decision_feasible_child_count
            ),
            per_decision_contradictory_child_count=pad_profile_decision_axis(
                exact.scheduler.decision_contradictory_child_count
            ),
            per_decision_completed_residual_count=pad_profile_decision_axis(
                exact.scheduler.decision_completed_residual_count
            ),
            search_counter_overflow=exact.scheduler.counter_overflow,
            per_decision_counter_overflow=pad_profile_decision_axis(
                exact.scheduler.decision_counter_overflow
            ),
        )
        solver_diagnostics = merge_knowledge_work_diagnostics(
            solver_diagnostics, scheduler_knowledge_work_counts(exact.scheduler)
        )
        raw_selected_predicates_fit = jnp.all(
            ~raw_selected_license_valid
            | (
                compiled.program.action_licenses.physical_predicate_count
                <= selected_physical_predicate_width
            )
        )
        exact_capacity_proven = (
            (raw_selected_license_count <= selected_license_capacity)
            & raw_selected_predicates_fit
            & (selected_license_count <= license_capacity)
            & typed_relations_within_capacity
            & predicate_formulas_within_capacity
        )
        capacity_diagnostics = result.capacity_diagnostics.replace(
            within_proven_capacity=result.capacity_diagnostics.within_proven_capacity
            & exact_capacity_proven
        )
        mistaken = exact.satisfiable & exact.universal_final_violation
        transition_axis = jnp.arange(MAX_TRANSITIONS, dtype=jnp.int16)
        mistaken_row = transition_axis == request.target_boundary
        mistaken_actions = result.mistaken_actions.replace(
            count=jnp.where(mistaken, 1, 0).astype(jnp.int16),
            valid=mistaken & mistaken_row,
            transition_index=jnp.where(
                mistaken & mistaken_row,
                transition_axis,
                jnp.asarray(-1, dtype=jnp.int16),
            ),
            historical_actor=jnp.where(
                mistaken & mistaken_row, acting_player, jnp.asarray(-1, dtype=jnp.int8)
            ),
            action_id=jnp.where(
                mistaken & mistaken_row,
                selected_action_id,
                jnp.asarray(-1, dtype=jnp.int8),
            ),
            rule_violation_mask=jnp.where(
                (mistaken & mistaken_row)[:, None],
                exact.universal_rule_violation_mask[None, :],
                False,
            ),
        )
        selected_result = result.replace(
            action_classification=selected_classification,
            mistaken_actions=mistaken_actions,
            solver_diagnostics=solver_diagnostics,
            capacity_diagnostics=capacity_diagnostics,
        )
        return selected_result, license_capacity, license_count
    return None, license_capacity, license_count


def solve_projected_action_semantics(
    request,
    result,
    catalogue_actions,
    merge_cache_capacity,
    knowledge_cache_capacity,
    program,
    represented_decision_count,
    represented_query_count,
    exact_frame_id,
    classification,
    predicate_formulas_within_capacity,
    decisions,
    sources,
    licenses,
    typed_relations_within_capacity,
    license_capacity,
    license_count,
    note_masks,
    note_slot_by_card,
    focused_meaning_note_field,
    output_capacity,
    output_count,
    output_valid,
    outputs,
):
    """Solve the exact program and project supported semantic outputs."""

    exact_program = program.replace(
        decisions=decisions,
        action_licenses=licenses,
        sources=sources,
        output_contributions=outputs,
    )
    exact_solver_arguments = {
        "frame_id": exact_frame_id,
        "merge_cache_capacity": merge_cache_capacity,
        "knowledge_cache_capacity": knowledge_cache_capacity,
    }
    if catalogue_actions:
        exact_solver_arguments["legal_action_mask"] = request.legal_action_mask
    exact = solve_exact_catalogue_program(exact_program, **exact_solver_arguments)
    aggregate_output_active = exact.supported_output_active
    aggregate_output_identity_mask = exact.supported_output_identity_mask
    exact_output_kind = outputs.kind
    exact_output_target = jnp.maximum(outputs.target_index, 0)
    exact_output_auxiliary = jnp.maximum(outputs.auxiliary_index, 0)
    signature_padding = empty_hsm_result(
        generation_id=result.generation_id, request=request
    )

    def project_signature(
        rule_follow_mask,
        rule_violation_mask,
        final_follow_mask,
        final_violation_mask,
        signature_output_active,
        signature_output_identity_mask,
    ):
        """Project one compiler-declared signature into public semantic rows."""
        signature_output_active = signature_output_active & output_valid
        projected_classification = classification.replace(
            available=classification.available
            | (request.target_boundary < request.evidence_boundary),
            rule_follow_mask=rule_follow_mask,
            rule_violation_mask=rule_violation_mask,
            final_follow_mask=final_follow_mask,
            final_violation_mask=final_violation_mask,
        )
        note_output = signature_output_active & (
            exact_output_kind == int(OutputKind.CARD_NOTE)
        )
        projected_note_masks = (
            jnp.zeros_like(note_masks)
            .at[
                jnp.where(note_output, exact_output_auxiliary, note_masks.shape[0]),
                jnp.where(note_output, exact_output_target, note_masks.shape[1]),
            ]
            .set(signature_output_identity_mask, mode="drop")
            .astype(jnp.uint32)
        )
        focused_note_output = (
            signature_output_active
            & (exact_output_kind == int(OutputKind.FOCUSED_MEANING))
            & (outputs.physical_card_id >= 0)
        )
        focused_note_slot = note_slot_by_card[
            jnp.clip(outputs.physical_card_id, 0, MAX_CARDS - 1)
        ]
        focused_note_valid = focused_note_output & (focused_note_slot < MAX_HAND_SIZE)
        projected_focused_note_masks = (
            jnp.zeros_like(note_masks)
            .at[
                jnp.where(
                    focused_note_valid,
                    focused_meaning_note_field[
                        jnp.clip(exact_output_auxiliary, 0, NUM_FOCUSED_MEANINGS - 1)
                    ],
                    note_masks.shape[0],
                ),
                jnp.where(focused_note_valid, focused_note_slot, note_masks.shape[1]),
            ]
            .set(signature_output_identity_mask, mode="drop")
        )
        projected_note_masks |= projected_focused_note_masks
        notes = result.card_notes.replace(
            play_identity_mask=projected_note_masks[0],
            ready_play_identity_mask=projected_note_masks[1],
            waiting_play_identity_mask=projected_note_masks[2],
            five_save_identity_mask=projected_note_masks[3],
            two_save_identity_mask=projected_note_masks[4],
            critical_save_identity_mask=projected_note_masks[5],
            prompt_identity_mask=projected_note_masks[6],
            finesse_identity_mask=projected_note_masks[7],
            good_touch_identity_mask=projected_note_masks[8],
        )
        connection_output = signature_output_active & (
            exact_output_kind == int(OutputKind.PLAY_CONNECTION)
        )
        projected_connection_masks = (
            jnp.zeros(
                (
                    result.play_connections.valid.size,
                    result.play_connections.prerequisite_identity_masks.shape[1] + 1,
                ),
                dtype=jnp.uint32,
            )
            .at[
                jnp.where(
                    connection_output,
                    exact_output_target,
                    result.play_connections.valid.size,
                ),
                jnp.where(
                    connection_output,
                    exact_output_auxiliary,
                    result.play_connections.prerequisite_identity_masks.shape[1] + 1,
                ),
            ]
            .set(signature_output_identity_mask, mode="drop")
        )
        connection_valid = result.play_connections.valid & (
            projected_connection_masks[:, 0] != 0
        )
        connections = result.play_connections.replace(
            valid=connection_valid,
            focus_identity_mask=projected_connection_masks[:, 0],
            prerequisite_identity_masks=projected_connection_masks[:, 1:],
        )
        connections = mask_invalid_projected_rows(
            connections, signature_padding.play_connections, connection_valid
        )
        obligation_output = signature_output_active & (
            exact_output_kind == int(OutputKind.OBLIGATION)
        )
        projected_obligation_masks = (
            jnp.zeros(
                (
                    result.obligations.valid.size,
                    result.obligations.candidate_identity_masks.shape[1] + 1,
                ),
                dtype=jnp.uint32,
            )
            .at[
                jnp.where(
                    obligation_output,
                    exact_output_target,
                    result.obligations.valid.size,
                ),
                jnp.where(
                    obligation_output,
                    exact_output_auxiliary,
                    result.obligations.candidate_identity_masks.shape[1] + 1,
                ),
            ]
            .set(signature_output_identity_mask, mode="drop")
        )
        obligation_valid = result.obligations.valid & (
            projected_obligation_masks[:, 0] != 0
        )
        obligations = result.obligations.replace(
            valid=obligation_valid,
            focus_identity_mask=projected_obligation_masks[:, 0],
            candidate_identity_masks=projected_obligation_masks[:, 1:],
        )
        obligations = mask_invalid_projected_rows(
            obligations, signature_padding.obligations, obligation_valid
        )
        focused_meanings = (
            jnp.zeros_like(classification.focused_meaning_mask)
            .at[exact_output_target, exact_output_auxiliary]
            .max(
                signature_output_active
                & (exact_output_kind == int(OutputKind.FOCUSED_MEANING)),
                mode="drop",
            )
        )
        semantic_evidence = (
            jnp.zeros_like(classification.semantic_evidence_mask)
            .at[exact_output_target, exact_output_auxiliary]
            .max(
                signature_output_active
                & (exact_output_kind == int(OutputKind.SEMANTIC_EVIDENCE)),
                mode="drop",
            )
        )
        semantic_evidence = semantic_evidence.at[
            :, int(EvidenceFlag.SAVE_PRINCIPLE_APPLIED)
        ].set(rule_follow_mask[int(Classifier.SAVE_PRINCIPLE)])
        return (
            notes,
            connections,
            obligations,
            projected_classification.replace(
                focused_meaning_mask=focused_meanings,
                semantic_evidence_mask=semantic_evidence,
            ),
        )

    notes, connections, obligations, exact_classification = project_signature(
        exact.rule_follow_mask,
        exact.rule_violation_mask,
        exact.final_follow_mask,
        exact.final_violation_mask,
        aggregate_output_active,
        aggregate_output_identity_mask,
    )
    solver_diagnostics = result.solver_diagnostics.replace(
        retained_interpretation_count=exact.retained_interpretation_count,
        decision_count=represented_decision_count,
        propagation_count=exact.propagation_count,
        exact_knowledge_query_count=represented_query_count,
        completed_branch_count=exact.scheduler.completed_branch_count,
        reused_residual_count=exact.scheduler.reused_residual_count,
        distinct_guard_reuse_count=exact.scheduler.distinct_guard_reuse_count,
        cache_miss_count=exact.scheduler.cache_miss_count,
        cache_fallback_count=exact.scheduler.cache_fallback_count,
    )
    solver_diagnostics = merge_knowledge_work_diagnostics(
        solver_diagnostics, scheduler_knowledge_work_counts(exact.scheduler)
    )
    if catalogue_actions:
        solver_diagnostics = solver_diagnostics.replace(
            selected_exact_solver_invocation_count=exact.action_local_solver_invocation_count,
            decision_choice_attempt_count=exact.scheduler.choice_attempt_count,
            immediately_inconsistent_choice_count=exact.scheduler.immediately_inconsistent_choice_count,
            semantic_cell_attempt_count=exact.scheduler.semantic_cell_attempt_count,
            semantic_cell_verified_count=exact.scheduler.semantic_cell_verified_count,
            search_decision_mask=pad_profile_decision_axis(
                exact.scheduler.search_decision_mask
            ),
            per_decision_choice_attempt_count=pad_profile_decision_axis(
                exact.scheduler.decision_choice_attempt_count
            ),
            per_decision_feasible_child_count=pad_profile_decision_axis(
                exact.scheduler.decision_feasible_child_count
            ),
            per_decision_contradictory_child_count=pad_profile_decision_axis(
                exact.scheduler.decision_contradictory_child_count
            ),
            per_decision_completed_residual_count=pad_profile_decision_axis(
                exact.scheduler.decision_completed_residual_count
            ),
            search_counter_overflow=exact.scheduler.counter_overflow,
            per_decision_counter_overflow=pad_profile_decision_axis(
                exact.scheduler.decision_counter_overflow
            ),
        )
    exact_capacity_proven = (
        (license_count <= license_capacity)
        & (output_count <= output_capacity)
        & typed_relations_within_capacity
        & predicate_formulas_within_capacity
    )
    capacity_diagnostics = result.capacity_diagnostics.replace(
        within_proven_capacity=result.capacity_diagnostics.within_proven_capacity
        & exact_capacity_proven
    )
    projected_result = result.replace(
        card_notes=notes,
        play_connections=connections,
        obligations=obligations,
        action_classification=exact_classification,
        solver_diagnostics=solver_diagnostics,
        capacity_diagnostics=capacity_diagnostics,
    )
    return projected_result
