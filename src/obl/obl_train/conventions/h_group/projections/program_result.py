"""Solve one canonical action plan and project its supported public result.

Behavioral owners populate the guarded program before this module is called.
This module only selects the requested action-local rows, invokes an exact
solver, and reduces solver-supported output and relationship rows into the
fixed public projection schemas.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jax import lax

from ..replay.limits import (
    MAX_ACTIONS,
    MAX_HAND_SIZE,
    MAX_TRANSITIONS,
)
from ..replay.preparation import PreparedReplayBoundary
from ..replay.projection import HSMEvaluationRequest
from ..rules.meaning import NUM_FOCUSED_MEANINGS
from ..solver.action_licenses import compact_action_licenses
from ..solver.cache import (
    DEFAULT_COMPLETED_STATE_CAPACITY,
    DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
)
from ..solver.catalogue import solve_exact_catalogue_program
from ..solver.executable import GuardedTemporalConstraintProgram
from ..solver.knowledge_plan import knowledge_frame_id
from ..solver.limits import MAX_DECISION_DIAGNOSTIC_ROWS
from ..solver.selected import solve_selected_action_plan
from ..solver.vocabulary import KnowledgeFrameKind, OutputKind
from ..solver.work import scheduler_knowledge_work_counts
from .semantic import HSMResult
from .work import merge_knowledge_work_diagnostics


def _pad_diagnostic_axis(
    values: jnp.ndarray, *, fill_value: int | bool = 0
) -> jnp.ndarray:
    """Pad a solver-shaped Decision axis to the public diagnostic capacity."""

    retained = min(values.shape[0], MAX_DECISION_DIAGNOSTIC_ROWS)
    padded = jnp.full(
        (MAX_DECISION_DIAGNOSTIC_ROWS,) + values.shape[1:],
        fill_value,
        dtype=values.dtype,
    )
    return padded.at[:retained].set(values[:retained])


def _disable_nonliteral_sources(
    program: GuardedTemporalConstraintProgram,
    request: HSMEvaluationRequest,
    disabled_source_transitions: jnp.ndarray,
) -> GuardedTemporalConstraintProgram:
    """Make retracted convention Sources unavailable at the target root."""

    sources = program.sources
    safe_transition = jnp.clip(
        sources.source_transition_index.astype(jnp.int32),
        0,
        MAX_TRANSITIONS - 1,
    )
    disabled = (
        sources.valid
        & ~sources.literal
        & (sources.source_transition_index >= 0)
        & disabled_source_transitions[safe_transition]
    )
    return program.replace(
        sources=sources.replace(
            available_from_boundary=jnp.where(
                disabled,
                request.target_boundary + jnp.int16(1),
                sources.available_from_boundary,
            ).astype(jnp.int16)
        )
    )


def _compact_target_action_licenses(
    program: GuardedTemporalConstraintProgram,
    request: HSMEvaluationRequest,
    *,
    catalogue_actions: bool,
    selected_action_id: jnp.ndarray | None,
    selected_license_capacity: int | None,
    selected_physical_predicate_width: int | None,
) -> tuple[GuardedTemporalConstraintProgram, jnp.ndarray]:
    """Retain only target-root licenses on the selected or catalogue axis."""

    licenses = program.action_licenses
    target_rows = licenses.valid & (
        licenses.root_boundary == request.target_boundary
    )
    if catalogue_actions:
        compact = compact_action_licenses(licenses, target_rows)
        return program.replace(action_licenses=compact), jnp.asarray(True)
    if selected_action_id is None:
        raise ValueError("selected aggregation requires one Canonical Action ID")
    if selected_license_capacity is None or selected_physical_predicate_width is None:
        raise ValueError("selected aggregation requires static license bounds")
    selected_rows = target_rows & (licenses.action_id == selected_action_id)
    raw_count = jnp.sum(selected_rows, dtype=jnp.int32)
    predicate_width_fits = jnp.all(
        ~selected_rows
        | (
            licenses.physical_predicate_count
            <= selected_physical_predicate_width
        )
    )
    compact = compact_action_licenses(
        licenses,
        selected_rows,
        capacity=selected_license_capacity,
        physical_predicate_width=selected_physical_predicate_width,
    )
    within_capacity = (
        (raw_count <= selected_license_capacity)
        & predicate_width_fits
        & (compact.count <= compact.valid.size)
    )
    return program.replace(action_licenses=compact), within_capacity


def _diagnostics_from_scheduler(
    result: HSMResult,
    exact: Any,
    *,
    represented_decision_count: jnp.ndarray,
    represented_query_count: jnp.ndarray,
    selected_invocation_count: jnp.ndarray,
) -> Any:
    """Project one exact scheduler into the bounded public diagnostics."""

    scheduler = exact.scheduler
    diagnostics = result.solver_diagnostics.replace(
        retained_interpretation_count=exact.retained_interpretation_count,
        decision_count=represented_decision_count,
        propagation_count=exact.propagation_count,
        exact_knowledge_query_count=represented_query_count,
        completed_branch_count=scheduler.completed_branch_count,
        reused_residual_count=scheduler.reused_residual_count,
        distinct_guard_reuse_count=scheduler.distinct_guard_reuse_count,
        cache_miss_count=scheduler.cache_miss_count,
        cache_fallback_count=scheduler.cache_fallback_count,
        selected_exact_solver_invocation_count=selected_invocation_count,
        decision_choice_attempt_count=scheduler.choice_attempt_count,
        immediately_inconsistent_choice_count=(
            scheduler.immediately_inconsistent_choice_count
        ),
        semantic_cell_attempt_count=scheduler.semantic_cell_attempt_count,
        semantic_cell_verified_count=scheduler.semantic_cell_verified_count,
        search_decision_mask=_pad_diagnostic_axis(
            scheduler.search_decision_mask
        ),
        per_decision_choice_attempt_count=_pad_diagnostic_axis(
            scheduler.decision_choice_attempt_count
        ),
        per_decision_feasible_child_count=_pad_diagnostic_axis(
            scheduler.decision_feasible_child_count
        ),
        per_decision_contradictory_child_count=_pad_diagnostic_axis(
            scheduler.decision_contradictory_child_count
        ),
        per_decision_completed_residual_count=_pad_diagnostic_axis(
            scheduler.decision_completed_residual_count
        ),
        search_counter_overflow=scheduler.counter_overflow,
        per_decision_counter_overflow=_pad_diagnostic_axis(
            scheduler.decision_counter_overflow
        ),
    )
    return merge_knowledge_work_diagnostics(
        diagnostics, scheduler_knowledge_work_counts(scheduler)
    )


def _project_selected_action(
    program: GuardedTemporalConstraintProgram,
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    result: HSMResult,
    selected_action_id: jnp.ndarray,
    *,
    disabled_source_transitions: jnp.ndarray,
    selected_license_capacity: int,
    selected_physical_predicate_width: int,
    merge_cache_capacity: int,
    knowledge_cache_capacity: int,
    knowledge_queries_enabled: bool,
    within_capacity: jnp.ndarray,
) -> HSMResult:
    """Solve and project the compact selected-action classification."""

    archive = boundary.replay
    frame_id = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        archive.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    exact, selected_fit = solve_selected_action_plan(
        program,
        frame_id=frame_id,
        root_boundary=request.target_boundary,
        selected_action_id=selected_action_id,
        disabled_source_transitions=disabled_source_transitions,
        license_row_capacity=selected_license_capacity,
        physical_predicate_width=selected_physical_predicate_width,
        merge_cache_capacity=merge_cache_capacity,
        knowledge_cache_capacity=knowledge_cache_capacity,
        knowledge_queries_enabled=knowledge_queries_enabled,
    )
    classification = result.action_classification
    safe_action = jnp.clip(selected_action_id.astype(jnp.int32), 0, MAX_ACTIONS - 1)
    rule_follow = jnp.zeros_like(classification.rule_follow_mask).at[
        :, safe_action
    ].set(exact.rule_follow_mask)
    rule_violation = jnp.zeros_like(classification.rule_violation_mask).at[
        :, safe_action
    ].set(exact.rule_violation_mask)
    final_follow = jnp.zeros_like(classification.final_follow_mask).at[
        safe_action
    ].set(exact.final_follow)
    final_violation = jnp.zeros_like(classification.final_violation_mask).at[
        safe_action
    ].set(exact.final_violation)
    classification = classification.replace(
        available=classification.available
        | (request.target_boundary < request.evidence_boundary),
        rule_follow_mask=rule_follow,
        rule_violation_mask=rule_violation,
        final_follow_mask=final_follow,
        final_violation_mask=final_violation,
        focused_meaning_mask=jnp.zeros_like(classification.focused_meaning_mask),
        semantic_evidence_mask=jnp.zeros_like(
            classification.semantic_evidence_mask
        ),
    )
    diagnostics = _diagnostics_from_scheduler(
        result,
        exact,
        represented_decision_count=exact.decision_count,
        represented_query_count=program.knowledge_queries.count,
        selected_invocation_count=jnp.asarray(1, dtype=jnp.int32),
    )
    mistaken = exact.satisfiable & exact.universal_final_violation
    transition_axis = jnp.arange(MAX_TRANSITIONS, dtype=jnp.int16)
    mistaken_row = transition_axis == request.target_boundary
    acting_player = archive.current_player[
        request.target_boundary.astype(jnp.int32)
    ]
    mistaken_actions = result.mistaken_actions.replace(
        count=jnp.where(mistaken, 1, 0).astype(jnp.int16),
        valid=mistaken & mistaken_row,
        transition_index=jnp.where(mistaken & mistaken_row, transition_axis, -1),
        historical_actor=jnp.where(
            mistaken & mistaken_row, acting_player, jnp.int8(-1)
        ),
        action_id=jnp.where(
            mistaken & mistaken_row,
            selected_action_id.astype(jnp.int8),
            jnp.int8(-1),
        ),
        rule_violation_mask=jnp.where(
            (mistaken & mistaken_row)[:, None],
            exact.universal_rule_violation_mask[None, :],
            False,
        ),
    )
    capacity = result.capacity_diagnostics.replace(
        within_proven_capacity=(
            result.capacity_diagnostics.within_proven_capacity
            & within_capacity
            & selected_fit
        )
    )
    return result.replace(
        action_classification=classification,
        mistaken_actions=mistaken_actions,
        solver_diagnostics=diagnostics,
        capacity_diagnostics=capacity,
    )


def _accumulate_output_masks(
    active: jnp.ndarray,
    kind: jnp.ndarray,
    target: jnp.ndarray,
    auxiliary: jnp.ndarray,
    identity_mask: jnp.ndarray,
    *,
    selected_kind: OutputKind,
    target_count: int,
    auxiliary_count: int,
) -> jnp.ndarray:
    """Bitwise-union supported identity contributions by reducer coordinate."""
    initial = jnp.zeros((target_count, auxiliary_count), dtype=jnp.uint32)

    def add_row(row: jnp.ndarray, masks: jnp.ndarray) -> jnp.ndarray:
        row_target = target[row].astype(jnp.int32)
        row_auxiliary = auxiliary[row].astype(jnp.int32)
        valid = (
            active[row]
            & (kind[row] == int(selected_kind))
            & (row_target >= 0)
            & (row_target < target_count)
            & (row_auxiliary >= 0)
            & (row_auxiliary < auxiliary_count)
        )
        safe_target = jnp.clip(row_target, 0, target_count - 1)
        safe_auxiliary = jnp.clip(row_auxiliary, 0, auxiliary_count - 1)
        updated = masks[safe_target, safe_auxiliary] | identity_mask[row]
        return masks.at[safe_target, safe_auxiliary].set(
            jnp.where(valid, updated, masks[safe_target, safe_auxiliary])
        )

    return lax.fori_loop(0, active.size, add_row, initial)


def _accumulate_output_flags(
    active: jnp.ndarray,
    kind: jnp.ndarray,
    target: jnp.ndarray,
    auxiliary: jnp.ndarray,
    *,
    selected_kind: OutputKind,
    target_count: int,
    auxiliary_count: int,
) -> jnp.ndarray:
    """Reduce supported Boolean output rows by their two public axes."""
    initial = jnp.zeros((target_count, auxiliary_count), dtype=jnp.bool_)

    def add_row(row: jnp.ndarray, flags: jnp.ndarray) -> jnp.ndarray:
        row_target = target[row].astype(jnp.int32)
        row_auxiliary = auxiliary[row].astype(jnp.int32)
        valid = (
            active[row]
            & (kind[row] == int(selected_kind))
            & (row_target >= 0)
            & (row_target < target_count)
            & (row_auxiliary >= 0)
            & (row_auxiliary < auxiliary_count)
        )
        safe_target = jnp.clip(row_target, 0, target_count - 1)
        safe_auxiliary = jnp.clip(row_auxiliary, 0, auxiliary_count - 1)
        return flags.at[safe_target, safe_auxiliary].set(
            flags[safe_target, safe_auxiliary] | valid
        )

    return lax.fori_loop(0, active.size, add_row, initial)


def _project_notes_and_action_outputs(
    program: GuardedTemporalConstraintProgram,
    request: HSMEvaluationRequest,
    result: HSMResult,
    exact: Any,
) -> tuple[Any, Any]:
    """Project card notes, focused meanings, and semantic evidence."""

    outputs = program.output_contributions
    active = exact.supported_output_active & outputs.valid
    masks = _accumulate_output_masks(
        active,
        outputs.kind,
        outputs.target_index,
        outputs.auxiliary_index,
        exact.supported_output_identity_mask,
        selected_kind=OutputKind.CARD_NOTE,
        target_count=MAX_HAND_SIZE,
        auxiliary_count=9,
    ).T
    card_by_slot = result.card_notes.stable_card_id
    physical_card = outputs.physical_card_id.astype(jnp.int32)
    physical_slot_match = (
        result.card_notes.valid[None, :]
        & (physical_card[:, None] == card_by_slot[None, :])
    )
    physical_slot = jnp.argmax(physical_slot_match, axis=1).astype(jnp.int32)
    focused_note_field = jnp.asarray((0, 3, 4, 5), dtype=jnp.int32)
    focused_note_valid = (
        active
        & (outputs.kind == int(OutputKind.FOCUSED_MEANING))
        & jnp.any(physical_slot_match, axis=1)
        & (outputs.auxiliary_index >= 0)
        & (outputs.auxiliary_index < NUM_FOCUSED_MEANINGS)
    )

    def add_focused_note(row: jnp.ndarray, note_masks: jnp.ndarray) -> jnp.ndarray:
        meaning = jnp.clip(
            outputs.auxiliary_index[row].astype(jnp.int32),
            0,
            NUM_FOCUSED_MEANINGS - 1,
        )
        field = focused_note_field[meaning]
        slot = physical_slot[row]
        updated = note_masks[field, slot] | exact.supported_output_identity_mask[row]
        return note_masks.at[field, slot].set(
            jnp.where(focused_note_valid[row], updated, note_masks[field, slot])
        )

    masks = lax.fori_loop(0, active.size, add_focused_note, masks)
    notes = result.card_notes.replace(
        play_identity_mask=masks[0],
        ready_play_identity_mask=masks[1],
        waiting_play_identity_mask=masks[2],
        five_save_identity_mask=masks[3],
        two_save_identity_mask=masks[4],
        critical_save_identity_mask=masks[5],
        prompt_identity_mask=masks[6],
        finesse_identity_mask=masks[7],
        good_touch_identity_mask=masks[8],
    )
    def add_clue_focus(row: jnp.ndarray, focus_slots: jnp.ndarray) -> jnp.ndarray:
        target = outputs.target_index[row].astype(jnp.int32)
        slot = outputs.auxiliary_index[row].astype(jnp.int8)
        valid = (
            active[row]
            & (outputs.kind[row] == int(OutputKind.CLUE_FOCUS))
            & (target >= 0)
            & (target < MAX_ACTIONS)
            & (slot >= 0)
            & (slot < MAX_HAND_SIZE)
        )
        safe_target = jnp.clip(target, 0, MAX_ACTIONS - 1)
        return focus_slots.at[safe_target].set(
            jnp.where(valid, slot, focus_slots[safe_target])
        )

    clue_focus_slot = lax.fori_loop(
        0,
        active.size,
        add_clue_focus,
        result.action_classification.clue_focus_slot,
    )
    classification = result.action_classification.replace(
        available=result.action_classification.available
        | (request.target_boundary < request.evidence_boundary),
        rule_follow_mask=exact.rule_follow_mask,
        rule_violation_mask=exact.rule_violation_mask,
        final_follow_mask=exact.final_follow_mask,
        final_violation_mask=exact.final_violation_mask,
        focused_meaning_mask=_accumulate_output_flags(
            active,
            outputs.kind,
            outputs.target_index,
            outputs.auxiliary_index,
            selected_kind=OutputKind.FOCUSED_MEANING,
            target_count=MAX_ACTIONS,
            auxiliary_count=result.action_classification.focused_meaning_mask.shape[1],
        ),
        semantic_evidence_mask=_accumulate_output_flags(
            active,
            outputs.kind,
            outputs.target_index,
            outputs.auxiliary_index,
            selected_kind=OutputKind.SEMANTIC_EVIDENCE,
            target_count=MAX_ACTIONS,
            auxiliary_count=(
                result.action_classification.semantic_evidence_mask.shape[1]
            ),
        ),
        clue_focus_slot=clue_focus_slot,
    )
    return notes, classification


def _project_catalogue(
    program: GuardedTemporalConstraintProgram,
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    result: HSMResult,
    *,
    merge_cache_capacity: int,
    knowledge_cache_capacity: int,
    within_capacity: jnp.ndarray,
) -> HSMResult:
    """Solve a catalogue and project only exact-supported canonical outputs."""

    frame_id = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        boundary.replay.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    exact = solve_exact_catalogue_program(
        program,
        frame_id=frame_id,
        legal_action_mask=request.legal_action_mask,
        merge_cache_capacity=merge_cache_capacity,
        knowledge_cache_capacity=knowledge_cache_capacity,
    )
    notes, classification = _project_notes_and_action_outputs(
        program, request, result, exact
    )
    diagnostics = _diagnostics_from_scheduler(
        result,
        exact,
        represented_decision_count=program.decisions.count,
        represented_query_count=program.knowledge_queries.count,
        selected_invocation_count=exact.action_local_solver_invocation_count,
    )
    output_capacity = program.output_contributions.valid.size
    capacity = result.capacity_diagnostics.replace(
        within_proven_capacity=(
            result.capacity_diagnostics.within_proven_capacity
            & within_capacity
            & (program.output_contributions.count <= output_capacity)
        ),
    )
    return result.replace(
        card_notes=notes,
        action_classification=classification,
        solver_diagnostics=diagnostics,
        capacity_diagnostics=capacity,
    )


def solve_compiled_action_plan(
    program: GuardedTemporalConstraintProgram,
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    result: HSMResult,
    *,
    disabled_source_transitions: jnp.ndarray,
    catalogue_actions: bool = False,
    selected_action_id: jnp.ndarray | None = None,
    selected_license_capacity: int | None = None,
    selected_physical_predicate_width: int | None = None,
    merge_cache_capacity: int = DEFAULT_COMPLETED_STATE_CAPACITY,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
    knowledge_queries_enabled: bool = True,
    within_capacity: jnp.ndarray,
) -> HSMResult:
    """Solve and project an already-emitted canonical action-local plan.

    Args:
        program: Complete guarded plan emitted by behavioral owners.
        boundary: Prepared observer replay supplying only execution coordinates.
        request: Target, evidence, authority, and legal-action coordinates.
        result: Fixed-shape result template carrying non-program base facts.
        disabled_source_transitions: Retracted nonliteral Source transitions.
        catalogue_actions: Whether to solve all authority-legal actions.
        selected_action_id: Required Canonical Action for a selected solve.
        selected_license_capacity: Static selected Action License bound.
        selected_physical_predicate_width: Static selected predicate width.
        merge_cache_capacity: Correctness-neutral completed-state cache bound.
        knowledge_cache_capacity: Correctness-neutral exact-knowledge cache bound.
        knowledge_queries_enabled: Whether selected exact Knowledge Queries run.
        within_capacity: Behavioral owners' cumulative structural capacity proof.

    Returns:
        Exact classification, supported semantic rows, and diagnostics
        projected into the supplied fixed-shape result template.
    """

    if not catalogue_actions:
        if selected_action_id is None:
            raise ValueError("selected aggregation requires one Canonical Action ID")
        if selected_license_capacity is None or selected_physical_predicate_width is None:
            raise ValueError("selected aggregation requires static license bounds")
        return _project_selected_action(
            program,
            boundary,
            request,
            result,
            selected_action_id,
            disabled_source_transitions=disabled_source_transitions,
            selected_license_capacity=selected_license_capacity,
            selected_physical_predicate_width=selected_physical_predicate_width,
            merge_cache_capacity=merge_cache_capacity,
            knowledge_cache_capacity=knowledge_cache_capacity,
            knowledge_queries_enabled=knowledge_queries_enabled,
            within_capacity=within_capacity,
        )
    program = _disable_nonliteral_sources(
        program, request, disabled_source_transitions
    )
    program, licenses_fit = _compact_target_action_licenses(
        program,
        request,
        catalogue_actions=True,
        selected_action_id=None,
        selected_license_capacity=None,
        selected_physical_predicate_width=None,
    )
    return _project_catalogue(
        program,
        boundary,
        request,
        result,
        merge_cache_capacity=merge_cache_capacity,
        knowledge_cache_capacity=knowledge_cache_capacity,
        within_capacity=within_capacity & licenses_fit,
    )
