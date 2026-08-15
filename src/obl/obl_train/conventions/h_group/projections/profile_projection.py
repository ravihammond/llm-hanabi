"""Project one completed exact catalogue into profiler-owned semantic rows.

Behavioral owners populate the guarded plan before this module is called.
This module reduces solver-supported output rows into profiler-owned schemas;
it does not compile rules, traverse physical worlds, or evaluate truth.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jax import lax

from ..replay.limits import (
    MAX_ACTIONS,
    MAX_HAND_SIZE,
)
from ..replay.preparation import PreparedReplayBoundary
from ..replay.projection import HSMEvaluationRequest
from ..rules.meaning import NUM_FOCUSED_MEANINGS
from ..solver.cache import (
    DEFAULT_COMPLETED_STATE_CAPACITY,
    DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
)
from ..solver.composition import solve_profiled_plan
from ..solver.plan import ActionLocalPlan
from ..solver.plan_compilation import knowledge_frame_id
from ..solver.limits import MAX_DECISION_DIAGNOSTIC_ROWS
from ..solver.vocabulary import KnowledgeFrameKind, OutputKind
from ..solver.work import scheduler_knowledge_work_counts
from .profile_semantic import ProfileSemanticResult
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


def _diagnostics_from_scheduler(
    result: ProfileSemanticResult,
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
        search_decision_mask=_pad_diagnostic_axis(scheduler.search_decision_mask),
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
    plan: ActionLocalPlan,
    request: HSMEvaluationRequest,
    result: ProfileSemanticResult,
    exact: Any,
) -> tuple[Any, Any]:
    """Project card notes, focused meanings, and semantic evidence."""

    outputs = plan.output_contributions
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
    physical_slot_match = result.card_notes.valid[None, :] & (
        physical_card[:, None] == card_by_slot[None, :]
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
    plan: ActionLocalPlan,
    request: HSMEvaluationRequest,
    result: ProfileSemanticResult,
    exact: Any,
    *,
    within_capacity: jnp.ndarray,
) -> ProfileSemanticResult:
    """Project only exact-supported canonical outputs."""
    notes, classification = _project_notes_and_action_outputs(
        plan, request, result, exact
    )
    diagnostics = _diagnostics_from_scheduler(
        result,
        exact,
        represented_decision_count=plan.decisions.count,
        represented_query_count=plan.knowledge_queries.count,
        selected_invocation_count=exact.action_local_solver_invocation_count,
    )
    output_capacity = plan.output_contributions.valid.size
    capacity = result.capacity_diagnostics.replace(
        within_proven_capacity=(
            result.capacity_diagnostics.within_proven_capacity
            & within_capacity
            & (plan.output_contributions.count <= output_capacity)
        ),
    )
    return result.replace(
        card_notes=notes,
        action_classification=classification,
        solver_diagnostics=diagnostics,
        capacity_diagnostics=capacity,
    )


def project_profiled_plan(
    plan: ActionLocalPlan,
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    result: ProfileSemanticResult,
    *,
    disabled_sources: jnp.ndarray,
    merge_cache_capacity: int = DEFAULT_COMPLETED_STATE_CAPACITY,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
    within_capacity: jnp.ndarray,
) -> ProfileSemanticResult:
    """Compose one exact catalogue solve with its profiler projection.

    Args:
        plan: Complete guarded plan emitted by behavioral owners.
        boundary: Prepared observer replay supplying only execution coordinates.
        request: Target, evidence, authority, and legal-action coordinates.
        result: Fixed-shape result template carrying non-plan base facts.
        disabled_sources: Retracted canonical nonliteral Source rows.
        merge_cache_capacity: Correctness-neutral completed-state cache bound.
        knowledge_cache_capacity: Correctness-neutral exact-knowledge cache bound.
        within_capacity: Behavioral owners' cumulative structural capacity proof.

    Returns:
        Exact classification, supported semantic rows, and diagnostics
        projected into the supplied fixed-shape result template.
    """

    frame_id = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        boundary.replay.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    exact, licenses_fit = solve_profiled_plan(
        plan,
        frame_id=frame_id,
        target_boundary=request.target_boundary,
        disabled_sources=disabled_sources,
        legal_action_mask=request.legal_action_mask,
        merge_cache_capacity=merge_cache_capacity,
        knowledge_cache_capacity=knowledge_cache_capacity,
    )
    return _project_catalogue(
        plan,
        request,
        result,
        exact,
        within_capacity=within_capacity & licenses_fit,
    )
