"""Project one completed exact catalogue into profiler-owned semantic rows.

Behavioral owners populate the guarded plan before this module is called.
This module reduces solver-supported output rows into profiler-owned schemas;
it does not compile rules, traverse physical worlds, or evaluate truth.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from flax import struct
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
from ..solver.plan import ActionLocalPlan
from ..solver.plan_compilation import knowledge_frame_id
from ..solver.solve import ExactActionSolve, solve_profiled_action_plan
from ..solver.vocabulary import KnowledgeFrameKind, OutputKind
from ..solver.work import saturating_add_count, scheduler_knowledge_work_counts
from ..rules.clues.licenses import clue_action_license_capacity
from ..solver.capacities import RuntimeShape
from ..solver.decisions import profile_decision_coordinates
from ..solver.limits import MAX_DECISION_DIAGNOSTIC_ROWS
from .profile_semantic import ProfileSemanticResult
from .profiler_work import merge_knowledge_work_diagnostics


@struct.dataclass
class ProfiledActionResult:
    """Profiler-owned evidence projected from one completed exact solve."""

    selected: ExactActionSolve
    output_active: jnp.ndarray
    output_identity_mask: jnp.ndarray
    supported_output_active: jnp.ndarray
    supported_output_identity_mask: jnp.ndarray


def _add_candidate_diagnostics(
    result: ProfileSemanticResult,
    plan: ActionLocalPlan,
    exact: Any,
) -> Any:
    """Add one candidate's same-solve work to profiler diagnostics."""

    selected = exact.selected
    scheduler = selected.scheduler
    diagnostics = merge_knowledge_work_diagnostics(
        result.solver_diagnostics,
        scheduler_knowledge_work_counts(scheduler),
    )
    one = jnp.asarray(1, dtype=jnp.int32)
    return diagnostics.replace(
        retained_interpretation_count=saturating_add_count(
            diagnostics.retained_interpretation_count,
            selected.retained_interpretation_count,
        ),
        decision_count=saturating_add_count(
            diagnostics.decision_count,
            plan.decisions.count,
        ),
        propagation_count=saturating_add_count(
            diagnostics.propagation_count,
            selected.propagation_count,
        ),
        exact_knowledge_query_count=saturating_add_count(
            diagnostics.exact_knowledge_query_count,
            plan.knowledge_queries.count,
        ),
        distinct_guard_reuse_count=saturating_add_count(
            diagnostics.distinct_guard_reuse_count,
            scheduler.distinct_guard_reuse_count,
        ),
        selected_exact_solver_invocation_count=saturating_add_count(
            diagnostics.selected_exact_solver_invocation_count,
            one,
        ),
        current_rule_candidate_count=saturating_add_count(
            diagnostics.current_rule_candidate_count,
            jnp.sum(
                plan.action_licenses.valid & (plan.action_licenses.source_id < 0),
                dtype=jnp.int32,
            ),
        ),
        current_connection_count=saturating_add_count(
            diagnostics.current_connection_count,
            jnp.sum(
                plan.play_connections.valid & (plan.play_connections.source_id < 0),
                dtype=jnp.int32,
            ),
        ),
        current_obligation_count=saturating_add_count(
            diagnostics.current_obligation_count,
            jnp.sum(
                plan.obligations.valid & (plan.obligations.source_id < 0),
                dtype=jnp.int32,
            ),
        ),
    )


def _append_candidate_decision_detail(
    result: ProfileSemanticResult,
    plan: ActionLocalPlan,
    exact: Any,
    action_id: jnp.ndarray,
) -> Any:
    """Retain bounded decision coordinates and work from this exact solve."""

    detail = result.decision_detail
    scheduler = exact.selected.scheduler
    capacity = MAX_DECISION_DIAGNOSTIC_ROWS
    candidate_valid = (
        plan.decisions.valid[:capacity] & scheduler.search_decision_mask[:capacity]
    )
    candidate_count = jnp.sum(candidate_valid, dtype=jnp.int32)
    packed = jnp.nonzero(candidate_valid, size=capacity, fill_value=0)[0]
    existing_count = jnp.sum(detail.valid, dtype=jnp.int32)
    axis = jnp.arange(capacity, dtype=jnp.int32)
    target = existing_count + axis
    row_valid = (axis < candidate_count) & (target < capacity)
    decision_card, decision_source, decision_root, decision_rule = (
        profile_decision_coordinates(plan)
    )

    def append(values: jnp.ndarray, source: jnp.ndarray) -> jnp.ndarray:
        """Scatter candidate rows into the remaining bounded prefix."""

        return values.at[target].set(source[packed], mode="drop")

    return detail.replace(
        valid=detail.valid.at[target].set(row_valid, mode="drop"),
        action_id=detail.action_id.at[target].set(
            jnp.full((capacity,), action_id, dtype=jnp.int8), mode="drop"
        ),
        decision_index=detail.decision_index.at[target].set(
            packed.astype(jnp.int16), mode="drop"
        ),
        kind=append(detail.kind, plan.decisions.kind[:capacity]),
        card_id=append(detail.card_id, decision_card[:capacity].astype(jnp.int8)),
        source_id=append(detail.source_id, decision_source[:capacity]),
        root_boundary=append(detail.root_boundary, decision_root[:capacity]),
        rule_id=append(detail.rule_id, decision_rule[:capacity]),
        domain_width=append(
            detail.domain_width,
            jax.lax.population_count(plan.decisions.domain_mask[:capacity]).astype(
                jnp.uint8
            ),
        ),
        relevant=detail.relevant.at[target].set(row_valid, mode="drop"),
        choice_attempts=append(
            detail.choice_attempts,
            scheduler.decision_choice_attempt_count[:capacity],
        ),
        feasible_children=append(
            detail.feasible_children,
            scheduler.decision_feasible_child_count[:capacity],
        ),
        contradictory_children=append(
            detail.contradictory_children,
            scheduler.decision_contradictory_child_count[:capacity],
        ),
        completed_residuals=append(
            detail.completed_residuals,
            scheduler.decision_completed_residual_count[:capacity],
        ),
        counter_overflow=append(
            detail.counter_overflow,
            scheduler.decision_counter_overflow[:capacity],
        ),
        truncated=detail.truncated | (existing_count + candidate_count > capacity),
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
    action_id: jnp.ndarray,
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
    existing_masks = jnp.stack(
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
    masks |= existing_masks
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
    action = action_id.astype(jnp.int32)
    focused_meanings = _accumulate_output_flags(
        active,
        outputs.kind,
        outputs.target_index,
        outputs.auxiliary_index,
        selected_kind=OutputKind.FOCUSED_MEANING,
        target_count=MAX_ACTIONS,
        auxiliary_count=result.action_classification.focused_meaning_mask.shape[1],
    )
    semantic_evidence = _accumulate_output_flags(
        active,
        outputs.kind,
        outputs.target_index,
        outputs.auxiliary_index,
        selected_kind=OutputKind.SEMANTIC_EVIDENCE,
        target_count=MAX_ACTIONS,
        auxiliary_count=result.action_classification.semantic_evidence_mask.shape[1],
    )
    classification = result.action_classification.replace(
        available=result.action_classification.available
        | (request.target_boundary < request.evidence_boundary),
        rule_follow_mask=result.action_classification.rule_follow_mask.at[
            :, action
        ].set(exact.selected.rule_follow_mask),
        rule_violation_mask=result.action_classification.rule_violation_mask.at[
            :, action
        ].set(exact.selected.rule_violation_mask),
        final_follow_mask=result.action_classification.final_follow_mask.at[action].set(
            exact.selected.final_follow
        ),
        final_violation_mask=result.action_classification.final_violation_mask.at[
            action
        ].set(exact.selected.final_violation),
        focused_meaning_mask=(
            result.action_classification.focused_meaning_mask | focused_meanings
        ),
        semantic_evidence_mask=(
            result.action_classification.semantic_evidence_mask | semantic_evidence
        ),
        clue_focus_slot=clue_focus_slot,
    )
    return notes, classification


def _project_action(
    plan: ActionLocalPlan,
    request: HSMEvaluationRequest,
    result: ProfileSemanticResult,
    exact: Any,
    action_id: jnp.ndarray,
    *,
    within_capacity: jnp.ndarray,
) -> ProfileSemanticResult:
    """Project one candidate's exact-supported canonical outputs."""
    notes, classification = _project_notes_and_action_outputs(
        plan, request, result, exact, action_id
    )
    diagnostics = _add_candidate_diagnostics(result, plan, exact)
    decision_detail = _append_candidate_decision_detail(result, plan, exact, action_id)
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
        decision_detail=decision_detail,
        capacity_diagnostics=capacity,
    )


def project_profiled_action(
    plan: ActionLocalPlan,
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    result: ProfileSemanticResult,
    action_id: jnp.ndarray,
    runtime_shape: RuntimeShape,
    *,
    disabled_sources: jnp.ndarray,
    merge_cache_capacity: int = DEFAULT_COMPLETED_STATE_CAPACITY,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
    within_capacity: jnp.ndarray,
) -> ProfileSemanticResult:
    """Compile one exact candidate solve into the profiler projection.

    Args:
        plan: Complete guarded plan emitted by behavioral owners.
        boundary: Prepared observer replay supplying only execution coordinates.
        request: Target, evidence, authority, and legal-action coordinates.
        result: Profiler aggregate carrying earlier legal candidates.
        action_id: Authority-legal Canonical Action ID for this candidate.
        runtime_shape: Shared action-local compiler and solver bounds.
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
    (
        selected,
        output_active,
        output_identity_mask,
        supported_output_active,
        supported_output_identity_mask,
        _,
        licenses_fit,
    ) = solve_profiled_action_plan(
        plan,
        frame_id=frame_id,
        root_boundary=request.target_boundary,
        selected_action_id=action_id,
        disabled_sources=disabled_sources,
        license_row_capacity=clue_action_license_capacity(
            runtime_shape.topology.num_players,
            runtime_shape.topology.hand_size,
        ),
        physical_predicate_width=runtime_shape.topology.hand_size,
        merge_cache_capacity=merge_cache_capacity,
        knowledge_cache_capacity=knowledge_cache_capacity,
    )
    exact = ProfiledActionResult(
        selected=selected,
        output_active=output_active,
        output_identity_mask=output_identity_mask,
        supported_output_active=supported_output_active,
        supported_output_identity_mask=supported_output_identity_mask,
    )
    return _project_action(
        plan,
        request,
        result,
        exact,
        action_id,
        within_capacity=within_capacity & licenses_fit,
    )
