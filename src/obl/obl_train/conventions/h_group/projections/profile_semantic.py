"""Profiler-owned semantic projection assembled from one exact catalogue."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp
from flax import struct

from ..history.fixed_point import MistakenActions, empty_mistaken_actions
from ..replay.limits import (
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_TRANSITIONS,
    NULL_CARD_ID,
)
from ..rules.evidence import (
    ActionClassification,
    CardNotes,
    empty_action_classification,
)
from ..solver.limits import MAX_DECISION_DIAGNOSTIC_ROWS

if TYPE_CHECKING:
    from ..replay.projection import HSMEvaluationRequest


@struct.dataclass
class SolverDiagnostics:
    """Profiler projection of exact-solver completion and work evidence."""

    retained_interpretation_count: jnp.ndarray
    decision_count: jnp.ndarray
    propagation_count: jnp.ndarray
    exact_knowledge_query_count: jnp.ndarray
    completed_branch_count: jnp.ndarray
    reused_residual_count: jnp.ndarray
    distinct_guard_reuse_count: jnp.ndarray
    cache_miss_count: jnp.ndarray
    cache_fallback_count: jnp.ndarray
    knowledge_frame_solve_request_count: jnp.ndarray
    knowledge_frame_cache_hit_count: jnp.ndarray
    knowledge_frame_cache_miss_count: jnp.ndarray
    knowledge_frame_cache_fallback_count: jnp.ndarray
    knowledge_query_cache_hit_count: jnp.ndarray
    knowledge_query_cache_miss_count: jnp.ndarray
    knowledge_query_cache_fallback_count: jnp.ndarray
    cardinality_pass_avoided_count: jnp.ndarray
    cardinality_propagation_pass_count: jnp.ndarray
    matching_request_count: jnp.ndarray
    complete_matching_traversal_count: jnp.ndarray
    exact_matching_reused_result_count: jnp.ndarray
    supported_identity_edge_count: jnp.ndarray
    matching_avoided_duplicate_work_count: jnp.ndarray
    selected_exact_solver_invocation_count: jnp.ndarray
    mistaken_action_fixed_point_pass_count: jnp.ndarray
    historical_root_evaluation_count: jnp.ndarray
    current_rule_candidate_count: jnp.ndarray
    current_connection_count: jnp.ndarray
    current_obligation_count: jnp.ndarray
    decision_choice_attempt_count: jnp.ndarray
    immediately_inconsistent_choice_count: jnp.ndarray
    semantic_cell_attempt_count: jnp.ndarray
    semantic_cell_verified_count: jnp.ndarray
    search_decision_mask: jnp.ndarray
    per_decision_choice_attempt_count: jnp.ndarray
    per_decision_feasible_child_count: jnp.ndarray
    per_decision_contradictory_child_count: jnp.ndarray
    per_decision_completed_residual_count: jnp.ndarray
    search_counter_overflow: jnp.ndarray
    per_decision_counter_overflow: jnp.ndarray


@struct.dataclass
class CapacityDiagnostics:
    """Profiler projection of usage against frozen structural bounds."""

    within_proven_capacity: jnp.ndarray
    transition_count: jnp.ndarray
    card_count: jnp.ndarray
    transition_capacity: jnp.ndarray
    card_capacity: jnp.ndarray


@struct.dataclass
class ProfileDecisionDetail:
    """Bounded same-solve decision evidence accumulated by legal candidate."""

    valid: jnp.ndarray
    action_id: jnp.ndarray
    decision_index: jnp.ndarray
    kind: jnp.ndarray
    card_id: jnp.ndarray
    source_id: jnp.ndarray
    root_boundary: jnp.ndarray
    rule_id: jnp.ndarray
    domain_width: jnp.ndarray
    relevant: jnp.ndarray
    choice_attempts: jnp.ndarray
    feasible_children: jnp.ndarray
    contradictory_children: jnp.ndarray
    completed_residuals: jnp.ndarray
    counter_overflow: jnp.ndarray
    truncated: jnp.ndarray


@struct.dataclass
class ProfileSemanticResult:
    """The profiler's private complete result before command projection.

    Attributes:
        generation_id: Archive Generation ID interpreted by this result.
        target_boundary: Replay Boundary whose meaning was interpreted.
        evidence_boundary: Boundary supplying grounded evidence.
        perspective_player: Player perspective used for replay projection.
        card_notes: Observer-relative current-hand semantic notes.
        action_classification: Final, per-rule, meaning, and evidence axes.
        mistaken_actions: Universally proven historical Mistaken Actions.
        solver_diagnostics: Exact-solver completion diagnostics.
        decision_detail: Bounded candidate-owned rows from the same exact solves.
        capacity_diagnostics: Frozen-capacity usage diagnostics.
    """

    generation_id: jnp.ndarray
    target_boundary: jnp.ndarray
    evidence_boundary: jnp.ndarray
    perspective_player: jnp.ndarray
    card_notes: CardNotes
    action_classification: ActionClassification
    mistaken_actions: MistakenActions
    solver_diagnostics: SolverDiagnostics
    decision_detail: ProfileDecisionDetail
    capacity_diagnostics: CapacityDiagnostics


def empty_profile_semantic_result(
    *,
    generation_id: jnp.ndarray,
    request: HSMEvaluationRequest,
) -> ProfileSemanticResult:
    """Construct a canonically padded private profiler result.

    This helper allocates internal schema storage only. An empty result is not
    an error fallback and must never be published in place of unresolved exact
    work.

    Args:
        generation_id: Nonzero Archive Generation ID.
        request: Evaluation coordinates and legal-action projection.
    Returns:
        A complete fixed-shape HSM Result with no semantic rows populated.
    """

    hand_bool = jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.bool_)
    hand_ids = jnp.full((MAX_HAND_SIZE,), NULL_CARD_ID, dtype=jnp.int8)
    hand_masks = jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.uint32)

    return ProfileSemanticResult(
        generation_id=jnp.asarray(generation_id, dtype=jnp.uint32),
        target_boundary=request.target_boundary,
        evidence_boundary=request.evidence_boundary,
        perspective_player=request.perspective_player,
        card_notes=CardNotes(
            valid=hand_bool,
            stable_card_id=hand_ids,
            candidate_identity_mask=hand_masks,
            play_identity_mask=hand_masks,
            ready_play_identity_mask=hand_masks,
            waiting_play_identity_mask=hand_masks,
            five_save_identity_mask=hand_masks,
            two_save_identity_mask=hand_masks,
            critical_save_identity_mask=hand_masks,
            prompt_identity_mask=hand_masks,
            finesse_identity_mask=hand_masks,
            good_touch_identity_mask=hand_masks,
            trash_identity_mask=hand_masks,
        ),
        action_classification=empty_action_classification(request.action_count),
        mistaken_actions=empty_mistaken_actions(),
        solver_diagnostics=SolverDiagnostics(
            retained_interpretation_count=jnp.asarray(0, dtype=jnp.int32),
            decision_count=jnp.asarray(0, dtype=jnp.int32),
            propagation_count=jnp.asarray(0, dtype=jnp.int32),
            exact_knowledge_query_count=jnp.asarray(0, dtype=jnp.int32),
            completed_branch_count=jnp.asarray(0, dtype=jnp.int32),
            reused_residual_count=jnp.asarray(0, dtype=jnp.int32),
            distinct_guard_reuse_count=jnp.asarray(0, dtype=jnp.int32),
            cache_miss_count=jnp.asarray(0, dtype=jnp.int32),
            cache_fallback_count=jnp.asarray(0, dtype=jnp.int32),
            knowledge_frame_solve_request_count=jnp.asarray(0, dtype=jnp.int32),
            knowledge_frame_cache_hit_count=jnp.asarray(0, dtype=jnp.int32),
            knowledge_frame_cache_miss_count=jnp.asarray(0, dtype=jnp.int32),
            knowledge_frame_cache_fallback_count=jnp.asarray(0, dtype=jnp.int32),
            knowledge_query_cache_hit_count=jnp.asarray(0, dtype=jnp.int32),
            knowledge_query_cache_miss_count=jnp.asarray(0, dtype=jnp.int32),
            knowledge_query_cache_fallback_count=jnp.asarray(0, dtype=jnp.int32),
            cardinality_pass_avoided_count=jnp.asarray(0, dtype=jnp.int32),
            cardinality_propagation_pass_count=jnp.asarray(0, dtype=jnp.int32),
            matching_request_count=jnp.asarray(0, dtype=jnp.int32),
            complete_matching_traversal_count=jnp.asarray(0, dtype=jnp.int32),
            exact_matching_reused_result_count=jnp.asarray(0, dtype=jnp.int32),
            supported_identity_edge_count=jnp.asarray(0, dtype=jnp.int32),
            matching_avoided_duplicate_work_count=jnp.asarray(0, dtype=jnp.int32),
            selected_exact_solver_invocation_count=jnp.asarray(
                0,
                dtype=jnp.int32,
            ),
            mistaken_action_fixed_point_pass_count=jnp.asarray(
                0,
                dtype=jnp.int32,
            ),
            historical_root_evaluation_count=jnp.asarray(0, dtype=jnp.int32),
            current_rule_candidate_count=jnp.asarray(0, dtype=jnp.int32),
            current_connection_count=jnp.asarray(0, dtype=jnp.int32),
            current_obligation_count=jnp.asarray(0, dtype=jnp.int32),
            decision_choice_attempt_count=jnp.asarray(0, dtype=jnp.int32),
            immediately_inconsistent_choice_count=jnp.asarray(
                0,
                dtype=jnp.int32,
            ),
            semantic_cell_attempt_count=jnp.asarray(0, dtype=jnp.int32),
            semantic_cell_verified_count=jnp.asarray(0, dtype=jnp.int32),
            search_decision_mask=jnp.zeros(
                (MAX_DECISION_DIAGNOSTIC_ROWS,),
                dtype=jnp.bool_,
            ),
            per_decision_choice_attempt_count=jnp.zeros(
                (MAX_DECISION_DIAGNOSTIC_ROWS,),
                dtype=jnp.int32,
            ),
            per_decision_feasible_child_count=jnp.zeros(
                (MAX_DECISION_DIAGNOSTIC_ROWS,),
                dtype=jnp.int32,
            ),
            per_decision_contradictory_child_count=jnp.zeros(
                (MAX_DECISION_DIAGNOSTIC_ROWS,),
                dtype=jnp.int32,
            ),
            per_decision_completed_residual_count=jnp.zeros(
                (MAX_DECISION_DIAGNOSTIC_ROWS,),
                dtype=jnp.int32,
            ),
            search_counter_overflow=jnp.asarray(False, dtype=jnp.bool_),
            per_decision_counter_overflow=jnp.zeros(
                (MAX_DECISION_DIAGNOSTIC_ROWS, 4),
                dtype=jnp.bool_,
            ),
        ),
        decision_detail=ProfileDecisionDetail(
            valid=jnp.zeros((MAX_DECISION_DIAGNOSTIC_ROWS,), dtype=jnp.bool_),
            action_id=jnp.full((MAX_DECISION_DIAGNOSTIC_ROWS,), -1, dtype=jnp.int8),
            decision_index=jnp.full(
                (MAX_DECISION_DIAGNOSTIC_ROWS,), -1, dtype=jnp.int16
            ),
            kind=jnp.zeros((MAX_DECISION_DIAGNOSTIC_ROWS,), dtype=jnp.uint8),
            card_id=jnp.full((MAX_DECISION_DIAGNOSTIC_ROWS,), -1, dtype=jnp.int8),
            source_id=jnp.full((MAX_DECISION_DIAGNOSTIC_ROWS,), -1, dtype=jnp.int16),
            root_boundary=jnp.full(
                (MAX_DECISION_DIAGNOSTIC_ROWS,), -1, dtype=jnp.int16
            ),
            rule_id=jnp.full((MAX_DECISION_DIAGNOSTIC_ROWS,), -1, dtype=jnp.int16),
            domain_width=jnp.zeros((MAX_DECISION_DIAGNOSTIC_ROWS,), dtype=jnp.uint8),
            relevant=jnp.zeros((MAX_DECISION_DIAGNOSTIC_ROWS,), dtype=jnp.bool_),
            choice_attempts=jnp.zeros((MAX_DECISION_DIAGNOSTIC_ROWS,), dtype=jnp.int32),
            feasible_children=jnp.zeros(
                (MAX_DECISION_DIAGNOSTIC_ROWS,), dtype=jnp.int32
            ),
            contradictory_children=jnp.zeros(
                (MAX_DECISION_DIAGNOSTIC_ROWS,), dtype=jnp.int32
            ),
            completed_residuals=jnp.zeros(
                (MAX_DECISION_DIAGNOSTIC_ROWS,), dtype=jnp.int32
            ),
            counter_overflow=jnp.zeros(
                (MAX_DECISION_DIAGNOSTIC_ROWS, 4), dtype=jnp.bool_
            ),
            truncated=jnp.asarray(False, dtype=jnp.bool_),
        ),
        capacity_diagnostics=CapacityDiagnostics(
            within_proven_capacity=jnp.asarray(True, dtype=jnp.bool_),
            transition_count=jnp.asarray(0, dtype=jnp.int16),
            card_count=jnp.asarray(0, dtype=jnp.int8),
            transition_capacity=jnp.asarray(MAX_TRANSITIONS, dtype=jnp.int16),
            card_capacity=jnp.asarray(MAX_CARDS, dtype=jnp.int8),
        ),
    )
