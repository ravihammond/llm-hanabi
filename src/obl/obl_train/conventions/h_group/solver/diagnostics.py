"""Exact-solver completion and capacity diagnostics."""

from __future__ import annotations


import jax.numpy as jnp
from flax import struct


@struct.dataclass
class SolverDiagnostics:
    """Correctness-bearing exact-solver completion diagnostics.

    Attributes:
        retained_interpretation_count: Exact interpretations aggregated.
        decision_count: Finite-domain decisions represented by the solve.
        propagation_count: Propagation work performed.
        exact_knowledge_query_count: Exact POSSIBLE/KNOWN queries performed.
        completed_branch_count: Residual branches solved completely.
        reused_residual_count: Completed residuals reused by later routes.
        distinct_guard_reuse_count: New Physical Guards retained after reuse.
        cache_miss_count: Completed residual index misses.
        cache_fallback_count: Exact recomputations caused by index capacity.
        knowledge_frame_solve_request_count: Complete frame answers requested.
        knowledge_frame_cache_hit_count: Complete exact frame-key hits.
        knowledge_frame_cache_miss_count: Complete exact frame-key misses.
        knowledge_frame_cache_fallback_count: Disabled/full frame-cache solves.
        knowledge_query_cache_hit_count: Complete exact query-key hits.
        knowledge_query_cache_miss_count: Complete exact query-key misses.
        knowledge_query_cache_fallback_count: Disabled/full query-cache solves.
        cardinality_pass_avoided_count: Fixed-point passes skipped by reuse.
        cardinality_propagation_pass_count: Fixed-point passes actually run.
        matching_request_count: Base and edge feasibility answers requested.
        complete_matching_traversal_count: Complete matching traversals run.
        exact_matching_reused_result_count: Edge answers from shared exact work.
        supported_identity_edge_count: Card/identity edges with full witnesses.
        matching_avoided_duplicate_work_count: Full edge traversals avoided.
        selected_exact_solver_invocation_count: Current action-local exact
            solves. A selected-action request contributes one; a catalogue
            contributes one for each authority-legal action.
        mistaken_action_fixed_point_pass_count: Historical fixed-point passes.
        historical_multi_root_solver_invocation_count: Historical shared solves.
        historical_root_evaluation_count: Historical roots evaluated by passes.
        decision_choice_attempt_count: Candidate Decision values attempted.
        immediately_inconsistent_choice_count: Choices rejected by propagation.
        semantic_cell_attempt_count: Maximal physical semantic cells considered.
        semantic_cell_verified_count: Cells surviving exact physical checks.
        search_decision_mask: Represented Decisions retained by relevance slicing.
        per_decision_choice_attempt_count: Attempts attributed per Decision.
        per_decision_feasible_child_count: Consistent children per Decision.
        per_decision_contradictory_child_count: Rejected children per Decision.
        per_decision_completed_residual_count: Leaves below each Decision.
        search_counter_overflow: Whether a scalar search counter saturated.
        per_decision_counter_overflow: Per-Decision ledger saturation flags.
    """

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
    historical_multi_root_solver_invocation_count: jnp.ndarray
    historical_root_evaluation_count: jnp.ndarray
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
    """Structural usage reported against the frozen contract bounds.

    Attributes:
        within_proven_capacity: Whether all structural proofs remain satisfied.
        transition_count: Canonical Transitions used.
        card_count: Stable Card IDs used.
        connection_count: Play connection rows used.
        obligation_count: Prompt/Finesse obligation rows used.
        transition_capacity: Frozen Canonical Transition capacity.
        card_capacity: Frozen Stable Card capacity.
        connection_capacity: Frozen Play connection capacity.
        obligation_capacity: Frozen obligation capacity.
    """

    within_proven_capacity: jnp.ndarray
    transition_count: jnp.ndarray
    card_count: jnp.ndarray
    connection_count: jnp.ndarray
    obligation_count: jnp.ndarray
    transition_capacity: jnp.ndarray
    card_capacity: jnp.ndarray
    connection_capacity: jnp.ndarray
    obligation_capacity: jnp.ndarray
