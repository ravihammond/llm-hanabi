"""Accumulate bounded exact-solver work and capacity diagnostics.

Counters saturate instead of wrapping, record overflow explicitly, and preserve
stable profiler axes. The helpers combine knowledge, scheduler, and decision
evidence without affecting semantic solver results.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from flax import struct
from .plan import ActionLocalPlan


@struct.dataclass
class KnowledgeWorkCounts:
    """Saturating request-local measurements for exact knowledge work."""

    frame_solve_requests: jnp.ndarray
    frame_cache_hits: jnp.ndarray
    frame_cache_misses: jnp.ndarray
    frame_cache_fallbacks: jnp.ndarray
    cardinality_passes_avoided: jnp.ndarray
    cardinality_propagation_passes: jnp.ndarray
    matching_requests: jnp.ndarray
    complete_matching_traversals: jnp.ndarray
    exact_matching_reused_results: jnp.ndarray
    supported_identity_edges: jnp.ndarray
    matching_avoided_duplicate_work: jnp.ndarray
    semantic_cells_attempted: jnp.ndarray
    semantic_cells_verified: jnp.ndarray
    semantic_cell_counter_overflow: jnp.ndarray
    mistaken_action_fixed_point_passes: jnp.ndarray
    historical_roots_evaluated: jnp.ndarray
    decision_choice_attempts: jnp.ndarray
    immediately_inconsistent_choices: jnp.ndarray
    completed_residuals: jnp.ndarray
    retained_interpretations: jnp.ndarray
    completed_state_reuses: jnp.ndarray
    cache_misses: jnp.ndarray
    cache_fallbacks: jnp.ndarray
    search_counter_overflow: jnp.ndarray


@struct.dataclass
class SchedulerDiagnostics:
    """Bounded work measurements emitted by one exact traversal."""

    completed_branch_count: jnp.ndarray
    reused_residual_count: jnp.ndarray
    distinct_guard_reuse_count: jnp.ndarray
    cache_miss_count: jnp.ndarray
    cache_fallback_count: jnp.ndarray
    knowledge_frame_solve_requests: jnp.ndarray
    knowledge_frame_cache_hits: jnp.ndarray
    knowledge_frame_cache_misses: jnp.ndarray
    knowledge_frame_cache_fallbacks: jnp.ndarray
    cardinality_passes_avoided: jnp.ndarray
    cardinality_propagation_passes: jnp.ndarray
    matching_requests: jnp.ndarray
    complete_matching_traversals: jnp.ndarray
    exact_matching_reused_results: jnp.ndarray
    supported_identity_edges: jnp.ndarray
    matching_avoided_duplicate_work: jnp.ndarray
    search_decision_mask: jnp.ndarray
    choice_attempt_count: jnp.ndarray
    immediately_inconsistent_choice_count: jnp.ndarray
    semantic_cell_attempt_count: jnp.ndarray
    semantic_cell_verified_count: jnp.ndarray
    decision_choice_attempt_count: jnp.ndarray
    decision_feasible_child_count: jnp.ndarray
    decision_contradictory_child_count: jnp.ndarray
    decision_completed_residual_count: jnp.ndarray
    counter_overflow: jnp.ndarray
    decision_counter_overflow: jnp.ndarray


def empty_knowledge_work_counts() -> KnowledgeWorkCounts:
    """Return zeroed saturating exact-knowledge measurements."""

    zero = jnp.asarray(0, dtype=jnp.int32)
    return KnowledgeWorkCounts(
        frame_solve_requests=zero,
        frame_cache_hits=zero,
        frame_cache_misses=zero,
        frame_cache_fallbacks=zero,
        cardinality_passes_avoided=zero,
        cardinality_propagation_passes=zero,
        matching_requests=zero,
        complete_matching_traversals=zero,
        exact_matching_reused_results=zero,
        supported_identity_edges=zero,
        matching_avoided_duplicate_work=zero,
        semantic_cells_attempted=zero,
        semantic_cells_verified=zero,
        semantic_cell_counter_overflow=jnp.asarray(False, dtype=jnp.bool_),
        mistaken_action_fixed_point_passes=zero,
        historical_roots_evaluated=zero,
        decision_choice_attempts=zero,
        immediately_inconsistent_choices=zero,
        completed_residuals=zero,
        retained_interpretations=zero,
        completed_state_reuses=zero,
        cache_misses=zero,
        cache_fallbacks=zero,
        search_counter_overflow=jnp.asarray(False, dtype=jnp.bool_),
    )


def scheduler_knowledge_work_counts(
    scheduler: SchedulerDiagnostics,
) -> KnowledgeWorkCounts:
    """Project one canonical action-local scheduler to shared work counts."""

    return empty_knowledge_work_counts().replace(
        frame_solve_requests=scheduler.knowledge_frame_solve_requests,
        frame_cache_hits=scheduler.knowledge_frame_cache_hits,
        frame_cache_misses=scheduler.knowledge_frame_cache_misses,
        frame_cache_fallbacks=scheduler.knowledge_frame_cache_fallbacks,
        cardinality_passes_avoided=scheduler.cardinality_passes_avoided,
        cardinality_propagation_passes=scheduler.cardinality_propagation_passes,
        matching_requests=scheduler.matching_requests,
        complete_matching_traversals=scheduler.complete_matching_traversals,
        exact_matching_reused_results=scheduler.exact_matching_reused_results,
        supported_identity_edges=scheduler.supported_identity_edges,
        matching_avoided_duplicate_work=(scheduler.matching_avoided_duplicate_work),
        semantic_cells_attempted=scheduler.semantic_cell_attempt_count,
        semantic_cells_verified=scheduler.semantic_cell_verified_count,
        semantic_cell_counter_overflow=scheduler.counter_overflow,
        decision_choice_attempts=scheduler.choice_attempt_count,
        immediately_inconsistent_choices=(
            scheduler.immediately_inconsistent_choice_count
        ),
        completed_residuals=scheduler.completed_branch_count,
        completed_state_reuses=scheduler.reused_residual_count,
        cache_misses=scheduler.cache_miss_count,
        cache_fallbacks=scheduler.cache_fallback_count,
        search_counter_overflow=scheduler.counter_overflow,
    )


def saturating_add_count(left: jnp.ndarray, right: jnp.ndarray) -> jnp.ndarray:
    """Add nonnegative interpretation counts with saturation."""

    maximum = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
    return jnp.where(left > maximum - right, maximum, left + right)


def saturating_add_with_overflow(
    left: jnp.ndarray,
    right: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Add nonnegative counts and report whether saturation occurred."""

    maximum = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
    overflow = left > maximum - right
    return jnp.where(overflow, maximum, left + right), overflow


def empty_scheduler_diagnostics(
    plan: ActionLocalPlan,
) -> SchedulerDiagnostics:
    """Return zeroed exact-search work for one compiled Decision shape."""

    zero = jnp.asarray(0, dtype=jnp.int32)
    decision_capacity = plan.decisions.valid.shape[0]
    return SchedulerDiagnostics(
        completed_branch_count=zero,
        reused_residual_count=zero,
        distinct_guard_reuse_count=zero,
        cache_miss_count=zero,
        cache_fallback_count=zero,
        knowledge_frame_solve_requests=zero,
        knowledge_frame_cache_hits=zero,
        knowledge_frame_cache_misses=zero,
        knowledge_frame_cache_fallbacks=zero,
        cardinality_passes_avoided=zero,
        cardinality_propagation_passes=zero,
        matching_requests=zero,
        complete_matching_traversals=zero,
        exact_matching_reused_results=zero,
        supported_identity_edges=zero,
        matching_avoided_duplicate_work=zero,
        search_decision_mask=jnp.zeros((decision_capacity,), dtype=jnp.bool_),
        choice_attempt_count=zero,
        immediately_inconsistent_choice_count=zero,
        semantic_cell_attempt_count=zero,
        semantic_cell_verified_count=zero,
        decision_choice_attempt_count=jnp.zeros(
            (decision_capacity,),
            dtype=jnp.int32,
        ),
        decision_feasible_child_count=jnp.zeros(
            (decision_capacity,),
            dtype=jnp.int32,
        ),
        decision_contradictory_child_count=jnp.zeros(
            (decision_capacity,),
            dtype=jnp.int32,
        ),
        decision_completed_residual_count=jnp.zeros(
            (decision_capacity,),
            dtype=jnp.int32,
        ),
        counter_overflow=jnp.asarray(False, dtype=jnp.bool_),
        decision_counter_overflow=jnp.zeros(
            (decision_capacity, 4),
            dtype=jnp.bool_,
        ),
    )


def knowledge_work_counts(work: Any) -> KnowledgeWorkCounts:
    """Project request-local cache state to compact work measurements."""

    return KnowledgeWorkCounts(
        frame_solve_requests=work.frame_solve_requests,
        frame_cache_hits=work.frame_cache_hits,
        frame_cache_misses=work.frame_cache_misses,
        frame_cache_fallbacks=work.frame_cache_fallbacks,
        cardinality_passes_avoided=work.cardinality_passes_avoided,
        cardinality_propagation_passes=work.cardinality_propagation_passes,
        matching_requests=work.matching_requests,
        complete_matching_traversals=work.complete_matching_traversals,
        exact_matching_reused_results=work.exact_matching_reused_results,
        supported_identity_edges=work.supported_identity_edges,
        matching_avoided_duplicate_work=work.matching_avoided_duplicate_work,
        semantic_cells_attempted=work.semantic_cells_attempted,
        semantic_cells_verified=work.semantic_cells_verified,
        semantic_cell_counter_overflow=work.semantic_cell_counter_overflow,
        mistaken_action_fixed_point_passes=jnp.asarray(0, dtype=jnp.int32),
        historical_roots_evaluated=jnp.asarray(0, dtype=jnp.int32),
        decision_choice_attempts=jnp.asarray(0, dtype=jnp.int32),
        immediately_inconsistent_choices=jnp.asarray(0, dtype=jnp.int32),
        completed_residuals=jnp.asarray(0, dtype=jnp.int32),
        retained_interpretations=jnp.asarray(0, dtype=jnp.int32),
        completed_state_reuses=jnp.asarray(0, dtype=jnp.int32),
        cache_misses=jnp.asarray(0, dtype=jnp.int32),
        cache_fallbacks=jnp.asarray(0, dtype=jnp.int32),
        search_counter_overflow=jnp.asarray(False, dtype=jnp.bool_),
    )


def add_knowledge_work_counts(
    left: KnowledgeWorkCounts,
    right: KnowledgeWorkCounts,
) -> KnowledgeWorkCounts:
    """Return the fieldwise saturating sum of exact-knowledge measurements."""

    combined = jax.tree.map(
        lambda left_value, right_value: (
            left_value | right_value
            if left_value.dtype == jnp.dtype(jnp.bool_)
            else saturating_add_count(left_value, right_value)
        ),
        left,
        right,
    )
    return combined
