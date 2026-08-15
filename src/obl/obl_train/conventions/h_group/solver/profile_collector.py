"""Retain bounded profiler state from independent action-local solves."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from flax import struct
from jax import lax

from ..replay.limits import MAX_ACTIONS
from .vocabulary import NUM_CLASSIFIERS
from .plan import ActionLocalPlan

from .cache import (
    DEFAULT_COMPLETED_STATE_CAPACITY,
    DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
)

from .cache import KnowledgeWorkCache, empty_knowledge_work_cache
from .solve import enumerate_action_plan_with_work
from .work import (
    SchedulerDiagnostics,
    add_scheduler_diagnostics,
    empty_scheduler_diagnostics,
    saturating_add_with_overflow,
)


@struct.dataclass
class ProfileSolve:
    """Bounded aggregate of independently solved legal action lanes."""

    satisfiable: jnp.ndarray
    retained_interpretation_count: jnp.ndarray
    rule_follow_mask: jnp.ndarray
    rule_violation_mask: jnp.ndarray
    final_follow_mask: jnp.ndarray
    final_violation_mask: jnp.ndarray
    output_active: jnp.ndarray
    output_identity_mask: jnp.ndarray
    supported_output_active: jnp.ndarray
    supported_output_identity_mask: jnp.ndarray
    action_local_solver_invocation_count: jnp.ndarray
    decision_count: jnp.ndarray
    propagation_count: jnp.ndarray
    scheduler: SchedulerDiagnostics


@partial(
    jax.jit,
    static_argnames=(
        "merge_cache_capacity",
        "knowledge_cache_capacity",
    ),
)
def collect_profiled_actions(
    plan: ActionLocalPlan,
    *,
    frame_id: jnp.ndarray,
    legal_action_mask: jnp.ndarray | None = None,
    reverse_values: bool = False,
    most_constrained_first: bool = True,
    enable_relevance_pruning: bool = True,
    merge_cache_capacity: int = DEFAULT_COMPLETED_STATE_CAPACITY,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
) -> ProfileSolve:
    """Combine independent action-local exact searches into one catalogue.

    Args:
        plan: Valid compiled Guarded Temporal Constraint Plan.
        frame_id: Shared grounded Knowledge Frame for every candidate action.
        legal_action_mask: Authority-legal Canonical Actions to classify. When
            omitted, actions represented by compiler Action Licenses are used.
        reverse_values: Whether to reverse finite-domain traversal order.
        most_constrained_first: Whether narrower domains are searched first.
        enable_relevance_pruning: Whether proven semantic don't-cares collapse.
        merge_cache_capacity: Completed-state rows available per action.
        knowledge_cache_capacity: Exact-knowledge rows shared across
            action-local searches.

    Returns:
        One fixed-shape aggregate of independent exact action results.
    """

    if merge_cache_capacity < 0 or knowledge_cache_capacity < 0:
        raise ValueError("performance cache capacities must be non-negative")
    if legal_action_mask is not None:
        if legal_action_mask.shape != (MAX_ACTIONS,):
            raise ValueError("legal action mask must match the fixed action axis")
        action_valid = legal_action_mask
    else:
        licenses = plan.action_licenses
        safe_actions = jnp.clip(
            licenses.action_id.astype(jnp.int32),
            0,
            MAX_ACTIONS - 1,
        )
        action_valid = (
            jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
            .at[safe_actions]
            .max(licenses.valid & (licenses.action_id >= 0), mode="drop")
        )
    aggregate = ProfileSolve(
        satisfiable=jnp.asarray(True, dtype=jnp.bool_),
        retained_interpretation_count=jnp.asarray(0, dtype=jnp.int32),
        rule_follow_mask=jnp.zeros(
            (NUM_CLASSIFIERS, MAX_ACTIONS),
            dtype=jnp.bool_,
        ),
        rule_violation_mask=jnp.zeros(
            (NUM_CLASSIFIERS, MAX_ACTIONS),
            dtype=jnp.bool_,
        ),
        final_follow_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        final_violation_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        output_active=jnp.zeros_like(plan.output_contributions.valid),
        output_identity_mask=jnp.zeros_like(plan.output_contributions.identity_mask),
        supported_output_active=jnp.zeros_like(plan.output_contributions.valid),
        supported_output_identity_mask=jnp.zeros_like(
            plan.output_contributions.identity_mask
        ),
        action_local_solver_invocation_count=jnp.asarray(0, dtype=jnp.int32),
        decision_count=jnp.sum(plan.decisions.valid, dtype=jnp.int32),
        propagation_count=jnp.asarray(0, dtype=jnp.int32),
        scheduler=empty_scheduler_diagnostics(plan),
    )

    shared_knowledge_work = empty_knowledge_work_cache(
        plan,
        # One correctness-neutral row is enough to retain the shared grounded
        # frame even when optional performance caches are disabled.
        capacity=max(knowledge_cache_capacity, 1),
    )

    def solve_action(
        action_id: jnp.ndarray,
        current: tuple[ProfileSolve, KnowledgeWorkCache],
    ) -> tuple[ProfileSolve, KnowledgeWorkCache]:
        """Solve and retain one authority-legal independent action lane.

        Invalid catalogue positions preserve the aggregate. A legal position
        contributes classification, supported output evidence, and same-solve
        telemetry while sharing only correctness-neutral Knowledge work.
        """

        def solve(
            active_state: tuple[ProfileSolve, KnowledgeWorkCache],
        ) -> tuple[ProfileSolve, KnowledgeWorkCache]:
            """Fold one exact action result into the catalogue aggregate."""

            active, knowledge_work = active_state
            (
                selected_with_outputs,
                updated_knowledge_work,
            ) = enumerate_action_plan_with_work(
                plan,
                frame_id=frame_id,
                selected_action_id=action_id.astype(jnp.int8),
                reverse_values=reverse_values,
                most_constrained_first=most_constrained_first,
                enable_relevance_pruning=enable_relevance_pruning,
                merge_cache_capacity=merge_cache_capacity,
                knowledge_cache_capacity=max(knowledge_cache_capacity, 1),
                knowledge_queries_enabled=True,
                collect_outputs=True,
                initial_knowledge_work=knowledge_work,
            )
            selected = selected_with_outputs.selected
            retained, retained_overflow = saturating_add_with_overflow(
                active.retained_interpretation_count,
                selected.retained_interpretation_count,
            )
            propagation, propagation_overflow = saturating_add_with_overflow(
                active.propagation_count,
                selected.propagation_count,
            )
            zero = jnp.asarray(0, dtype=jnp.int32)
            action_scheduler = selected.scheduler.replace(
                knowledge_frame_solve_requests=zero,
                knowledge_frame_cache_hits=zero,
                knowledge_frame_cache_misses=zero,
                knowledge_frame_cache_fallbacks=zero,
                knowledge_query_cache_hits=zero,
                knowledge_query_cache_misses=zero,
                knowledge_query_cache_fallbacks=zero,
                cardinality_passes_avoided=zero,
                cardinality_propagation_passes=zero,
                matching_requests=zero,
                complete_matching_traversals=zero,
                exact_matching_reused_results=zero,
                supported_identity_edges=zero,
                matching_avoided_duplicate_work=zero,
                semantic_cell_attempt_count=zero,
                semantic_cell_verified_count=zero,
            )
            scheduler = add_scheduler_diagnostics(
                active.scheduler,
                action_scheduler,
            )
            scheduler = scheduler.replace(
                counter_overflow=(
                    scheduler.counter_overflow
                    | retained_overflow
                    | propagation_overflow
                )
            )
            return (
                active.replace(
                    satisfiable=active.satisfiable & selected.satisfiable,
                    retained_interpretation_count=retained,
                    rule_follow_mask=active.rule_follow_mask.at[:, action_id].set(
                        selected.rule_follow_mask
                    ),
                    rule_violation_mask=active.rule_violation_mask.at[:, action_id].set(
                        selected.rule_violation_mask
                    ),
                    final_follow_mask=active.final_follow_mask.at[action_id].set(
                        selected.final_follow
                    ),
                    final_violation_mask=active.final_violation_mask.at[action_id].set(
                        selected.final_violation
                    ),
                    output_active=(
                        active.output_active | selected_with_outputs.output_active
                    ),
                    output_identity_mask=(
                        active.output_identity_mask
                        | selected_with_outputs.output_identity_mask
                    ),
                    supported_output_active=(
                        active.supported_output_active
                        | selected_with_outputs.supported_output_active
                    ),
                    supported_output_identity_mask=(
                        active.supported_output_identity_mask
                        | selected_with_outputs.supported_output_identity_mask
                    ),
                    action_local_solver_invocation_count=(
                        active.action_local_solver_invocation_count + jnp.int32(1)
                    ),
                    propagation_count=propagation,
                    scheduler=scheduler,
                ),
                updated_knowledge_work,
            )

        return lax.cond(action_valid[action_id], solve, lambda value: value, current)

    aggregate, shared_knowledge_work = lax.fori_loop(
        0,
        MAX_ACTIONS,
        solve_action,
        (aggregate, shared_knowledge_work),
    )
    scheduler = aggregate.scheduler.replace(
        knowledge_frame_solve_requests=shared_knowledge_work.frame_solve_requests,
        knowledge_frame_cache_hits=shared_knowledge_work.frame_cache_hits,
        knowledge_frame_cache_misses=shared_knowledge_work.frame_cache_misses,
        knowledge_frame_cache_fallbacks=shared_knowledge_work.frame_cache_fallbacks,
        knowledge_query_cache_hits=shared_knowledge_work.query_cache_hits,
        knowledge_query_cache_misses=shared_knowledge_work.query_cache_misses,
        knowledge_query_cache_fallbacks=shared_knowledge_work.query_cache_fallbacks,
        cardinality_passes_avoided=(shared_knowledge_work.cardinality_passes_avoided),
        cardinality_propagation_passes=(
            shared_knowledge_work.cardinality_propagation_passes
        ),
        matching_requests=shared_knowledge_work.matching_requests,
        complete_matching_traversals=(
            shared_knowledge_work.complete_matching_traversals
        ),
        exact_matching_reused_results=(
            shared_knowledge_work.exact_matching_reused_results
        ),
        supported_identity_edges=shared_knowledge_work.supported_identity_edges,
        matching_avoided_duplicate_work=(
            shared_knowledge_work.matching_avoided_duplicate_work
        ),
        semantic_cell_attempt_count=(shared_knowledge_work.semantic_cells_attempted),
        semantic_cell_verified_count=(shared_knowledge_work.semantic_cells_verified),
        counter_overflow=(
            aggregate.scheduler.counter_overflow
            | shared_knowledge_work.semantic_cell_counter_overflow
        ),
    )
    return aggregate.replace(scheduler=scheduler)
