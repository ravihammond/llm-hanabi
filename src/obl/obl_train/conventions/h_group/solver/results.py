"""Results ownership for exact H-Group solving."""

from __future__ import annotations

from typing import TYPE_CHECKING


from flax import struct

import jax.numpy as jnp


from ..replay.limits import (
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)

if TYPE_CHECKING:
    from .cache import KnowledgeWorkCache


_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
DEFAULT_COMPLETED_STATE_CAPACITY = 8
DEFAULT_KNOWLEDGE_CACHE_CAPACITY = 8
_COPY_SLOT_IDENTITIES = jnp.asarray(
    [
        identity
        for identity, count in enumerate(STANDARD_IDENTITY_COPY_COUNTS)
        for _ in range(count)
    ],
    dtype=jnp.int8,
)


@struct.dataclass
class SelectedCompletedStateIndex:
    """Fixed-shape completed residuals for selected-action exact solving.

    Each state row owns one fully reduced exact contribution because selected
    solving reduces classifications without retaining per-world payloads.
    Route rows remain separate so equal residuals reached under distinct
    Decision-domain conditions still contribute independently.

    Attributes:
        state_valid: Fully solved reusable residual rows.
        state_hash: Non-authoritative residual-key shortlist hashes.
        state_decision_domains: Complete collision-safe residual keys.
        contribution: Exact selected-action reducer contribution per state.
        route_valid: Retained complete incoming route rows.
        route_state_id: Completed state reached by each route.
        route_decision_domains: Complete Decision-domain condition per route.
        completed_branch_count: Saturating count of completed route branches.
        reused_residual_count: Saturating count of completed-state hits.
        distinct_guard_reuse_count: Saturating count of routes added after reuse.
        cache_miss_count: Saturating count of absent residual keys.
        cache_fallback_count: Saturating count of exact uncached fallbacks.
        knowledge_work: Request-local exact knowledge caches and counters.
    """

    state_valid: jnp.ndarray
    state_hash: jnp.ndarray
    state_decision_domains: jnp.ndarray
    contribution: "_SelectedInterpretationAggregate"
    route_valid: jnp.ndarray
    route_state_id: jnp.ndarray
    route_decision_domains: jnp.ndarray
    completed_branch_count: jnp.ndarray
    reused_residual_count: jnp.ndarray
    distinct_guard_reuse_count: jnp.ndarray
    cache_miss_count: jnp.ndarray
    cache_fallback_count: jnp.ndarray
    knowledge_work: "KnowledgeWorkCache"


@struct.dataclass
class ExactSemanticProgram:
    """Compact physical predicates that can distinguish semantic outputs.

    The canonical guarded program remains the sole physical authority. This
    projection merely packs the valid per-card identity predicates referenced by
    requested outputs and action licenses. Exact search splits a physical frame
    only when one of these predicates is unresolved.

    Attributes:
        count: Number of valid prefix rows.
        physical_card_id: Stable Card owning each predicate.
        identity_mask: Identity subset in which the semantic predicate holds.
        within_capacity: Whether every referenced predicate fit the working set.
    """

    count: jnp.ndarray
    physical_card_id: jnp.ndarray
    identity_mask: jnp.ndarray
    within_capacity: jnp.ndarray


@struct.dataclass
class KnowledgeWorkCounts:
    """Saturating request-local measurements for exact knowledge work.

    Attributes:
        frame_solve_requests: Complete Knowledge Frame answers requested.
        frame_cache_hits: Complete exact frame-key hits.
        frame_cache_misses: Complete exact frame-key misses.
        frame_cache_fallbacks: Disabled/full frame-cache exact solves.
        query_cache_hits: Complete exact query-key hits.
        query_cache_misses: Complete exact query-key misses.
        query_cache_fallbacks: Disabled/full query-cache exact solves.
        cardinality_passes_avoided: Fixed-point passes skipped by exact reuse.
        cardinality_propagation_passes: Fixed-point passes actually executed.
        matching_requests: Base and edge copy-feasibility answers requested.
        complete_matching_traversals: Complete augmenting traversals executed.
        exact_matching_reused_results: Edge answers from shared reachability.
        supported_identity_edges: Card/identity edges with complete witnesses.
        matching_avoided_duplicate_work: Full edge traversals avoided.
        semantic_cells_attempted: Maximal physical semantic cells considered.
        semantic_cells_verified: Cells surviving exact physical checks.
        semantic_cell_counter_overflow: Whether either semantic-cell counter
            saturated.
        mistaken_action_fixed_point_passes: Historical fixed-point iterations.
        historical_multi_root_solver_invocations: Historical shared solves.
        historical_roots_evaluated: Past semantic roots included in those solves.
        decision_choice_attempts: Candidate Decision values attempted.
        immediately_inconsistent_choices: Choices rejected by propagation.
        completed_residuals: Search leaves handed to exact reducers.
        retained_interpretations: Verified interpretations consumed by reducers.
        completed_state_reuses: Exact completed states replayed.
        cache_misses: Completed-state index misses.
        cache_fallbacks: Exact recomputations caused by index capacity.
        search_decision_mask: Decisions retained by relevance slicing.
        per_decision_choice_attempts: Attempts attributed per Decision.
        per_decision_feasible_children: Consistent children per Decision.
        per_decision_contradictory_children: Rejected children per Decision.
        per_decision_completed_residuals: Leaves below each Decision.
        search_counter_overflow: Whether a scalar search count saturated.
        per_decision_counter_overflow: Per-Decision ledger saturation flags.
    """

    frame_solve_requests: jnp.ndarray
    frame_cache_hits: jnp.ndarray
    frame_cache_misses: jnp.ndarray
    frame_cache_fallbacks: jnp.ndarray
    query_cache_hits: jnp.ndarray
    query_cache_misses: jnp.ndarray
    query_cache_fallbacks: jnp.ndarray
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
    historical_multi_root_solver_invocations: jnp.ndarray
    historical_roots_evaluated: jnp.ndarray
    decision_choice_attempts: jnp.ndarray
    immediately_inconsistent_choices: jnp.ndarray
    completed_residuals: jnp.ndarray
    retained_interpretations: jnp.ndarray
    completed_state_reuses: jnp.ndarray
    cache_misses: jnp.ndarray
    cache_fallbacks: jnp.ndarray
    search_decision_mask: jnp.ndarray
    per_decision_choice_attempts: jnp.ndarray
    per_decision_feasible_children: jnp.ndarray
    per_decision_contradictory_children: jnp.ndarray
    per_decision_completed_residuals: jnp.ndarray
    search_counter_overflow: jnp.ndarray
    per_decision_counter_overflow: jnp.ndarray


@struct.dataclass
class MultiRootExactSummary:
    """Minimal exact outcomes for every compiled semantic root.

    This is the only exact-solver surface consumed by the Mistaken Action
    fixed point. It deliberately has no output-contribution or
    public-result fields: one row answers only whether the accepted action at
    that historical root is satisfiable and universally violating.

    Attributes:
        root_valid: Roots included in the fused exact evaluation.
        satisfiable: Whether each root has at least one feasible physical world.
        universal_final_violation: Whether every feasible world finally violates.
        universal_rule_violation_mask: Rule rows violating in every feasible
            world for each root.
        within_capacity: Whether every root-local semantic working set fit.
        knowledge_work: Exact knowledge/cache work performed across all roots.
    """

    root_valid: jnp.ndarray
    satisfiable: jnp.ndarray
    universal_final_violation: jnp.ndarray
    universal_rule_violation_mask: jnp.ndarray
    within_capacity: jnp.ndarray
    knowledge_work: KnowledgeWorkCounts


@struct.dataclass
class DepthFirstSearchState:
    """Fixed-shape continuation state for one sequential exact DFS.

    Attributes:
        active: Whether the search has unfinished work.
        depth: Current Decision depth.
        decision_domains: Propagated finite domains at the current depth.
        guard_status: Propagated Guard status at the current depth.
        consistent: Whether the current state remains feasible.
        cursor: Next value position for each Decision depth.
        trail_domain: Restorable parent domain at each Decision depth.
        choice_attempt_count: Candidate Decision values attempted.
        immediately_inconsistent_choice_count: Choices rejected by propagation.
        completed_residual_count: Search leaves handed to the residual reducer.
        decision_choice_attempt_count: Attempts attributed to each Decision.
        decision_feasible_child_count: Consistent children per Decision.
        decision_contradictory_child_count: Rejected children per Decision.
        decision_completed_residual_count: Leaves below each Decision.
        counter_overflow: Whether a scalar traversal counter saturated.
        decision_counter_overflow: Per-Decision saturation flags for the four
            ledger counters.
    """

    active: jnp.ndarray
    depth: jnp.ndarray
    decision_domains: jnp.ndarray
    guard_status: jnp.ndarray
    consistent: jnp.ndarray
    cursor: jnp.ndarray
    trail_domain: jnp.ndarray
    choice_attempt_count: jnp.ndarray
    immediately_inconsistent_choice_count: jnp.ndarray
    completed_residual_count: jnp.ndarray
    decision_choice_attempt_count: jnp.ndarray
    decision_feasible_child_count: jnp.ndarray
    decision_contradictory_child_count: jnp.ndarray
    decision_completed_residual_count: jnp.ndarray
    counter_overflow: jnp.ndarray
    decision_counter_overflow: jnp.ndarray


@struct.dataclass
class FrameSolution:
    """Exact feasible identity edges for one Knowledge Frame.

    Attributes:
        satisfiable: Whether the frame has at least one complete assignment.
        card_valid: Stable Cards represented in the selected frame.
        identity_domains: Identity edges belonging to complete assignments.
        matching_requests: Base and eligible-edge feasibility answers requested.
        complete_matching_traversals: Complete augmenting traversals executed.
        exact_reused_results: Edge answers derived from shared exact reachability.
        supported_edges: Eligible card/identity edges retained.
        avoided_duplicate_work: Full edge-forcing traversals avoided.
    """

    satisfiable: jnp.ndarray
    card_valid: jnp.ndarray
    identity_domains: jnp.ndarray
    matching_requests: jnp.ndarray
    complete_matching_traversals: jnp.ndarray
    exact_reused_results: jnp.ndarray
    supported_edges: jnp.ndarray
    avoided_duplicate_work: jnp.ndarray


@struct.dataclass
class ExactSolveResult:
    """Fixed-shape aggregate of independent action-local exact searches.

    Attributes:
        satisfiable: Whether at least one independently verified interpretation
            was retained.
        retained_interpretation_count: Saturating diagnostic count of verified
            interpretations consumed by the reducers.
        rule_follow_mask: Per-rule actions supported by every interpretation.
        rule_violation_mask: Per-rule actions supported by any interpretation.
        final_follow_mask: Hierarchy-resolved universal follow actions.
        final_violation_mask: Hierarchy-resolved existential violations.
        output_active: Union of action-local universal output rows.
        output_identity_mask: Feasible identity support for active output rows.
        supported_output_active: Output rows active in an action-local solve.
        supported_output_identity_mask: Feasible identity support across all
            interpretations that activate each supported output row.
        action_local_solver_invocation_count: Action-local exact searches
            combined into this result.
        decision_count: Number of finite decisions represented by the solve.
        propagation_count: Saturating diagnostic propagation-work count.
        scheduler: Exact search and cache work measurements.
    """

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
    scheduler: "SchedulerDiagnostics"


@struct.dataclass
class SchedulerDiagnostics:
    """Honest measurements emitted by the exact search.

    Attributes:
        completed_branch_count: Residual branches solved completely.
        reused_residual_count: Completed residuals reused by later routes.
        distinct_guard_reuse_count: New route guards retained after reuse.
        cache_miss_count: Residuals absent from the completed-state index.
        cache_fallback_count: Exact recomputations caused by disabled/full index.
        knowledge_frame_solve_requests: Complete frame answers requested.
        knowledge_frame_cache_hits: Complete exact frame-key hits.
        knowledge_frame_cache_misses: Complete exact frame-key misses.
        knowledge_frame_cache_fallbacks: Disabled/full frame-cache solves.
        knowledge_query_cache_hits: Complete exact query-key hits.
        knowledge_query_cache_misses: Complete exact query-key misses.
        knowledge_query_cache_fallbacks: Disabled/full query-cache solves.
        cardinality_passes_avoided: Fixed-point passes skipped by reuse.
        cardinality_propagation_passes: Fixed-point passes actually executed.
        matching_requests: Base and edge copy-feasibility answers requested.
        complete_matching_traversals: Complete augmenting traversals executed.
        exact_matching_reused_results: Edge answers from shared reachability.
        supported_identity_edges: Card/identity edges with complete witnesses.
        matching_avoided_duplicate_work: Full edge traversals avoided.
        search_decision_mask: Decisions traversed after relevance slicing.
        choice_attempt_count: Candidate Decision values attempted.
        immediately_inconsistent_choice_count: Choices rejected by propagation.
        semantic_cell_attempt_count: Maximal physical semantic cells considered.
        semantic_cell_verified_count: Cells surviving exact physical checks.
        decision_choice_attempt_count: Attempts attributed to each Decision.
        decision_feasible_child_count: Consistent children per Decision.
        decision_contradictory_child_count: Rejected children per Decision.
        decision_completed_residual_count: Completed leaves below each Decision.
        counter_overflow: Whether any scalar search counter saturated.
        decision_counter_overflow: Per-Decision saturation flags for ledger
            counters in attempt, feasible, contradictory, residual order.
    """

    completed_branch_count: jnp.ndarray
    reused_residual_count: jnp.ndarray
    distinct_guard_reuse_count: jnp.ndarray
    cache_miss_count: jnp.ndarray
    cache_fallback_count: jnp.ndarray
    knowledge_frame_solve_requests: jnp.ndarray
    knowledge_frame_cache_hits: jnp.ndarray
    knowledge_frame_cache_misses: jnp.ndarray
    knowledge_frame_cache_fallbacks: jnp.ndarray
    knowledge_query_cache_hits: jnp.ndarray
    knowledge_query_cache_misses: jnp.ndarray
    knowledge_query_cache_fallbacks: jnp.ndarray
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


@struct.dataclass
class ExactSelectedSolveResult:
    """Selected-action aggregate with no profiler or full-action axes.

    Attributes:
        satisfiable: Whether at least one exact interpretation survives.
        retained_interpretation_count: Saturating count of surviving exact
            interpretations.
        rule_follow_mask: Per-classifier Follow facts for the selected action.
        rule_violation_mask: Per-classifier Violation facts for the selected
            action.
        universal_rule_violation_mask: Per-classifier violations established
            in every surviving interpretation.
        final_follow: Hierarchy-resolved Follow classification.
        final_violation: Hierarchy-resolved Violation classification.
        universal_final_violation: Whether every surviving interpretation
            establishes the final Violation classification.
        decision_count: Number of exact-search decisions in the program.
        propagation_count: Saturating count of propagation operations.
        scheduler: Bounded work and cache diagnostics from the exact solve.
    """

    satisfiable: jnp.ndarray
    retained_interpretation_count: jnp.ndarray
    rule_follow_mask: jnp.ndarray
    rule_violation_mask: jnp.ndarray
    universal_rule_violation_mask: jnp.ndarray
    final_follow: jnp.ndarray
    final_violation: jnp.ndarray
    universal_final_violation: jnp.ndarray
    decision_count: jnp.ndarray
    propagation_count: jnp.ndarray
    scheduler: SchedulerDiagnostics


@struct.dataclass
class _ExactSelectedSolveWithOutputs:
    """Internal selected solve plus catalogue-only explanatory rows."""

    selected: ExactSelectedSolveResult
    output_active: jnp.ndarray
    output_identity_mask: jnp.ndarray
    supported_output_active: jnp.ndarray
    supported_output_identity_mask: jnp.ndarray


@struct.dataclass
class _SelectedInterpretationAggregate:
    """Minimal reducer state for one selected Canonical Action."""

    count: jnp.ndarray
    rule_follow: jnp.ndarray
    rule_violation: jnp.ndarray
    universal_rule_violation: jnp.ndarray
    final_follow: jnp.ndarray
    final_violation: jnp.ndarray
    universal_final_violation: jnp.ndarray
    output_active: jnp.ndarray
    output_identity_mask: jnp.ndarray
    supported_output_active: jnp.ndarray


@struct.dataclass
class _MultiRootInterpretationAggregate:
    """Universal reducers for one fused semantic-root batch."""

    count: jnp.ndarray
    universal_rule_violation: jnp.ndarray
    universal_final_violation: jnp.ndarray
