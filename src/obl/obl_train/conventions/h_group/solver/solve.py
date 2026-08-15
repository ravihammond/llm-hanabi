"""Solve one canonical action-local plan through the exact traversal.

Selected solving narrows the shared guarded plan to one authority-legal
action, schedules relevant decision residuals, and folds verified Semantic
Cells to a Follow/Violation pair. Physical traversal and activation remain in
their canonical owners; this module retains only selected-width aggregation
and completed-residual reuse.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from flax import struct
from jax import lax

from .action_licenses import compact_action_licenses
from .plan import ActionLocalPlan

from .cache import (
    DEFAULT_COMPLETED_STATE_CAPACITY,
    DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
)

from .cache import (
    KnowledgeWorkCache,
    SelectedCompletedStateIndex,
    empty_completed_state_index,
)
from .decisions import (
    run_decision_search,
    relevant_decisions_for_action,
)
from .decision_order import (
    canonical_decision_keys,
    derived_knowledge_query_decisions,
)
from .knowledge import (
    solve_knowledge_queries_cached,
)
from .fold import (
    FeasibleWorldFold,
    empty_feasible_world_fold,
    fold_semantic_cell,
    merge_feasible_world_fold,
)
from .semantic_cells import (
    compile_profiled_semantic_partition,
    compile_selected_semantic_partition,
    traverse_semantic_cells,
)
from .state import SolverState, restore_solver_state
from .work import SchedulerDiagnostics, saturating_add_count


@struct.dataclass
class ExactActionSolve:
    """Exact classification retained for one selected Canonical Action."""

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


def _compute_selected_leaf_contribution(
    state: SolverState,
    aggregate: FeasibleWorldFold,
    work: KnowledgeWorkCache,
    *,
    plan: ActionLocalPlan,
    frame_id: jnp.ndarray,
    semantic_partition,
    selected_action_id: jnp.ndarray,
) -> tuple[FeasibleWorldFold, KnowledgeWorkCache]:
    """Solve one propagated residual into selected-action reducers."""

    def retain_verified(
        physical_identity_domains: jnp.ndarray,
        value: FeasibleWorldFold,
    ) -> FeasibleWorldFold:
        """Fold one verified cell into the selected-action collector."""
        return fold_semantic_cell(
            value,
            plan,
            frame_id,
            state,
            physical_identity_domains,
            selected_action_id,
        )

    return traverse_semantic_cells(
        plan,
        frame_id,
        state,
        semantic_partition,
        aggregate,
        work,
        retain_verified,
    )


def _retain_selected_leaf(
    state: SolverState,
    value: tuple[FeasibleWorldFold, SelectedCompletedStateIndex],
    *,
    plan: ActionLocalPlan,
    selected_relevant: jnp.ndarray,
    knowledge_queries_enabled: bool,
    empty: FeasibleWorldFold,
    frame_id: jnp.ndarray,
    semantic_partition,
    selected_action_id: jnp.ndarray,
) -> tuple[FeasibleWorldFold, SelectedCompletedStateIndex]:
    """Reuse or completely solve one selected-action residual."""
    aggregate, index = value
    if knowledge_queries_enabled:
        solved, knowledge_work = lax.cond(
            plan.knowledge_queries.count > 0,
            lambda current: solve_knowledge_queries_cached(
                plan, current[0], current[1]
            ),
            lambda current: current,
            (state, index.knowledge_work),
        )
    else:
        solved, knowledge_work = (state, index.knowledge_work)
    index = index.replace(knowledge_work=knowledge_work)
    residual_domains = jnp.where(
        selected_relevant, solved.decision_domains, plan.decisions.domain_mask
    )
    weights = jnp.arange(
        1, residual_domains.shape[0] + 1, dtype=jnp.uint32
    ) * jnp.uint32(2654435761)
    residual_hash = jnp.bitwise_xor.reduce(residual_domains * weights)
    index = index.replace(
        completed_branch_count=saturating_add_count(
            index.completed_branch_count, jnp.int32(1)
        )
    )

    def compute(
        current: tuple[FeasibleWorldFold, SelectedCompletedStateIndex],
        *,
        state_hit: jnp.ndarray,
        store_state: jnp.ndarray,
        state_id: jnp.ndarray,
        route_row: jnp.ndarray,
    ) -> tuple[FeasibleWorldFold, SelectedCompletedStateIndex]:
        """Solve and optionally cache one previously unseen residual."""

        current_aggregate, current_index = current
        contribution, knowledge_work = _compute_selected_leaf_contribution(
            solved,
            empty,
            current_index.knowledge_work,
            plan=plan,
            frame_id=frame_id,
            semantic_partition=semantic_partition,
            selected_action_id=selected_action_id,
        )
        current_index = current_index.replace(
            knowledge_work=knowledge_work,
            cache_miss_count=saturating_add_count(
                current_index.cache_miss_count, (~state_hit).astype(jnp.int32)
            ),
            cache_fallback_count=saturating_add_count(
                current_index.cache_fallback_count, (~store_state).astype(jnp.int32)
            ),
        )

        def store(
            stored: SelectedCompletedStateIndex,
        ) -> SelectedCompletedStateIndex:
            """Publish a complete residual contribution and its route key."""

            stored = _store_selected_contribution(stored, state_id, contribution)
            return stored.replace(
                state_valid=stored.state_valid.at[state_id].set(True),
                state_hash=stored.state_hash.at[state_id].set(residual_hash),
                state_decision_domains=stored.state_decision_domains.at[state_id].set(
                    residual_domains
                ),
                route_valid=stored.route_valid.at[route_row].set(True),
                route_state_id=stored.route_state_id.at[route_row].set(state_id),
                route_decision_domains=stored.route_decision_domains.at[route_row].set(
                    solved.decision_domains
                ),
            )

        if current_index.state_valid.shape[0] > 0:
            current_index = lax.cond(
                store_state, store, lambda stored: stored, current_index
            )
        return (
            merge_feasible_world_fold(current_aggregate, contribution),
            current_index,
        )

    if index.state_valid.shape[0] == 0:
        return compute(
            (aggregate, index),
            state_hit=jnp.asarray(False),
            store_state=jnp.asarray(False),
            state_id=jnp.asarray(0, dtype=jnp.int32),
            route_row=jnp.asarray(0, dtype=jnp.int32),
        )
    state_matches = (
        index.state_valid
        & (index.state_hash == residual_hash)
        & jnp.all(index.state_decision_domains == residual_domains[None, :], axis=1)
    )
    state_hit = jnp.any(state_matches)
    matched_state_id = jnp.argmax(state_matches).astype(jnp.int32)
    free_states = ~index.state_valid
    has_state_room = jnp.any(free_states)
    free_state_id = jnp.argmax(free_states).astype(jnp.int32)
    route_matches = (
        index.route_valid
        & (index.route_state_id == matched_state_id)
        & jnp.all(
            index.route_decision_domains == solved.decision_domains[None, :], axis=1
        )
    )
    identical_route = state_hit & jnp.any(route_matches)
    free_routes = ~index.route_valid
    has_route_room = jnp.any(free_routes)
    route_row = jnp.argmax(free_routes).astype(jnp.int32)
    reuse_distinct_guard = state_hit & ~identical_route & has_route_room
    store_state = ~state_hit & has_state_room & has_route_room
    pending_state_id = jnp.where(state_hit, matched_state_id, free_state_id)

    def skip_identical(
        current: tuple[FeasibleWorldFold, SelectedCompletedStateIndex],
    ) -> tuple[FeasibleWorldFold, SelectedCompletedStateIndex]:
        """Skip a route already represented by the selected aggregate."""

        current_aggregate, current_index = current
        return (
            current_aggregate,
            current_index.replace(
                reused_residual_count=saturating_add_count(
                    current_index.reused_residual_count, jnp.int32(1)
                )
            ),
        )

    def replay(
        current: tuple[FeasibleWorldFold, SelectedCompletedStateIndex],
    ) -> tuple[FeasibleWorldFold, SelectedCompletedStateIndex]:
        """Reuse a cached residual through a distinct guard route."""

        current_aggregate, current_index = current
        contribution = _selected_contribution_row(current_index, matched_state_id)
        return (
            merge_feasible_world_fold(current_aggregate, contribution),
            current_index.replace(
                route_valid=current_index.route_valid.at[route_row].set(True),
                route_state_id=current_index.route_state_id.at[route_row].set(
                    matched_state_id
                ),
                route_decision_domains=current_index.route_decision_domains.at[
                    route_row
                ].set(solved.decision_domains),
                reused_residual_count=saturating_add_count(
                    current_index.reused_residual_count, jnp.int32(1)
                ),
                distinct_guard_reuse_count=saturating_add_count(
                    current_index.distinct_guard_reuse_count, jnp.int32(1)
                ),
            ),
        )

    return lax.cond(
        identical_route,
        skip_identical,
        lambda current: lax.cond(
            reuse_distinct_guard,
            replay,
            lambda uncached: compute(
                uncached,
                state_hit=state_hit,
                store_state=store_state,
                state_id=pending_state_id,
                route_row=route_row,
            ),
            current,
        ),
        (aggregate, index),
    )


def _selected_contribution_row(
    index: SelectedCompletedStateIndex,
    row: jnp.ndarray,
) -> FeasibleWorldFold:
    """Return the reduced exact contribution owned by one completed state.

    Args:
        index: Selected-action completed-state index.
        row: Exactly matched completed-state row.

    Returns:
        The fully reduced exact contribution stored for the row.
    """

    return jax.tree.map(lambda value: value[row], index.contribution)


def _store_selected_contribution(
    index: SelectedCompletedStateIndex,
    row: jnp.ndarray,
    contribution: FeasibleWorldFold,
) -> SelectedCompletedStateIndex:
    """Store one fully computed selected contribution in a fixed state row.

    Args:
        index: Selected-action completed-state index under construction.
        row: State row that owns the contribution.
        contribution: Fully solved selected-action reducer state.

    Returns:
        The index with the selected row replaced.
    """

    return index.replace(
        contribution=jax.tree.map(
            lambda values, value: values.at[row].set(value),
            index.contribution,
            contribution,
        )
    )


def _enumerate_action_plan_with_work(
    plan: ActionLocalPlan,
    *,
    frame_id: jnp.ndarray,
    selected_action_id: jnp.ndarray,
    semantic_partition,
    output_capacity: int,
    reverse_values: bool,
    most_constrained_first: bool,
    enable_relevance_pruning: bool,
    merge_cache_capacity: int = DEFAULT_COMPLETED_STATE_CAPACITY,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
    knowledge_queries_enabled: bool = True,
    initial_knowledge_work: KnowledgeWorkCache | None = None,
) -> tuple[ExactActionSolve, FeasibleWorldFold, KnowledgeWorkCache]:
    """Enumerate a selected-action slice with bounded completed-state reuse.

    Args:
        plan: Compiled Guarded Temporal Constraint Plan.
        frame_id: Knowledge Frame verified by each residual solve.
        selected_action_id: Canonical Action classified by the reducers.
        reverse_values: Whether to reverse finite-domain traversal order.
        most_constrained_first: Whether narrower domains are searched first.
        enable_relevance_pruning: Whether proven semantic don't-cares collapse.
        merge_cache_capacity: Completed-state, contribution, and route rows.
        knowledge_cache_capacity: Rows in each request-local exact knowledge
            store. Zero disables reuse; fullness continues exact recomputation.
        knowledge_queries_enabled: Whether exact Knowledge Query rows are part
            of the static plan shape.
        initial_knowledge_work: Optional request-shared exact Knowledge Frame
            cache and counters retained from earlier candidate actions.

    Returns:
        The exact fixed-shape selected-action aggregate and updated shared
        exact-knowledge work.
    """
    selected_relevant = relevant_decisions_for_action(
        plan, selected_action_id, frame_id
    )
    search_mask = (
        plan.decisions.valid
        & (selected_relevant | ~jnp.asarray(enable_relevance_pruning))
        & ~derived_knowledge_query_decisions(plan)
    )
    domain_width = lax.population_count(plan.decisions.domain_mask).astype(jnp.int32)
    event_key, rule_key, card_key, kind_key, decision_key = canonical_decision_keys(
        plan
    )
    sentinel = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)

    def masked(key):
        """Place irrelevant search keys after every relevant coordinate."""

        return jnp.where(search_mask, key, sentinel)

    width_key = jnp.where(
        search_mask & jnp.asarray(most_constrained_first), domain_width, 0
    )
    decision_ids = jnp.lexsort(
        (
            masked(decision_key),
            masked(kind_key),
            masked(card_key),
            masked(rule_key),
            masked(event_key),
            masked(width_key),
        )
    )
    search_decision_count = jnp.sum(search_mask, dtype=jnp.int32)
    root = restore_solver_state(plan, plan.decisions.domain_mask)
    empty = empty_feasible_world_fold(output_capacity)

    empty_index = empty_completed_state_index(
        plan,
        capacity=merge_cache_capacity,
        output_capacity=output_capacity,
        knowledge_cache_capacity=knowledge_cache_capacity,
    )
    if initial_knowledge_work is not None:
        empty_index = empty_index.replace(knowledge_work=initial_knowledge_work)

    (aggregate, completed_index), scheduler = run_decision_search(
        plan,
        root=root,
        decision_ids=decision_ids,
        search_decision_count=search_decision_count,
        aggregate=(empty, empty_index),
        retain_leaf=lambda state, value: _retain_selected_leaf(
            state,
            value,
            plan=plan,
            selected_relevant=selected_relevant,
            knowledge_queries_enabled=knowledge_queries_enabled,
            empty=empty,
            frame_id=frame_id,
            semantic_partition=semantic_partition,
            selected_action_id=selected_action_id,
        ),
        reverse_values=reverse_values,
    )
    scheduler = scheduler.replace(
        completed_branch_count=completed_index.completed_branch_count,
        reused_residual_count=completed_index.reused_residual_count,
        distinct_guard_reuse_count=completed_index.distinct_guard_reuse_count,
        cache_miss_count=completed_index.cache_miss_count,
        cache_fallback_count=completed_index.cache_fallback_count,
        knowledge_frame_solve_requests=completed_index.knowledge_work.frame_solve_requests,
        knowledge_frame_cache_hits=completed_index.knowledge_work.frame_cache_hits,
        knowledge_frame_cache_misses=completed_index.knowledge_work.frame_cache_misses,
        knowledge_frame_cache_fallbacks=completed_index.knowledge_work.frame_cache_fallbacks,
        knowledge_query_cache_hits=completed_index.knowledge_work.query_cache_hits,
        knowledge_query_cache_misses=completed_index.knowledge_work.query_cache_misses,
        knowledge_query_cache_fallbacks=completed_index.knowledge_work.query_cache_fallbacks,
        cardinality_passes_avoided=completed_index.knowledge_work.cardinality_passes_avoided,
        cardinality_propagation_passes=completed_index.knowledge_work.cardinality_propagation_passes,
        matching_requests=completed_index.knowledge_work.matching_requests,
        complete_matching_traversals=completed_index.knowledge_work.complete_matching_traversals,
        exact_matching_reused_results=completed_index.knowledge_work.exact_matching_reused_results,
        supported_identity_edges=completed_index.knowledge_work.supported_identity_edges,
        matching_avoided_duplicate_work=completed_index.knowledge_work.matching_avoided_duplicate_work,
        semantic_cell_attempt_count=completed_index.knowledge_work.semantic_cells_attempted,
        semantic_cell_verified_count=completed_index.knowledge_work.semantic_cells_verified,
        counter_overflow=scheduler.counter_overflow
        | completed_index.knowledge_work.semantic_cell_counter_overflow,
    )
    counter_max = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
    work_per_interpretation = jnp.maximum(search_decision_count, jnp.int32(1))
    propagation_count = jnp.where(
        aggregate.count > counter_max // work_per_interpretation,
        counter_max,
        aggregate.count * work_per_interpretation,
    )
    result = ExactActionSolve(
        satisfiable=aggregate.count > 0,
        retained_interpretation_count=aggregate.count,
        rule_follow_mask=aggregate.rule_follow,
        rule_violation_mask=aggregate.rule_violation,
        universal_rule_violation_mask=aggregate.universal_rule_violation,
        final_follow=aggregate.final_follow,
        final_violation=aggregate.final_violation,
        universal_final_violation=aggregate.universal_final_violation,
        decision_count=search_decision_count,
        propagation_count=propagation_count,
        scheduler=scheduler,
    )
    return result, aggregate, completed_index.knowledge_work


def enumerate_action_plan(
    plan: ActionLocalPlan,
    *,
    frame_id: jnp.ndarray,
    selected_action_id: jnp.ndarray,
    reverse_values: bool,
    most_constrained_first: bool,
    enable_relevance_pruning: bool,
    merge_cache_capacity: int = DEFAULT_COMPLETED_STATE_CAPACITY,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
    knowledge_queries_enabled: bool = True,
) -> ExactActionSolve:
    """Return one selected-action result without exposing reuse storage."""

    result, _, _ = _enumerate_action_plan_with_work(
        plan,
        frame_id=frame_id,
        selected_action_id=selected_action_id,
        semantic_partition=compile_selected_semantic_partition(
            plan, selected_action_id
        ),
        output_capacity=0,
        reverse_values=reverse_values,
        most_constrained_first=most_constrained_first,
        enable_relevance_pruning=enable_relevance_pruning,
        merge_cache_capacity=merge_cache_capacity,
        knowledge_cache_capacity=knowledge_cache_capacity,
        knowledge_queries_enabled=knowledge_queries_enabled,
    )
    return result


def _prepare_action_plan(
    plan: ActionLocalPlan,
    *,
    root_boundary: jnp.ndarray,
    selected_action_id: jnp.ndarray,
    disabled_sources: jnp.ndarray,
    license_row_capacity: int,
    physical_predicate_width: int,
) -> tuple[ActionLocalPlan, jnp.ndarray]:
    """Activate Sources and compact one action's exact license rows."""

    if not 0 < license_row_capacity <= plan.action_licenses.valid.size:
        raise ValueError("selected Action License capacity is invalid")
    if disabled_sources.shape != plan.sources.valid.shape:
        raise ValueError("disabled Source mask must match the canonical Source axis")
    source_transition = plan.sources.source_transition_index.astype(jnp.int32)
    source_active = plan.sources.literal | (
        (source_transition >= 0)
        & (source_transition < root_boundary)
        & ~disabled_sources
    )
    plan = plan.replace(
        sources=plan.sources.replace(valid=plan.sources.valid & source_active)
    )
    licenses = plan.action_licenses
    selected_rows = (
        licenses.valid
        & (licenses.root_boundary == root_boundary)
        & (licenses.action_id == selected_action_id)
    )
    raw_count = jnp.sum(selected_rows, dtype=jnp.int32)
    predicate_width_fits = jnp.all(
        ~selected_rows | (licenses.physical_predicate_count <= physical_predicate_width)
    )
    compact = compact_action_licenses(
        licenses,
        selected_rows,
        capacity=license_row_capacity,
        physical_predicate_width=physical_predicate_width,
    )
    within_capacity = (
        (raw_count <= license_row_capacity)
        & predicate_width_fits
        & (compact.count <= compact.valid.size)
    )
    return plan.replace(action_licenses=compact), within_capacity


@partial(
    jax.jit,
    static_argnames=(
        "license_row_capacity",
        "physical_predicate_width",
        "merge_cache_capacity",
        "knowledge_cache_capacity",
    ),
)
def solve_profiled_action_plan(
    plan: ActionLocalPlan,
    *,
    frame_id: jnp.ndarray,
    root_boundary: jnp.ndarray,
    selected_action_id: jnp.ndarray,
    disabled_sources: jnp.ndarray,
    license_row_capacity: int,
    physical_predicate_width: int,
    merge_cache_capacity: int = DEFAULT_COMPLETED_STATE_CAPACITY,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
) -> tuple[
    ExactActionSolve,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    KnowledgeWorkCache,
    jnp.ndarray,
]:
    """Solve one profiler candidate while retaining its same-solve evidence."""

    if merge_cache_capacity < 0 or knowledge_cache_capacity < 0:
        raise ValueError("performance cache capacities must be non-negative")
    selected_plan, within_capacity = _prepare_action_plan(
        plan,
        root_boundary=root_boundary,
        selected_action_id=selected_action_id,
        disabled_sources=disabled_sources,
        license_row_capacity=license_row_capacity,
        physical_predicate_width=physical_predicate_width,
    )
    exact, aggregate, work = _enumerate_action_plan_with_work(
        selected_plan,
        frame_id=frame_id,
        selected_action_id=selected_action_id,
        semantic_partition=compile_profiled_semantic_partition(
            selected_plan, selected_action_id
        ),
        output_capacity=selected_plan.output_contributions.valid.size,
        reverse_values=False,
        most_constrained_first=True,
        enable_relevance_pruning=True,
        merge_cache_capacity=merge_cache_capacity,
        knowledge_cache_capacity=knowledge_cache_capacity,
        knowledge_queries_enabled=False,
    )
    return (
        exact,
        aggregate.output_active,
        jnp.where(
            aggregate.output_active,
            aggregate.output_identity_mask,
            jnp.uint32(0),
        ),
        aggregate.supported_output_active,
        jnp.where(
            aggregate.supported_output_active,
            aggregate.output_identity_mask,
            jnp.uint32(0),
        ),
        work,
        within_capacity,
    )


@partial(
    jax.jit,
    static_argnames=(
        "license_row_capacity",
        "physical_predicate_width",
        "merge_cache_capacity",
        "knowledge_cache_capacity",
        "knowledge_queries_enabled",
    ),
)
def solve_action_plan(
    plan: ActionLocalPlan,
    *,
    frame_id: jnp.ndarray,
    root_boundary: jnp.ndarray,
    selected_action_id: jnp.ndarray,
    disabled_sources: jnp.ndarray,
    license_row_capacity: int,
    physical_predicate_width: int,
    reverse_values: bool = False,
    most_constrained_first: bool = True,
    enable_relevance_pruning: bool = True,
    merge_cache_capacity: int = DEFAULT_COMPLETED_STATE_CAPACITY,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
    knowledge_queries_enabled: bool = True,
) -> tuple[ExactActionSolve, jnp.ndarray]:
    """Solve one root/action slice of the canonical guarded plan.

    Current training and accepted historical actions call this same interface.
    The root coordinate selects Action Licenses and makes only earlier,
    non-retracted convention Sources active. Literal Sources are immutable.

    Args:
        plan: Canonical guarded plan containing action-local rule rows.
        frame_id: Observer-relative physical Knowledge Frame for exact solving.
        root_boundary: Exact pre-action Replay Boundary owned by the root.
        selected_action_id: Authority-accepted Canonical Action ID.
        disabled_sources: Monotone canonical Source-row mask.
        license_row_capacity: Static selected-action license bound.
        physical_predicate_width: Static predicates retained per license.
        reverse_values: Whether finite values are traversed in reverse.
        most_constrained_first: Whether narrower domains sort first.
        enable_relevance_pruning: Whether semantic don't-cares collapse.
        merge_cache_capacity: Correctness-neutral completed-state cache rows.
        knowledge_cache_capacity: Correctness-neutral knowledge cache rows.
        knowledge_queries_enabled: Whether exact Knowledge Queries run.

    Returns:
        The exact selected result and whether every selected row fit.
    """

    if merge_cache_capacity < 0 or knowledge_cache_capacity < 0:
        raise ValueError("performance cache capacities must be non-negative")
    selected_plan, within_capacity = _prepare_action_plan(
        plan,
        root_boundary=root_boundary,
        selected_action_id=selected_action_id,
        disabled_sources=disabled_sources,
        license_row_capacity=license_row_capacity,
        physical_predicate_width=physical_predicate_width,
    )
    return (
        enumerate_action_plan(
            selected_plan,
            frame_id=frame_id,
            selected_action_id=selected_action_id,
            reverse_values=reverse_values,
            most_constrained_first=most_constrained_first,
            enable_relevance_pruning=enable_relevance_pruning,
            merge_cache_capacity=merge_cache_capacity,
            knowledge_cache_capacity=knowledge_cache_capacity,
            knowledge_queries_enabled=knowledge_queries_enabled,
        ),
        within_capacity,
    )


@partial(
    jax.jit,
    static_argnames=(
        "license_row_capacity",
        "physical_predicate_width",
        "merge_cache_capacity",
        "knowledge_cache_capacity",
        "knowledge_queries_enabled",
    ),
)
def classify_action_plan(
    plan: ActionLocalPlan,
    *,
    frame_id: jnp.ndarray,
    root_boundary: jnp.ndarray,
    selected_action_id: jnp.ndarray,
    disabled_sources: jnp.ndarray,
    license_row_capacity: int,
    physical_predicate_width: int,
    merge_cache_capacity: int = DEFAULT_COMPLETED_STATE_CAPACITY,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
    knowledge_queries_enabled: bool = True,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return only hierarchy Booleans from one concrete selected solve."""

    exact, _ = solve_action_plan(
        plan,
        frame_id=frame_id,
        root_boundary=root_boundary,
        selected_action_id=selected_action_id,
        disabled_sources=disabled_sources,
        license_row_capacity=license_row_capacity,
        physical_predicate_width=physical_predicate_width,
        merge_cache_capacity=merge_cache_capacity,
        knowledge_cache_capacity=knowledge_cache_capacity,
        knowledge_queries_enabled=knowledge_queries_enabled,
    )
    return exact.final_follow, exact.final_violation
