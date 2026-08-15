"""Solve one canonical action-local plan through the exact traversal.

Selected solving narrows the shared guarded plan to one authority-legal
action, schedules relevant decision residuals, and folds verified Semantic
Cells to a Follow/Violation pair. Physical traversal and activation remain in
their canonical owners; only the profiler owns completed-residual reuse and
rich explanatory evidence.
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
    ProfiledCompletedStateIndex,
    empty_profiled_completed_state_index,
    empty_knowledge_work_cache,
)
from .decisions import (
    run_profiled_decision_search,
    run_selected_decision_search,
    relevant_decisions_for_action,
)
from .decision_order import (
    canonical_decision_keys,
    derived_knowledge_query_decisions,
)
from .fold import (
    ProfiledWorldFold,
    SelectedWorldFold,
    empty_profiled_world_fold,
    empty_selected_world_fold,
    fold_profiled_semantic_cell,
    fold_selected_semantic_cell,
    merge_profiled_world_fold,
)
from .semantic_cells import (
    compile_profiled_semantic_partition,
    compile_selected_semantic_partition,
    traverse_semantic_cells,
)
from .state import SolverState, restore_solver_state
from .work import (
    KnowledgeWorkCounts,
    SchedulerDiagnostics,
    knowledge_work_counts,
    saturating_add_count,
)


@struct.dataclass
class ProfiledActionSolve:
    """Profiler-only rich result retained from one candidate solve."""

    retained_interpretation_count: jnp.ndarray
    rule_follow_mask: jnp.ndarray
    rule_violation_mask: jnp.ndarray
    final_follow: jnp.ndarray
    final_violation: jnp.ndarray
    scheduler: SchedulerDiagnostics


@struct.dataclass
class HistoricalActionSolve:
    """Narrow proof retained for one accepted historical action."""

    satisfiable: jnp.ndarray
    retained_interpretation_count: jnp.ndarray
    universal_rule_violation_mask: jnp.ndarray
    universal_final_violation: jnp.ndarray
    work: KnowledgeWorkCounts


def _compute_profiled_leaf_contribution(
    state: SolverState,
    aggregate: ProfiledWorldFold,
    work: KnowledgeWorkCache,
    *,
    plan: ActionLocalPlan,
    frame_id: jnp.ndarray,
    semantic_partition,
    selected_action_id: jnp.ndarray,
) -> tuple[ProfiledWorldFold, KnowledgeWorkCache]:
    """Solve one propagated residual into the profiler evidence reducer."""

    def retain_verified(
        physical_identity_domains: jnp.ndarray,
        value: ProfiledWorldFold,
    ) -> ProfiledWorldFold:
        """Fold one verified cell into the profiler evidence collector."""
        return fold_profiled_semantic_cell(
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


def _retain_profiled_leaf(
    state: SolverState,
    value: tuple[ProfiledWorldFold, ProfiledCompletedStateIndex],
    *,
    plan: ActionLocalPlan,
    selected_relevant: jnp.ndarray,
    empty: ProfiledWorldFold,
    frame_id: jnp.ndarray,
    semantic_partition,
    selected_action_id: jnp.ndarray,
) -> tuple[ProfiledWorldFold, ProfiledCompletedStateIndex]:
    """Reuse or completely solve one profiler candidate residual."""
    aggregate, index = value
    solved = state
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
        current: tuple[ProfiledWorldFold, ProfiledCompletedStateIndex],
        *,
        state_hit: jnp.ndarray,
        store_state: jnp.ndarray,
        state_id: jnp.ndarray,
        route_row: jnp.ndarray,
    ) -> tuple[ProfiledWorldFold, ProfiledCompletedStateIndex]:
        """Solve and optionally cache one previously unseen residual."""

        current_aggregate, current_index = current
        contribution, knowledge_work = _compute_profiled_leaf_contribution(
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
            stored: ProfiledCompletedStateIndex,
        ) -> ProfiledCompletedStateIndex:
            """Publish a complete residual contribution and its route key."""

            stored = _store_profiled_contribution(stored, state_id, contribution)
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
            merge_profiled_world_fold(current_aggregate, contribution),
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
        current: tuple[ProfiledWorldFold, ProfiledCompletedStateIndex],
    ) -> tuple[ProfiledWorldFold, ProfiledCompletedStateIndex]:
        """Skip a route already represented by the profiler aggregate."""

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
        current: tuple[ProfiledWorldFold, ProfiledCompletedStateIndex],
    ) -> tuple[ProfiledWorldFold, ProfiledCompletedStateIndex]:
        """Reuse a cached residual through a distinct guard route."""

        current_aggregate, current_index = current
        contribution = _profiled_contribution_row(current_index, matched_state_id)
        return (
            merge_profiled_world_fold(current_aggregate, contribution),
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


def _profiled_contribution_row(
    index: ProfiledCompletedStateIndex,
    row: jnp.ndarray,
) -> ProfiledWorldFold:
    """Return the profiler contribution owned by one completed state.

    Args:
        index: Profiler candidate completed-state index.
        row: Exactly matched completed-state row.

    Returns:
        The fully reduced exact contribution stored for the row.
    """

    return jax.tree.map(lambda value: value[row], index.contribution)


def _store_profiled_contribution(
    index: ProfiledCompletedStateIndex,
    row: jnp.ndarray,
    contribution: ProfiledWorldFold,
) -> ProfiledCompletedStateIndex:
    """Store one fully computed profiler contribution in a fixed state row.

    Args:
        index: Profiler candidate completed-state index under construction.
        row: State row that owns the contribution.
        contribution: Fully solved profiler evidence reducer state.

    Returns:
        The index with the profiler contribution row replaced.
    """

    return index.replace(
        contribution=jax.tree.map(
            lambda values, value: values.at[row].set(value),
            index.contribution,
            contribution,
        )
    )


def _enumerate_profiled_action_plan(
    plan: ActionLocalPlan,
    *,
    frame_id: jnp.ndarray,
    selected_action_id: jnp.ndarray,
    merge_cache_capacity: int = DEFAULT_COMPLETED_STATE_CAPACITY,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
) -> tuple[ProfiledActionSolve, ProfiledWorldFold, KnowledgeWorkCache]:
    """Enumerate one profiler candidate with bounded completed-state reuse.

    Args:
        plan: Compiled Guarded Temporal Constraint Plan.
        frame_id: Knowledge Frame verified by each residual solve.
        selected_action_id: Canonical Action classified by the reducers.
        merge_cache_capacity: Completed-state, contribution, and route rows.
        knowledge_cache_capacity: Rows in each request-local exact knowledge
            store. Zero disables reuse; fullness continues exact recomputation.

    Returns:
        The exact fixed-shape profiler aggregate and updated shared
        exact-knowledge work.
    """
    selected_relevant = relevant_decisions_for_action(
        plan, selected_action_id, frame_id
    )
    search_mask = (
        plan.decisions.valid
        & selected_relevant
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

    decision_ids = jnp.lexsort(
        (
            masked(decision_key),
            masked(kind_key),
            masked(card_key),
            masked(rule_key),
            masked(event_key),
            masked(domain_width),
        )
    )
    search_decision_count = jnp.sum(search_mask, dtype=jnp.int32)
    root = restore_solver_state(plan, plan.decisions.domain_mask)
    semantic_partition = compile_profiled_semantic_partition(
        plan, selected_action_id
    )
    output_capacity = plan.output_contributions.valid.size
    empty = empty_profiled_world_fold(output_capacity)

    empty_index = empty_profiled_completed_state_index(
        plan,
        capacity=merge_cache_capacity,
        output_capacity=output_capacity,
        knowledge_cache_capacity=knowledge_cache_capacity,
    )
    (aggregate, completed_index), scheduler = run_profiled_decision_search(
        plan,
        root=root,
        decision_ids=decision_ids,
        search_decision_count=search_decision_count,
        aggregate=(empty, empty_index),
        retain_leaf=lambda state, value: _retain_profiled_leaf(
            state,
            value,
            plan=plan,
            selected_relevant=selected_relevant,
            empty=empty,
            frame_id=frame_id,
            semantic_partition=semantic_partition,
            selected_action_id=selected_action_id,
        ),
        reverse_values=False,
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
    result = ProfiledActionSolve(
        retained_interpretation_count=aggregate.count,
        rule_follow_mask=aggregate.rule_follow,
        rule_violation_mask=aggregate.rule_violation,
        final_follow=aggregate.final_follow,
        final_violation=aggregate.final_violation,
        scheduler=scheduler,
    )
    return result, aggregate, completed_index.knowledge_work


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
    ProfiledActionSolve,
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
    exact, aggregate, work = _enumerate_profiled_action_plan(
        selected_plan,
        frame_id=frame_id,
        selected_action_id=selected_action_id,
        merge_cache_capacity=merge_cache_capacity,
        knowledge_cache_capacity=knowledge_cache_capacity,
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


def _enumerate_narrow_action(
    plan: ActionLocalPlan,
    *,
    frame_id: jnp.ndarray,
    selected_action_id: jnp.ndarray,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
) -> tuple[SelectedWorldFold, KnowledgeWorkCounts]:
    """Run the diagnostics-free exact collector for one accepted action.

    Args:
        plan: Scalar-action compacted executable plan.
        frame_id: Exact observer-relative Knowledge Frame.
        selected_action_id: Accepted Canonical Action ID.
        knowledge_cache_capacity: Correctness-neutral exact frame cache rows.

    Returns:
        Narrow hierarchy fold and scalar exact-knowledge work.
    """

    selected_relevant = relevant_decisions_for_action(
        plan, selected_action_id, frame_id
    )
    search_mask = (
        plan.decisions.valid
        & selected_relevant
        & ~derived_knowledge_query_decisions(plan)
    )
    domain_width = lax.population_count(plan.decisions.domain_mask).astype(jnp.int32)
    event_key, rule_key, card_key, kind_key, decision_key = canonical_decision_keys(
        plan
    )
    sentinel = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)

    def masked(key):
        """Sort irrelevant Decision rows after every retained row."""

        return jnp.where(search_mask, key, sentinel)

    decision_ids = jnp.lexsort(
        (
            masked(decision_key),
            masked(kind_key),
            masked(card_key),
            masked(rule_key),
            masked(event_key),
            masked(domain_width),
        )
    )
    search_decision_count = jnp.sum(search_mask, dtype=jnp.int32)
    root = restore_solver_state(plan, plan.decisions.domain_mask)
    partition = compile_selected_semantic_partition(plan, selected_action_id)
    empty = empty_selected_world_fold()
    initial_work = empty_knowledge_work_cache(
        plan, capacity=knowledge_cache_capacity
    )

    def retain_leaf(
        state: SolverState,
        value: tuple[SelectedWorldFold, KnowledgeWorkCache],
    ) -> tuple[SelectedWorldFold, KnowledgeWorkCache]:
        """Solve physical cells once and retain only selected hierarchy truth."""

        aggregate, work = value

        def retain_verified(
            physical_identity_domains: jnp.ndarray,
            current: SelectedWorldFold,
        ) -> SelectedWorldFold:
            return fold_selected_semantic_cell(
                current,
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
            partition,
            aggregate,
            work,
            retain_verified,
        )

    aggregate, work = run_selected_decision_search(
        plan,
        root=root,
        decision_ids=decision_ids,
        search_decision_count=search_decision_count,
        aggregate=(empty, initial_work),
        retain_leaf=retain_leaf,
        reverse_values=False,
    )
    return aggregate, knowledge_work_counts(work).replace(
        retained_interpretations=aggregate.count
    )


@partial(
    jax.jit,
    static_argnames=(
        "license_row_capacity",
        "physical_predicate_width",
        "knowledge_cache_capacity",
    ),
)
def solve_historical_action_plan(
    plan: ActionLocalPlan,
    *,
    frame_id: jnp.ndarray,
    root_boundary: jnp.ndarray,
    selected_action_id: jnp.ndarray,
    disabled_sources: jnp.ndarray,
    license_row_capacity: int,
    physical_predicate_width: int,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
) -> tuple[HistoricalActionSolve, jnp.ndarray]:
    """Return one accepted historical action's narrow exact proof."""

    if knowledge_cache_capacity < 0:
        raise ValueError("knowledge cache capacity must be non-negative")
    selected_plan, within_capacity = _prepare_action_plan(
        plan,
        root_boundary=root_boundary,
        selected_action_id=selected_action_id,
        disabled_sources=disabled_sources,
        license_row_capacity=license_row_capacity,
        physical_predicate_width=physical_predicate_width,
    )
    aggregate, work = _enumerate_narrow_action(
        selected_plan,
        frame_id=frame_id,
        selected_action_id=selected_action_id,
        knowledge_cache_capacity=knowledge_cache_capacity,
    )
    return HistoricalActionSolve(
        satisfiable=aggregate.count > 0,
        retained_interpretation_count=aggregate.count,
        universal_rule_violation_mask=aggregate.universal_rule_violation,
        universal_final_violation=aggregate.universal_final_violation,
        work=work,
    ), within_capacity


@partial(
    jax.jit,
    static_argnames=(
        "license_row_capacity",
        "physical_predicate_width",
        "knowledge_cache_capacity",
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
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return only hierarchy Booleans from one concrete selected solve."""

    if knowledge_cache_capacity < 0:
        raise ValueError("knowledge cache capacity must be non-negative")
    selected_plan, _ = _prepare_action_plan(
        plan,
        root_boundary=root_boundary,
        selected_action_id=selected_action_id,
        disabled_sources=disabled_sources,
        license_row_capacity=license_row_capacity,
        physical_predicate_width=physical_predicate_width,
    )
    aggregate, _ = _enumerate_narrow_action(
        selected_plan,
        frame_id=frame_id,
        selected_action_id=selected_action_id,
        knowledge_cache_capacity=knowledge_cache_capacity,
    )
    valid = aggregate.count > 0
    return valid & aggregate.final_follow, valid & aggregate.final_violation
