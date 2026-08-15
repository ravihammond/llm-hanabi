"""Collect one selected action from the canonical exact traversal.

Selected solving narrows the shared guarded program to one authority-legal
action, schedules relevant decision residuals, and folds verified Semantic
Cells to a Follow/Violation pair. Physical traversal and activation remain in
their canonical owners; this module retains only selected-width aggregation
and completed-residual reuse.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from jax import lax

from ..replay.limits import (
    MAX_ACTIONS,
    MAX_TRANSITIONS,
)
from .action_licenses import compact_action_licenses
from .hierarchy import reduce_hierarchy
from .vocabulary import NUM_CLASSIFIERS
from .executable import GuardedTemporalConstraintProgram

from .cache import (
    DEFAULT_COMPLETED_STATE_CAPACITY,
    DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
)

from .activation import interpretation_reducers
from .cache import (
    KnowledgeWorkCache,
    SelectedCompletedStateIndex,
    _empty_selected_completed_state_index,
)
from .decisions import (
    _run_sequential_decision_search,
    _selected_relevant_decisions,
)
from .decision_order import (
    canonical_decision_keys,
    derived_knowledge_query_decisions,
)
from .knowledge import (
    _solve_knowledge_queries_cached,
)
from .relations import compile_exact_static_plan
from .results import (
    ExactSelectedSolveResult,
    _ExactSelectedSolveWithOutputs,
    _SelectedInterpretationAggregate,
)
from .semantic_cells import (
    _compile_exact_semantic_program,
    stream_exact_semantic_cells,
)
from .state import SolverState, _restore_solver_state
from .work import saturating_add_count


def _compute_selected_leaf_contribution(
    state: SolverState,
    aggregate: _SelectedInterpretationAggregate,
    work: KnowledgeWorkCache,
    *,
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    semantic_program,
    selected_action_id: jnp.ndarray,
    collect_outputs: bool,
    static_plan,
) -> tuple[_SelectedInterpretationAggregate, KnowledgeWorkCache]:
    """Solve one propagated residual into selected-action reducers."""
    safe_selected_action = jnp.clip(selected_action_id, 0, MAX_ACTIONS - 1)

    def retain_verified(
        physical_identity_domains: jnp.ndarray,
        value: _SelectedInterpretationAggregate,
    ) -> _SelectedInterpretationAggregate:
        """Fold one verified cell into the selected-action collector."""

        (
            catalogue_rule_follow,
            catalogue_rule_violation,
            _,
            retained_output_active,
            retained_output_identity_mask,
        ) = interpretation_reducers(
            program,
            frame_id,
            state,
            physical_identity_domains,
            static_plan=static_plan,
            selected_action_id=selected_action_id,
        )
        rule_follow = catalogue_rule_follow[:, safe_selected_action]
        rule_violation = catalogue_rule_violation[:, safe_selected_action]
        if collect_outputs:
            output_active = retained_output_active
            output_identity_mask = retained_output_identity_mask
        else:
            output_active = jnp.zeros((0,), dtype=jnp.bool_)
            output_identity_mask = jnp.zeros((0,), dtype=jnp.uint32)
        hierarchy = reduce_hierarchy(rule_follow, rule_violation)
        first = value.count == 0
        return value.replace(
            count=saturating_add_count(value.count, jnp.int32(1)),
            rule_follow=jnp.where(first, rule_follow, value.rule_follow & rule_follow),
            rule_violation=value.rule_violation | rule_violation,
            universal_rule_violation=jnp.where(
                first,
                rule_violation,
                value.universal_rule_violation & rule_violation,
            ),
            final_follow=jnp.where(
                first, hierarchy.follow, value.final_follow & hierarchy.follow
            ),
            final_violation=value.final_violation | hierarchy.violation,
            universal_final_violation=jnp.where(
                first,
                hierarchy.violation,
                value.universal_final_violation & hierarchy.violation,
            ),
            output_active=jnp.where(
                first, output_active, value.output_active & output_active
            ),
            output_identity_mask=jnp.where(
                first,
                output_identity_mask,
                value.output_identity_mask | output_identity_mask,
            ),
            supported_output_active=jnp.where(
                first,
                output_active,
                value.supported_output_active | output_active,
            ),
        )

    return stream_exact_semantic_cells(
        program,
        frame_id,
        state,
        semantic_program,
        aggregate,
        work,
        retain_verified,
    )


def _retain_selected_leaf(
    state: SolverState,
    value: tuple[_SelectedInterpretationAggregate, SelectedCompletedStateIndex],
    *,
    program: GuardedTemporalConstraintProgram,
    selected_relevant: jnp.ndarray,
    knowledge_queries_enabled: bool,
    empty: _SelectedInterpretationAggregate,
    frame_id: jnp.ndarray,
    semantic_program,
    selected_action_id: jnp.ndarray,
    collect_outputs: bool,
    static_plan,
) -> tuple[_SelectedInterpretationAggregate, SelectedCompletedStateIndex]:
    """Reuse or completely solve one selected-action residual."""
    aggregate, index = value
    if knowledge_queries_enabled:
        solved, knowledge_work = lax.cond(
            program.knowledge_queries.count > 0,
            lambda current: _solve_knowledge_queries_cached(
                program, current[0], current[1]
            ),
            lambda current: current,
            (state, index.knowledge_work),
        )
    else:
        solved, knowledge_work = (state, index.knowledge_work)
    index = index.replace(knowledge_work=knowledge_work)
    residual_domains = jnp.where(
        selected_relevant, solved.decision_domains, program.decisions.domain_mask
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
        current: tuple[_SelectedInterpretationAggregate, SelectedCompletedStateIndex],
        *,
        state_hit: jnp.ndarray,
        store_state: jnp.ndarray,
        state_id: jnp.ndarray,
        route_row: jnp.ndarray,
    ) -> tuple[_SelectedInterpretationAggregate, SelectedCompletedStateIndex]:
        """Solve and optionally cache one previously unseen residual."""

        current_aggregate, current_index = current
        contribution, knowledge_work = _compute_selected_leaf_contribution(
            solved,
            empty,
            current_index.knowledge_work,
            program=program,
            frame_id=frame_id,
            semantic_program=semantic_program,
            selected_action_id=selected_action_id,
            collect_outputs=collect_outputs,
            static_plan=static_plan,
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
            _merge_selected_contribution(current_aggregate, contribution),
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
        current: tuple[_SelectedInterpretationAggregate, SelectedCompletedStateIndex],
    ) -> tuple[_SelectedInterpretationAggregate, SelectedCompletedStateIndex]:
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
        current: tuple[_SelectedInterpretationAggregate, SelectedCompletedStateIndex],
    ) -> tuple[_SelectedInterpretationAggregate, SelectedCompletedStateIndex]:
        """Reuse a cached residual through a distinct guard route."""

        current_aggregate, current_index = current
        contribution = _selected_contribution_row(current_index, matched_state_id)
        return (
            _merge_selected_contribution(current_aggregate, contribution),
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


def _merge_selected_contribution(
    aggregate: _SelectedInterpretationAggregate,
    contribution: _SelectedInterpretationAggregate,
) -> _SelectedInterpretationAggregate:
    """Merge one complete residual through selected-action fixed reducers.

    Args:
        aggregate: Selected-action results accumulated across earlier routes.
        contribution: Fully solved result for one completed residual.

    Returns:
        The aggregate after universal and existential reductions.
    """

    def merge(
        current: _SelectedInterpretationAggregate,
    ) -> _SelectedInterpretationAggregate:
        """Combine one nonempty residual with the selected aggregate."""

        first = current.count == 0
        return current.replace(
            count=saturating_add_count(current.count, contribution.count),
            rule_follow=jnp.where(
                first,
                contribution.rule_follow,
                current.rule_follow & contribution.rule_follow,
            ),
            rule_violation=current.rule_violation | contribution.rule_violation,
            universal_rule_violation=jnp.where(
                first,
                contribution.universal_rule_violation,
                (
                    current.universal_rule_violation
                    & contribution.universal_rule_violation
                ),
            ),
            final_follow=jnp.where(
                first,
                contribution.final_follow,
                current.final_follow & contribution.final_follow,
            ),
            final_violation=current.final_violation | contribution.final_violation,
            universal_final_violation=jnp.where(
                first,
                contribution.universal_final_violation,
                (
                    current.universal_final_violation
                    & contribution.universal_final_violation
                ),
            ),
            output_active=jnp.where(
                first,
                contribution.output_active,
                current.output_active & contribution.output_active,
            ),
            output_identity_mask=jnp.where(
                first,
                contribution.output_identity_mask,
                current.output_identity_mask | contribution.output_identity_mask,
            ),
            supported_output_active=jnp.where(
                first,
                contribution.supported_output_active,
                (
                    current.supported_output_active
                    | contribution.supported_output_active
                ),
            ),
        )

    return lax.cond(
        contribution.count > 0,
        merge,
        lambda current: current,
        aggregate,
    )


def _selected_contribution_row(
    index: SelectedCompletedStateIndex,
    row: jnp.ndarray,
) -> _SelectedInterpretationAggregate:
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
    contribution: _SelectedInterpretationAggregate,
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


def _enumerate_selected_program_with_work(
    program: GuardedTemporalConstraintProgram,
    *,
    frame_id: jnp.ndarray,
    selected_action_id: jnp.ndarray,
    reverse_values: bool,
    most_constrained_first: bool,
    enable_relevance_pruning: bool,
    merge_cache_capacity: int = DEFAULT_COMPLETED_STATE_CAPACITY,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
    knowledge_queries_enabled: bool = True,
    collect_outputs: bool = False,
    initial_knowledge_work: KnowledgeWorkCache | None = None,
) -> tuple[_ExactSelectedSolveWithOutputs, KnowledgeWorkCache]:
    """Enumerate a selected-action slice with bounded completed-state reuse.

    Args:
        program: Compiled Guarded Temporal Constraint Program.
        frame_id: Knowledge Frame verified by each residual solve.
        selected_action_id: Canonical Action classified by the reducers.
        reverse_values: Whether to reverse finite-domain traversal order.
        most_constrained_first: Whether narrower domains are searched first.
        enable_relevance_pruning: Whether proven semantic don't-cares collapse.
        merge_cache_capacity: Completed-state, contribution, and route rows.
        knowledge_cache_capacity: Rows in each request-local exact knowledge
            store. Zero disables reuse; fullness continues exact recomputation.
        knowledge_queries_enabled: Whether exact Knowledge Query rows are part
            of the static program shape.
        collect_outputs: Whether to retain catalogue-only explanatory rows.
        initial_knowledge_work: Optional request-shared exact Knowledge Frame
            cache and counters retained from earlier candidate actions.

    Returns:
        The exact fixed-shape selected-action aggregate and updated shared
        exact-knowledge work.
    """
    selected_relevant = _selected_relevant_decisions(
        program, selected_action_id, frame_id
    )
    search_mask = (
        program.decisions.valid
        & (selected_relevant | ~jnp.asarray(enable_relevance_pruning))
        & ~derived_knowledge_query_decisions(program)
    )
    domain_width = lax.population_count(program.decisions.domain_mask).astype(jnp.int32)
    event_key, rule_key, card_key, kind_key, decision_key = canonical_decision_keys(
        program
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
    root = _restore_solver_state(program, program.decisions.domain_mask)
    semantic_program = _compile_exact_semantic_program(
        program, selected_action_id=selected_action_id
    )
    static_plan = compile_exact_static_plan(program) if collect_outputs else None
    output_capacity = program.output_contributions.valid.size if collect_outputs else 0
    empty = _SelectedInterpretationAggregate(
        count=jnp.asarray(0, dtype=jnp.int32),
        rule_follow=jnp.zeros((NUM_CLASSIFIERS,), dtype=jnp.bool_),
        rule_violation=jnp.zeros((NUM_CLASSIFIERS,), dtype=jnp.bool_),
        universal_rule_violation=jnp.zeros((NUM_CLASSIFIERS,), dtype=jnp.bool_),
        final_follow=jnp.asarray(False),
        final_violation=jnp.asarray(False),
        universal_final_violation=jnp.asarray(False),
        output_active=jnp.zeros((output_capacity,), dtype=jnp.bool_),
        output_identity_mask=jnp.zeros((output_capacity,), dtype=jnp.uint32),
        supported_output_active=jnp.zeros((output_capacity,), dtype=jnp.bool_),
    )

    empty_index = _empty_selected_completed_state_index(
        program,
        capacity=merge_cache_capacity,
        output_capacity=output_capacity,
        knowledge_cache_capacity=knowledge_cache_capacity,
    )
    if initial_knowledge_work is not None:
        empty_index = empty_index.replace(knowledge_work=initial_knowledge_work)

    (aggregate, completed_index), scheduler = _run_sequential_decision_search(
        program,
        root=root,
        decision_ids=decision_ids,
        search_decision_count=search_decision_count,
        aggregate=(empty, empty_index),
        retain_leaf=lambda state, value: _retain_selected_leaf(
            state,
            value,
            program=program,
            selected_relevant=selected_relevant,
            knowledge_queries_enabled=knowledge_queries_enabled,
            empty=empty,
            frame_id=frame_id,
            semantic_program=semantic_program,
            selected_action_id=selected_action_id,
            collect_outputs=collect_outputs,
            static_plan=static_plan,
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
    result = _ExactSelectedSolveWithOutputs(
        selected=ExactSelectedSolveResult(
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
        ),
        output_active=aggregate.output_active,
        output_identity_mask=jnp.where(
            aggregate.output_active, aggregate.output_identity_mask, jnp.uint32(0)
        ),
        supported_output_active=aggregate.supported_output_active,
        supported_output_identity_mask=jnp.where(
            aggregate.supported_output_active,
            aggregate.output_identity_mask,
            jnp.uint32(0),
        ),
    )
    return (result, completed_index.knowledge_work)


def _enumerate_selected_program(
    program: GuardedTemporalConstraintProgram,
    *,
    frame_id: jnp.ndarray,
    selected_action_id: jnp.ndarray,
    reverse_values: bool,
    most_constrained_first: bool,
    enable_relevance_pruning: bool,
    merge_cache_capacity: int = DEFAULT_COMPLETED_STATE_CAPACITY,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
    knowledge_queries_enabled: bool = True,
) -> ExactSelectedSolveResult:
    """Return one selected-action result without exposing reuse storage."""

    result, _ = _enumerate_selected_program_with_work(
        program,
        frame_id=frame_id,
        selected_action_id=selected_action_id,
        reverse_values=reverse_values,
        most_constrained_first=most_constrained_first,
        enable_relevance_pruning=enable_relevance_pruning,
        merge_cache_capacity=merge_cache_capacity,
        knowledge_cache_capacity=knowledge_cache_capacity,
        knowledge_queries_enabled=knowledge_queries_enabled,
    )
    return result.selected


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
def solve_selected_action_plan(
    program: GuardedTemporalConstraintProgram,
    *,
    frame_id: jnp.ndarray,
    root_boundary: jnp.ndarray,
    selected_action_id: jnp.ndarray,
    disabled_source_transitions: jnp.ndarray,
    license_row_capacity: int,
    physical_predicate_width: int,
    reverse_values: bool = False,
    most_constrained_first: bool = True,
    enable_relevance_pruning: bool = True,
    merge_cache_capacity: int = DEFAULT_COMPLETED_STATE_CAPACITY,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
    knowledge_queries_enabled: bool = True,
) -> tuple[ExactSelectedSolveResult, jnp.ndarray]:
    """Solve one root/action slice of the canonical guarded plan.

    Current training and accepted historical actions call this same interface.
    The root coordinate selects Action Licenses and makes only earlier,
    non-retracted convention Sources active. Literal Sources are immutable.

    Args:
        program: Canonical guarded plan containing action-local rule rows.
        frame_id: Observer-relative physical Knowledge Frame for exact solving.
        root_boundary: Exact pre-action Replay Boundary owned by the root.
        selected_action_id: Authority-accepted Canonical Action ID.
        disabled_source_transitions: Monotone Mistaken Action Source mask.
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
    if not 0 < license_row_capacity <= program.action_licenses.valid.size:
        raise ValueError("selected Action License capacity is invalid")
    source_transition = program.sources.source_transition_index.astype(jnp.int32)
    source_in_range = (source_transition >= 0) & (
        source_transition < MAX_TRANSITIONS
    )
    safe_source_transition = jnp.clip(source_transition, 0, MAX_TRANSITIONS - 1)
    source_active = program.sources.literal | (
        source_in_range
        & (source_transition < root_boundary)
        & ~disabled_source_transitions[safe_source_transition]
    )
    program = program.replace(
        sources=program.sources.replace(valid=program.sources.valid & source_active)
    )
    licenses = program.action_licenses
    selected_rows = (
        licenses.valid
        & (licenses.root_boundary == root_boundary)
        & (licenses.action_id == selected_action_id)
    )
    raw_count = jnp.sum(selected_rows, dtype=jnp.int32)
    predicate_width_fits = jnp.all(
        ~selected_rows
        | (licenses.physical_predicate_count <= physical_predicate_width)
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
    selected_program = program.replace(action_licenses=compact)
    return (
        _enumerate_selected_program(
            selected_program,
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
