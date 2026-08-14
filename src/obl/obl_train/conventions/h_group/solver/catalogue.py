"""Expose the retained exact-solving entry points for H-Group workflows.

Selected-action, profiler-catalogue, and historical multi-root callers share
the same compiled program and exact kernels. This module bounds only their
collection and final result projection; it does not define rule semantics.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from jax import lax

from ..replay.limits import (
    MAX_ACTIONS,
    MAX_TRANSITIONS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from ..rules.meaning import NUM_CLASSIFIERS
from .executable import GuardedTemporalConstraintProgram

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
from .cache import (
    DEFAULT_COMPLETED_STATE_CAPACITY,
    DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
)

_COPY_SLOT_IDENTITIES = jnp.asarray(
    [
        identity
        for identity, count in enumerate(STANDARD_IDENTITY_COPY_COUNTS)
        for _ in range(count)
    ],
    dtype=jnp.int8,
)

from .cache import KnowledgeWorkCache, empty_knowledge_work_cache
from .historical import _enumerate_multi_root_program, _program_without_disabled_sources
from .results import ExactSelectedSolveResult, ExactSolveResult, MultiRootExactSummary
from .selected import _enumerate_selected_program, _enumerate_selected_program_with_work
from .work import (
    _add_scheduler_diagnostics,
    _empty_scheduler_diagnostics,
    saturating_add_with_overflow,
)


@partial(
    jax.jit,
    static_argnames=(
        "merge_cache_capacity",
        "knowledge_cache_capacity",
    ),
)
def solve_exact_catalogue_program(
    program: GuardedTemporalConstraintProgram,
    *,
    frame_id: jnp.ndarray,
    legal_action_mask: jnp.ndarray | None = None,
    reverse_values: bool = False,
    most_constrained_first: bool = True,
    enable_relevance_pruning: bool = True,
    merge_cache_capacity: int = DEFAULT_COMPLETED_STATE_CAPACITY,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
) -> ExactSolveResult:
    """Combine independent action-local exact searches into one catalogue.

    Args:
        program: Valid compiled Guarded Temporal Constraint Program.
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
        licenses = program.action_licenses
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
    aggregate = ExactSolveResult(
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
        output_active=jnp.zeros_like(program.output_contributions.valid),
        output_identity_mask=jnp.zeros_like(program.output_contributions.identity_mask),
        supported_output_active=jnp.zeros_like(program.output_contributions.valid),
        supported_output_identity_mask=jnp.zeros_like(
            program.output_contributions.identity_mask
        ),
        action_local_solver_invocation_count=jnp.asarray(0, dtype=jnp.int32),
        decision_count=jnp.sum(program.decisions.valid, dtype=jnp.int32),
        propagation_count=jnp.asarray(0, dtype=jnp.int32),
        scheduler=_empty_scheduler_diagnostics(program),
    )

    shared_knowledge_work = empty_knowledge_work_cache(
        program,
        # One correctness-neutral row is enough to retain the shared grounded
        # frame even when optional performance caches are disabled.
        capacity=max(knowledge_cache_capacity, 1),
    )

    def solve_action(
        action_id: jnp.ndarray,
        current: tuple[ExactSolveResult, KnowledgeWorkCache],
    ) -> tuple[ExactSolveResult, KnowledgeWorkCache]:
        """Solve and retain one authority-legal independent action lane.

        Invalid catalogue positions preserve the aggregate. A legal position
        contributes classification, supported output evidence, and same-solve
        telemetry while sharing only correctness-neutral Knowledge work.
        """

        def solve(
            active_state: tuple[ExactSolveResult, KnowledgeWorkCache],
        ) -> tuple[ExactSolveResult, KnowledgeWorkCache]:
            """Fold one exact action result into the catalogue aggregate."""

            active, knowledge_work = active_state
            (
                selected_with_outputs,
                updated_knowledge_work,
            ) = _enumerate_selected_program_with_work(
                program,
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
            scheduler = _add_scheduler_diagnostics(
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


@partial(
    jax.jit,
    static_argnames=(
        "merge_cache_capacity",
        "knowledge_cache_capacity",
        "knowledge_queries_enabled",
    ),
)
def solve_exact_selected_program(
    program: GuardedTemporalConstraintProgram,
    *,
    frame_id: jnp.ndarray,
    selected_action_id: jnp.ndarray,
    reverse_values: bool = False,
    most_constrained_first: bool = True,
    enable_relevance_pruning: bool = True,
    merge_cache_capacity: int = DEFAULT_COMPLETED_STATE_CAPACITY,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
    knowledge_queries_enabled: bool = True,
) -> ExactSelectedSolveResult:
    """Solve one selected action with minimal result storage.

    Each completed residual stores one reduced selected-action contribution.
    Reaching it under a distinct route replays that contribution through the
    classification reducers; disabled or full storage recomputes exactly.

    Args:
        program: Valid compiled Guarded Temporal Constraint Program.
        frame_id: Knowledge Frame whose physical assignments are verified.
        selected_action_id: Canonical Action classified by this solve.
        reverse_values: Whether to reverse finite-domain traversal order.
        most_constrained_first: Whether narrower domains are searched first.
        enable_relevance_pruning: Whether proven semantic don't-cares collapse.
        merge_cache_capacity: Completed-state, contribution, and route rows.
        knowledge_cache_capacity: Rows in each request-local exact knowledge
            store. Zero disables reuse; fullness continues exact recomputation.
        knowledge_queries_enabled: Whether exact Knowledge Query rows are part
            of the static program shape.

    Returns:
        The exact fixed-shape selected-action aggregate.

    Raises:
        ValueError: If a performance capacity is invalid.
    """

    if merge_cache_capacity < 0 or knowledge_cache_capacity < 0:
        raise ValueError("performance cache capacities must be non-negative")
    return _enumerate_selected_program(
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


@partial(
    jax.jit,
    static_argnames=(
        "knowledge_cache_capacity",
        "knowledge_queries_enabled",
        "license_row_capacity",
        "physical_predicate_width",
        "physical_predicate_set_capacity",
    ),
)
def solve_exact_multi_root(
    program: GuardedTemporalConstraintProgram,
    *,
    outer_observer: jnp.ndarray,
    root_valid: jnp.ndarray,
    root_boundary: jnp.ndarray,
    root_actor: jnp.ndarray,
    root_legal_action_mask: jnp.ndarray,
    root_source_transition_mask: jnp.ndarray,
    disabled_source_transitions: jnp.ndarray,
    reverse_values: bool = False,
    most_constrained_first: bool = True,
    enable_relevance_pruning: bool = True,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
    knowledge_queries_enabled: bool = True,
    license_row_capacity: int | None = None,
    physical_predicate_width: int | None = None,
    physical_predicate_set_capacity: int | None = None,
) -> MultiRootExactSummary:
    """Solve all historical semantic roots in one minimal exact pass.

    The finite Decision tree is traversed once. Every completed shared state is
    reduced through the immutable outer observer's ONTIC frame at each root,
    plus that root's chronological Source mask, legal actions, historical
    semantic actor, and root-tagged Action Licenses. Physical worlds are
    represented by maximal symbolic cells induced by license predicates;
    concrete card-identity Cartesian products are never materialized.

    Args:
        program: One shared chronological guarded program.
        outer_observer: Immutable observer whose ONTIC physical worlds are
            evaluated at every semantic root.
        root_valid: Compiler-owned valid semantic-root rows.
        root_boundary: Replay Boundary for each root.
        root_actor: Historical actor owning each root's convention semantics.
        root_legal_action_mask: Legal Canonical Actions for every root.
        root_source_transition_mask: Historical Source transitions available at
            each root before Mistaken Action disabling.
        disabled_source_transitions: Convention-derived Source transitions
            disabled by earlier fixed-point passes.
        reverse_values: Whether finite values are enumerated in reverse.
        most_constrained_first: Whether narrower domains sort first.
        enable_relevance_pruning: Whether proven semantic don't-cares collapse.
        knowledge_cache_capacity: Rows in each request-local exact knowledge
            store. Zero disables reuse; fullness continues exact recomputation.
        knowledge_queries_enabled: Whether exact Knowledge Query rows are part
            of the static program shape.
        license_row_capacity: Static maximum Action License rows owned by one
            semantic root. ``None`` retains the generic full table.
        physical_predicate_width: Static physical predicate slots retained per
            Action License. ``None`` retains the generic full width.
        physical_predicate_set_capacity: Static physical-set rows addressable
            from one root. ``None`` retains the global table capacity.

    Returns:
        Per-root satisfiability and universal violation facts only.

    Raises:
        ValueError: If a root or transition axis is inconsistent with the
            compiled schema.
    """

    if knowledge_cache_capacity < 0:
        raise ValueError("knowledge cache capacity must be non-negative")
    if outer_observer.shape != ():
        raise ValueError("outer observer must be one scalar")
    root_count = root_valid.shape[0]
    if root_boundary.shape != (root_count,):
        raise ValueError("root boundary shape must match root validity")
    if root_actor.shape != (root_count,):
        raise ValueError("root actor shape must match root validity")
    if root_legal_action_mask.shape != (root_count, MAX_ACTIONS):
        raise ValueError("root legal-action mask has the wrong shape")
    if (
        root_source_transition_mask.ndim != 2
        or root_source_transition_mask.shape[0] != root_count
        or root_source_transition_mask.shape[1] <= 0
        or root_source_transition_mask.shape[1] > MAX_TRANSITIONS
    ):
        raise ValueError("root source-transition mask has the wrong shape")
    if disabled_source_transitions.shape != (MAX_TRANSITIONS,):
        raise ValueError("disabled source-transition mask has the wrong shape")
    enabled_program = _program_without_disabled_sources(
        program,
        disabled_source_transitions,
    )
    return _enumerate_multi_root_program(
        enabled_program,
        outer_observer=outer_observer,
        root_valid=root_valid,
        root_boundary=root_boundary,
        root_actor=root_actor,
        root_legal_action_mask=root_legal_action_mask,
        root_source_transition_mask=root_source_transition_mask,
        disabled_source_transitions=disabled_source_transitions,
        reverse_values=reverse_values,
        most_constrained_first=most_constrained_first,
        enable_relevance_pruning=enable_relevance_pruning,
        knowledge_cache_capacity=knowledge_cache_capacity,
        knowledge_queries_enabled=knowledge_queries_enabled,
        license_row_capacity=license_row_capacity,
        physical_predicate_width=physical_predicate_width,
        physical_predicate_set_capacity=physical_predicate_set_capacity,
    )
