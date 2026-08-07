"""Exact fixed-shape identity feasibility for compiled HSM programs."""

from __future__ import annotations

from enum import IntEnum
from functools import partial
from typing import Any, Callable

from flax import struct
import jax
import jax.numpy as jnp
from jax import lax
import numpy as np

from ._shared_core.hierarchy import reduce_hierarchy
from .contract import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_DIAGNOSES,
    MAX_DIAGNOSIS_GUARD_CLAUSES,
    MAX_HAND_SIZE,
    MAX_HSM_PROFILE_DECISIONS,
    MAX_PHYSICAL_PREDICATE_ATOMS,
    MAX_PHYSICAL_PREDICATE_CLAUSES,
    MAX_TRANSITIONS,
    NUM_CLASSIFIERS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from .identity import canonical_semantic_program_digest
from .manifests import MAX_ACTIVE_WORK_WINDOW
from .program import (
    ActionLicenseTable,
    DecisionKind,
    GuardedTemporalConstraintProgram,
    KnowledgeFrameKind,
    KnowledgeQueryKind,
    LicenseKind,
    PhysicalPredicatePolarity,
    PhysicalPredicateSetTable,
    PredicateFormulaKind,
)

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
DEFAULT_DIAGNOSIS_CAPACITY = MAX_DIAGNOSES
DEFAULT_DIAGNOSIS_GUARD_CLAUSE_CAPACITY = MAX_DIAGNOSIS_GUARD_CLAUSES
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


def _validate_active_work_window(active_work_window: int) -> None:
    """Validate the reviewed static Work Arena compilation dimension."""

    if active_work_window <= 0:
        raise ValueError("active-work window must be positive")
    if active_work_window > MAX_ACTIVE_WORK_WINDOW:
        raise ValueError(
            "active-work window exceeds the reviewed static ceiling "
            f"of {MAX_ACTIVE_WORK_WINDOW}"
        )


class GuardStatus(IntEnum):
    """Exact status of a guard under current decision domains."""

    IMPOSSIBLE = -1
    UNRESOLVED = 0
    TRUE = 1


@struct.dataclass
class SolverState:
    """Explicitly threaded monotone state for one exact search node.

    Attributes:
        decision_domains: Current allowed-value masks for every Decision row.
        guard_status: Current three-valued status for every Guard row.
        consistent: Whether all narrowing performed at this node is consistent.
    """

    decision_domains: jnp.ndarray
    guard_status: jnp.ndarray
    consistent: jnp.ndarray


@struct.dataclass
class KnowledgeQueryCache:
    """Optional collision-safe exact-query cache with fixed capacity.

    Attributes:
        valid: Rows containing a stored exact answer.
        key_hash: Non-authoritative shortlist hash for the complete key.
        kind: Knowledge Query kind component of each key.
        frame_id: Owning Knowledge Frame component of each key.
        card_id: Stable Card ID component of each key.
        identity_mask: Candidate Identity Mask component of each key.
        decision_domains: Complete decision context component of each key.
        consistent: Inherited consistency component of each key.
        answer: Exact Boolean answer stored for each valid row.
    """

    valid: jnp.ndarray
    key_hash: jnp.ndarray
    kind: jnp.ndarray
    frame_id: jnp.ndarray
    card_id: jnp.ndarray
    identity_mask: jnp.ndarray
    decision_domains: jnp.ndarray
    consistent: jnp.ndarray
    answer: jnp.ndarray


@struct.dataclass
class ResidualMergeCache:
    """Collision-safe fixed-capacity keys for syntactic residual merging.

    Attributes:
        valid: Rows containing an exact residual key.
        residual_hash: Fast hash used only to shortlist possible matches.
        decision_domains: Complete future-relevant Decision domains.
    """

    valid: jnp.ndarray
    residual_hash: jnp.ndarray
    decision_domains: jnp.ndarray


@struct.dataclass
class CompletedStateIndex:
    """Fixed-shape completed residuals and their reusable exact contributions.

    State hashes only shortlist rows. ``state_decision_domains`` is the complete
    collision-safe residual key. Contributions are stored in a separate bounded
    pool so states with one result do not reserve maximum diagnosis storage.
    Route rows retain the complete incoming Decision-domain guard independently
    from the residual key.

    Attributes:
        state_valid: Fully solved reusable residual rows.
        state_hash: Non-authoritative residual-key shortlist hashes.
        state_decision_domains: Complete collision-safe residual keys.
        contribution_valid: Saved exact-contribution rows.
        contribution_state_id: Completed state owning each contribution.
        contribution_follow: Saved rule-level Follow contributions.
        contribution_violation: Saved rule-level Violation contributions.
        contribution_application_active: Saved Convention Application states.
        contribution_output_active: Saved active output rows.
        contribution_output_identity_mask: Saved exact output identity support.
        contribution_identity_domains: Saved feasible Physical Card domains.
        route_valid: Retained complete incoming Physical Guard routes.
        route_state_id: Completed state reached by each route.
        route_decision_domains: Complete Decision-domain condition per route.
        completed_branch_count: Saturating count of completed route branches.
        reused_residual_count: Saturating count of completed-state hits.
        distinct_guard_reuse_count: Saturating count of guards added after reuse.
        cache_miss_count: Saturating count of absent residual keys.
        cache_fallback_count: Saturating count of exact uncached fallbacks.
        knowledge_work: Request-local exact knowledge caches and counters.
    """

    state_valid: jnp.ndarray
    state_hash: jnp.ndarray
    state_decision_domains: jnp.ndarray
    contribution_valid: jnp.ndarray
    contribution_state_id: jnp.ndarray
    contribution_follow: jnp.ndarray
    contribution_violation: jnp.ndarray
    contribution_application_active: jnp.ndarray
    contribution_output_active: jnp.ndarray
    contribution_output_identity_mask: jnp.ndarray
    contribution_identity_domains: jnp.ndarray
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
class SelectedCompletedStateIndex:
    """Fixed-shape completed residuals for selected-action exact solving.

    Each state row owns one fully reduced exact contribution because selected
    solving does not materialize per-world HSM Diagnoses or Physical Guards.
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
class CompiledFullDiagnosticProgram:
    """Canonical guarded program paired with its exact observer frame."""

    program: GuardedTemporalConstraintProgram
    frame_id: jnp.ndarray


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
        parallel_lane_forks: Child subtrees admitted to additional lanes.
        backpressure_descents: Work kept local while lanes were occupied.
        peak_active_lanes: Maximum concurrent active Work Arena lanes.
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
    parallel_lane_forks: jnp.ndarray
    backpressure_descents: jnp.ndarray
    peak_active_lanes: jnp.ndarray
    search_decision_mask: jnp.ndarray
    per_decision_choice_attempts: jnp.ndarray
    per_decision_feasible_children: jnp.ndarray
    per_decision_contradictory_children: jnp.ndarray
    per_decision_completed_residuals: jnp.ndarray
    search_counter_overflow: jnp.ndarray
    per_decision_counter_overflow: jnp.ndarray


def empty_knowledge_work_counts() -> KnowledgeWorkCounts:
    """Return zeroed saturating exact-knowledge measurements."""

    zero = jnp.asarray(0, dtype=jnp.int32)
    return KnowledgeWorkCounts(
        frame_solve_requests=zero,
        frame_cache_hits=zero,
        frame_cache_misses=zero,
        frame_cache_fallbacks=zero,
        query_cache_hits=zero,
        query_cache_misses=zero,
        query_cache_fallbacks=zero,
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
        historical_multi_root_solver_invocations=zero,
        historical_roots_evaluated=zero,
        decision_choice_attempts=zero,
        immediately_inconsistent_choices=zero,
        completed_residuals=zero,
        retained_interpretations=zero,
        completed_state_reuses=zero,
        cache_misses=zero,
        cache_fallbacks=zero,
        parallel_lane_forks=zero,
        backpressure_descents=zero,
        peak_active_lanes=zero,
        search_decision_mask=jnp.zeros(
            (MAX_HSM_PROFILE_DECISIONS,),
            dtype=jnp.bool_,
        ),
        per_decision_choice_attempts=jnp.zeros(
            (MAX_HSM_PROFILE_DECISIONS,),
            dtype=jnp.int32,
        ),
        per_decision_feasible_children=jnp.zeros(
            (MAX_HSM_PROFILE_DECISIONS,),
            dtype=jnp.int32,
        ),
        per_decision_contradictory_children=jnp.zeros(
            (MAX_HSM_PROFILE_DECISIONS,),
            dtype=jnp.int32,
        ),
        per_decision_completed_residuals=jnp.zeros(
            (MAX_HSM_PROFILE_DECISIONS,),
            dtype=jnp.int32,
        ),
        search_counter_overflow=jnp.asarray(False, dtype=jnp.bool_),
        per_decision_counter_overflow=jnp.zeros(
            (MAX_HSM_PROFILE_DECISIONS, 4),
            dtype=jnp.bool_,
        ),
    )


@struct.dataclass
class MultiRootExactSummary:
    """Diagnosis-free exact outcomes for every compiled semantic root.

    This is the only exact-solver surface consumed by the Mistaken Action
    fixed point.  It deliberately has no diagnosis, output-contribution, or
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


def empty_multi_root_exact_summary(root_valid: jnp.ndarray) -> MultiRootExactSummary:
    """Return a shape-correct empty summary for a compiled root batch."""

    return MultiRootExactSummary(
        root_valid=root_valid,
        satisfiable=jnp.zeros_like(root_valid),
        universal_final_violation=jnp.zeros_like(root_valid),
        universal_rule_violation_mask=jnp.zeros(
            root_valid.shape + (NUM_CLASSIFIERS,),
            dtype=jnp.bool_,
        ),
        within_capacity=jnp.asarray(True, dtype=jnp.bool_),
        knowledge_work=empty_knowledge_work_counts(),
    )


@struct.dataclass
class FullDiagnosticProgramSlice:
    """Exact full-diagnostic roots retained from one compiled program."""

    program: GuardedTemporalConstraintProgram
    frame_id: jnp.ndarray
    semantic_program: ExactSemanticProgram
    relevant_decision_mask: jnp.ndarray


@struct.dataclass
class FullDiagnosticExactRoot:
    """Propagated exact root consumed by the resumable symbolic-cell solver."""

    sliced: FullDiagnosticProgramSlice
    solver_state: SolverState


@struct.dataclass
class WorkArena:
    """Fixed-shape concurrent lanes for resumable exact DFS.

    A lane owns one disjoint search subtree. ``base_depth`` is the split depth
    that created the lane; exhausting that depth retires the lane instead of
    crossing back into a sibling owned elsewhere. When no lane is free, the
    ordinary per-depth continuation cursor provides lossless backpressure.

    Attributes:
        active: Lanes containing unfinished subtrees.
        base_depth: Lowest Decision depth owned by each lane.
        depth: Current Decision depth in each lane.
        decision_domains: Per-lane propagated finite domains.
        guard_status: Per-lane propagated Guard status.
        consistent: Per-lane propagation consistency.
        cursor: Next value position for each Decision depth.
        trail_domain: Restorable parent domain at each Decision depth.
        peak_active: Maximum simultaneously active lanes observed.
        fork_count: Number of child subtrees admitted to a free lane.
        backpressure_count: Splits retained as local continuations because all
            lanes were occupied.
        branch_release_count: Retired lanes whose storage was cleared.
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
    base_depth: jnp.ndarray
    depth: jnp.ndarray
    decision_domains: jnp.ndarray
    guard_status: jnp.ndarray
    consistent: jnp.ndarray
    cursor: jnp.ndarray
    trail_domain: jnp.ndarray
    peak_active: jnp.ndarray
    fork_count: jnp.ndarray
    backpressure_count: jnp.ndarray
    branch_release_count: jnp.ndarray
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
class KnowledgeFrameCache:
    """Fixed-capacity complete answers for exact Knowledge Frame keys.

    The cache belongs to one HSM request. ``frame_hash`` is only a shortlist;
    reuse additionally requires equality across the request's program identity,
    frame identity, complete Decision context, and every assumed identity
    domain. Historical actor frames therefore remain distinct even when their
    stored shapes happen to be equal.

    Attributes:
        valid: Rows containing complete exact answers.
        frame_hash: Non-authoritative shortlist hash for each key.
        program_identity: Semantic program identity component of each key.
        frame_id: Knowledge Frame identity component of each key.
        decision_domains: Complete finite-decision context per key.
        assumed_card_id: Stable Card assumption per key.
        assumed_identity_mask: Candidate Identity Mask assumption per key.
        assumed_identity_domains: Complete per-card assumed domains per key.
        consistent: Inherited Solver State consistency per key.
        satisfiable: Stored exact frame satisfiability answers.
        card_valid: Stored structural Stable Card validity.
        identity_domains: Stored exact feasible Candidate Identity Masks.
        matching_requests: Matching requests used by each stored answer.
        complete_matching_traversals: Complete traversals used by each answer.
        exact_reused_results: Edge results shared by each stored answer.
        supported_edges: Feasible edges in each stored answer.
        avoided_duplicate_work: Duplicate traversals avoided by each answer.
        cardinality_propagation_passes: Passes used to compute each answer.
    """

    valid: jnp.ndarray
    frame_hash: jnp.ndarray
    program_identity: jnp.ndarray
    frame_id: jnp.ndarray
    decision_domains: jnp.ndarray
    assumed_card_id: jnp.ndarray
    assumed_identity_mask: jnp.ndarray
    assumed_identity_domains: jnp.ndarray
    consistent: jnp.ndarray
    satisfiable: jnp.ndarray
    card_valid: jnp.ndarray
    identity_domains: jnp.ndarray
    matching_requests: jnp.ndarray
    complete_matching_traversals: jnp.ndarray
    exact_reused_results: jnp.ndarray
    supported_edges: jnp.ndarray
    avoided_duplicate_work: jnp.ndarray
    cardinality_propagation_passes: jnp.ndarray


@struct.dataclass
class CardinalityCache:
    """Fixed-capacity exact cardinality fixed-point results.

    Attributes:
        valid: Rows containing complete fixed-point answers.
        cardinality_hash: Non-authoritative shortlist hash for each key.
        program_identity: Semantic program identity component of each key.
        frame_id: Knowledge Frame identity component of each key.
        decision_domains: Complete finite-decision context per key.
        input_identity_domains: Complete input Candidate Identity Masks.
        output_identity_domains: Complete propagated Candidate Identity Masks.
        consistent: Whether each stored fixed point is satisfiable.
        propagation_passes: Passes used to compute each stored fixed point.
    """

    valid: jnp.ndarray
    cardinality_hash: jnp.ndarray
    program_identity: jnp.ndarray
    frame_id: jnp.ndarray
    decision_domains: jnp.ndarray
    input_identity_domains: jnp.ndarray
    output_identity_domains: jnp.ndarray
    consistent: jnp.ndarray
    propagation_passes: jnp.ndarray


@struct.dataclass
class KnowledgeWorkCache:
    """Request-local exact knowledge answers and saturating work counts.

    Attributes:
        frames: Fixed-capacity complete Knowledge Frame answers.
        cardinalities: Fixed-capacity cardinality fixed-point answers.
        queries: Fixed-capacity complete Knowledge Query answers.
        frame_solve_requests: Complete frame answers requested.
        frame_cache_hits: Complete exact frame-key hits.
        frame_cache_misses: Complete exact frame-key misses.
        frame_cache_fallbacks: Disabled/full frame-cache exact solves.
        query_cache_hits: Complete exact query-key hits.
        query_cache_misses: Complete exact query-key misses.
        query_cache_fallbacks: Disabled/full query-cache exact solves.
        cardinality_passes_avoided: Fixed-point passes skipped by reuse.
        cardinality_propagation_passes: Fixed-point passes actually executed.
        matching_requests: Base and edge copy-feasibility answers requested.
        complete_matching_traversals: Complete augmenting traversals executed.
        exact_matching_reused_results: Edge answers from shared reachability.
        supported_identity_edges: Card/identity edges with complete witnesses.
        matching_avoided_duplicate_work: Full edge traversals avoided.
        semantic_cells_attempted: Maximal physical semantic cells considered.
        semantic_cells_verified: Cells surviving exact physical checks.
        semantic_cell_counter_overflow: Whether either semantic counter
            saturated.
    """

    frames: KnowledgeFrameCache
    cardinalities: CardinalityCache
    queries: KnowledgeQueryCache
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


@struct.dataclass
class ExactDiagnosisTable:
    """Complete fixed-capacity semantic signatures and exact DNF guards.

    The compiler-owned action-license and output-contribution tables define the
    semantic signature. The rule-agnostic solver compares every signature field
    exactly; it does not rank or discard a compatible interpretation.

    Each guard clause stores the exact Knowledge-Frame identity domains proven
    feasible for one residual. Clauses are a disjunction, while values inside
    one clause remain conjoined with the compiled program. Independent masks
    are therefore never widened into a false Cartesian product. Search-only
    Decision residuals are intentionally absent from this public-proof seam.

    Attributes:
        count: Number of materialized semantic signatures.
        valid: Valid diagnosis rows.
        guard_clause_count: Exact DNF clauses owned by each diagnosis.
        guard_clause_valid: Valid clause rows for each diagnosis.
        guard_identity_domain: Exact feasible identity domains per clause.
        rule_follow_mask: Per-diagnosis compiler-declared Follow rows.
        rule_violation_mask: Per-diagnosis compiler-declared Violation rows.
        final_follow_mask: Per-diagnosis hierarchy-resolved Follow actions.
        final_violation_mask: Per-diagnosis hierarchy-resolved violations.
        application_active: Per-diagnosis compiler-declared active applications.
        output_identity_mask: Per-diagnosis output identity values.
        signature_hash: Non-authoritative shortlist hash for exact comparisons.
        capacity_exceeded: Sticky exact-materialization overflow indicator.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    guard_clause_count: jnp.ndarray
    guard_clause_valid: jnp.ndarray
    guard_identity_domain: jnp.ndarray
    rule_follow_mask: jnp.ndarray
    rule_violation_mask: jnp.ndarray
    final_follow_mask: jnp.ndarray
    final_violation_mask: jnp.ndarray
    application_active: jnp.ndarray
    output_identity_mask: jnp.ndarray
    signature_hash: jnp.ndarray
    capacity_exceeded: jnp.ndarray


@struct.dataclass
class ExactSolveResult:
    """Fixed-shape aggregate produced by exact streamed interpretation search.

    Attributes:
        satisfiable: Whether at least one independently verified interpretation
            was retained.
        retained_interpretation_count: Saturating diagnostic count of verified
            interpretations consumed by the reducers.
        rule_follow_mask: Per-rule actions supported by every interpretation.
        rule_violation_mask: Per-rule actions supported by any interpretation.
        final_follow_mask: Hierarchy-resolved universal follow actions.
        final_violation_mask: Hierarchy-resolved existential violations.
        output_active: Output rows active in every retained interpretation of
            a full solve, or the union of action-local universal rows for a
            catalogue.
        output_identity_mask: Feasible identity support for active output rows.
        supported_output_active: Output rows active in at least one retained
            interpretation, or one action-local catalogue solve.
        supported_output_identity_mask: Feasible identity support across all
            interpretations that activate each supported output row.
        action_local_solver_invocation_count: Action-local exact searches
            combined into this result. Full-diagnostic solving leaves it zero.
        decision_count: Number of finite decisions represented by the solve.
        propagation_count: Saturating diagnostic propagation-work count.
        diagnoses: Every distinct compiler-declared semantic signature.
        consensus_rule_follow_mask: Follow rows shared by every diagnosis.
        consensus_rule_violation_mask: Violation rows shared by every diagnosis.
        consensus_final_follow_mask: Final Follow shared by every diagnosis.
        consensus_final_violation_mask: Final violation shared by every diagnosis.
        consensus_output_active: Output claims shared by every diagnosis.
        consensus_output_identity_mask: Identity values shared by every diagnosis.
        scheduler: Actual concurrent-lane/backpressure measurements.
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
    diagnoses: ExactDiagnosisTable
    consensus_rule_follow_mask: jnp.ndarray
    consensus_rule_violation_mask: jnp.ndarray
    consensus_final_follow_mask: jnp.ndarray
    consensus_final_violation_mask: jnp.ndarray
    consensus_output_active: jnp.ndarray
    consensus_output_identity_mask: jnp.ndarray
    scheduler: "SchedulerDiagnostics"


@struct.dataclass
class SchedulerDiagnostics:
    """Honest measurements emitted by the exact Work Arena.

    Attributes:
        peak_active: Maximum simultaneously active subtree lanes.
        fork_count: Child subtrees admitted to free lanes.
        backpressure_count: Splits retained locally while every lane was full.
        completed_branch_count: Residual branches solved completely.
        reused_residual_count: Completed residuals reused by later routes.
        distinct_guard_reuse_count: New route guards retained after reuse.
        cache_miss_count: Residuals absent from the completed-state index.
        cache_fallback_count: Exact recomputations caused by disabled/full index.
        branch_release_count: Retired Work Arena lanes cleared on backtracking.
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

    peak_active: jnp.ndarray
    fork_count: jnp.ndarray
    backpressure_count: jnp.ndarray
    completed_branch_count: jnp.ndarray
    reused_residual_count: jnp.ndarray
    distinct_guard_reuse_count: jnp.ndarray
    cache_miss_count: jnp.ndarray
    cache_fallback_count: jnp.ndarray
    branch_release_count: jnp.ndarray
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
    """Selected-action aggregate with no diagnostic or full-action axes."""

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
    """Diagnosis-free universal reducers for one fused semantic-root batch."""

    count: jnp.ndarray
    universal_rule_violation: jnp.ndarray
    universal_final_violation: jnp.ndarray


@struct.dataclass
class _InterpretationAggregate:
    """Named reducer state threaded through exact JAX control flow."""

    count: jnp.ndarray
    follow: jnp.ndarray
    violation: jnp.ndarray
    final_follow: jnp.ndarray
    final_violation: jnp.ndarray
    output_active: jnp.ndarray
    output_identity_mask: jnp.ndarray
    supported_output_active: jnp.ndarray
    diagnoses: ExactDiagnosisTable


def _saturating_add_count(left: jnp.ndarray, right: jnp.ndarray) -> jnp.ndarray:
    """Add nonnegative interpretation counts without diagnostic overflow."""

    maximum = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
    return jnp.where(left > maximum - right, maximum, left + right)


def _saturating_add_with_overflow(
    left: jnp.ndarray,
    right: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Add nonnegative counts and report whether saturation occurred."""

    maximum = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
    overflow = left > maximum - right
    return jnp.where(overflow, maximum, left + right), overflow


def _empty_scheduler_diagnostics(
    program: GuardedTemporalConstraintProgram,
) -> SchedulerDiagnostics:
    """Return zeroed exact-search work for one compiled Decision shape."""

    zero = jnp.asarray(0, dtype=jnp.int32)
    decision_capacity = program.decisions.valid.shape[0]
    return SchedulerDiagnostics(
        peak_active=zero,
        fork_count=zero,
        backpressure_count=zero,
        completed_branch_count=zero,
        reused_residual_count=zero,
        distinct_guard_reuse_count=zero,
        cache_miss_count=zero,
        cache_fallback_count=zero,
        branch_release_count=zero,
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


def _add_scheduler_diagnostics(
    left: SchedulerDiagnostics,
    right: SchedulerDiagnostics,
) -> SchedulerDiagnostics:
    """Combine truthful saturating work from independent action-local solves."""

    combined = jax.tree.map(
        lambda left_value, right_value: (
            left_value | right_value
            if left_value.dtype == jnp.dtype(jnp.bool_)
            else _saturating_add_count(left_value, right_value)
        ),
        left,
        right,
    )
    scalar_count_fields = (
        "fork_count",
        "backpressure_count",
        "completed_branch_count",
        "reused_residual_count",
        "distinct_guard_reuse_count",
        "cache_miss_count",
        "cache_fallback_count",
        "branch_release_count",
        "knowledge_frame_solve_requests",
        "knowledge_frame_cache_hits",
        "knowledge_frame_cache_misses",
        "knowledge_frame_cache_fallbacks",
        "knowledge_query_cache_hits",
        "knowledge_query_cache_misses",
        "knowledge_query_cache_fallbacks",
        "cardinality_passes_avoided",
        "cardinality_propagation_passes",
        "matching_requests",
        "complete_matching_traversals",
        "exact_matching_reused_results",
        "supported_identity_edges",
        "matching_avoided_duplicate_work",
        "choice_attempt_count",
        "immediately_inconsistent_choice_count",
        "semantic_cell_attempt_count",
        "semantic_cell_verified_count",
    )
    scalar_overflow = jnp.asarray(False, dtype=jnp.bool_)
    for field_name in scalar_count_fields:
        _, overflow = _saturating_add_with_overflow(
            getattr(left, field_name),
            getattr(right, field_name),
        )
        scalar_overflow |= overflow

    decision_counts = []
    decision_overflow = []
    for field_name in (
        "decision_choice_attempt_count",
        "decision_feasible_child_count",
        "decision_contradictory_child_count",
        "decision_completed_residual_count",
    ):
        values, overflow = _saturating_add_with_overflow(
            getattr(left, field_name),
            getattr(right, field_name),
        )
        decision_counts.append(values)
        decision_overflow.append(overflow)

    return combined.replace(
        peak_active=jnp.maximum(left.peak_active, right.peak_active),
        decision_choice_attempt_count=decision_counts[0],
        decision_feasible_child_count=decision_counts[1],
        decision_contradictory_child_count=decision_counts[2],
        decision_completed_residual_count=decision_counts[3],
        counter_overflow=(
            left.counter_overflow | right.counter_overflow | scalar_overflow
        ),
        decision_counter_overflow=(
            left.decision_counter_overflow
            | right.decision_counter_overflow
            | jnp.stack(decision_overflow, axis=1)
        ),
    )


def _pad_profile_decision_axis(
    values: jnp.ndarray,
    *,
    fill_value: int | bool = 0,
) -> jnp.ndarray:
    """Pad a manifest-sized Decision axis to the profiler capacity."""

    retained = min(values.shape[0], MAX_HSM_PROFILE_DECISIONS)
    padded = jnp.full(
        (MAX_HSM_PROFILE_DECISIONS,) + values.shape[1:],
        fill_value,
        dtype=values.dtype,
    )
    return padded.at[:retained].set(values[:retained])


def _saturating_sum_counts(values: jnp.ndarray) -> jnp.ndarray:
    """Return a saturating sum over one fixed count vector."""

    return lax.fori_loop(
        0,
        values.size,
        lambda index, total: _saturating_add_count(total, values[index]),
        jnp.asarray(0, dtype=jnp.int32),
    )


def knowledge_work_counts(work: KnowledgeWorkCache) -> KnowledgeWorkCounts:
    """Project request-local cache state to compact work measurements."""

    return KnowledgeWorkCounts(
        frame_solve_requests=work.frame_solve_requests,
        frame_cache_hits=work.frame_cache_hits,
        frame_cache_misses=work.frame_cache_misses,
        frame_cache_fallbacks=work.frame_cache_fallbacks,
        query_cache_hits=work.query_cache_hits,
        query_cache_misses=work.query_cache_misses,
        query_cache_fallbacks=work.query_cache_fallbacks,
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
        historical_multi_root_solver_invocations=jnp.asarray(0, dtype=jnp.int32),
        historical_roots_evaluated=jnp.asarray(0, dtype=jnp.int32),
        decision_choice_attempts=jnp.asarray(0, dtype=jnp.int32),
        immediately_inconsistent_choices=jnp.asarray(0, dtype=jnp.int32),
        completed_residuals=jnp.asarray(0, dtype=jnp.int32),
        retained_interpretations=jnp.asarray(0, dtype=jnp.int32),
        completed_state_reuses=jnp.asarray(0, dtype=jnp.int32),
        cache_misses=jnp.asarray(0, dtype=jnp.int32),
        cache_fallbacks=jnp.asarray(0, dtype=jnp.int32),
        parallel_lane_forks=jnp.asarray(0, dtype=jnp.int32),
        backpressure_descents=jnp.asarray(0, dtype=jnp.int32),
        peak_active_lanes=jnp.asarray(0, dtype=jnp.int32),
        search_decision_mask=jnp.zeros(
            (MAX_HSM_PROFILE_DECISIONS,),
            dtype=jnp.bool_,
        ),
        per_decision_choice_attempts=jnp.zeros(
            (MAX_HSM_PROFILE_DECISIONS,),
            dtype=jnp.int32,
        ),
        per_decision_feasible_children=jnp.zeros(
            (MAX_HSM_PROFILE_DECISIONS,),
            dtype=jnp.int32,
        ),
        per_decision_contradictory_children=jnp.zeros(
            (MAX_HSM_PROFILE_DECISIONS,),
            dtype=jnp.int32,
        ),
        per_decision_completed_residuals=jnp.zeros(
            (MAX_HSM_PROFILE_DECISIONS,),
            dtype=jnp.int32,
        ),
        search_counter_overflow=jnp.asarray(False, dtype=jnp.bool_),
        per_decision_counter_overflow=jnp.zeros(
            (MAX_HSM_PROFILE_DECISIONS, 4),
            dtype=jnp.bool_,
        ),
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
            else _saturating_add_count(left_value, right_value)
        ),
        left,
        right,
    )
    return combined.replace(
        peak_active_lanes=jnp.maximum(
            left.peak_active_lanes,
            right.peak_active_lanes,
        )
    )


def _empty_exact_diagnoses(
    program: GuardedTemporalConstraintProgram,
    *,
    diagnosis_capacity: int,
    guard_clause_capacity: int,
) -> ExactDiagnosisTable:
    """Allocate the complete diagnosis reducer selected by static capacities."""

    output_capacity = program.output_contributions.valid.size
    return ExactDiagnosisTable(
        count=jnp.asarray(0, dtype=jnp.int32),
        valid=jnp.zeros((diagnosis_capacity,), dtype=jnp.bool_),
        guard_clause_count=jnp.zeros((diagnosis_capacity,), dtype=jnp.int32),
        guard_clause_valid=jnp.zeros(
            (diagnosis_capacity, guard_clause_capacity), dtype=jnp.bool_
        ),
        guard_identity_domain=jnp.zeros(
            (diagnosis_capacity, guard_clause_capacity, MAX_CARDS),
            dtype=jnp.uint32,
        ),
        rule_follow_mask=jnp.zeros(
            (diagnosis_capacity, NUM_CLASSIFIERS, MAX_ACTIONS),
            dtype=jnp.bool_,
        ),
        rule_violation_mask=jnp.zeros(
            (diagnosis_capacity, NUM_CLASSIFIERS, MAX_ACTIONS),
            dtype=jnp.bool_,
        ),
        final_follow_mask=jnp.zeros((diagnosis_capacity, MAX_ACTIONS), dtype=jnp.bool_),
        final_violation_mask=jnp.zeros(
            (diagnosis_capacity, MAX_ACTIONS), dtype=jnp.bool_
        ),
        application_active=jnp.zeros(
            (diagnosis_capacity, output_capacity), dtype=jnp.bool_
        ),
        output_identity_mask=jnp.zeros(
            (diagnosis_capacity, output_capacity), dtype=jnp.uint32
        ),
        signature_hash=jnp.zeros((diagnosis_capacity,), dtype=jnp.uint32),
        capacity_exceeded=jnp.asarray(False),
    )


def _diagnosis_signature_hash(
    follow: jnp.ndarray,
    violation: jnp.ndarray,
    output_active: jnp.ndarray,
    output_identity_mask: jnp.ndarray,
) -> jnp.ndarray:
    """Return a fast non-authoritative shortlist hash.

    This intentionally modest checksum makes collision tests cheap. Complete
    elementwise equality below remains the sole merge authority.
    """

    return (
        jnp.sum(follow.astype(jnp.uint32), dtype=jnp.uint32)
        + jnp.sum(violation.astype(jnp.uint32), dtype=jnp.uint32)
        + jnp.sum(output_active.astype(jnp.uint32), dtype=jnp.uint32)
        + jnp.sum(output_identity_mask, dtype=jnp.uint32)
    )


def _diagnosis_signature_matches(
    diagnoses: ExactDiagnosisTable,
    follow: jnp.ndarray,
    violation: jnp.ndarray,
    output_active: jnp.ndarray,
    output_identity_mask: jnp.ndarray,
) -> jnp.ndarray:
    """Compare complete compiler-declared signatures without hash authority."""

    signature_hash = _diagnosis_signature_hash(
        follow,
        violation,
        output_active,
        output_identity_mask,
    )
    return (
        diagnoses.valid
        & (diagnoses.signature_hash == signature_hash)
        & jnp.all(diagnoses.rule_follow_mask == follow[None, ...], axis=(1, 2))
        & jnp.all(diagnoses.rule_violation_mask == violation[None, ...], axis=(1, 2))
        & jnp.all(diagnoses.application_active == output_active[None, ...], axis=1)
        & jnp.all(
            diagnoses.output_identity_mask == output_identity_mask[None, ...],
            axis=1,
        )
    )


def _insert_exact_guard_clause(
    diagnoses: ExactDiagnosisTable,
    *,
    diagnosis_index: jnp.ndarray,
    identity_domains: jnp.ndarray,
) -> tuple[ExactDiagnosisTable, jnp.ndarray]:
    """Insert one exact DNF clause with lossless domain subsumption.

    Clauses in one diagnosis already share the complete public semantic
    signature and remain conjoined with the same canonical physical program.
    A clause whose per-card identity domains contain another clause therefore
    absorbs that narrower clause. Incomparable domains stay separate; in
    particular, this function never unions masks across physical worlds.

    Args:
        diagnoses: Exact diagnosis table being reduced.
        diagnosis_index: Diagnosis row owning the clause.
        identity_domains: Complete physical identity domains for the new clause.

    Returns:
        The updated table and whether the fixed clause capacity was exceeded.
    """

    clause_valid = diagnoses.guard_clause_valid[diagnosis_index]
    clause_identities = diagnoses.guard_identity_domain[diagnosis_index]
    existing_covers_candidate = clause_valid & jnp.all(
        (clause_identities | identity_domains[None, :]) == clause_identities,
        axis=1,
    )
    candidate_covers_existing = clause_valid & jnp.all(
        (clause_identities | identity_domains[None, :])
        == identity_domains[None, :],
        axis=1,
    )
    absorbed = jnp.any(existing_covers_candidate)
    reduced_valid = clause_valid & ~(~absorbed & candidate_covers_existing)
    free = ~reduced_valid
    has_free = jnp.any(free)
    insert = ~absorbed & has_free
    insert_index = jnp.argmax(free)
    reduced_valid = reduced_valid.at[insert_index].set(
        reduced_valid[insert_index] | insert
    )
    clause_identities = lax.cond(
        insert,
        lambda value: value.at[insert_index].set(identity_domains),
        lambda value: value,
        clause_identities,
    )
    updated = diagnoses.replace(
        guard_clause_count=diagnoses.guard_clause_count.at[diagnosis_index].set(
            jnp.sum(reduced_valid, dtype=jnp.int32)
        ),
        guard_clause_valid=diagnoses.guard_clause_valid.at[diagnosis_index].set(
            reduced_valid
        ),
        guard_identity_domain=diagnoses.guard_identity_domain.at[diagnosis_index].set(
            clause_identities
        ),
    )
    return updated, ~absorbed & ~has_free


def _retain_exact_diagnosis(
    diagnoses: ExactDiagnosisTable,
    identity_domains: jnp.ndarray,
    follow: jnp.ndarray,
    violation: jnp.ndarray,
    application_active: jnp.ndarray,
    output_identity_mask: jnp.ndarray,
) -> ExactDiagnosisTable:
    """Merge one verified interpretation by exact signature and exact clause."""

    matches = _diagnosis_signature_matches(
        diagnoses,
        follow,
        violation,
        application_active,
        output_identity_mask,
    )
    signature_hash = _diagnosis_signature_hash(
        follow,
        violation,
        application_active,
        output_identity_mask,
    )
    hierarchy = reduce_hierarchy(follow, violation)
    found = jnp.any(matches)
    diagnosis_capacity = diagnoses.valid.size
    target = jnp.where(found, jnp.argmax(matches), diagnoses.count)
    diagnosis_room = found | (diagnoses.count < diagnosis_capacity)
    safe_target = jnp.clip(target, 0, diagnosis_capacity - 1)

    def store_new_signature(table: ExactDiagnosisTable) -> ExactDiagnosisTable:
        return table.replace(
            count=table.count + jnp.int32(1),
            valid=table.valid.at[safe_target].set(True),
            rule_follow_mask=table.rule_follow_mask.at[safe_target].set(follow),
            rule_violation_mask=table.rule_violation_mask.at[safe_target].set(
                violation
            ),
            final_follow_mask=table.final_follow_mask.at[safe_target].set(
                hierarchy.follow
            ),
            final_violation_mask=table.final_violation_mask.at[safe_target].set(
                hierarchy.violation
            ),
            application_active=table.application_active.at[safe_target].set(
                application_active
            ),
            output_identity_mask=table.output_identity_mask.at[safe_target].set(
                output_identity_mask
            ),
            signature_hash=table.signature_hash.at[safe_target].set(signature_hash),
        )

    updated = lax.cond(
        ~found & diagnosis_room,
        store_new_signature,
        lambda table: table,
        diagnoses,
    )

    def retain_clause(
        table: ExactDiagnosisTable,
    ) -> tuple[ExactDiagnosisTable, jnp.ndarray]:
        return _insert_exact_guard_clause(
            table,
            diagnosis_index=safe_target,
            identity_domains=identity_domains,
        )

    updated, clause_capacity_exceeded = lax.cond(
        diagnosis_room,
        retain_clause,
        lambda table: (table, jnp.asarray(False)),
        updated,
    )
    return updated.replace(
        capacity_exceeded=(
            updated.capacity_exceeded | ~diagnosis_room | clause_capacity_exceeded
        )
    )


def empty_knowledge_query_cache(
    program: GuardedTemporalConstraintProgram,
    *,
    capacity: int,
) -> KnowledgeQueryCache:
    """Allocate an optional performance cache; zero disables caching.

    Args:
        program: Program whose Decision capacity determines exact-key shape.
        capacity: Maximum number of cached answers.

    Returns:
        An empty fixed-capacity Knowledge Query cache.
    """

    decision_capacity = program.decisions.domain_mask.shape[0]
    return KnowledgeQueryCache(
        valid=jnp.zeros((capacity,), dtype=jnp.bool_),
        key_hash=jnp.zeros((capacity,), dtype=jnp.uint32),
        kind=jnp.zeros((capacity,), dtype=jnp.uint8),
        frame_id=jnp.zeros((capacity,), dtype=jnp.int32),
        card_id=jnp.zeros((capacity,), dtype=jnp.int32),
        identity_mask=jnp.zeros((capacity,), dtype=jnp.uint32),
        decision_domains=jnp.zeros((capacity, decision_capacity), dtype=jnp.uint32),
        consistent=jnp.zeros((capacity,), dtype=jnp.bool_),
        answer=jnp.zeros((capacity,), dtype=jnp.bool_),
    )


def empty_knowledge_frame_cache(
    program: GuardedTemporalConstraintProgram,
    *,
    capacity: int,
) -> KnowledgeFrameCache:
    """Allocate request-local fixed storage for complete frame answers.

    Args:
        program: Program whose fixed axes determine cache row shapes.
        capacity: Maximum complete answers retained for this request.

    Returns:
        Empty fixed-shape Knowledge Frame storage.
    """

    decision_capacity = program.decisions.domain_mask.shape[0]
    return KnowledgeFrameCache(
        valid=jnp.zeros((capacity,), dtype=jnp.bool_),
        frame_hash=jnp.zeros((capacity,), dtype=jnp.uint32),
        program_identity=jnp.zeros(
            (capacity, canonical_semantic_program_digest().size),
            dtype=jnp.uint8,
        ),
        frame_id=jnp.zeros((capacity,), dtype=jnp.int32),
        decision_domains=jnp.zeros((capacity, decision_capacity), dtype=jnp.uint32),
        assumed_card_id=jnp.full((capacity,), -1, dtype=jnp.int32),
        assumed_identity_mask=jnp.zeros((capacity,), dtype=jnp.uint32),
        assumed_identity_domains=jnp.zeros((capacity, MAX_CARDS), dtype=jnp.uint32),
        consistent=jnp.zeros((capacity,), dtype=jnp.bool_),
        satisfiable=jnp.zeros((capacity,), dtype=jnp.bool_),
        card_valid=jnp.zeros((capacity, MAX_CARDS), dtype=jnp.bool_),
        identity_domains=jnp.zeros((capacity, MAX_CARDS), dtype=jnp.uint32),
        matching_requests=jnp.zeros((capacity,), dtype=jnp.int32),
        complete_matching_traversals=jnp.zeros((capacity,), dtype=jnp.int32),
        exact_reused_results=jnp.zeros((capacity,), dtype=jnp.int32),
        supported_edges=jnp.zeros((capacity,), dtype=jnp.int32),
        avoided_duplicate_work=jnp.zeros((capacity,), dtype=jnp.int32),
        cardinality_propagation_passes=jnp.zeros((capacity,), dtype=jnp.int32),
    )


def knowledge_frame_cache_lookup(
    cache: KnowledgeFrameCache,
    *,
    frame_hash: jnp.ndarray,
    program_identity: jnp.ndarray,
    frame_id: jnp.ndarray,
    decision_domains: jnp.ndarray,
    consistent: jnp.ndarray,
    assumed_card_id: jnp.ndarray,
    assumed_identity_mask: jnp.ndarray,
    assumed_identity_domains: jnp.ndarray,
) -> tuple[jnp.ndarray, FrameSolution, jnp.ndarray]:
    """Return a frame answer only after complete collision-safe equality.

    Args:
        cache: Request-local frame storage.
        frame_hash: Non-authoritative key shortlist.
        program_identity: Exact request program identity.
        frame_id: Exact Knowledge Frame identity.
        decision_domains: Complete finite-decision context.
        consistent: Inherited Solver State consistency.
        assumed_card_id: Stable Card constrained by the solve.
        assumed_identity_mask: Identity mask assumed for that card.
        assumed_identity_domains: Complete per-card assumed domains.

    Returns:
        Exact-hit flag, stored solution, and its cardinality pass count.
    """

    empty_solution = FrameSolution(
        satisfiable=jnp.asarray(False),
        card_valid=jnp.zeros((MAX_CARDS,), dtype=jnp.bool_),
        identity_domains=jnp.zeros((MAX_CARDS,), dtype=jnp.uint32),
        matching_requests=jnp.asarray(0, dtype=jnp.int32),
        complete_matching_traversals=jnp.asarray(0, dtype=jnp.int32),
        exact_reused_results=jnp.asarray(0, dtype=jnp.int32),
        supported_edges=jnp.asarray(0, dtype=jnp.int32),
        avoided_duplicate_work=jnp.asarray(0, dtype=jnp.int32),
    )
    if cache.valid.shape[0] == 0:
        return jnp.asarray(False), empty_solution, jnp.asarray(0, dtype=jnp.int32)
    matches = (
        cache.valid
        & (cache.frame_hash == frame_hash)
        & jnp.all(cache.program_identity == program_identity[None, :], axis=1)
        & (cache.frame_id == frame_id)
        & (cache.assumed_card_id == assumed_card_id)
        & (cache.assumed_identity_mask == assumed_identity_mask)
        & (cache.consistent == consistent)
        & jnp.all(cache.decision_domains == decision_domains[None, :], axis=1)
        & jnp.all(
            cache.assumed_identity_domains == assumed_identity_domains[None, :],
            axis=1,
        )
    )
    hit = jnp.any(matches)
    row = jnp.argmax(matches).astype(jnp.int32)
    solution = FrameSolution(
        satisfiable=cache.satisfiable[row],
        card_valid=cache.card_valid[row],
        identity_domains=cache.identity_domains[row],
        matching_requests=cache.matching_requests[row],
        complete_matching_traversals=cache.complete_matching_traversals[row],
        exact_reused_results=cache.exact_reused_results[row],
        supported_edges=cache.supported_edges[row],
        avoided_duplicate_work=cache.avoided_duplicate_work[row],
    )
    return (
        hit,
        jax.tree.map(
            lambda cached, empty: jnp.where(hit, cached, empty),
            solution,
            empty_solution,
        ),
        jnp.where(
            hit,
            cache.cardinality_propagation_passes[row],
            jnp.int32(0),
        ),
    )


def knowledge_frame_cache_store(
    cache: KnowledgeFrameCache,
    *,
    frame_hash: jnp.ndarray,
    program_identity: jnp.ndarray,
    frame_id: jnp.ndarray,
    decision_domains: jnp.ndarray,
    consistent: jnp.ndarray,
    assumed_card_id: jnp.ndarray,
    assumed_identity_mask: jnp.ndarray,
    assumed_identity_domains: jnp.ndarray,
    solution: FrameSolution,
    cardinality_propagation_passes: jnp.ndarray | None = None,
) -> KnowledgeFrameCache:
    """Store one complete frame answer without replacing existing rows.

    Args:
        cache: Request-local frame storage.
        frame_hash: Non-authoritative key shortlist.
        program_identity: Exact request program identity.
        frame_id: Exact Knowledge Frame identity.
        decision_domains: Complete finite-decision context.
        consistent: Inherited Solver State consistency.
        assumed_card_id: Stable Card constrained by the solve.
        assumed_identity_mask: Identity mask assumed for that card.
        assumed_identity_domains: Complete per-card assumed domains.
        solution: Complete exact answer.
        cardinality_propagation_passes: Passes used to compute the answer.

    Returns:
        Updated storage, or the unchanged disabled/full storage.
    """

    if cache.valid.shape[0] == 0:
        return cache
    if cardinality_propagation_passes is None:
        cardinality_propagation_passes = jnp.asarray(0, dtype=jnp.int32)
    free = ~cache.valid
    has_free = jnp.any(free)
    row = jnp.argmax(free).astype(jnp.int32)

    def store(value: KnowledgeFrameCache) -> KnowledgeFrameCache:
        return value.replace(
            valid=value.valid.at[row].set(True),
            frame_hash=value.frame_hash.at[row].set(frame_hash),
            program_identity=value.program_identity.at[row].set(program_identity),
            frame_id=value.frame_id.at[row].set(frame_id),
            decision_domains=value.decision_domains.at[row].set(decision_domains),
            consistent=value.consistent.at[row].set(consistent),
            assumed_card_id=value.assumed_card_id.at[row].set(assumed_card_id),
            assumed_identity_mask=value.assumed_identity_mask.at[row].set(
                assumed_identity_mask
            ),
            assumed_identity_domains=value.assumed_identity_domains.at[row].set(
                assumed_identity_domains
            ),
            satisfiable=value.satisfiable.at[row].set(solution.satisfiable),
            card_valid=value.card_valid.at[row].set(solution.card_valid),
            identity_domains=value.identity_domains.at[row].set(
                solution.identity_domains
            ),
            matching_requests=value.matching_requests.at[row].set(
                solution.matching_requests
            ),
            complete_matching_traversals=value.complete_matching_traversals.at[row].set(
                solution.complete_matching_traversals
            ),
            exact_reused_results=value.exact_reused_results.at[row].set(
                solution.exact_reused_results
            ),
            supported_edges=value.supported_edges.at[row].set(solution.supported_edges),
            avoided_duplicate_work=value.avoided_duplicate_work.at[row].set(
                solution.avoided_duplicate_work
            ),
            cardinality_propagation_passes=(
                value.cardinality_propagation_passes.at[row].set(
                    cardinality_propagation_passes
                )
            ),
        )

    return lax.cond(has_free, store, lambda value: value, cache)


def empty_cardinality_cache(
    program: GuardedTemporalConstraintProgram,
    *,
    capacity: int,
) -> CardinalityCache:
    """Allocate request-local fixed storage for cardinality fixed points.

    Args:
        program: Program whose fixed axes determine cache row shapes.
        capacity: Maximum fixed-point answers retained for this request.

    Returns:
        Empty fixed-shape cardinality storage.
    """

    decision_capacity = program.decisions.domain_mask.shape[0]
    return CardinalityCache(
        valid=jnp.zeros((capacity,), dtype=jnp.bool_),
        cardinality_hash=jnp.zeros((capacity,), dtype=jnp.uint32),
        program_identity=jnp.zeros(
            (capacity, canonical_semantic_program_digest().size),
            dtype=jnp.uint8,
        ),
        frame_id=jnp.zeros((capacity,), dtype=jnp.int32),
        decision_domains=jnp.zeros((capacity, decision_capacity), dtype=jnp.uint32),
        input_identity_domains=jnp.zeros((capacity, MAX_CARDS), dtype=jnp.uint32),
        output_identity_domains=jnp.zeros((capacity, MAX_CARDS), dtype=jnp.uint32),
        consistent=jnp.zeros((capacity,), dtype=jnp.bool_),
        propagation_passes=jnp.zeros((capacity,), dtype=jnp.int32),
    )


def cardinality_cache_lookup(
    cache: CardinalityCache,
    *,
    cardinality_hash: jnp.ndarray,
    program_identity: jnp.ndarray,
    frame_id: jnp.ndarray,
    decision_domains: jnp.ndarray,
    input_identity_domains: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Look up a cardinality result using hash then complete key equality.

    Args:
        cache: Request-local cardinality storage.
        cardinality_hash: Non-authoritative key shortlist.
        program_identity: Exact request program identity.
        frame_id: Exact Knowledge Frame identity.
        decision_domains: Complete finite-decision context.
        input_identity_domains: Every input card domain.

    Returns:
        Hit flag, output domains, consistency, and stored pass count.
    """

    if cache.valid.shape[0] == 0:
        return (
            jnp.asarray(False),
            jnp.zeros((MAX_CARDS,), dtype=jnp.uint32),
            jnp.asarray(False),
            jnp.asarray(0, dtype=jnp.int32),
        )
    matches = (
        cache.valid
        & (cache.cardinality_hash == cardinality_hash)
        & jnp.all(cache.program_identity == program_identity[None, :], axis=1)
        & (cache.frame_id == frame_id)
        & jnp.all(cache.decision_domains == decision_domains[None, :], axis=1)
        & jnp.all(
            cache.input_identity_domains == input_identity_domains[None, :],
            axis=1,
        )
    )
    hit = jnp.any(matches)
    row = jnp.argmax(matches).astype(jnp.int32)
    return (
        hit,
        jnp.where(hit, cache.output_identity_domains[row], jnp.uint32(0)),
        hit & cache.consistent[row],
        jnp.where(hit, cache.propagation_passes[row], jnp.int32(0)),
    )


def cardinality_cache_store(
    cache: CardinalityCache,
    *,
    cardinality_hash: jnp.ndarray,
    program_identity: jnp.ndarray,
    frame_id: jnp.ndarray,
    decision_domains: jnp.ndarray,
    input_identity_domains: jnp.ndarray,
    output_identity_domains: jnp.ndarray,
    consistent: jnp.ndarray,
    propagation_passes: jnp.ndarray,
) -> CardinalityCache:
    """Store one complete cardinality result without replacing rows.

    Args:
        cache: Request-local cardinality storage.
        cardinality_hash: Non-authoritative key shortlist.
        program_identity: Exact request program identity.
        frame_id: Exact Knowledge Frame identity.
        decision_domains: Complete finite-decision context.
        input_identity_domains: Every input card domain.
        output_identity_domains: Complete propagated domains.
        consistent: Whether the fixed point is satisfiable.
        propagation_passes: Actual fixed-point passes executed.

    Returns:
        Updated storage, or the unchanged disabled/full storage.
    """

    if cache.valid.shape[0] == 0:
        return cache
    free = ~cache.valid
    has_free = jnp.any(free)
    row = jnp.argmax(free).astype(jnp.int32)

    def store(value: CardinalityCache) -> CardinalityCache:
        return value.replace(
            valid=value.valid.at[row].set(True),
            cardinality_hash=value.cardinality_hash.at[row].set(cardinality_hash),
            program_identity=value.program_identity.at[row].set(program_identity),
            frame_id=value.frame_id.at[row].set(frame_id),
            decision_domains=value.decision_domains.at[row].set(decision_domains),
            input_identity_domains=value.input_identity_domains.at[row].set(
                input_identity_domains
            ),
            output_identity_domains=value.output_identity_domains.at[row].set(
                output_identity_domains
            ),
            consistent=value.consistent.at[row].set(consistent),
            propagation_passes=value.propagation_passes.at[row].set(propagation_passes),
        )

    return lax.cond(has_free, store, lambda value: value, cache)


def empty_knowledge_work_cache(
    program: GuardedTemporalConstraintProgram,
    *,
    capacity: int,
) -> KnowledgeWorkCache:
    """Allocate all bounded knowledge reuse storage for one exact request.

    Args:
        program: Program whose fixed axes determine cache row shapes.
        capacity: Maximum rows in each performance-only store.

    Returns:
        Empty request-local stores and zeroed saturating counters.
    """

    zero = jnp.asarray(0, dtype=jnp.int32)
    return KnowledgeWorkCache(
        frames=empty_knowledge_frame_cache(program, capacity=capacity),
        cardinalities=empty_cardinality_cache(program, capacity=capacity),
        queries=empty_knowledge_query_cache(program, capacity=capacity),
        frame_solve_requests=zero,
        frame_cache_hits=zero,
        frame_cache_misses=zero,
        frame_cache_fallbacks=zero,
        query_cache_hits=zero,
        query_cache_misses=zero,
        query_cache_fallbacks=zero,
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
    )


def empty_residual_merge_cache(
    program: GuardedTemporalConstraintProgram,
    *,
    capacity: int,
) -> ResidualMergeCache:
    """Allocate an optional residual cache; zero disables merging.

    Args:
        program: Program whose Decision capacity determines exact-key shape.
        capacity: Maximum number of cached residual keys.

    Returns:
        An empty fixed-capacity residual cache.
    """

    return ResidualMergeCache(
        valid=jnp.zeros((capacity,), dtype=jnp.bool_),
        residual_hash=jnp.zeros((capacity,), dtype=jnp.uint32),
        decision_domains=jnp.zeros(
            (capacity, program.decisions.domain_mask.shape[0]), dtype=jnp.uint32
        ),
    )


def _empty_completed_state_index(
    program: GuardedTemporalConstraintProgram,
    *,
    capacity: int,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
) -> CompletedStateIndex:
    """Allocate the bounded completed-state index and contribution pools.

    The capacity statically sizes completed states, saved exact contributions,
    and complete incoming Physical Guard routes. Zero disables reuse without
    changing exact execution.

    Args:
        program: Program whose Decision and output capacities determine shapes.
        capacity: Maximum rows in each fixed-shape index pool.
        knowledge_cache_capacity: Rows in each request-local knowledge store.

    Returns:
        An empty collision-safe full-diagnostic completed-state index.
    """

    decision_capacity = program.decisions.domain_mask.shape[0]
    output_capacity = program.output_contributions.valid.shape[0]
    return CompletedStateIndex(
        state_valid=jnp.zeros((capacity,), dtype=jnp.bool_),
        state_hash=jnp.zeros((capacity,), dtype=jnp.uint32),
        state_decision_domains=jnp.zeros(
            (capacity, decision_capacity), dtype=jnp.uint32
        ),
        contribution_valid=jnp.zeros((capacity,), dtype=jnp.bool_),
        contribution_state_id=jnp.full((capacity,), -1, dtype=jnp.int32),
        contribution_follow=jnp.zeros(
            (capacity, NUM_CLASSIFIERS, MAX_ACTIONS), dtype=jnp.bool_
        ),
        contribution_violation=jnp.zeros(
            (capacity, NUM_CLASSIFIERS, MAX_ACTIONS), dtype=jnp.bool_
        ),
        contribution_application_active=jnp.zeros(
            (capacity, output_capacity), dtype=jnp.bool_
        ),
        contribution_output_active=jnp.zeros(
            (capacity, output_capacity), dtype=jnp.bool_
        ),
        contribution_output_identity_mask=jnp.zeros(
            (capacity, output_capacity), dtype=jnp.uint32
        ),
        contribution_identity_domains=jnp.zeros(
            (capacity, MAX_CARDS), dtype=jnp.uint32
        ),
        route_valid=jnp.zeros((capacity,), dtype=jnp.bool_),
        route_state_id=jnp.full((capacity,), -1, dtype=jnp.int32),
        route_decision_domains=jnp.zeros(
            (capacity, decision_capacity), dtype=jnp.uint32
        ),
        completed_branch_count=jnp.asarray(0, dtype=jnp.int32),
        reused_residual_count=jnp.asarray(0, dtype=jnp.int32),
        distinct_guard_reuse_count=jnp.asarray(0, dtype=jnp.int32),
        cache_miss_count=jnp.asarray(0, dtype=jnp.int32),
        cache_fallback_count=jnp.asarray(0, dtype=jnp.int32),
        knowledge_work=empty_knowledge_work_cache(
            program,
            capacity=knowledge_cache_capacity,
        ),
    )


def _empty_selected_completed_state_index(
    program: GuardedTemporalConstraintProgram,
    *,
    capacity: int,
    output_capacity: int,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
) -> SelectedCompletedStateIndex:
    """Allocate a bounded selected-action completed-state index.

    The capacity statically sizes state, reduced-contribution, and complete
    incoming-route rows. Zero disables reuse without changing exact execution.

    Args:
        program: Program whose Decision capacity determines exact-key shape.
        capacity: Maximum rows in each fixed-shape index pool.
        output_capacity: Catalogue-only explanatory rows retained per state.
            Ordinary selected-action solving supplies zero.
        knowledge_cache_capacity: Rows in each request-local knowledge store.

    Returns:
        An empty collision-safe selected-action index.
    """

    decision_capacity = program.decisions.domain_mask.shape[0]
    return SelectedCompletedStateIndex(
        state_valid=jnp.zeros((capacity,), dtype=jnp.bool_),
        state_hash=jnp.zeros((capacity,), dtype=jnp.uint32),
        state_decision_domains=jnp.zeros(
            (capacity, decision_capacity), dtype=jnp.uint32
        ),
        contribution=_SelectedInterpretationAggregate(
            count=jnp.zeros((capacity,), dtype=jnp.int32),
            rule_follow=jnp.zeros((capacity, NUM_CLASSIFIERS), dtype=jnp.bool_),
            rule_violation=jnp.zeros((capacity, NUM_CLASSIFIERS), dtype=jnp.bool_),
            universal_rule_violation=jnp.zeros(
                (capacity, NUM_CLASSIFIERS), dtype=jnp.bool_
            ),
            final_follow=jnp.zeros((capacity,), dtype=jnp.bool_),
            final_violation=jnp.zeros((capacity,), dtype=jnp.bool_),
            universal_final_violation=jnp.zeros((capacity,), dtype=jnp.bool_),
            output_active=jnp.zeros(
                (capacity, output_capacity),
                dtype=jnp.bool_,
            ),
            output_identity_mask=jnp.zeros(
                (capacity, output_capacity),
                dtype=jnp.uint32,
            ),
            supported_output_active=jnp.zeros(
                (capacity, output_capacity),
                dtype=jnp.bool_,
            ),
        ),
        route_valid=jnp.zeros((capacity,), dtype=jnp.bool_),
        route_state_id=jnp.full((capacity,), -1, dtype=jnp.int32),
        route_decision_domains=jnp.zeros(
            (capacity, decision_capacity), dtype=jnp.uint32
        ),
        completed_branch_count=jnp.asarray(0, dtype=jnp.int32),
        reused_residual_count=jnp.asarray(0, dtype=jnp.int32),
        distinct_guard_reuse_count=jnp.asarray(0, dtype=jnp.int32),
        cache_miss_count=jnp.asarray(0, dtype=jnp.int32),
        cache_fallback_count=jnp.asarray(0, dtype=jnp.int32),
        knowledge_work=empty_knowledge_work_cache(
            program,
            capacity=knowledge_cache_capacity,
        ),
    )


def residual_cache_lookup(
    cache: ResidualMergeCache,
    *,
    residual_hash: jnp.ndarray,
    decision_domains: jnp.ndarray,
) -> jnp.ndarray:
    """Accept a merge only after hash and every future field are equal.

    Args:
        cache: Fixed-capacity residual cache.
        residual_hash: Hash of the future-relevant residual fields.
        decision_domains: Complete future-relevant Decision domains.

    Returns:
        Whether an exactly equal residual key is already cached.
    """

    if cache.valid.shape[0] == 0:
        return jnp.asarray(False)
    matches = (
        cache.valid
        & (cache.residual_hash == residual_hash)
        & jnp.all(cache.decision_domains == decision_domains[None, :], axis=1)
    )
    return jnp.any(matches)


def residual_cache_store(
    cache: ResidualMergeCache,
    *,
    residual_hash: jnp.ndarray,
    decision_domains: jnp.ndarray,
) -> ResidualMergeCache:
    """Store one exact residual key, or continue unchanged when full.

    Args:
        cache: Fixed-capacity residual cache.
        residual_hash: Hash of the future-relevant residual fields.
        decision_domains: Complete future-relevant Decision domains.

    Returns:
        Updated cache, or the original cache when it is full or disabled.
    """

    if cache.valid.shape[0] == 0:
        return cache
    free = ~cache.valid
    has_free = jnp.any(free)
    row = jnp.argmax(free).astype(jnp.int32)
    return lax.cond(
        has_free,
        lambda value: value.replace(
            valid=value.valid.at[row].set(True),
            residual_hash=value.residual_hash.at[row].set(residual_hash),
            decision_domains=value.decision_domains.at[row].set(decision_domains),
        ),
        lambda value: value,
        cache,
    )


def query_cache_lookup(
    cache: KnowledgeQueryCache,
    *,
    kind: jnp.ndarray,
    frame_id: jnp.ndarray,
    card_id: jnp.ndarray,
    identity_mask: jnp.ndarray,
    decision_domains: jnp.ndarray,
    consistent: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return a cached answer only after collision-safe exact-key equality.

    Args:
        cache: Fixed-capacity Knowledge Query cache.
        kind: Requested Knowledge Query kind.
        frame_id: Requested owning Knowledge Frame.
        card_id: Requested Stable Card ID.
        identity_mask: Requested Candidate Identity Mask.
        decision_domains: Complete current decision context.
        consistent: Inherited Solver State consistency.

    Returns:
        A pair containing the exact-key hit flag and cached answer.
    """

    if cache.valid.shape[0] == 0:
        return jnp.asarray(False), jnp.asarray(False)
    key_hash = _knowledge_key_hash(
        kind,
        frame_id,
        card_id,
        identity_mask,
        decision_domains,
        consistent,
    )
    matches = (
        cache.valid
        & (cache.key_hash == key_hash)
        & (cache.kind == kind)
        & (cache.frame_id == frame_id)
        & (cache.card_id == card_id)
        & (cache.identity_mask == identity_mask)
        & (cache.consistent == consistent)
        & jnp.all(cache.decision_domains == decision_domains[None, :], axis=1)
    )
    hit = jnp.any(matches)
    row = jnp.argmax(matches).astype(jnp.int32)
    return hit, jnp.where(hit, cache.answer[row], False)


def query_cache_store(
    cache: KnowledgeQueryCache,
    *,
    kind: jnp.ndarray,
    frame_id: jnp.ndarray,
    card_id: jnp.ndarray,
    identity_mask: jnp.ndarray,
    decision_domains: jnp.ndarray,
    consistent: jnp.ndarray,
    answer: jnp.ndarray,
) -> KnowledgeQueryCache:
    """Store into the first free row, leaving a full cache unchanged.

    Args:
        cache: Fixed-capacity Knowledge Query cache.
        kind: Knowledge Query kind to include in the key.
        frame_id: Owning Knowledge Frame to include in the key.
        card_id: Stable Card ID to include in the key.
        identity_mask: Candidate Identity Mask to include in the key.
        decision_domains: Complete decision context to include in the key.
        consistent: Inherited Solver State consistency to include in the key.
        answer: Exact Boolean query answer.

    Returns:
        The updated cache, or the original cache when no row is free.
    """

    if cache.valid.shape[0] == 0:
        return cache
    key_hash = _knowledge_key_hash(
        kind,
        frame_id,
        card_id,
        identity_mask,
        decision_domains,
        consistent,
    )
    free = ~cache.valid
    has_free = jnp.any(free)
    row = jnp.argmax(free).astype(jnp.int32)

    def store(value):
        return value.replace(
            valid=value.valid.at[row].set(True),
            key_hash=value.key_hash.at[row].set(key_hash),
            kind=value.kind.at[row].set(kind),
            frame_id=value.frame_id.at[row].set(frame_id),
            card_id=value.card_id.at[row].set(card_id),
            identity_mask=value.identity_mask.at[row].set(identity_mask),
            decision_domains=value.decision_domains.at[row].set(decision_domains),
            consistent=value.consistent.at[row].set(consistent),
            answer=value.answer.at[row].set(answer),
        )

    return lax.cond(has_free, store, lambda value: value, cache)


def _guard_statuses(
    program: GuardedTemporalConstraintProgram,
    decision_domains: jnp.ndarray,
) -> jnp.ndarray:
    """Classify all guards from the complete referenced decision domains."""

    decision_ids = program.guards.decision_id
    safe_decisions = jnp.maximum(decision_ids, 0)
    domains = decision_domains[safe_decisions]
    allowed = program.guards.allowed_value_mask
    supported = domains & allowed
    resolved_true = (domains != 0) & ((domains & ~allowed) == 0)
    status = jnp.where(
        supported == 0,
        int(GuardStatus.IMPOSSIBLE),
        jnp.where(
            resolved_true,
            int(GuardStatus.TRUE),
            int(GuardStatus.UNRESOLVED),
        ),
    )
    return jnp.where(
        program.guards.valid,
        status,
        int(GuardStatus.UNRESOLVED),
    ).astype(jnp.int8)


def initialize_solver_state(
    program: GuardedTemporalConstraintProgram,
) -> SolverState:
    """Initialize one immutable root search node from compiled decisions.

    Args:
        program: Compiled Guarded Temporal Constraint Program.

    Returns:
        The root Solver State with all guards classified.
    """

    domains = program.decisions.domain_mask
    consistent = jnp.all(jnp.where(program.decisions.valid, domains != 0, True))
    return SolverState(
        decision_domains=domains,
        guard_status=_guard_statuses(program, domains),
        consistent=consistent,
    )


def _restore_solver_state(
    program: GuardedTemporalConstraintProgram,
    decision_domains: jnp.ndarray,
) -> SolverState:
    """Restore a checkpoint and conservatively reschedule dependent work.

    Guard status and domain consistency are materialized search state, so they
    are rebuilt immediately. All remaining propagator families are stateless:
    Knowledge Queries, identity/cardinality relations, provenance, licenses,
    verification, and output reducers reread these restored domains when the
    residual is evaluated. Recomputing from the checkpoint therefore avoids
    carrying any child-derived state into a sibling.
    """

    return SolverState(
        decision_domains=decision_domains,
        guard_status=_guard_statuses(program, decision_domains),
        consistent=jnp.all(
            jnp.where(program.decisions.valid, decision_domains != 0, True)
        ),
    )


def narrow_decision(
    state: SolverState,
    program: GuardedTemporalConstraintProgram,
    decision_id: jnp.ndarray,
    allowed_value_mask: jnp.ndarray,
) -> SolverState:
    """Return a child node narrowed by an assumption, preserving the parent.

    Args:
        state: Parent Solver State.
        program: Compiled Guarded Temporal Constraint Program.
        decision_id: Decision row to narrow.
        allowed_value_mask: Values retained by the child assumption.

    Returns:
        A new child Solver State; the parent remains unchanged.
    """

    safe_decision = jnp.maximum(decision_id, 0)
    narrowed = state.decision_domains[safe_decision] & allowed_value_mask.astype(
        jnp.uint32
    )
    domains = state.decision_domains.at[safe_decision].set(narrowed)
    child = _restore_solver_state(program, domains)
    return child.replace(consistent=state.consistent & child.consistent)


def _augment_matching(
    compatible: jnp.ndarray,
    match_slot_card: jnp.ndarray,
    start_card: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Find and apply one augmenting path without recursion."""

    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)
    # Breadth-first state records the alternating path in reverse: each newly
    # reached slot remembers its source card, and each displaced card remembers
    # the occupied slot through which it was reached.
    frontier = card_axis == start_card
    seen_cards = frontier
    seen_slots = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
    parent_slot = jnp.full((MAX_CARDS,), -1, dtype=jnp.int32)
    slot_from_card = jnp.full((MAX_CARDS,), -1, dtype=jnp.int32)
    found_slot = jnp.asarray(-1, dtype=jnp.int32)

    def expand(_, state):
        (
            current_frontier,
            current_seen_cards,
            current_seen_slots,
            current_parent_slot,
            current_slot_from_card,
            current_found_slot,
        ) = state
        active = (current_found_slot < 0) & jnp.any(current_frontier)
        edges = current_frontier[:, None] & compatible & ~current_seen_slots[None, :]
        new_slots = jnp.any(edges, axis=0) & active
        from_cards = jnp.argmax(edges, axis=0).astype(jnp.int32)
        current_slot_from_card = jnp.where(
            new_slots, from_cards, current_slot_from_card
        )
        free_slots = new_slots & (match_slot_card < 0)
        has_free = jnp.any(free_slots)
        first_free = jnp.argmax(free_slots).astype(jnp.int32)
        current_found_slot = jnp.where(
            (current_found_slot < 0) & has_free,
            first_free,
            current_found_slot,
        )

        occupied_edges = new_slots[:, None] & (
            match_slot_card[:, None] == card_axis[None, :]
        )
        discovered_cards = jnp.any(occupied_edges, axis=0) & ~current_seen_cards
        discovered_parent = jnp.argmax(occupied_edges, axis=0).astype(jnp.int32)
        current_parent_slot = jnp.where(
            discovered_cards, discovered_parent, current_parent_slot
        )
        next_frontier = discovered_cards & ~has_free
        return (
            next_frontier,
            current_seen_cards | discovered_cards,
            current_seen_slots | new_slots,
            current_parent_slot,
            current_slot_from_card,
            current_found_slot,
        )

    (
        _,
        _,
        _,
        parent_slot,
        slot_from_card,
        found_slot,
    ) = lax.fori_loop(
        0,
        MAX_CARDS,
        expand,
        (
            frontier,
            seen_cards,
            seen_slots,
            parent_slot,
            slot_from_card,
            found_slot,
        ),
    )

    def flip(_, state):
        # Walk those reverse links from the free slot and flip every alternating
        # edge. MAX_CARDS bounds the path length and keeps control flow static.
        matching, slot = state
        active = slot >= 0
        safe_slot = jnp.maximum(slot, 0)
        card = slot_from_card[safe_slot]
        safe_card = jnp.maximum(card, 0)
        previous_slot = parent_slot[safe_card]
        matching = lax.cond(
            active,
            lambda value: value.at[safe_slot].set(card),
            lambda value: value,
            matching,
        )
        return matching, jnp.where(active, previous_slot, slot)

    match_slot_card, _ = lax.fori_loop(
        0, MAX_CARDS, flip, (match_slot_card, found_slot)
    )
    return match_slot_card, found_slot >= 0


def _complete_copy_assignment(
    identity_domains: jnp.ndarray,
    card_valid: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Build one complete card-to-copy-slot matching when one exists.

    Args:
        identity_domains: Candidate Identity Mask for every Stable Card row.
        card_valid: Stable Cards that must be assigned to standard-deck copies.

    Returns:
        A tuple containing the slot-to-card matching with ``-1`` for free copy
        slots, whether every valid card was matched, and the card-by-slot
        compatibility matrix.
    """

    slot_bits = jnp.left_shift(
        jnp.asarray(1, dtype=jnp.uint32),
        _COPY_SLOT_IDENTITIES.astype(jnp.uint32),
    )
    compatible = (identity_domains[:, None] & slot_bits[None, :]) != 0
    matching = jnp.full((MAX_CARDS,), -1, dtype=jnp.int32)
    satisfiable = jnp.asarray(True, dtype=jnp.bool_)

    def match_card(card, state):
        current_matching, current_satisfiable = state

        def augment(value):
            next_matching, found = _augment_matching(compatible, value[0], card)
            return next_matching, value[1] & found

        return lax.cond(card_valid[card], augment, lambda value: value, state)

    matching, satisfiable = lax.fori_loop(
        0, MAX_CARDS, match_card, (matching, satisfiable)
    )
    return matching, satisfiable, compatible


def _has_complete_copy_assignment(
    identity_domains: jnp.ndarray,
    card_valid: jnp.ndarray,
) -> jnp.ndarray:
    """Return whether all valid cards fit standard deck multiplicities."""

    _, satisfiable, _ = _complete_copy_assignment(identity_domains, card_valid)
    return satisfiable


def enforce_copy_feasibility(
    identity_domains: jnp.ndarray,
    card_valid: jnp.ndarray,
) -> FrameSolution:
    """Enforce generalized arc consistency for standard Hanabi copies.

    One complete matching witnesses satisfiability. Fixed-shape alternating
    reachability then derives every edge that can participate in any complete
    matching, sharing the witness instead of rebuilding a matching per edge.
    This detects copy exhaustion, multiplicity conflicts, and Hall sets without
    relying on scalar counts.

    Args:
        identity_domains: Candidate Identity Mask for every Stable Card row.
        card_valid: Stable Cards participating in the selected frame.

    Returns:
        Frame feasibility and exactly supported card--Identity edges.
    """

    matching, base_satisfiable, compatible = _complete_copy_assignment(
        identity_domains, card_valid
    )
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)
    safe_matched_cards = jnp.maximum(matching, 0)
    # Rows and columns are copy slots. An edge i -> j means the card currently
    # occupying slot i can move to slot j during an alternating-path repair.
    alternating_edges = (matching[:, None] >= 0) & compatible[safe_matched_cards]
    reachability = alternating_edges | jnp.eye(MAX_CARDS, dtype=jnp.bool_)

    def close_reachability(pivot, reachable):
        """Add every slot path passing through one Floyd-Warshall pivot."""

        return reachable | (reachable[:, pivot, None] & reachable[pivot, None, :])

    reachability = lax.fori_loop(
        0,
        MAX_CARDS,
        close_reachability,
        reachability,
    )
    free_slots = matching < 0
    reaches_free_slot = jnp.any(reachability & free_slots[None, :], axis=1)
    # A forced card-to-slot edge can also release that card's currently matched
    # slot. Indexing the closure by [candidate slot, released slot] detects the
    # alternating cycle that repairs the displaced assignment.
    matched_card_slot = jnp.argmax(
        matching[:, None] == card_axis[None, :],
        axis=0,
    ).astype(jnp.int32)
    reaches_released_slot = jax.vmap(
        lambda card: reachability[:, matched_card_slot[card]]
    )(card_axis)
    supported_slots = (
        compatible
        & (free_slots[None, :] | reaches_free_slot[None, :] | reaches_released_slot)
        & card_valid[:, None]
        & base_satisfiable
    )
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int8)
    supported = jnp.any(
        supported_slots[:, None, :]
        & (_COPY_SLOT_IDENTITIES[None, None, :] == identity_axis[None, :, None]),
        axis=2,
    )
    identity_bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    )
    filtered = jnp.bitwise_or.reduce(
        jnp.where(supported, identity_bits[None, :], jnp.uint32(0)), axis=1
    )
    filtered = jnp.where(card_valid & base_satisfiable, filtered, jnp.uint32(0))
    eligible = card_valid[:, None] & (
        (identity_domains[:, None] & identity_bits[None, :]) != 0
    )
    eligible_edge_count = jnp.sum(eligible, dtype=jnp.int32)
    return FrameSolution(
        satisfiable=base_satisfiable,
        card_valid=card_valid,
        identity_domains=filtered,
        matching_requests=jnp.int32(1) + eligible_edge_count,
        complete_matching_traversals=jnp.asarray(1, dtype=jnp.int32),
        exact_reused_results=eligible_edge_count,
        supported_edges=jnp.sum(supported, dtype=jnp.int32),
        avoided_duplicate_work=eligible_edge_count,
    )


def _guard_is_true(
    program: GuardedTemporalConstraintProgram,
    decision_domains: jnp.ndarray,
    guard_id: jnp.ndarray,
) -> jnp.ndarray:
    """Return whether a guard is unconditionally active in current domains."""

    safe_guard = jnp.maximum(guard_id, 0)
    decision_id = program.guards.decision_id[safe_guard]
    safe_decision = jnp.maximum(decision_id, 0)
    domain = decision_domains[safe_decision]
    allowed = program.guards.allowed_value_mask[safe_guard]
    resolved_true = (domain != 0) & ((domain & ~allowed) == 0)
    return (guard_id < 0) | (
        program.guards.valid[safe_guard]
        & program.decisions.valid[safe_decision]
        & resolved_true
    )


def _frame_boundary(
    program: GuardedTemporalConstraintProgram, frame_id: jnp.ndarray
) -> jnp.ndarray:
    """Return the selected frame boundary through a padded-safe lookup."""

    safe_frame = jnp.maximum(frame_id, 0)
    return program.knowledge_frames.boundary[safe_frame]


def _source_is_active(
    program: GuardedTemporalConstraintProgram,
    state: SolverState,
    source_id: jnp.ndarray,
    frame_id: jnp.ndarray,
) -> jnp.ndarray:
    """Resolve boundary availability for one enabled semantic source."""

    safe_source = jnp.maximum(source_id, 0)
    source_valid = program.sources.valid[safe_source]
    available = program.sources.available_from_boundary[safe_source] <= _frame_boundary(
        program, frame_id
    )
    return (source_id < 0) | (source_valid & available)


def _required_sources_are_active(
    program: GuardedTemporalConstraintProgram,
    state: SolverState,
    required_source_ids: jnp.ndarray,
    required_source_count: jnp.ndarray,
    frame_id: jnp.ndarray,
) -> jnp.ndarray:
    """Require every declared prerequisite Source to remain frame-active."""

    arity = required_source_ids.shape[0]
    count = required_source_count.astype(jnp.int32)
    required = jnp.arange(arity, dtype=jnp.int32) < count
    source_capacity = program.sources.valid.shape[0]
    source_ids = required_source_ids.astype(jnp.int32)
    in_range = (source_ids >= 0) & (source_ids < source_capacity)
    safe_source_ids = jnp.clip(source_ids, 0, source_capacity - 1)
    source_active = jax.vmap(
        lambda source_id: _source_is_active(
            program,
            state,
            source_id,
            frame_id,
        )
    )(safe_source_ids)
    return (
        (count >= 0)
        & (count <= arity)
        & jnp.all(~required | (in_range & source_active))
    )


def _license_required_sources_are_active(
    program: GuardedTemporalConstraintProgram,
    state: SolverState,
    licenses: ActionLicenseTable,
    frame_id: jnp.ndarray,
) -> jnp.ndarray:
    """Resolve every Action License's conjunctive Source prerequisites."""

    return jax.vmap(
        lambda source_ids, source_count: _required_sources_are_active(
            program,
            state,
            source_ids,
            source_count,
            frame_id,
        )
    )(licenses.required_source_ids, licenses.required_source_count)


def _physical_predicate_conjunction_holds(
    predicate_count: jnp.ndarray,
    physical_card_ids: jnp.ndarray,
    physical_identity_masks: jnp.ndarray,
    physical_identity_domains: jnp.ndarray,
) -> jnp.ndarray:
    """Return whether every declared physical predicate holds.

    ``predicate_count`` may be scalar for one Action License or batched across
    the license table.  Only the declared prefix participates; schema
    validation separately requires canonical ``(-1, 0)`` padding.
    """

    predicate_axis = jnp.arange(physical_card_ids.shape[-1], dtype=jnp.int32)
    declared = predicate_axis < predicate_count.astype(jnp.int32)[..., None]
    safe_cards = jnp.clip(physical_card_ids, 0, MAX_CARDS - 1)
    supported = (physical_identity_domains[safe_cards] & physical_identity_masks) != 0
    return jnp.all(~declared | supported, axis=-1)


def physical_predicate_set_truth(
    predicate_sets: PhysicalPredicateSetTable,
    physical_identity_domains: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return possible and proven truth for every canonical physical DNF set.

    MATCH and EXCLUDE atoms are evaluated three-valuedly against symbolic card
    domains. A set can therefore remain possible without being proven before
    exact semantic partitioning. Once every referenced atom has induced an
    exact cell, the two results coincide.

    Args:
        predicate_sets: Fixed-shape OR-of-AND physical predicates.
        physical_identity_domains: Candidate Identity Mask by Stable Card ID.

    Returns:
        Boolean vectors ``(possible, proven)`` on the predicate-set row axis.
    """

    set_axis = jnp.arange(predicate_sets.valid.size, dtype=jnp.int32)
    set_active = predicate_sets.valid & (set_axis < predicate_sets.count)
    clause_axis = jnp.arange(
        MAX_PHYSICAL_PREDICATE_CLAUSES,
        dtype=jnp.int32,
    )
    clause_active = clause_axis[None, :] < predicate_sets.clause_count[:, None]
    atom_axis = jnp.arange(MAX_PHYSICAL_PREDICATE_ATOMS, dtype=jnp.int32)
    atom_active = clause_active[:, :, None] & (
        atom_axis[None, None, :] < predicate_sets.atom_count[:, :, None]
    )
    safe_cards = jnp.clip(predicate_sets.physical_card_ids, 0, MAX_CARDS - 1)
    domains = physical_identity_domains[safe_cards]
    masks = predicate_sets.identity_masks
    matches_possible = (domains & masks) != 0
    matches_proven = (domains != 0) & ((domains & ~masks) == 0)
    excludes_possible = (domains & ~masks) != 0
    excludes_proven = (domains != 0) & ((domains & masks) == 0)
    excludes = predicate_sets.polarity == int(PhysicalPredicatePolarity.EXCLUDE)
    atom_possible = jnp.where(excludes, excludes_possible, matches_possible)
    atom_proven = jnp.where(excludes, excludes_proven, matches_proven)
    clause_possible = clause_active & jnp.all(
        ~atom_active | atom_possible,
        axis=-1,
    )
    clause_proven = clause_active & jnp.all(
        ~atom_active | atom_proven,
        axis=-1,
    )
    return (
        set_active & jnp.any(clause_possible, axis=-1),
        set_active & jnp.any(clause_proven, axis=-1),
    )


@struct.dataclass
class PredicateFormulaTruth:
    """Three-valued truth for every shared Predicate Formula row."""

    possible: jnp.ndarray
    proven: jnp.ndarray


def predicate_formula_truth(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    state: SolverState,
    physical_identity_domains: jnp.ndarray,
    predicate_set_truth: tuple[jnp.ndarray, jnp.ndarray] | None = None,
) -> PredicateFormulaTruth:
    """Evaluate the canonical topological formula table once.

    ``possible`` means that at least one assignment in the symbolic physical
    cell satisfies the row; ``proven`` means every assignment does. Source
    availability is exact in one frame, while physical leaves inherit the
    three-valued truth of their shared DNF set.
    """

    formulas = program.predicate_formulas
    set_possible, set_proven = (
        physical_predicate_set_truth(
            program.physical_predicate_sets,
            physical_identity_domains,
        )
        if predicate_set_truth is None
        else predicate_set_truth
    )
    initial = (
        jnp.zeros_like(formulas.valid),
        jnp.zeros_like(formulas.valid),
    )

    def evaluate(row_id: jnp.ndarray, truth):
        possible, proven = truth
        kind = formulas.kind[row_id].astype(jnp.int32)
        safe_set = jnp.clip(
            formulas.physical_predicate_set_id[row_id],
            0,
            set_possible.size - 1,
        )
        safe_source = jnp.clip(
            formulas.source_id[row_id],
            0,
            program.sources.valid.size - 1,
        )
        safe_left = jnp.clip(formulas.left_id[row_id], 0, formulas.valid.size - 1)
        safe_right = jnp.clip(
            formulas.right_id[row_id],
            0,
            formulas.valid.size - 1,
        )
        source_active = _source_is_active(
            program,
            state,
            safe_source,
            frame_id,
        )
        left_possible = possible[safe_left]
        left_proven = proven[safe_left]
        right_possible = possible[safe_right]
        right_proven = proven[safe_right]
        row_possible = jnp.select(
            (
                kind == int(PredicateFormulaKind.PHYSICAL_SET),
                kind == int(PredicateFormulaKind.SOURCE_ACTIVE),
                kind == int(PredicateFormulaKind.NOT),
                kind == int(PredicateFormulaKind.AND),
                kind == int(PredicateFormulaKind.OR),
            ),
            (
                set_possible[safe_set],
                source_active,
                ~left_proven,
                left_possible & right_possible,
                left_possible | right_possible,
            ),
            default=False,
        )
        row_proven = jnp.select(
            (
                kind == int(PredicateFormulaKind.PHYSICAL_SET),
                kind == int(PredicateFormulaKind.SOURCE_ACTIVE),
                kind == int(PredicateFormulaKind.NOT),
                kind == int(PredicateFormulaKind.AND),
                kind == int(PredicateFormulaKind.OR),
            ),
            (
                set_proven[safe_set],
                source_active,
                ~left_possible,
                left_proven & right_proven,
                left_proven | right_proven,
            ),
            default=False,
        )
        active = formulas.valid[row_id]
        return (
            possible.at[row_id].set(active & row_possible),
            proven.at[row_id].set(active & row_proven),
        )

    possible, proven = lax.fori_loop(0, formulas.count, evaluate, initial)
    return PredicateFormulaTruth(possible=possible, proven=proven)


def _predicate_formula_gate_holds(
    truth: PredicateFormulaTruth,
    formula_id: jnp.ndarray,
    expected: jnp.ndarray,
) -> jnp.ndarray:
    """Resolve optional expected formula references in an exact semantic cell."""

    in_range = (formula_id >= 0) & (formula_id < truth.possible.size)
    safe_formula = jnp.clip(formula_id, 0, truth.possible.size - 1)
    expected_holds = jnp.where(
        expected,
        truth.proven[safe_formula],
        ~truth.possible[safe_formula],
    )
    return (formula_id < 0) | (in_range & expected_holds)


def _physical_predicate_set_conjunction_truth(
    predicate_sets: PhysicalPredicateSetTable,
    reference_count: jnp.ndarray,
    predicate_set_ids: jnp.ndarray,
    predicate_set_expected: jnp.ndarray,
    physical_identity_domains: jnp.ndarray,
    predicate_set_truth: tuple[jnp.ndarray, jnp.ndarray] | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Evaluate a fixed-width conjunction of expected predicate-set truths."""

    set_possible, set_proven = (
        physical_predicate_set_truth(
            predicate_sets,
            physical_identity_domains,
        )
        if predicate_set_truth is None
        else predicate_set_truth
    )
    reference_axis = jnp.arange(predicate_set_ids.shape[-1], dtype=jnp.int32)
    declared = reference_axis < reference_count.astype(jnp.int32)[..., None]
    in_range = (predicate_set_ids >= 0) & (
        predicate_set_ids < predicate_sets.valid.size
    )
    safe_ids = jnp.clip(predicate_set_ids, 0, predicate_sets.valid.size - 1)
    expected = predicate_set_expected.astype(jnp.bool_)
    reference_possible = jnp.where(
        expected,
        set_possible[safe_ids],
        ~set_proven[safe_ids],
    )
    reference_proven = jnp.where(
        expected,
        set_proven[safe_ids],
        ~set_possible[safe_ids],
    )
    valid_count = (reference_count >= 0) & (
        reference_count <= predicate_set_ids.shape[-1]
    )
    return (
        valid_count
        & jnp.all(~declared | (in_range & reference_possible), axis=-1),
        valid_count
        & jnp.all(~declared | (in_range & reference_proven), axis=-1),
    )


def _evidence_is_available(
    program: GuardedTemporalConstraintProgram,
    state: SolverState,
    evidence_id: jnp.ndarray,
    frame_id: jnp.ndarray,
) -> jnp.ndarray:
    """Resolve one explicit frame-local Evidence Availability row."""

    safe_evidence = jnp.maximum(evidence_id, 0)
    row = program.evidence_availability
    available = (
        row.valid[safe_evidence]
        & row.available[safe_evidence]
        & (row.frame_id[safe_evidence] == frame_id)
        & _guard_is_true(program, state.decision_domains, row.guard_id[safe_evidence])
        & _source_is_active(program, state, row.source_id[safe_evidence], frame_id)
    )
    return (evidence_id < 0) | available


def _provenance_activation(
    program: GuardedTemporalConstraintProgram,
    state: SolverState,
    frame_id: jnp.ndarray,
) -> jnp.ndarray:
    """Evaluate acyclic provenance rows in compiler order."""

    table = program.provenance
    parent_axis = jnp.arange(table.parent_ids.shape[1], dtype=jnp.int32)
    active = jnp.zeros_like(table.valid)

    def activate(index, current):
        parents = table.parent_ids[index]
        parent_valid = parent_axis < table.parent_count[index]
        safe_parents = jnp.maximum(parents, 0)
        parents_active = jnp.all(jnp.where(parent_valid, current[safe_parents], True))
        row_active = (
            table.valid[index]
            & (table.boundary[index] <= _frame_boundary(program, frame_id))
            & parents_active
            & _guard_is_true(program, state.decision_domains, table.guard_id[index])
            & _source_is_active(program, state, table.source_id[index], frame_id)
            & _evidence_is_available(program, state, table.evidence_id[index], frame_id)
        )
        return current.at[index].set(row_active)

    return lax.fori_loop(0, table.count, activate, active)


def _propagate_cardinalities(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    identity_domains: jnp.ndarray,
    state: SolverState,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Propagate exact lower and upper bounds to a monotone fixed point."""

    table = program.cardinalities
    member_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)

    def pass_once(propagation_state):
        start_domains, start_consistent, _ = propagation_state

        def apply_row(index, row_state):
            current_domains, current_consistent = row_state
            members = table.member_card_ids[index]
            member_valid = member_axis < table.member_count[index]
            safe_members = jnp.maximum(members, 0)
            member_domains = current_domains[safe_members]
            mask = table.identity_mask[index]
            possible = member_valid & ((member_domains & mask) != 0)
            definite = member_valid & ((member_domains & ~mask) == 0)
            possible_count = jnp.sum(possible, dtype=jnp.int32)
            definite_count = jnp.sum(definite, dtype=jnp.int32)
            applies = (
                table.valid[index]
                & (table.frame_id[index] == frame_id)
                & _guard_is_true(program, state.decision_domains, table.guard_id[index])
                & _source_is_active(program, state, table.source_id[index], frame_id)
            )
            row_consistent = (definite_count <= table.maximum_count[index]) & (
                possible_count >= table.minimum_count[index]
            )
            force_out = applies & (definite_count == table.maximum_count[index])
            force_in = applies & (possible_count == table.minimum_count[index])

            def update_member(member_index, domains):
                card = safe_members[member_index]
                old = domains[card]
                remove = force_out & possible[member_index] & ~definite[member_index]
                require = force_in & possible[member_index] & ~definite[member_index]
                narrowed = jnp.where(remove, old & ~mask, old)
                narrowed = jnp.where(require, narrowed & mask, narrowed)
                return lax.cond(
                    member_valid[member_index],
                    lambda value: value.at[card].set(narrowed),
                    lambda value: value,
                    domains,
                )

            current_domains = lax.fori_loop(
                0, MAX_CARDS, update_member, current_domains
            )
            current_consistent = current_consistent & (~applies | row_consistent)
            return current_domains, current_consistent

        next_domains, next_consistent = lax.fori_loop(
            0,
            table.count,
            apply_row,
            (start_domains, start_consistent),
        )
        changed = jnp.any(next_domains != start_domains)
        return next_domains, next_consistent, changed

    def condition(loop_state):
        iteration, _, consistent, changed = loop_state
        return (iteration < MAX_CARDS * NUM_IDENTITIES) & consistent & changed

    def body(loop_state):
        iteration, domains, consistent, _ = loop_state
        next_domains, next_consistent, changed = pass_once((domains, consistent, True))
        nonempty = jnp.all(domains != 0)
        return iteration + 1, next_domains, next_consistent & nonempty, changed

    passes, domains, consistent, _ = lax.while_loop(
        condition,
        body,
        (
            jnp.asarray(0, dtype=jnp.int32),
            identity_domains,
            jnp.asarray(True, dtype=jnp.bool_),
            jnp.asarray(True, dtype=jnp.bool_),
        ),
    )
    return domains, consistent, passes


@struct.dataclass
class _PlayConnectionPackageStaticRelations:
    """Program-static indices for canonical Play Connection packages."""

    prerequisite_connection_exists: jnp.ndarray
    safe_connection_decisions: jnp.ndarray
    safe_prerequisite_decisions: jnp.ndarray
    safe_connection_cards: jnp.ndarray
    safe_prerequisite_cards: jnp.ndarray
    owned_prerequisite: jnp.ndarray


@struct.dataclass
class _ExactStaticPlan:
    """Program-static structure shared by every exact semantic cell."""

    output_destination_order: jnp.ndarray
    connection_packages: _PlayConnectionPackageStaticRelations


def _compile_play_connection_package_static_relations(
    program: GuardedTemporalConstraintProgram,
) -> _PlayConnectionPackageStaticRelations:
    """Compile structural Play Connection relations once per exact program."""

    connections = program.play_connections
    prerequisites = program.play_prerequisites
    connection_axis = jnp.arange(connections.valid.size, dtype=jnp.int32)
    prerequisite_axis = jnp.arange(prerequisites.valid.size, dtype=jnp.int32)
    safe_prerequisite_connections = jnp.clip(
        prerequisites.connection_id,
        0,
        connections.valid.size - 1,
    )
    prerequisite_connection_exists = (
        (prerequisites.connection_id >= 0)
        & (prerequisites.connection_id < connections.valid.size)
        & connections.valid[safe_prerequisite_connections]
    )
    owned_prerequisite = (
        prerequisites.valid[None, :]
        & prerequisite_connection_exists[None, :]
        & (
            prerequisite_axis[None, :]
            >= connections.prerequisite_start[:, None]
        )
        & (
            prerequisite_axis[None, :]
            < (
                connections.prerequisite_start
                + connections.prerequisite_count
            )[:, None]
        )
        & (prerequisites.connection_id[None, :] == connection_axis[:, None])
    )
    return _PlayConnectionPackageStaticRelations(
        prerequisite_connection_exists=prerequisite_connection_exists,
        safe_connection_decisions=jnp.maximum(
            connections.identity_decision_id,
            0,
        ),
        safe_prerequisite_decisions=jnp.maximum(
            prerequisites.identity_decision_id,
            0,
        ),
        safe_connection_cards=jnp.maximum(connections.focus_card_id, 0),
        safe_prerequisite_cards=jnp.maximum(prerequisites.card_id, 0),
        owned_prerequisite=owned_prerequisite,
    )


def _compile_exact_static_plan(
    program: GuardedTemporalConstraintProgram,
) -> _ExactStaticPlan:
    """Compile exact reducer structure that is invariant across search cells."""

    outputs = program.output_contributions
    row_ids = jnp.arange(outputs.valid.shape[0], dtype=jnp.int32)
    return _ExactStaticPlan(
        output_destination_order=jnp.lexsort(
            (
                row_ids,
                outputs.auxiliary_index,
                outputs.target_index,
                outputs.kind.astype(jnp.int32),
                ~outputs.valid,
            )
        ),
        connection_packages=(
            _compile_play_connection_package_static_relations(program)
        ),
    )


@struct.dataclass
class _PlayConnectionPackageRelations:
    """Resolved predicates shared by connection propagation and projection."""

    connection_active: jnp.ndarray
    focus_card_id: jnp.ndarray
    focus_identity_mask: jnp.ndarray
    prerequisite_active: jnp.ndarray
    prerequisite_card_id: jnp.ndarray
    prerequisite_identity_mask: jnp.ndarray
    owned_prerequisite: jnp.ndarray


def _play_connection_package_relations(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    state: SolverState,
    physical_identity_domains: jnp.ndarray,
    static_relations: _PlayConnectionPackageStaticRelations | None = None,
    formula_truth: PredicateFormulaTruth | None = None,
    predicate_set_truth: tuple[jnp.ndarray, jnp.ndarray] | None = None,
) -> _PlayConnectionPackageRelations:
    """Resolve canonical focus-and-prerequisite Play Connection packages.

    The returned masks are observer-relative compiler domains narrowed only by
    their declared Identity Decisions. No archive physical identity is read.
    Consumers may therefore use this one representation both to propagate a
    Knowledge Frame and to test a verified exact symbolic cell.
    """

    connections = program.play_connections
    prerequisites = program.play_prerequisites
    static_relations = (
        _compile_play_connection_package_static_relations(program)
        if static_relations is None
        else static_relations
    )
    card_valid = physical_identity_domains != 0
    focus_identity_mask = connections.focus_identity_mask & jnp.where(
        connections.identity_decision_id >= 0,
        state.decision_domains[static_relations.safe_connection_decisions],
        jnp.uint32(_FULL_IDENTITY_MASK),
    )
    prerequisite_identity_mask = prerequisites.identity_mask & jnp.where(
        prerequisites.identity_decision_id >= 0,
        state.decision_domains[static_relations.safe_prerequisite_decisions],
        jnp.uint32(_FULL_IDENTITY_MASK),
    )
    connection_predicate_sets_proven = _physical_predicate_set_conjunction_truth(
        program.physical_predicate_sets,
        connections.physical_predicate_set_count,
        connections.physical_predicate_set_ids,
        connections.physical_predicate_set_expected,
        physical_identity_domains,
        predicate_set_truth,
    )[1]
    formula_truth = (
        predicate_formula_truth(
            program,
            frame_id,
            state,
            physical_identity_domains,
            predicate_set_truth=predicate_set_truth,
        )
        if formula_truth is None
        else formula_truth
    )
    connection_formula_active = _predicate_formula_gate_holds(
        formula_truth,
        connections.formula_id,
        connections.formula_expected,
    )
    connection_active = (
        connections.valid
        & card_valid[static_relations.safe_connection_cards]
        & connection_predicate_sets_proven
        & connection_formula_active
        & jax.vmap(
            lambda guard_id: _guard_is_true(
                program,
                state.decision_domains,
                guard_id,
            )
        )(connections.guard_id)
        & jax.vmap(
            lambda source_id: _source_is_active(
                program,
                state,
                source_id,
                frame_id,
            )
        )(connections.source_id)
    )
    prerequisite_active = (
        prerequisites.valid
        & static_relations.prerequisite_connection_exists
        & card_valid[static_relations.safe_prerequisite_cards]
        & jax.vmap(
            lambda guard_id: _guard_is_true(
                program,
                state.decision_domains,
                guard_id,
            )
        )(prerequisites.guard_id)
        & jax.vmap(
            lambda source_id: _source_is_active(
                program,
                state,
                source_id,
                frame_id,
            )
        )(prerequisites.source_id)
    )
    return _PlayConnectionPackageRelations(
        connection_active=connection_active,
        focus_card_id=static_relations.safe_connection_cards,
        focus_identity_mask=focus_identity_mask,
        prerequisite_active=prerequisite_active,
        prerequisite_card_id=static_relations.safe_prerequisite_cards,
        prerequisite_identity_mask=prerequisite_identity_mask,
        owned_prerequisite=static_relations.owned_prerequisite,
    )


def _play_connection_package_holds(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    state: SolverState,
    physical_identity_domains: jnp.ndarray,
    static_relations: _PlayConnectionPackageStaticRelations | None = None,
    formula_truth: PredicateFormulaTruth | None = None,
    predicate_set_truth: tuple[jnp.ndarray, jnp.ndarray] | None = None,
) -> jnp.ndarray:
    """Return which canonical Play Connection packages hold in one exact cell."""

    relations = _play_connection_package_relations(
        program,
        frame_id,
        state,
        physical_identity_domains,
        static_relations,
        formula_truth,
        predicate_set_truth,
    )
    focus_supported = (
        physical_identity_domains[relations.focus_card_id]
        & relations.focus_identity_mask
    ) != 0
    prerequisite_supported = (
        physical_identity_domains[relations.prerequisite_card_id]
        & relations.prerequisite_identity_mask
    ) != 0
    active_owned_prerequisite = (
        relations.owned_prerequisite
        & relations.prerequisite_active[None, :]
    )
    complete_package = jnp.sum(
        active_owned_prerequisite,
        axis=1,
        dtype=jnp.int32,
    ) == program.play_connections.prerequisite_count
    prerequisites_supported = jnp.all(
        ~active_owned_prerequisite | prerequisite_supported[None, :],
        axis=1,
    )
    return (
        relations.connection_active
        & focus_supported
        & complete_package
        & prerequisites_supported
    )


def _apply_identity_relations(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    state: SolverState,
    identity_domains: jnp.ndarray,
    card_valid: jnp.ndarray,
) -> jnp.ndarray:
    """Apply active typed card--Identity relations without guessing guards."""

    provenance_active = _provenance_activation(program, state, frame_id)

    def apply_table(
        table,
        card_field: str,
        mask_field: str,
        decision_field: str,
        provenance_field: str | None = None,
        row_enabled: jnp.ndarray | None = None,
        row_active: jnp.ndarray | None = None,
        resolved_masks: jnp.ndarray | None = None,
    ):
        cards = getattr(table, card_field)
        masks = getattr(table, mask_field)
        decision_ids = getattr(table, decision_field)
        if row_enabled is None:
            row_enabled = jnp.ones_like(table.valid)

        def apply_row(index, domains):
            card = cards[index]
            safe_card = jnp.maximum(card, 0)
            decision = decision_ids[index]
            safe_decision = jnp.maximum(decision, 0)
            if resolved_masks is None:
                relation_mask = masks[index].astype(jnp.uint32) & jnp.where(
                    decision >= 0,
                    state.decision_domains[safe_decision],
                    jnp.uint32(_FULL_IDENTITY_MASK),
                )
            else:
                relation_mask = resolved_masks[index]
            provenance_id = (
                jnp.asarray(-1, dtype=jnp.int32)
                if provenance_field is None
                else getattr(table, provenance_field)[index]
            )
            safe_provenance = jnp.maximum(provenance_id, 0)
            base_active = (
                card_valid[safe_card]
                & _guard_is_true(
                    program,
                    state.decision_domains,
                    table.guard_id[index],
                )
                & _source_is_active(
                    program,
                    state,
                    table.source_id[index],
                    frame_id,
                )
                if row_active is None
                else row_active[index]
            )
            active = (
                table.valid[index]
                & row_enabled[index]
                & base_active
                & ((provenance_id < 0) | provenance_active[safe_provenance])
            )
            narrowed = (domains[safe_card] & relation_mask).astype(jnp.uint32)
            return domains.at[safe_card].set(
                jnp.where(active, narrowed, domains[safe_card])
            )

        return lax.fori_loop(0, table.count, apply_row, identity_domains)

    connections = program.play_connections
    prerequisites = program.play_prerequisites
    connection_axis = jnp.arange(connections.valid.size, dtype=jnp.int32)
    safe_prerequisite_connections = jnp.clip(
        prerequisites.connection_id,
        0,
        connections.valid.size - 1,
    )
    prerequisite_connection_exists = (
        (prerequisites.connection_id >= 0)
        & (prerequisites.connection_id < connections.valid.size)
        & connections.valid[safe_prerequisite_connections]
    )

    # Historical clue lanes share one accepted-source guard.  Each connection
    # and its prerequisite slice is a disjunctive package; different Sources
    # remain independent conjuncts.
    packaged_connections = (
        connections.valid
        & (connections.guard_id >= 0)
    )
    packaged_prerequisites = (
        prerequisites.valid
        & prerequisite_connection_exists
        & packaged_connections[safe_prerequisite_connections]
    )
    relations = _play_connection_package_relations(
        program,
        frame_id,
        state,
        identity_domains,
    )

    identity_domains = apply_table(
        connections,
        "focus_card_id",
        "focus_identity_mask",
        "identity_decision_id",
        row_enabled=~packaged_connections,
        row_active=relations.connection_active,
        resolved_masks=relations.focus_identity_mask,
    )
    identity_domains = apply_table(
        prerequisites,
        "card_id",
        "identity_mask",
        "identity_decision_id",
        row_enabled=~packaged_prerequisites,
        row_active=relations.prerequisite_active,
        resolved_masks=relations.prerequisite_identity_mask,
    )
    identity_domains = apply_table(
        program.witnesses,
        "card_id",
        "identity_mask",
        "identity_decision_id",
        "provenance_id",
    )

    connection_masks = relations.focus_identity_mask
    prerequisite_masks = relations.prerequisite_identity_mask
    safe_connection_cards = relations.focus_card_id
    safe_prerequisite_cards = relations.prerequisite_card_id
    connection_active = packaged_connections & relations.connection_active
    prerequisite_active = packaged_prerequisites & relations.prerequisite_active
    owned_prerequisite = (
        relations.owned_prerequisite & prerequisite_active[None, :]
    )
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)
    prerequisite_for_card = (
        owned_prerequisite[:, :, None]
        & (safe_prerequisite_cards[None, :, None] == card_axis[None, None, :])
    )
    package_mentions_card = jnp.any(prerequisite_for_card, axis=1)
    package_card_masks = jnp.bitwise_and.reduce(
        jnp.where(
            prerequisite_for_card,
            prerequisite_masks[None, :, None],
            jnp.uint32(_FULL_IDENTITY_MASK),
        ),
        axis=1,
    )
    same_package_group = (
        packaged_connections[:, None]
        & packaged_connections[None, :]
        & (connections.source_id[:, None] == connections.source_id[None, :])
        & (connections.guard_id[:, None] == connections.guard_id[None, :])
        & (
            connections.focus_card_id[:, None]
            == connections.focus_card_id[None, :]
        )
    )
    earlier_connection = connection_axis[None, :] < connection_axis[:, None]
    package_group_leader = packaged_connections & ~jnp.any(
        same_package_group & earlier_connection,
        axis=1,
    )

    def apply_package_group(index, domains):
        group = same_package_group[index]
        focus_card = safe_connection_cards[index]
        focus_compatible = (
            (domains[safe_connection_cards] & connection_masks) != 0
        )
        prerequisites_compatible = jnp.all(
            ~package_mentions_card
            | ((domains[None, :] & package_card_masks) != 0),
            axis=1,
        )
        compatible = (
            group
            & connection_active
            & focus_compatible
            & prerequisites_compatible
        )
        focus_support = jnp.bitwise_or.reduce(
            jnp.where(compatible, connection_masks, jnp.uint32(0))
        )
        group_mentions_card = jnp.any(
            group[:, None] & package_mentions_card,
            axis=0,
        )
        # A compatible package that omits a card leaves that card unconstrained.
        package_card_support = jnp.where(
            package_mentions_card,
            package_card_masks,
            jnp.uint32(_FULL_IDENTITY_MASK),
        )
        prerequisite_support = jnp.bitwise_or.reduce(
            jnp.where(
                compatible[:, None],
                package_card_support,
                jnp.uint32(0),
            ),
            axis=0,
        )
        narrowed = jnp.where(
            group_mentions_card,
            domains & prerequisite_support,
            domains,
        )
        narrowed = narrowed.at[focus_card].set(
            narrowed[focus_card] & focus_support
        )
        group_active = package_group_leader[index] & connection_active[index]
        return jnp.where(group_active, narrowed, domains)

    # Package compatibility is domain-dependent, so independent source groups
    # are propagated to a monotone fixed point rather than relying on row order.
    def package_condition(loop_state):
        iteration, _, changed = loop_state
        return changed & (iteration < MAX_CARDS * NUM_IDENTITIES)

    def package_body(loop_state):
        iteration, domains, _ = loop_state
        narrowed = lax.fori_loop(
            0,
            connections.count,
            apply_package_group,
            domains,
        )
        return iteration + jnp.int32(1), narrowed, jnp.any(narrowed != domains)

    _, identity_domains, _ = lax.while_loop(
        package_condition,
        package_body,
        (
            jnp.asarray(0, dtype=jnp.int32),
            identity_domains,
            jnp.asarray(True, dtype=jnp.bool_),
        ),
    )
    return identity_domains


def _prepare_knowledge_frame_domains(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    state: SolverState,
    assumed_card_id: jnp.ndarray,
    assumed_identity_mask: jnp.ndarray,
    assumed_identity_domains: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Build the exact domains entering cardinality propagation."""

    restrictions = program.identity_restrictions
    domains = jnp.full((MAX_CARDS,), _FULL_IDENTITY_MASK, dtype=jnp.uint32)
    card_valid = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)

    def apply_restriction(index, restriction_state):
        current_domains, current_valid = restriction_state
        card = restrictions.card_id[index]
        safe_card = jnp.maximum(card, 0)
        applies = (
            restrictions.valid[index]
            & (restrictions.frame_id[index] == frame_id)
            & _guard_is_true(
                program, state.decision_domains, restrictions.guard_id[index]
            )
            & _source_is_active(program, state, restrictions.source_id[index], frame_id)
            & _evidence_is_available(
                program, state, restrictions.evidence_id[index], frame_id
            )
            & (card >= 0)
            & (card < MAX_CARDS)
        )
        narrowed = (
            current_domains[safe_card] & restrictions.allowed_identity_mask[index]
        )
        current_domains = current_domains.at[safe_card].set(
            jnp.where(applies, narrowed, current_domains[safe_card])
        )
        current_valid = current_valid.at[safe_card].set(
            current_valid[safe_card] | applies
        )
        return current_domains, current_valid

    domains, card_valid = lax.fori_loop(
        0,
        restrictions.count,
        apply_restriction,
        (domains, card_valid),
    )
    safe_assumed_card = jnp.maximum(assumed_card_id, 0)
    assumption_applies = (assumed_card_id >= 0) & (assumed_card_id < MAX_CARDS)
    assumed_domain = domains[safe_assumed_card] & assumed_identity_mask
    domains = domains.at[safe_assumed_card].set(
        jnp.where(
            assumption_applies,
            assumed_domain,
            domains[safe_assumed_card],
        )
    )
    card_valid = card_valid.at[safe_assumed_card].set(
        card_valid[safe_assumed_card] | assumption_applies
    )
    assumed_valid = assumed_identity_domains != 0
    domains = jnp.where(
        assumed_valid,
        domains & assumed_identity_domains,
        domains,
    )
    card_valid |= assumed_valid
    domains = _apply_identity_relations(program, frame_id, state, domains, card_valid)
    nonempty = jnp.all(jnp.where(card_valid, domains != 0, True))
    return domains, card_valid, nonempty


def solve_knowledge_frame(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    state: SolverState | None = None,
    *,
    assumed_card_id: jnp.ndarray | None = None,
    assumed_identity_mask: jnp.ndarray | None = None,
    assumed_identity_domains: jnp.ndarray | None = None,
) -> FrameSolution:
    """Solve exact Physical Card Identity feasibility for one frame.

    Args:
        program: Compiled Guarded Temporal Constraint Program.
        frame_id: Knowledge Frame row to solve.
        state: Optional already-narrowed Solver State.
        assumed_card_id: Optional Stable Card constrained by a subsolve.
        assumed_identity_mask: Candidate Identity Mask required by the subsolve.
        assumed_identity_domains: Optional per-card domains conjoined with the
            compiled frame.

    Returns:
        Frame satisfiability and exactly supported identity domains.
    """

    if state is None:
        state = initialize_solver_state(program)
    if assumed_card_id is None:
        assumed_card_id = jnp.asarray(-1, dtype=jnp.int32)
    if assumed_identity_mask is None:
        assumed_identity_mask = jnp.asarray(_FULL_IDENTITY_MASK, dtype=jnp.uint32)
    if assumed_identity_domains is None:
        assumed_identity_domains = jnp.zeros((MAX_CARDS,), dtype=jnp.uint32)
    domains, card_valid, nonempty = _prepare_knowledge_frame_domains(
        program,
        frame_id,
        state,
        assumed_card_id,
        assumed_identity_mask,
        assumed_identity_domains,
    )
    domains, cardinalities_consistent, _ = _propagate_cardinalities(
        program, frame_id, domains, state
    )
    solution = enforce_copy_feasibility(domains, card_valid)
    return solution.replace(
        satisfiable=(
            solution.satisfiable
            & state.consistent
            & nonempty
            & cardinalities_consistent
        )
    )


def _knowledge_key_hash(*values: jnp.ndarray) -> jnp.ndarray:
    """Return a cheap non-authoritative shortlist hash for packed key fields."""

    result = jnp.asarray(0x811C9DC5, dtype=jnp.uint32)
    multiplier = jnp.asarray(0x9E3779B1, dtype=jnp.uint32)
    for value in values:
        flat = jnp.ravel(value).astype(jnp.uint32)
        weights = jnp.arange(1, flat.size + 1, dtype=jnp.uint32) * multiplier
        result ^= jnp.bitwise_xor.reduce(flat * weights)
    return result


def _solve_knowledge_frame_cached(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    state: SolverState,
    work: KnowledgeWorkCache,
    *,
    assumed_card_id: jnp.ndarray | None = None,
    assumed_identity_mask: jnp.ndarray | None = None,
    assumed_identity_domains: jnp.ndarray | None = None,
) -> tuple[FrameSolution, KnowledgeWorkCache]:
    """Reuse one complete exact frame answer within the current request."""

    assumed_card_id = (
        jnp.asarray(-1, dtype=jnp.int32) if assumed_card_id is None else assumed_card_id
    )
    assumed_identity_mask = (
        jnp.asarray(_FULL_IDENTITY_MASK, dtype=jnp.uint32)
        if assumed_identity_mask is None
        else assumed_identity_mask
    )
    assumed_identity_domains = (
        jnp.zeros((MAX_CARDS,), dtype=jnp.uint32)
        if assumed_identity_domains is None
        else assumed_identity_domains
    )
    program_identity = canonical_semantic_program_digest()
    frame_hash = _knowledge_key_hash(
        program_identity,
        frame_id,
        state.decision_domains,
        state.consistent,
        assumed_card_id,
        assumed_identity_mask,
        assumed_identity_domains,
    )
    hit, cached, frame_avoided_passes = knowledge_frame_cache_lookup(
        work.frames,
        frame_hash=frame_hash,
        program_identity=program_identity,
        frame_id=frame_id,
        decision_domains=state.decision_domains,
        consistent=state.consistent,
        assumed_card_id=assumed_card_id,
        assumed_identity_mask=assumed_identity_mask,
        assumed_identity_domains=assumed_identity_domains,
    )
    frame_room = (
        jnp.any(~work.frames.valid)
        if work.frames.valid.shape[0] > 0
        else jnp.asarray(False)
    )
    work = work.replace(
        frame_solve_requests=_saturating_add_count(
            work.frame_solve_requests, jnp.int32(1)
        ),
        frame_cache_hits=_saturating_add_count(
            work.frame_cache_hits, hit.astype(jnp.int32)
        ),
        frame_cache_misses=_saturating_add_count(
            work.frame_cache_misses, (~hit).astype(jnp.int32)
        ),
        frame_cache_fallbacks=_saturating_add_count(
            work.frame_cache_fallbacks,
            (~hit & ~frame_room).astype(jnp.int32),
        ),
        cardinality_passes_avoided=_saturating_add_count(
            work.cardinality_passes_avoided,
            jnp.where(hit, frame_avoided_passes, jnp.int32(0)),
        ),
    )

    def compute(current: KnowledgeWorkCache):
        input_domains, card_valid, nonempty = _prepare_knowledge_frame_domains(
            program,
            frame_id,
            state,
            assumed_card_id,
            assumed_identity_mask,
            assumed_identity_domains,
        )
        cardinality_hash = _knowledge_key_hash(
            program_identity,
            frame_id,
            state.decision_domains,
            input_domains,
        )
        (
            cardinality_hit,
            propagated_domains,
            cardinalities_consistent,
            avoided_passes,
        ) = cardinality_cache_lookup(
            current.cardinalities,
            cardinality_hash=cardinality_hash,
            program_identity=program_identity,
            frame_id=frame_id,
            decision_domains=state.decision_domains,
            input_identity_domains=input_domains,
        )

        def propagate(_):
            domains, consistent, passes = _propagate_cardinalities(
                program,
                frame_id,
                input_domains,
                state,
            )
            updated = cardinality_cache_store(
                current.cardinalities,
                cardinality_hash=cardinality_hash,
                program_identity=program_identity,
                frame_id=frame_id,
                decision_domains=state.decision_domains,
                input_identity_domains=input_domains,
                output_identity_domains=domains,
                consistent=consistent,
                propagation_passes=passes,
            )
            return domains, consistent, passes, updated

        def reuse(_):
            return (
                propagated_domains,
                cardinalities_consistent,
                jnp.asarray(0, dtype=jnp.int32),
                current.cardinalities,
            )

        domains, consistent, actual_passes, cardinality_cache = lax.cond(
            cardinality_hit,
            reuse,
            propagate,
            operand=None,
        )
        solution = enforce_copy_feasibility(domains, card_valid)
        solution = solution.replace(
            satisfiable=(
                solution.satisfiable & state.consistent & nonempty & consistent
            )
        )
        frames = knowledge_frame_cache_store(
            current.frames,
            frame_hash=frame_hash,
            program_identity=program_identity,
            frame_id=frame_id,
            decision_domains=state.decision_domains,
            consistent=state.consistent,
            assumed_card_id=assumed_card_id,
            assumed_identity_mask=assumed_identity_mask,
            assumed_identity_domains=assumed_identity_domains,
            solution=solution,
            cardinality_propagation_passes=jnp.where(
                cardinality_hit,
                avoided_passes,
                actual_passes,
            ),
        )
        return solution, current.replace(
            frames=frames,
            cardinalities=cardinality_cache,
            cardinality_passes_avoided=_saturating_add_count(
                current.cardinality_passes_avoided,
                jnp.where(cardinality_hit, avoided_passes, jnp.int32(0)),
            ),
            cardinality_propagation_passes=_saturating_add_count(
                current.cardinality_propagation_passes,
                actual_passes,
            ),
            matching_requests=_saturating_add_count(
                current.matching_requests,
                solution.matching_requests,
            ),
            complete_matching_traversals=_saturating_add_count(
                current.complete_matching_traversals,
                solution.complete_matching_traversals,
            ),
            exact_matching_reused_results=_saturating_add_count(
                current.exact_matching_reused_results,
                solution.exact_reused_results,
            ),
            supported_identity_edges=_saturating_add_count(
                current.supported_identity_edges,
                solution.supported_edges,
            ),
            matching_avoided_duplicate_work=_saturating_add_count(
                current.matching_avoided_duplicate_work,
                solution.avoided_duplicate_work,
            ),
        )

    return lax.cond(hit, lambda current: (cached, current), compute, work)


def _solve_knowledge_queries_cached(
    program: GuardedTemporalConstraintProgram,
    state: SolverState,
    work: KnowledgeWorkCache,
) -> tuple[SolverState, KnowledgeWorkCache]:
    """Resolve dependency-ordered queries with exact request-local reuse."""

    queries = program.knowledge_queries

    def solve_query(index, current):
        current_state, current_work = current
        active = (
            queries.valid[index]
            & _guard_is_true(
                program, current_state.decision_domains, queries.guard_id[index]
            )
            & _source_is_active(
                program,
                current_state,
                queries.source_id[index],
                queries.frame_id[index],
            )
        )

        def resolve(value):
            value_state, value_work = value
            query_mask = queries.identity_mask[index]
            is_possible = queries.kind[index] == int(KnowledgeQueryKind.POSSIBLE)
            assumption = jnp.where(
                is_possible,
                query_mask,
                jnp.uint32(_FULL_IDENTITY_MASK) & ~query_mask,
            )
            query_hit, cached_answer = query_cache_lookup(
                value_work.queries,
                kind=queries.kind[index],
                frame_id=queries.frame_id[index],
                card_id=queries.card_id[index],
                identity_mask=queries.identity_mask[index],
                decision_domains=value_state.decision_domains,
                consistent=value_state.consistent,
            )
            query_room = (
                jnp.any(~value_work.queries.valid)
                if value_work.queries.valid.shape[0] > 0
                else jnp.asarray(False)
            )

            def compute(work_value: KnowledgeWorkCache):
                subsolve, work_value = _solve_knowledge_frame_cached(
                    program,
                    queries.frame_id[index],
                    value_state,
                    work_value,
                    assumed_card_id=queries.card_id[index],
                    assumed_identity_mask=assumption,
                )
                # Marginals alone are insufficient for exact epistemic answers.
                satisfiable = subsolve.satisfiable & _has_verified_frame_candidate(
                    program,
                    queries.frame_id[index],
                    value_state,
                    subsolve,
                )
                answer = jnp.where(is_possible, satisfiable, ~satisfiable)
                return answer, work_value.replace(
                    queries=query_cache_store(
                        work_value.queries,
                        kind=queries.kind[index],
                        frame_id=queries.frame_id[index],
                        card_id=queries.card_id[index],
                        identity_mask=queries.identity_mask[index],
                        decision_domains=value_state.decision_domains,
                        consistent=value_state.consistent,
                        answer=answer,
                    )
                )

            answer, value_work = lax.cond(
                query_hit,
                lambda work_value: (cached_answer, work_value),
                compute,
                value_work,
            )
            value_work = value_work.replace(
                query_cache_hits=_saturating_add_count(
                    value_work.query_cache_hits,
                    query_hit.astype(jnp.int32),
                ),
                query_cache_misses=_saturating_add_count(
                    value_work.query_cache_misses,
                    (~query_hit).astype(jnp.int32),
                ),
                query_cache_fallbacks=_saturating_add_count(
                    value_work.query_cache_fallbacks,
                    (~query_hit & ~query_room).astype(jnp.int32),
                ),
            )
            answer_domain = jnp.where(answer, jnp.uint32(2), jnp.uint32(1))
            return (
                narrow_decision(
                    value_state,
                    program,
                    queries.result_decision_id[index],
                    answer_domain,
                ),
                value_work,
            )

        return lax.cond(active, resolve, lambda value: value, current)

    # Every complete dependency of row i is owned by a row < i. One prefix pass
    # therefore observes final dependency values exactly once. This is O(Q)
    # dynamic work; a fixed-point rescan would be O(Q²) in the longest chain.
    return lax.fori_loop(0, queries.count, solve_query, (state, work))


def solve_knowledge_queries(
    program: GuardedTemporalConstraintProgram,
    state: SolverState,
) -> SolverState:
    """Resolve dependency-ordered POSSIBLE and KNOWN rows by exact subsolves.

    Args:
        program: Compiled program with dependency-ordered exact query rows.
        state: Complete Decision context for the owning Knowledge Frames.

    Returns:
        State narrowed by every active exact query answer.
    """

    solved, _ = _solve_knowledge_queries_cached(
        program,
        state,
        empty_knowledge_work_cache(program, capacity=0),
    )
    return solved


def validate_query_dependencies(
    program: GuardedTemporalConstraintProgram,
) -> None:
    """Reject cycles in complete exact-query frame dependencies.

    This is a compile-time invariant check. Runtime solving remains pure JAX
    and assumes the compiler has supplied an acyclic dependency graph.

    Args:
        program: Compiled Guarded Temporal Constraint Program to validate.

    Raises:
        ValueError: If query result ownership is ambiguous or cyclic.
    """

    queries = program.knowledge_queries
    query_count = int(queries.count)
    valid = np.asarray(queries.valid[:query_count], dtype=bool)
    results = np.asarray(queries.result_decision_id[:query_count], dtype=np.int32)
    guard_decisions = np.asarray(program.guards.decision_id, dtype=np.int32)
    producers: dict[int, int] = {}
    for query_id in range(query_count):
        if not valid[query_id]:
            continue
        decision_id = int(results[query_id])
        if decision_id in producers:
            raise ValueError("exact query result decision has multiple producers")
        producers[decision_id] = query_id

    dependencies: list[list[int]] = [[] for _ in range(query_count)]

    def dependency_decisions(query_id: int) -> set[int]:
        """Collect decisions consumed by one query's complete frame subsolve."""

        frame_id = int(queries.frame_id[query_id])
        queried_card = int(queries.card_id[query_id])
        decisions: set[int] = set()
        visited_provenance: set[int] = set()

        def add_decision(decision_id: int) -> None:
            if decision_id >= 0:
                decisions.add(decision_id)

        def add_guard(guard_id: int) -> None:
            if guard_id >= 0:
                add_decision(int(guard_decisions[guard_id]))
                add_source(int(program.guards.source_id[guard_id]))

        def add_provenance(provenance_id: int) -> None:
            if provenance_id < 0 or provenance_id in visited_provenance:
                return
            visited_provenance.add(provenance_id)
            row = program.provenance
            add_guard(int(row.guard_id[provenance_id]))
            add_source(int(row.source_id[provenance_id]))
            add_decision(int(row.inherited_decision_id[provenance_id]))
            add_evidence(int(row.evidence_id[provenance_id]))
            parent_count = int(row.parent_count[provenance_id])
            for parent_id in np.asarray(
                row.parent_ids[provenance_id, :parent_count], dtype=np.int32
            ):
                add_provenance(int(parent_id))

        def add_source(source_id: int) -> None:
            if source_id < 0:
                return
            add_provenance(int(program.sources.provenance_id[source_id]))

        def add_evidence(evidence_id: int) -> None:
            if evidence_id < 0:
                return
            row = program.evidence_availability
            add_guard(int(row.guard_id[evidence_id]))
            add_source(int(row.source_id[evidence_id]))
            add_provenance(int(row.provenance_id[evidence_id]))

        add_guard(int(queries.guard_id[query_id]))
        add_source(int(queries.source_id[query_id]))

        relevant_cards = {queried_card}
        restrictions = program.identity_restrictions
        for row_id in np.flatnonzero(np.asarray(restrictions.valid, dtype=bool)):
            if int(restrictions.frame_id[row_id]) != frame_id:
                continue
            relevant_cards.add(int(restrictions.card_id[row_id]))
            add_guard(int(restrictions.guard_id[row_id]))
            add_source(int(restrictions.source_id[row_id]))
            add_evidence(int(restrictions.evidence_id[row_id]))

        cardinalities = program.cardinalities
        for row_id in np.flatnonzero(np.asarray(cardinalities.valid, dtype=bool)):
            if int(cardinalities.frame_id[row_id]) == frame_id:
                add_guard(int(cardinalities.guard_id[row_id]))
                add_source(int(cardinalities.source_id[row_id]))

        relation_specs = (
            (program.play_connections, "focus_card_id", "identity_decision_id", None),
            (program.play_prerequisites, "card_id", "identity_decision_id", None),
            (program.witnesses, "card_id", "identity_decision_id", "provenance_id"),
        )
        for table, card_field, decision_field, provenance_field in relation_specs:
            table_cards = getattr(table, card_field)
            for row_id in np.flatnonzero(np.asarray(table.valid, dtype=bool)):
                if int(table_cards[row_id]) not in relevant_cards:
                    continue
                add_guard(int(table.guard_id[row_id]))
                add_source(int(table.source_id[row_id]))
                add_decision(int(getattr(table, decision_field)[row_id]))
                if provenance_field is not None:
                    add_provenance(int(getattr(table, provenance_field)[row_id]))
        return decisions

    for query_id in range(query_count):
        if not valid[query_id]:
            continue
        dependencies[query_id].extend(
            producer
            for decision_id in dependency_decisions(query_id)
            if (producer := producers.get(decision_id)) is not None
        )

    colors = [0] * query_count

    def visit(query_id: int) -> None:
        if colors[query_id] == 1:
            raise ValueError("exact query dependency cycle")
        if colors[query_id] == 2:
            return
        colors[query_id] = 1
        for dependency in dependencies[query_id]:
            visit(dependency)
        colors[query_id] = 2

    for query_id in range(query_count):
        if valid[query_id]:
            visit(query_id)

    for query_id, query_dependencies in enumerate(dependencies):
        if valid[query_id] and any(
            dependency >= query_id for dependency in query_dependencies
        ):
            raise ValueError("exact query dependencies must precede their consumers")


def _singleton_frame_assignment_holds(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    state: SolverState,
    card_valid: jnp.ndarray,
    identity_domains: jnp.ndarray,
) -> jnp.ndarray:
    """Independently validate one all-singleton physical frame.

    This is deliberately separate from the propagation that produced the
    domains.  Raw restrictions are checked again, typed relations must leave
    the singleton domains unchanged, every cardinality must reach a consistent
    fixed point, and the cards must fit the standard-deck copy matching.
    Knowledge Query answers are independently checked by the caller because a
    query subsolve cannot recursively ask itself to verify its own answer.
    """

    singleton = jnp.all(
        jnp.where(
            card_valid,
            lax.population_count(identity_domains) == 1,
            True,
        )
    )
    restrictions = program.identity_restrictions
    safe_cards = jnp.maximum(restrictions.card_id, 0)
    restriction_active = (
        restrictions.valid
        & (restrictions.frame_id == frame_id)
        & _guard_is_true(
            program,
            state.decision_domains,
            restrictions.guard_id,
        )
        & jax.vmap(
            lambda source_id: _source_is_active(
                program,
                state,
                source_id,
                frame_id,
            )
        )(restrictions.source_id)
        & jax.vmap(
            lambda evidence_id: _evidence_is_available(
                program,
                state,
                evidence_id,
                frame_id,
            )
        )(restrictions.evidence_id)
    )
    restrictions_hold = jnp.all(
        ~restriction_active
        | (
            card_valid[safe_cards]
            & ((identity_domains[safe_cards] & restrictions.allowed_identity_mask) != 0)
        )
    )
    relational_domains = _apply_identity_relations(
        program,
        frame_id,
        state,
        identity_domains,
        card_valid,
    )
    relations_hold = jnp.all(
        jnp.where(
            card_valid,
            relational_domains == identity_domains,
            True,
        )
    )
    propagation_domains = jnp.where(
        card_valid,
        identity_domains,
        jnp.uint32(_FULL_IDENTITY_MASK),
    )
    cardinality_domains, cardinalities_hold, _ = _propagate_cardinalities(
        program,
        frame_id,
        propagation_domains,
        state,
    )
    cardinalities_hold &= jnp.all(
        jnp.where(
            card_valid,
            cardinality_domains == identity_domains,
            True,
        )
    )
    return (
        state.consistent
        & singleton
        & restrictions_hold
        & relations_hold
        & cardinalities_hold
        & _has_complete_copy_assignment(identity_domains, card_valid)
    )


def _has_verified_frame_candidate(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    state: SolverState,
    solution: FrameSolution,
) -> jnp.ndarray:
    """Find one exact joint witness by iterative branch-and-propagate.

    Each stack depth owns one propagated domain matrix and the untried values
    of its selected card.  Descending fixes at least one non-singleton card;
    backtracking consumes one stored value.  The finite card/identity axes
    therefore guarantee termination without recursion or dynamic allocation.

    Unlike the former complete-assignment enumerator, every choice immediately
    reruns cardinality propagation and copy matching.  Contradictory subtrees
    are discarded before another card is chosen, while all-singleton leaves
    are independently checked from the raw compiler rows.
    """

    stack_capacity = MAX_CARDS + 1
    domain_stack = (
        jnp.zeros(
            (stack_capacity, MAX_CARDS),
            dtype=jnp.uint32,
        )
        .at[0]
        .set(solution.identity_domains)
    )
    branch_card = jnp.full((stack_capacity,), -1, dtype=jnp.int32)
    remaining_values = jnp.zeros((stack_capacity,), dtype=jnp.uint32)
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis)

    def condition(search_state):
        _, _, _, _, _, found, done = search_state
        return ~found & ~done

    def body(search_state):
        (
            depth,
            current_stack,
            current_branch_card,
            current_remaining,
            entering,
            _,
            _,
        ) = search_state

        def enter_node(_):
            domains = current_stack[depth]
            widths = lax.population_count(domains).astype(jnp.int32)
            ambiguous = solution.card_valid & (widths > 1)
            has_branch = jnp.any(ambiguous)
            score = jnp.where(ambiguous, widths, NUM_IDENTITIES + 1)
            card = jnp.argmin(score).astype(jnp.int32)

            def prepare_branch(_):
                return (
                    depth,
                    current_stack,
                    current_branch_card.at[depth].set(card),
                    current_remaining.at[depth].set(domains[card]),
                    jnp.asarray(False),
                    jnp.asarray(False),
                    jnp.asarray(False),
                )

            def verify_leaf(_):
                found = _singleton_frame_assignment_holds(
                    program,
                    frame_id,
                    state,
                    solution.card_valid,
                    domains,
                )
                exhausted = (depth == 0) & ~found
                return (
                    jnp.maximum(depth - 1, 0),
                    current_stack,
                    current_branch_card,
                    current_remaining,
                    jnp.asarray(False),
                    found,
                    exhausted,
                )

            return lax.cond(has_branch, prepare_branch, verify_leaf, operand=None)

        def choose_or_backtrack(_):
            options = current_remaining[depth]
            has_option = options != 0

            def choose(_):
                card = current_branch_card[depth]
                eligible = (options & identity_bits) != 0
                identity = jnp.argmax(eligible).astype(jnp.uint32)
                bit = jnp.left_shift(jnp.uint32(1), identity)
                next_remaining = current_remaining.at[depth].set(options & ~bit)
                child_domains = current_stack[depth].at[card].set(bit)
                propagation_domains = jnp.where(
                    solution.card_valid,
                    child_domains,
                    jnp.uint32(_FULL_IDENTITY_MASK),
                )
                (
                    propagated_domains,
                    cardinalities_consistent,
                    _,
                ) = _propagate_cardinalities(
                    program,
                    frame_id,
                    propagation_domains,
                    state,
                )
                child_domains = jnp.where(
                    solution.card_valid,
                    propagated_domains,
                    jnp.uint32(0),
                )
                nonempty = jnp.all(
                    jnp.where(solution.card_valid, child_domains != 0, True)
                )
                child_satisfiable = (
                    cardinalities_consistent
                    & nonempty
                    & _has_complete_copy_assignment(
                        child_domains,
                        solution.card_valid,
                    )
                )

                def descend(_):
                    return (
                        depth + 1,
                        current_stack.at[depth + 1].set(child_domains),
                        current_branch_card,
                        next_remaining,
                        jnp.asarray(True),
                        jnp.asarray(False),
                        jnp.asarray(False),
                    )

                def reject(_):
                    return (
                        depth,
                        current_stack,
                        current_branch_card,
                        next_remaining,
                        jnp.asarray(False),
                        jnp.asarray(False),
                        jnp.asarray(False),
                    )

                return lax.cond(child_satisfiable, descend, reject, operand=None)

            def backtrack(_):
                exhausted = depth == 0
                return (
                    jnp.maximum(depth - 1, 0),
                    current_stack,
                    current_branch_card,
                    current_remaining,
                    jnp.asarray(False),
                    jnp.asarray(False),
                    exhausted,
                )

            return lax.cond(has_option, choose, backtrack, operand=None)

        return lax.cond(entering, enter_node, choose_or_backtrack, operand=None)

    _, _, _, _, _, found, _ = lax.while_loop(
        condition,
        body,
        (
            jnp.asarray(0, dtype=jnp.int32),
            domain_stack,
            branch_card,
            remaining_values,
            jnp.asarray(True),
            jnp.asarray(False),
            ~solution.satisfiable,
        ),
    )
    return found


def _knowledge_query_answers_hold(
    program: GuardedTemporalConstraintProgram,
    state: SolverState,
) -> jnp.ndarray:
    """Independently recompute every active exact-query result decision."""

    queries = program.knowledge_queries

    def verify_query(index, currently_valid):
        result_decision = queries.result_decision_id[index]
        safe_result = jnp.maximum(result_decision, 0)
        active = (
            queries.valid[index]
            & _guard_is_true(program, state.decision_domains, queries.guard_id[index])
            & _source_is_active(
                program,
                state,
                queries.source_id[index],
                queries.frame_id[index],
            )
        )

        def recompute(_):
            # The stored answer must not constrain its own subsolve. Restore
            # that result to its root domain while retaining its dependencies.
            verification_domains = state.decision_domains.at[safe_result].set(
                program.decisions.domain_mask[safe_result]
            )
            verification_state = state.replace(
                decision_domains=verification_domains,
                guard_status=_guard_statuses(program, verification_domains),
            )
            query_mask = queries.identity_mask[index]
            is_possible = queries.kind[index] == int(KnowledgeQueryKind.POSSIBLE)
            assumption = jnp.where(
                is_possible,
                query_mask,
                jnp.uint32(_FULL_IDENTITY_MASK) & ~query_mask,
            )
            subsolve = solve_knowledge_frame(
                program,
                queries.frame_id[index],
                verification_state,
                assumed_card_id=queries.card_id[index],
                assumed_identity_mask=assumption,
            )
            satisfiable = subsolve.satisfiable & _has_verified_frame_candidate(
                program,
                queries.frame_id[index],
                verification_state,
                subsolve,
            )
            answer = jnp.where(is_possible, satisfiable, ~satisfiable)
            expected_domain = jnp.where(answer, jnp.uint32(2), jnp.uint32(1))
            return state.decision_domains[safe_result] == expected_domain

        answer_holds = lax.cond(
            active,
            recompute,
            lambda _: jnp.asarray(True, dtype=jnp.bool_),
            operand=None,
        )
        return currently_valid & answer_holds

    return lax.fori_loop(
        0,
        queries.count,
        verify_query,
        jnp.asarray(True, dtype=jnp.bool_),
    )


def _interpretation_reducers(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    state: SolverState,
    physical_identity_domains: jnp.ndarray | None = None,
    *,
    static_plan: _ExactStaticPlan | None = None,
) -> tuple[
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
]:
    """Evaluate one verified interpretation's fixed-shape reducer inputs.

    ``physical_identity_domains`` is one exact symbolic cell of the verified
    physical assignment space. Compiler-declared identity-valued applications
    are intersected with that cell before their semantic signature is reduced.
    This is what lets two physically compatible worlds remain one diagnosis
    when their semantics agree, while preventing incompatible connections or
    beliefs from being unioned into an impossible diagnosis.
    """

    static_plan = (
        _compile_exact_static_plan(program)
        if static_plan is None
        else static_plan
    )
    semantic_domains = (
        jnp.full(
            (MAX_CARDS,),
            jnp.uint32(_FULL_IDENTITY_MASK),
        )
        if physical_identity_domains is None
        else physical_identity_domains
    )
    predicate_set_truth = physical_predicate_set_truth(
        program.physical_predicate_sets,
        semantic_domains,
    )
    formula_truth = predicate_formula_truth(
        program,
        frame_id,
        state,
        semantic_domains,
        predicate_set_truth=predicate_set_truth,
    )
    licenses = program.action_licenses
    safe_guards = jnp.maximum(licenses.guard_id, 0)
    guard_active = (licenses.guard_id < 0) | (
        program.guards.valid[safe_guards]
        & (state.guard_status[safe_guards] == int(GuardStatus.TRUE))
    )
    source_active = jax.vmap(
        lambda source_id: _source_is_active(program, state, source_id, frame_id)
    )(licenses.source_id)
    required_sources_active = _license_required_sources_are_active(
        program,
        state,
        licenses,
        frame_id,
    )
    safe_decisions = jnp.maximum(licenses.decision_id, 0)
    decision_active = (licenses.decision_id < 0) | (
        state.decision_domains[safe_decisions] == jnp.uint32(2)
    )
    license_physical_active = (
        licenses.physical_predicate_count == 0
        if physical_identity_domains is None
        else _physical_predicate_conjunction_holds(
            licenses.physical_predicate_count,
            licenses.physical_card_ids,
            licenses.physical_identity_masks,
            physical_identity_domains,
        )
    )
    license_predicate_sets_active = (
        licenses.physical_predicate_set_count == 0
        if physical_identity_domains is None
        else _physical_predicate_set_conjunction_truth(
            program.physical_predicate_sets,
            licenses.physical_predicate_set_count,
            licenses.physical_predicate_set_ids,
            licenses.physical_predicate_set_expected,
            physical_identity_domains,
            predicate_set_truth,
        )[1]
    )
    license_formula_active = _predicate_formula_gate_holds(
        formula_truth,
        licenses.formula_id,
        licenses.formula_expected,
    )
    active = (
        licenses.valid
        & guard_active
        & source_active
        & required_sources_active
        & decision_active
        & license_physical_active
        & license_predicate_sets_active
        & license_formula_active
    )
    safe_actions = jnp.maximum(licenses.action_id, 0)
    safe_classifiers = jnp.maximum(licenses.classifier_id, 0)
    positive = active & licenses.positive
    negative = active & ~licenses.positive

    def scatter_kind(kind: LicenseKind) -> jnp.ndarray:
        selected = licenses.kind == int(kind)
        asserted = (
            jnp.zeros((NUM_CLASSIFIERS, MAX_ACTIONS), dtype=jnp.bool_)
            .at[safe_classifiers, safe_actions]
            .max(positive & selected, mode="drop")
        )
        retracted = (
            jnp.zeros((NUM_CLASSIFIERS, MAX_ACTIONS), dtype=jnp.bool_)
            .at[safe_classifiers, safe_actions]
            .max(negative & selected, mode="drop")
        )
        return asserted & ~retracted

    outputs = program.output_contributions
    safe_output_guards = jnp.maximum(outputs.guard_id, 0)
    output_guard_active = (outputs.guard_id < 0) | (
        program.guards.valid[safe_output_guards]
        & (state.guard_status[safe_output_guards] == int(GuardStatus.TRUE))
    )
    output_source_active = jax.vmap(
        lambda source_id: _source_is_active(program, state, source_id, frame_id)
    )(outputs.source_id)
    safe_provenance = jnp.maximum(outputs.provenance_id, 0)
    provenance_active = _provenance_activation(program, state, frame_id)
    output_provenance_active = (outputs.provenance_id < 0) | provenance_active[
        safe_provenance
    ]
    output_predicate_sets_active = (
        outputs.physical_predicate_set_count == 0
        if physical_identity_domains is None
        else _physical_predicate_set_conjunction_truth(
            program.physical_predicate_sets,
            outputs.physical_predicate_set_count,
            outputs.physical_predicate_set_ids,
            outputs.physical_predicate_set_expected,
            physical_identity_domains,
            predicate_set_truth,
        )[1]
    )
    output_formula_active = _predicate_formula_gate_holds(
        formula_truth,
        outputs.formula_id,
        outputs.formula_expected,
    )
    safe_output_connections = jnp.maximum(outputs.connection_id, 0)
    has_connection_package = outputs.connection_id >= 0
    connection_package_holds = _play_connection_package_holds(
        program,
        frame_id,
        state,
        semantic_domains,
        static_plan.connection_packages,
        formula_truth,
        predicate_set_truth,
    )
    output_contribution_active = (
        outputs.valid
        & output_guard_active
        & output_source_active
        & output_provenance_active
        & output_predicate_sets_active
        & output_formula_active
        & (
            ~has_connection_package
            | connection_package_holds[safe_output_connections]
        )
    )
    safe_identity_decisions = jnp.maximum(outputs.identity_decision_id, 0)
    selected_identity_mask = jnp.where(
        has_connection_package,
        outputs.identity_mask,
        jnp.where(
            outputs.identity_decision_id >= 0,
            state.decision_domains[safe_identity_decisions],
            outputs.identity_mask,
        ),
    )
    if physical_identity_domains is not None:
        safe_physical_cards = jnp.maximum(outputs.physical_card_id, 0)
        physical_domain = physical_identity_domains[safe_physical_cards]
        has_physical_subject = (
            (outputs.physical_card_id >= 0) & ~has_connection_package
        )
        selected_identity_mask = jnp.where(
            has_physical_subject,
            selected_identity_mask & physical_domain,
            selected_identity_mask,
        )
        output_contribution_active &= ~has_physical_subject | (
            selected_identity_mask != 0
        )
    contributed_identity_mask = outputs.identity_mask & selected_identity_mask
    application_active = (
        output_contribution_active
        & outputs.positive
        & ((outputs.physical_card_id < 0) | (contributed_identity_mask != 0))
    )

    # The exact plan groups destinations once per compiled program. Each cell
    # only reduces the dynamic activation and identity masks in that order.
    order = static_plan.output_destination_order
    ordered_valid = outputs.valid[order]
    ordered_kind = outputs.kind[order]
    ordered_target = outputs.target_index[order]
    ordered_auxiliary = outputs.auxiliary_index[order]
    ordered_active = output_contribution_active[order]
    ordered_positive = outputs.positive[order]
    ordered_masks = contributed_identity_mask[order]

    def accumulate_destination(carry, row):
        (
            previous_valid,
            previous_kind,
            previous_target,
            previous_auxiliary,
            previous_asserted,
            previous_retracted,
            previous_mask,
        ) = carry
        valid, kind, target, auxiliary, active, positive, identity_mask = row
        same_destination = (
            valid
            & previous_valid
            & (kind == previous_kind)
            & (target == previous_target)
            & (auxiliary == previous_auxiliary)
        )
        asserted_here = active & positive
        retracted_here = active & ~positive
        mask_here = jnp.where(asserted_here, identity_mask, jnp.uint32(0))
        asserted = jnp.where(
            same_destination, previous_asserted | asserted_here, asserted_here
        )
        retracted = jnp.where(
            same_destination, previous_retracted | retracted_here, retracted_here
        )
        identity_mask = jnp.where(
            same_destination, previous_mask | mask_here, mask_here
        )
        next_carry = (
            valid,
            kind,
            target,
            auxiliary,
            asserted,
            retracted,
            identity_mask,
        )
        return next_carry, (asserted, retracted, identity_mask)

    initial_destination = (
        jnp.asarray(False),
        jnp.asarray(0, dtype=ordered_kind.dtype),
        jnp.asarray(0, dtype=ordered_target.dtype),
        jnp.asarray(0, dtype=ordered_auxiliary.dtype),
        jnp.asarray(False),
        jnp.asarray(False),
        jnp.asarray(0, dtype=jnp.uint32),
    )
    _, cumulative = lax.scan(
        accumulate_destination,
        initial_destination,
        (
            ordered_valid,
            ordered_kind,
            ordered_target,
            ordered_auxiliary,
            ordered_active,
            ordered_positive,
            ordered_masks,
        ),
    )

    def broadcast_destination(carry, row):
        (
            next_valid,
            next_kind,
            next_target,
            next_auxiliary,
            next_asserted,
            next_retracted,
            next_mask,
        ) = carry
        valid, kind, target, auxiliary, asserted, retracted, identity_mask = row
        same_destination = (
            valid
            & next_valid
            & (kind == next_kind)
            & (target == next_target)
            & (auxiliary == next_auxiliary)
        )
        final_asserted = jnp.where(same_destination, next_asserted, asserted)
        final_retracted = jnp.where(same_destination, next_retracted, retracted)
        final_mask = jnp.where(same_destination, next_mask, identity_mask)
        next_carry = (
            valid,
            kind,
            target,
            auxiliary,
            final_asserted,
            final_retracted,
            final_mask,
        )
        return next_carry, (final_asserted, final_retracted, final_mask)

    _, destination = lax.scan(
        broadcast_destination,
        initial_destination,
        (
            ordered_valid,
            ordered_kind,
            ordered_target,
            ordered_auxiliary,
            cumulative[0],
            cumulative[1],
            cumulative[2],
        ),
        reverse=True,
    )
    reduced_active = ordered_valid & ordered_positive & destination[0] & ~destination[1]
    reduced_masks = jnp.where(reduced_active, destination[2], jnp.uint32(0))
    output_active = jnp.zeros_like(outputs.valid).at[order].set(reduced_active)
    output_identity_mask = (
        jnp.zeros_like(outputs.identity_mask).at[order].set(reduced_masks)
    )
    hierarchy = reduce_hierarchy(
        scatter_kind(LicenseKind.FOLLOW)[None],
        scatter_kind(LicenseKind.VIOLATION)[None],
    )
    return (
        hierarchy.follow,
        hierarchy.violation,
        application_active,
        output_active,
        output_identity_mask,
    )


def _referenced_physical_predicate_sets(
    predicate_sets: PhysicalPredicateSetTable,
    references: tuple[
        tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray],
        ...,
    ],
) -> jnp.ndarray:
    """Return the set rows referenced by active semantic consumers."""

    referenced = jnp.zeros_like(predicate_sets.valid)
    for row_valid, reference_count, reference_ids in references:
        reference_axis = jnp.arange(reference_ids.shape[-1], dtype=jnp.int32)
        declared = reference_axis[None, :] < reference_count[:, None]
        in_range = (reference_ids >= 0) & (reference_ids < predicate_sets.valid.size)
        safe_ids = jnp.clip(reference_ids, 0, predicate_sets.valid.size - 1)
        referenced = referenced.at[safe_ids].max(
            row_valid[:, None] & declared & in_range,
            mode="drop",
        )
    return referenced & predicate_sets.valid


def _formula_referenced_physical_predicate_sets(
    predicate_sets: PhysicalPredicateSetTable,
    formulas: Any,
    references: tuple[tuple[jnp.ndarray, jnp.ndarray], ...],
) -> jnp.ndarray:
    """Return physical leaves transitively reached from formula consumers."""

    referenced_formulas = jnp.zeros_like(formulas.valid)
    for row_valid, formula_ids in references:
        in_range = (formula_ids >= 0) & (formula_ids < formulas.valid.size)
        safe_ids = jnp.clip(formula_ids, 0, formulas.valid.size - 1)
        referenced_formulas = referenced_formulas.at[safe_ids].max(
            row_valid & in_range,
            mode="drop",
        )

    def include_children(offset: jnp.ndarray, referenced: jnp.ndarray):
        row_id = formulas.valid.size - offset - 1
        kind = formulas.kind[row_id].astype(jnp.int32)
        active = (
            referenced[row_id]
            & formulas.valid[row_id]
            & (row_id < formulas.count)
        )
        unary = kind == int(PredicateFormulaKind.NOT)
        binary = (kind == int(PredicateFormulaKind.AND)) | (
            kind == int(PredicateFormulaKind.OR)
        )
        left_id = formulas.left_id[row_id]
        right_id = formulas.right_id[row_id]
        left_in_range = (left_id >= 0) & (left_id < row_id)
        right_in_range = (right_id >= 0) & (right_id < row_id)
        referenced = referenced.at[jnp.maximum(left_id, 0)].max(
            active & (unary | binary) & left_in_range,
            mode="drop",
        )
        return referenced.at[jnp.maximum(right_id, 0)].max(
            active & binary & right_in_range,
            mode="drop",
        )

    referenced_formulas = lax.fori_loop(
        0,
        formulas.valid.size,
        include_children,
        referenced_formulas,
    )
    physical_ids = formulas.physical_predicate_set_id.astype(jnp.int32)
    physical_in_range = (physical_ids >= 0) & (
        physical_ids < predicate_sets.valid.size
    )
    safe_physical_ids = jnp.clip(
        physical_ids,
        0,
        predicate_sets.valid.size - 1,
    )
    physical_leaf = (
        referenced_formulas
        & formulas.valid
        & (jnp.arange(formulas.valid.size, dtype=jnp.int32) < formulas.count)
        & (formulas.kind == int(PredicateFormulaKind.PHYSICAL_SET))
        & physical_in_range
    )
    return (
        jnp.zeros_like(predicate_sets.valid)
        .at[safe_physical_ids]
        .max(physical_leaf, mode="drop")
        & predicate_sets.valid
    )


def _compact_referenced_physical_predicate_sets(
    program: GuardedTemporalConstraintProgram,
    *,
    row_capacity: int,
    license_row_requested: jnp.ndarray | None = None,
    output_row_requested: jnp.ndarray | None = None,
    connection_row_requested: jnp.ndarray | None = None,
) -> tuple[GuardedTemporalConstraintProgram, jnp.ndarray]:
    """Pack exact-consumer physical sets and remap every shared reference.

    The chronological table is sized for every semantic root. One exact solve
    only needs sets reachable from its retained licenses, outputs, connection
    packages, and formulas. Overflow clears the compact table and references;
    the returned proof bit is propagated to the public capacity diagnostic.
    """

    predicate_sets = program.physical_predicate_sets
    if not 0 < row_capacity <= predicate_sets.valid.size:
        raise ValueError("compact physical predicate-set capacity is invalid")

    licenses = program.action_licenses
    outputs = program.output_contributions
    connections = program.play_connections
    license_row_requested = (
        licenses.valid
        if license_row_requested is None
        else licenses.valid & license_row_requested
    )
    output_row_requested = (
        outputs.valid
        if output_row_requested is None
        else outputs.valid & output_row_requested
    )
    connection_row_requested = (
        connections.valid
        if connection_row_requested is None
        else connections.valid & connection_row_requested
    )
    referenced_sets = _referenced_physical_predicate_sets(
        predicate_sets,
        (
            (
                license_row_requested,
                licenses.physical_predicate_set_count,
                licenses.physical_predicate_set_ids,
            ),
            (
                output_row_requested,
                outputs.physical_predicate_set_count,
                outputs.physical_predicate_set_ids,
            ),
            (
                connection_row_requested,
                connections.physical_predicate_set_count,
                connections.physical_predicate_set_ids,
            ),
        ),
    )
    referenced_sets |= _formula_referenced_physical_predicate_sets(
        predicate_sets,
        program.predicate_formulas,
        (
            (license_row_requested, licenses.formula_id),
            (output_row_requested, outputs.formula_id),
            (connection_row_requested, connections.formula_id),
        ),
    )
    referenced_count = jnp.sum(referenced_sets, dtype=jnp.int32)
    within_capacity = referenced_count <= row_capacity
    packed_set_ids = jnp.nonzero(
        referenced_sets,
        size=row_capacity,
        fill_value=0,
    )[0]
    row_axis = jnp.arange(row_capacity, dtype=jnp.int32)
    row_valid = within_capacity & (row_axis < referenced_count)
    clause_axis = jnp.arange(
        MAX_PHYSICAL_PREDICATE_CLAUSES,
        dtype=jnp.int32,
    )
    selected_clause_count = predicate_sets.clause_count[packed_set_ids]
    clause_valid = row_valid[:, None] & (
        clause_axis[None, :] < selected_clause_count[:, None]
    )
    atom_axis = jnp.arange(MAX_PHYSICAL_PREDICATE_ATOMS, dtype=jnp.int32)
    selected_atom_count = predicate_sets.atom_count[packed_set_ids]
    atom_valid = clause_valid[:, :, None] & (
        atom_axis[None, None, :] < selected_atom_count[:, :, None]
    )
    compact_sets = PhysicalPredicateSetTable(
        count=jnp.where(within_capacity, referenced_count, 0),
        valid=row_valid,
        clause_count=jnp.where(row_valid, selected_clause_count, 0),
        atom_count=jnp.where(clause_valid, selected_atom_count, 0),
        physical_card_ids=jnp.where(
            atom_valid,
            predicate_sets.physical_card_ids[packed_set_ids],
            -1,
        ).astype(jnp.int32),
        identity_masks=jnp.where(
            atom_valid,
            predicate_sets.identity_masks[packed_set_ids],
            jnp.uint32(0),
        ),
        polarity=jnp.where(
            atom_valid,
            predicate_sets.polarity[packed_set_ids],
            int(PhysicalPredicatePolarity.MATCH),
        ).astype(jnp.uint8),
    )
    old_to_new = jnp.full(
        predicate_sets.valid.shape,
        -1,
        dtype=jnp.int32,
    ).at[
        jnp.where(row_valid, packed_set_ids, predicate_sets.valid.size)
    ].set(
        jnp.where(row_valid, row_axis, -1),
        mode="drop",
    )

    def remap_ids(ids: jnp.ndarray) -> jnp.ndarray:
        in_range = (ids >= 0) & (ids < predicate_sets.valid.size)
        safe_ids = jnp.clip(ids, 0, predicate_sets.valid.size - 1)
        return jnp.where(
            within_capacity & in_range,
            old_to_new[safe_ids],
            -1,
        ).astype(jnp.int32)

    formulas = program.predicate_formulas.replace(
        physical_predicate_set_id=remap_ids(
            program.predicate_formulas.physical_predicate_set_id
        )
    )
    return (
        program.replace(
            physical_predicate_sets=compact_sets,
            predicate_formulas=formulas,
            action_licenses=licenses.replace(
                physical_predicate_set_count=jnp.where(
                    within_capacity,
                    licenses.physical_predicate_set_count,
                    0,
                ),
                physical_predicate_set_ids=remap_ids(
                    licenses.physical_predicate_set_ids
                ),
            ),
            output_contributions=outputs.replace(
                physical_predicate_set_count=jnp.where(
                    within_capacity,
                    outputs.physical_predicate_set_count,
                    0,
                ),
                physical_predicate_set_ids=remap_ids(
                    outputs.physical_predicate_set_ids
                ),
            ),
            play_connections=connections.replace(
                physical_predicate_set_count=jnp.where(
                    within_capacity,
                    connections.physical_predicate_set_count,
                    0,
                ),
                physical_predicate_set_ids=remap_ids(
                    connections.physical_predicate_set_ids
                ),
            ),
        ),
        within_capacity,
    )


def _physical_predicate_set_semantic_atoms(
    predicate_sets: PhysicalPredicateSetTable,
    referenced_sets: jnp.ndarray,
    *,
    row_capacity: int | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Pack referenced DNF atoms for exact physical cell partitioning.

    ``row_capacity`` bounds the request-local working set independently of the
    global predicate table. Overflow publishes no set atoms and is returned to
    the caller, which must surface the failed capacity proof.
    """

    table_capacity = predicate_sets.valid.size
    row_capacity = table_capacity if row_capacity is None else row_capacity
    if not 0 < row_capacity <= table_capacity:
        raise ValueError("physical predicate-set working capacity is invalid")

    referenced_count = jnp.sum(referenced_sets, dtype=jnp.int32)
    within_capacity = referenced_count <= row_capacity
    packed_set_ids = jnp.nonzero(
        referenced_sets,
        size=row_capacity,
        fill_value=0,
    )[0]
    set_axis = jnp.arange(row_capacity, dtype=jnp.int32)
    set_active = within_capacity & (set_axis < referenced_count)

    clause_axis = jnp.arange(
        MAX_PHYSICAL_PREDICATE_CLAUSES,
        dtype=jnp.int32,
    )
    clause_count = predicate_sets.clause_count[packed_set_ids]
    clause_active = set_active[:, None] & (
        clause_axis[None, :] < clause_count[:, None]
    )
    atom_axis = jnp.arange(MAX_PHYSICAL_PREDICATE_ATOMS, dtype=jnp.int32)
    atom_count = predicate_sets.atom_count[packed_set_ids]
    atom_active = atom_axis[None, None, :] < atom_count[:, :, None]
    valid = clause_active[:, :, None] & atom_active
    return (
        valid.reshape(-1),
        predicate_sets.physical_card_ids[packed_set_ids].reshape(-1),
        predicate_sets.identity_masks[packed_set_ids].reshape(-1),
        within_capacity,
    )


def _compile_exact_semantic_program(
    program: GuardedTemporalConstraintProgram,
    *,
    selected_action_id: jnp.ndarray | None = None,
    physical_predicate_set_capacity: int | None = None,
) -> ExactSemanticProgram:
    """Pack only physical predicates capable of changing requested semantics."""

    outputs = program.output_contributions
    licenses = program.action_licenses
    output_row_requested = outputs.valid
    license_row_requested = licenses.valid
    output_valid = (
        output_row_requested
        & (outputs.connection_id < 0)
        & (outputs.physical_card_id >= 0)
        & (outputs.identity_mask != 0)
    )
    connections = program.play_connections
    prerequisites = program.play_prerequisites
    safe_output_connections = jnp.clip(
        outputs.connection_id,
        0,
        connections.valid.size - 1,
    )
    package_output_valid = (
        outputs.valid
        & (outputs.connection_id >= 0)
        & (outputs.connection_id < connections.valid.size)
    )
    predicate_axis = jnp.arange(
        licenses.physical_card_ids.shape[1],
        dtype=jnp.int32,
    )
    license_valid = (
        license_row_requested[:, None]
        & (predicate_axis[None, :] < licenses.physical_predicate_count[:, None])
        & (licenses.physical_card_ids >= 0)
        & (licenses.physical_identity_masks != 0)
    )
    if selected_action_id is not None:
        license_valid &= licenses.action_id[:, None] == selected_action_id
        license_row_requested &= licenses.action_id == selected_action_id
        # The selected executable has no diagnosis output surface.
        output_valid &= False
        package_output_valid &= False
        output_row_requested &= False
    referenced_connection = (
        jnp.zeros_like(connections.valid)
        .at[safe_output_connections]
        .max(package_output_valid, mode="drop")
    )
    connection_predicate_valid = (
        connections.valid
        & referenced_connection
        & (connections.focus_card_id >= 0)
        & (connections.focus_identity_mask != 0)
    )
    safe_prerequisite_connections = jnp.clip(
        prerequisites.connection_id,
        0,
        connections.valid.size - 1,
    )
    prerequisite_predicate_valid = (
        prerequisites.valid
        & (prerequisites.connection_id >= 0)
        & referenced_connection[safe_prerequisite_connections]
        & (prerequisites.card_id >= 0)
        & (prerequisites.identity_mask != 0)
    )
    referenced_sets = _referenced_physical_predicate_sets(
        program.physical_predicate_sets,
        (
            (
                license_row_requested,
                licenses.physical_predicate_set_count,
                licenses.physical_predicate_set_ids,
            ),
            (
                output_row_requested,
                outputs.physical_predicate_set_count,
                outputs.physical_predicate_set_ids,
            ),
            (
                connections.valid & referenced_connection,
                connections.physical_predicate_set_count,
                connections.physical_predicate_set_ids,
            ),
        ),
    )
    referenced_sets |= _formula_referenced_physical_predicate_sets(
        program.physical_predicate_sets,
        program.predicate_formulas,
        (
            (license_row_requested, licenses.formula_id),
            (output_row_requested, outputs.formula_id),
            (
                connections.valid & referenced_connection,
                connections.formula_id,
            ),
        ),
    )
    set_atom_valid, set_atom_cards, set_atom_masks, sets_within_capacity = (
        _physical_predicate_set_semantic_atoms(
            program.physical_predicate_sets,
            referenced_sets,
            row_capacity=physical_predicate_set_capacity,
        )
    )
    valid = jnp.concatenate(
        (
            output_valid,
            connection_predicate_valid,
            prerequisite_predicate_valid,
            license_valid.reshape(-1),
            set_atom_valid,
        )
    )
    cards = jnp.concatenate(
        (
            outputs.physical_card_id,
            connections.focus_card_id,
            prerequisites.card_id,
            licenses.physical_card_ids.reshape(-1),
            set_atom_cards,
        )
    ).astype(jnp.int32)
    masks = jnp.concatenate(
        (
            outputs.identity_mask,
            connections.focus_identity_mask,
            prerequisites.identity_mask,
            licenses.physical_identity_masks.reshape(-1),
            set_atom_masks,
        )
    ).astype(jnp.uint32)
    capacity = valid.size
    count = jnp.sum(valid, dtype=jnp.int32)
    selected = jnp.nonzero(valid, size=capacity, fill_value=0)[0]
    axis = jnp.arange(capacity, dtype=jnp.int32)
    prefix_valid = axis < count
    return ExactSemanticProgram(
        count=count,
        physical_card_id=jnp.where(prefix_valid, cards[selected], -1),
        identity_mask=jnp.where(prefix_valid, masks[selected], jnp.uint32(0)),
        within_capacity=sets_within_capacity,
    )


def _semantic_cell_for_card(
    semantic_program: ExactSemanticProgram,
    *,
    card_id: jnp.ndarray,
    feasible_domain: jnp.ndarray,
    representative_identity: jnp.ndarray,
) -> jnp.ndarray:
    """Return one maximal domain cell with identical semantic predicates."""

    representative_bit = jnp.left_shift(
        jnp.uint32(1),
        representative_identity.astype(jnp.uint32),
    )
    full_mask = jnp.asarray(_FULL_IDENTITY_MASK, dtype=jnp.uint32)

    def refine(row_id: jnp.ndarray, domain: jnp.ndarray) -> jnp.ndarray:
        predicate = semantic_program.identity_mask[row_id]
        applies = semantic_program.physical_card_id[row_id] == card_id
        predicate_cell = jnp.where(
            (representative_bit & predicate) != 0,
            predicate,
            full_mask & ~predicate,
        )
        return jnp.where(applies, domain & predicate_cell, domain)

    return lax.fori_loop(
        0,
        semantic_program.count,
        refine,
        feasible_domain,
    )


def _physical_semantic_partition(
    semantic_program: ExactSemanticProgram,
    feasible_identity_domains: jnp.ndarray,
    identity_assignment: jnp.ndarray,
) -> jnp.ndarray:
    """Return the exact symbolic cell induced by compiler semantic predicates.

    Physical worlds are partitioned only by the identity predicates that can
    change a requested semantic output. The returned masks remain conjoined
    with the canonical physical program, so widening equal semantic worlds
    never invents a Cartesian product that bypasses copy limits or evidence.
    """

    full_mask = jnp.asarray((1 << NUM_IDENTITIES) - 1, dtype=jnp.uint32)

    def refine(row_id: jnp.ndarray, domains: jnp.ndarray) -> jnp.ndarray:
        card_id = semantic_program.physical_card_id[row_id]
        safe_card_id = jnp.maximum(card_id, 0)
        identity = identity_assignment[safe_card_id]
        assigned_bit = jnp.left_shift(
            jnp.uint32(1),
            jnp.maximum(identity, 0).astype(jnp.uint32),
        )
        predicate = semantic_program.identity_mask[row_id]
        predicate_holds = (assigned_bit & predicate) != 0
        partition = jnp.where(predicate_holds, predicate, full_mask & ~predicate)
        applies = (card_id >= 0) & (identity >= 0) & (predicate != 0)
        narrowed = domains[safe_card_id] & partition
        return lax.cond(
            applies,
            lambda value: value.at[safe_card_id].set(narrowed),
            lambda value: value,
            domains,
        )

    return lax.fori_loop(
        0,
        semantic_program.count,
        refine,
        feasible_identity_domains,
    )


def _selected_interpretation_reducers(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    state: SolverState,
    selected_action_id: jnp.ndarray,
    physical_identity_domains: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Evaluate only rule rows contributing to one selected action."""

    licenses = program.action_licenses
    semantic_domains = (
        jnp.full(
            (MAX_CARDS,),
            jnp.uint32(_FULL_IDENTITY_MASK),
        )
        if physical_identity_domains is None
        else physical_identity_domains
    )
    predicate_set_truth = physical_predicate_set_truth(
        program.physical_predicate_sets,
        semantic_domains,
    )
    formula_truth = predicate_formula_truth(
        program,
        frame_id,
        state,
        semantic_domains,
        predicate_set_truth=predicate_set_truth,
    )
    safe_guards = jnp.maximum(licenses.guard_id, 0)
    guard_active = (licenses.guard_id < 0) | (
        program.guards.valid[safe_guards]
        & (state.guard_status[safe_guards] == int(GuardStatus.TRUE))
    )
    source_active = jax.vmap(
        lambda source_id: _source_is_active(program, state, source_id, frame_id)
    )(licenses.source_id)
    required_sources_active = _license_required_sources_are_active(
        program,
        state,
        licenses,
        frame_id,
    )
    safe_decisions = jnp.maximum(licenses.decision_id, 0)
    decision_active = (licenses.decision_id < 0) | (
        state.decision_domains[safe_decisions] == jnp.uint32(2)
    )
    license_physical_active = (
        licenses.physical_predicate_count == 0
        if physical_identity_domains is None
        else _physical_predicate_conjunction_holds(
            licenses.physical_predicate_count,
            licenses.physical_card_ids,
            licenses.physical_identity_masks,
            physical_identity_domains,
        )
    )
    license_predicate_sets_active = (
        licenses.physical_predicate_set_count == 0
        if physical_identity_domains is None
        else _physical_predicate_set_conjunction_truth(
            program.physical_predicate_sets,
            licenses.physical_predicate_set_count,
            licenses.physical_predicate_set_ids,
            licenses.physical_predicate_set_expected,
            physical_identity_domains,
            predicate_set_truth,
        )[1]
    )
    license_formula_active = _predicate_formula_gate_holds(
        formula_truth,
        licenses.formula_id,
        licenses.formula_expected,
    )
    active = (
        licenses.valid
        & (licenses.action_id == selected_action_id)
        & guard_active
        & source_active
        & required_sources_active
        & decision_active
        & license_physical_active
        & license_predicate_sets_active
        & license_formula_active
    )
    safe_classifiers = jnp.maximum(licenses.classifier_id, 0)
    positive = active & licenses.positive
    negative = active & ~licenses.positive

    def reduce_kind(kind: LicenseKind) -> jnp.ndarray:
        selected = licenses.kind == int(kind)
        asserted = (
            jnp.zeros((NUM_CLASSIFIERS,), dtype=jnp.bool_)
            .at[safe_classifiers]
            .max(positive & selected, mode="drop")
        )
        retracted = (
            jnp.zeros((NUM_CLASSIFIERS,), dtype=jnp.bool_)
            .at[safe_classifiers]
            .max(negative & selected, mode="drop")
        )
        return asserted & ~retracted

    hierarchy = reduce_hierarchy(
        reduce_kind(LicenseKind.FOLLOW)[None],
        reduce_kind(LicenseKind.VIOLATION)[None],
    )
    return hierarchy.follow, hierarchy.violation


def _future_relevant_decisions(
    program: GuardedTemporalConstraintProgram,
) -> jnp.ndarray:
    """Prove syntactic relevance to feasibility, provenance, cost, or output."""

    relevant = jnp.zeros_like(program.decisions.valid)

    def include(current, table, field: str):
        decision_ids = getattr(table, field)
        safe_ids = jnp.maximum(decision_ids, 0)
        return current.at[safe_ids].max(table.valid & (decision_ids >= 0), mode="drop")

    references = (
        (program.guards, "decision_id"),
        (program.knowledge_queries, "result_decision_id"),
        (program.focused_interpretations, "meaning_decision_id"),
        (program.play_connections, "identity_decision_id"),
        (program.play_connections, "progress_decision_id"),
        (program.play_prerequisites, "identity_decision_id"),
        (program.play_prerequisites, "witness_decision_id"),
        (program.witnesses, "owner_decision_id"),
        (program.witnesses, "identity_decision_id"),
        (program.obligations, "owner_decision_id"),
        (program.obligations, "progress_decision_id"),
        (program.progress, "progress_decision_id"),
        (program.action_licenses, "decision_id"),
        (program.provenance, "inherited_decision_id"),
        (program.output_contributions, "identity_decision_id"),
    )
    for table, field in references:
        relevant = include(relevant, table, field)
    return relevant


def _derived_knowledge_query_decisions(
    program: GuardedTemporalConstraintProgram,
) -> jnp.ndarray:
    """Return result Decisions solved exactly rather than searched as choices."""

    queries = program.knowledge_queries
    result_id = queries.result_decision_id
    safe_result = jnp.maximum(result_id, 0)
    return (
        jnp.zeros_like(program.decisions.valid)
        .at[safe_result]
        .max(queries.valid & (result_id >= 0), mode="drop")
    )


def _scoped_relevant_decisions(
    program: GuardedTemporalConstraintProgram,
    *,
    active_frames: jnp.ndarray,
    active_licenses: jnp.ndarray,
) -> jnp.ndarray:
    """Return dependencies owned by selected frames and Action Licenses."""

    if active_frames.shape != program.knowledge_frames.valid.shape:
        raise ValueError("active Knowledge Frames must match the program")
    if active_licenses.shape != program.action_licenses.valid.shape:
        raise ValueError("active Action Licenses must match the program")

    decisions = jnp.zeros_like(program.decisions.valid)
    guards = jnp.zeros_like(program.guards.valid)
    sources = jnp.zeros_like(program.sources.valid)
    evidence = jnp.zeros_like(program.evidence_availability.valid)
    provenance = jnp.zeros_like(program.provenance.valid)

    def include(current, references, active):
        references = references.reshape((-1,))
        active = active.reshape((-1,))
        safe = jnp.maximum(references, 0)
        return current.at[safe].max(active & (references >= 0), mode="drop")

    decisions = include(
        decisions,
        program.action_licenses.decision_id,
        active_licenses,
    )
    guards = include(guards, program.action_licenses.guard_id, active_licenses)
    sources = include(sources, program.action_licenses.source_id, active_licenses)
    required_source_slots = (
        jnp.arange(
            program.action_licenses.required_source_ids.shape[1],
            dtype=jnp.int32,
        )[None, :]
        < program.action_licenses.required_source_count[:, None]
    )
    sources = include(
        sources,
        program.action_licenses.required_source_ids,
        active_licenses[:, None] & required_source_slots,
    )

    def rows_in_active_frames(table) -> jnp.ndarray:
        """Return valid rows owned by one of the selected Knowledge Frames."""

        frame_ids = table.frame_id.astype(jnp.int32)
        frame_in_range = (frame_ids >= 0) & (frame_ids < active_frames.size)
        safe_frame_ids = jnp.clip(frame_ids, 0, active_frames.size - 1)
        return table.valid & frame_in_range & active_frames[safe_frame_ids]

    frame_tables = (
        program.identity_restrictions,
        program.cardinalities,
    )
    for table in frame_tables:
        active = rows_in_active_frames(table)
        if hasattr(table, "guard_id"):
            guards = include(guards, table.guard_id, active)
        if hasattr(table, "source_id"):
            sources = include(sources, table.source_id, active)
    relation_tables = (
        program.play_connections,
        program.play_prerequisites,
        program.witnesses,
    )
    for table in relation_tables:
        if hasattr(table, "guard_id"):
            guards = include(guards, table.guard_id, table.valid)
        if hasattr(table, "source_id"):
            sources = include(sources, table.source_id, table.valid)
    # Query results may feed active provenance across frame boundaries. Keep
    # their dependencies global until that transitive relation is frame-tagged.
    guards = include(
        guards,
        program.knowledge_queries.guard_id,
        program.knowledge_queries.valid,
    )
    sources = include(
        sources,
        program.knowledge_queries.source_id,
        program.knowledge_queries.valid,
    )
    active_restrictions = rows_in_active_frames(program.identity_restrictions)
    evidence = include(
        evidence,
        program.identity_restrictions.evidence_id,
        active_restrictions,
    )
    provenance = include(
        provenance,
        program.witnesses.provenance_id,
        program.witnesses.valid,
    )

    decision_fields = (
        (
            program.knowledge_queries,
            "result_decision_id",
            program.knowledge_queries.valid,
        ),
        (
            program.play_connections,
            "identity_decision_id",
            program.play_connections.valid,
        ),
        (
            program.play_connections,
            "progress_decision_id",
            program.play_connections.valid,
        ),
        (
            program.play_prerequisites,
            "identity_decision_id",
            program.play_prerequisites.valid,
        ),
        (
            program.play_prerequisites,
            "witness_decision_id",
            program.play_prerequisites.valid,
        ),
        (program.witnesses, "owner_decision_id", program.witnesses.valid),
        (program.witnesses, "identity_decision_id", program.witnesses.valid),
    )
    for table, field, active in decision_fields:
        decisions = include(decisions, getattr(table, field), active)

    def close_dependencies(_, dependency_state):
        current_guards, current_sources, current_evidence, current_provenance = (
            dependency_state
        )
        current_provenance = include(
            current_provenance,
            program.sources.provenance_id,
            current_sources & program.sources.valid,
        )
        current_provenance = include(
            current_provenance,
            program.evidence_availability.provenance_id,
            current_evidence & program.evidence_availability.valid,
        )
        parent_active = (
            current_provenance[:, None]
            & program.provenance.valid[:, None]
            & (
                jnp.arange(program.provenance.parent_ids.shape[1])[None, :]
                < program.provenance.parent_count[:, None]
            )
        )
        current_provenance = include(
            current_provenance,
            program.provenance.parent_ids,
            parent_active,
        )
        current_evidence = include(
            current_evidence,
            program.provenance.evidence_id,
            current_provenance & program.provenance.valid,
        )
        current_guards = include(
            current_guards,
            program.evidence_availability.guard_id,
            current_evidence & program.evidence_availability.valid,
        )
        current_guards = include(
            current_guards,
            program.provenance.guard_id,
            current_provenance & program.provenance.valid,
        )
        current_sources = include(
            current_sources,
            program.guards.source_id,
            current_guards & program.guards.valid,
        )
        current_sources = include(
            current_sources,
            program.evidence_availability.source_id,
            current_evidence & program.evidence_availability.valid,
        )
        current_sources = include(
            current_sources,
            program.provenance.source_id,
            current_provenance & program.provenance.valid,
        )
        return (
            current_guards,
            current_sources,
            current_evidence,
            current_provenance,
        )

    safety_bound = (
        program.guards.count
        + program.sources.count
        + program.evidence_availability.count
        + program.provenance.count
        + jnp.int32(1)
    )

    def closure_condition(loop_state):
        _, _, _, _, changed, iteration = loop_state
        return changed & (iteration < safety_bound)

    def closure_body(loop_state):
        (
            current_guards,
            current_sources,
            current_evidence,
            current_provenance,
            _,
            iteration,
        ) = loop_state
        next_masks = close_dependencies(
            iteration,
            (
                current_guards,
                current_sources,
                current_evidence,
                current_provenance,
            ),
        )
        changed = (
            jnp.any(next_masks[0] != current_guards)
            | jnp.any(next_masks[1] != current_sources)
            | jnp.any(next_masks[2] != current_evidence)
            | jnp.any(next_masks[3] != current_provenance)
        )
        return (*next_masks, changed, iteration + jnp.int32(1))

    guards, sources, evidence, provenance, _, _ = lax.while_loop(
        closure_condition,
        closure_body,
        (
            guards,
            sources,
            evidence,
            provenance,
            jnp.asarray(True),
            jnp.asarray(0, dtype=jnp.int32),
        ),
    )
    decisions = include(
        decisions,
        program.guards.decision_id,
        guards & program.guards.valid,
    )
    decisions = include(
        decisions,
        program.provenance.inherited_decision_id,
        provenance & program.provenance.valid,
    )
    return decisions & program.decisions.valid


def _selected_relevant_decisions(
    program: GuardedTemporalConstraintProgram,
    selected_action_id: jnp.ndarray,
    frame_id: jnp.ndarray,
) -> jnp.ndarray:
    """Return the selected action's dependencies in one exact frame."""

    frame_capacity = program.knowledge_frames.valid.size
    frame_in_range = (frame_id >= 0) & (frame_id < frame_capacity)
    safe_frame_id = jnp.clip(frame_id, 0, frame_capacity - 1)
    active_frames = (
        jnp.zeros_like(program.knowledge_frames.valid)
        .at[safe_frame_id]
        .set(frame_in_range)
    )
    active_licenses = program.action_licenses.valid & (
        program.action_licenses.action_id == selected_action_id
    )
    return _scoped_relevant_decisions(
        program,
        active_frames=active_frames,
        active_licenses=active_licenses,
    )


def _canonical_decision_keys(
    program: GuardedTemporalConstraintProgram,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Build the PRD's deterministic semantic tie-break fields."""

    capacity = program.decisions.valid.shape[0]
    sentinel = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
    event = jnp.full((capacity,), sentinel, dtype=jnp.int32)
    rule = jnp.full((capacity,), sentinel, dtype=jnp.int32)
    card = jnp.full((capacity,), sentinel, dtype=jnp.int32)

    def scatter_min(current, decision_ids, values, valid):
        safe_ids = jnp.maximum(decision_ids, 0)
        contributions = jnp.where(valid & (decision_ids >= 0), values, sentinel)
        return current.at[safe_ids].min(contributions, mode="drop")

    sources = program.sources
    safe_decision_sources = jnp.maximum(program.decisions.source_id, 0)
    direct_source_events = sources.source_transition_index[
        safe_decision_sources
    ].astype(jnp.int32)
    event = scatter_min(
        event,
        jnp.arange(capacity, dtype=jnp.int32),
        direct_source_events,
        program.decisions.valid
        & (program.decisions.source_id >= 0)
        & sources.valid[safe_decision_sources],
    )
    guards = program.guards
    safe_guard_sources = jnp.maximum(guards.source_id, 0)
    event = scatter_min(
        event,
        guards.decision_id,
        sources.source_transition_index[safe_guard_sources].astype(jnp.int32),
        guards.valid & (guards.source_id >= 0) & sources.valid[safe_guard_sources],
    )

    licenses = program.action_licenses
    rule = scatter_min(
        rule,
        licenses.decision_id,
        licenses.classifier_id.astype(jnp.int32),
        licenses.valid,
    )
    safe_license_guards = jnp.maximum(licenses.guard_id, 0)
    rule = scatter_min(
        rule,
        guards.decision_id[safe_license_guards],
        licenses.classifier_id.astype(jnp.int32),
        licenses.valid & (licenses.guard_id >= 0) & guards.valid[safe_license_guards],
    )

    def include_card(table, decision_field: str, card_values):
        return scatter_min(
            card,
            getattr(table, decision_field),
            jnp.asarray(card_values, dtype=jnp.int32),
            table.valid,
        )

    focused = program.focused_interpretations
    card = include_card(focused, "meaning_decision_id", focused.focus_card_id)
    connections = program.play_connections
    card = include_card(connections, "identity_decision_id", connections.focus_card_id)
    card = include_card(connections, "progress_decision_id", connections.focus_card_id)
    prerequisites = program.play_prerequisites
    card = include_card(prerequisites, "identity_decision_id", prerequisites.card_id)
    card = include_card(prerequisites, "witness_decision_id", prerequisites.card_id)
    witnesses = program.witnesses
    card = include_card(witnesses, "owner_decision_id", witnesses.card_id)
    card = include_card(witnesses, "identity_decision_id", witnesses.card_id)

    # Guard-owned decisions inherit the smallest Stable Card ID of the guarded
    # semantic rows. This keeps equivalent compiler layouts on the same order.
    guard_card = jnp.full_like(guards.decision_id, sentinel, dtype=jnp.int32)

    def include_guard_card(current, table, card_values):
        guard_ids = table.guard_id
        safe_guards = jnp.maximum(guard_ids, 0)
        contributions = jnp.where(
            table.valid & (guard_ids >= 0),
            jnp.asarray(card_values, dtype=jnp.int32),
            sentinel,
        )
        return current.at[safe_guards].min(contributions, mode="drop")

    guard_card = include_guard_card(guard_card, focused, focused.focus_card_id)
    guard_card = include_guard_card(guard_card, connections, connections.focus_card_id)
    guard_card = include_guard_card(guard_card, prerequisites, prerequisites.card_id)
    guard_card = include_guard_card(guard_card, witnesses, witnesses.card_id)
    restrictions = program.identity_restrictions
    guard_card = include_guard_card(guard_card, restrictions, restrictions.card_id)
    card = scatter_min(card, guards.decision_id, guard_card, guards.valid)

    return (
        event,
        rule,
        card,
        program.decisions.kind.astype(jnp.int32),
        jnp.arange(capacity, dtype=jnp.int32),
    )


def profile_decision_coordinates(
    program: GuardedTemporalConstraintProgram,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return bounded card, Source, root, and rule coordinates per Decision."""

    capacity = program.decisions.valid.shape[0]
    sentinel = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
    _, rule, card, _, _ = _canonical_decision_keys(program)
    source = jnp.where(
        program.decisions.valid & (program.decisions.source_id >= 0),
        program.decisions.source_id.astype(jnp.int32),
        sentinel,
    )
    root = jnp.full((capacity,), sentinel, dtype=jnp.int32)

    def scatter_min(current, decision_ids, values, valid):
        safe_ids = jnp.maximum(decision_ids, 0)
        contributions = jnp.where(valid & (decision_ids >= 0), values, sentinel)
        return current.at[safe_ids].min(contributions, mode="drop")

    guards = program.guards
    source = scatter_min(
        source,
        guards.decision_id,
        guards.source_id.astype(jnp.int32),
        guards.valid & (guards.source_id >= 0),
    )
    licenses = program.action_licenses
    source = scatter_min(
        source,
        licenses.decision_id,
        licenses.source_id.astype(jnp.int32),
        licenses.valid & (licenses.source_id >= 0),
    )
    root = scatter_min(
        root,
        licenses.decision_id,
        licenses.root_boundary.astype(jnp.int32),
        licenses.valid & (licenses.root_boundary >= 0),
    )
    safe_guard_ids = jnp.maximum(licenses.guard_id, 0)
    guarded_decision_ids = guards.decision_id[safe_guard_ids]
    guarded_license = (
        licenses.valid & (licenses.guard_id >= 0) & guards.valid[safe_guard_ids]
    )
    source = scatter_min(
        source,
        guarded_decision_ids,
        licenses.source_id.astype(jnp.int32),
        guarded_license & (licenses.source_id >= 0),
    )
    root = scatter_min(
        root,
        guarded_decision_ids,
        licenses.root_boundary.astype(jnp.int32),
        guarded_license & (licenses.root_boundary >= 0),
    )
    rule = scatter_min(
        rule,
        guarded_decision_ids,
        licenses.classifier_id.astype(jnp.int32),
        guarded_license & (licenses.classifier_id >= 0),
    )
    physical_axis = jnp.arange(
        licenses.physical_card_ids.shape[1],
        dtype=jnp.int32,
    )
    physical_valid = (
        physical_axis[None, :] < licenses.physical_predicate_count[:, None]
    ) & (licenses.physical_card_ids >= 0)
    license_card = jnp.min(
        jnp.where(
            physical_valid,
            licenses.physical_card_ids.astype(jnp.int32),
            sentinel,
        ),
        axis=1,
    )
    card = scatter_min(
        card,
        licenses.decision_id,
        license_card,
        licenses.valid & jnp.any(physical_valid, axis=1),
    )
    card = scatter_min(
        card,
        guarded_decision_ids,
        license_card,
        guarded_license & jnp.any(physical_valid, axis=1),
    )

    def normalize(values: jnp.ndarray) -> jnp.ndarray:
        return jnp.where(values == sentinel, -1, values).astype(jnp.int16)

    return normalize(card), normalize(source), normalize(root), normalize(rule)


def _retain_completed_contribution(
    aggregate: _InterpretationAggregate,
    *,
    identity_domains: jnp.ndarray,
    follow: jnp.ndarray,
    violation: jnp.ndarray,
    application_active: jnp.ndarray,
    output_active: jnp.ndarray,
    output_identity_mask: jnp.ndarray,
    collect_semantic_output: bool,
    materialize_diagnoses: bool,
) -> _InterpretationAggregate:
    """Apply one verified exact contribution through the fixed reducers.

    The reducer preserves universal Follow/output facts, existential Violation
    and identity support, and the correlation between a diagnosis signature and
    its Physical Card domains.

    Args:
        aggregate: Fixed reducer state accumulated so far.
        identity_domains: Exact feasible Physical Card domains for this world.
        follow: Rule-level Follow classifications for this world.
        violation: Rule-level Violation classifications for this world.
        application_active: Convention Applications active in this world.
        output_active: Derived output rows active in this world.
        output_identity_mask: Identity support for active output rows.
        collect_semantic_output: Whether to update semantic result reducers.
        materialize_diagnoses: Whether to retain correlated diagnosis rows.

    Returns:
        The updated fixed-shape interpretation aggregate.
    """

    next_count = _saturating_add_count(aggregate.count, jnp.int32(1))
    if not collect_semantic_output:
        return aggregate.replace(count=next_count)
    first = aggregate.count == 0
    hierarchy = reduce_hierarchy(follow, violation)
    next_diagnoses = (
        _retain_exact_diagnosis(
            aggregate.diagnoses,
            identity_domains,
            follow,
            violation,
            application_active,
            output_identity_mask,
        )
        if materialize_diagnoses
        else aggregate.diagnoses
    )
    return aggregate.replace(
        count=next_count,
        follow=jnp.where(first, follow, aggregate.follow & follow),
        violation=aggregate.violation | violation,
        final_follow=jnp.where(
            first,
            hierarchy.follow,
            aggregate.final_follow & hierarchy.follow,
        ),
        final_violation=aggregate.final_violation | hierarchy.violation,
        output_active=jnp.where(
            first,
            output_active,
            aggregate.output_active & output_active,
        ),
        output_identity_mask=jnp.where(
            first,
            output_identity_mask,
            aggregate.output_identity_mask | output_identity_mask,
        ),
        supported_output_active=jnp.where(
            first,
            output_active,
            aggregate.supported_output_active | output_active,
        ),
        diagnoses=next_diagnoses,
    )


def _store_completed_contribution(
    index: CompletedStateIndex,
    *,
    state_id: jnp.ndarray,
    follow: jnp.ndarray,
    violation: jnp.ndarray,
    application_active: jnp.ndarray,
    output_active: jnp.ndarray,
    output_identity_mask: jnp.ndarray,
    identity_domains: jnp.ndarray,
) -> tuple[CompletedStateIndex, jnp.ndarray]:
    """Append one exact contribution to a pending completed state.

    Args:
        index: Fixed-shape completed-state index under construction.
        state_id: State row that owns the contribution.
        follow: Rule-level Follow classifications.
        violation: Rule-level Violation classifications.
        application_active: Active Convention Application rows.
        output_active: Active Derived Belief/output rows.
        output_identity_mask: Exact identity support per output row.
        identity_domains: Exact feasible Physical Card domains.

    Returns:
        The possibly updated index and whether its contribution pool was full.
    """

    if index.contribution_valid.shape[0] == 0:
        return index, jnp.asarray(True)
    free = ~index.contribution_valid
    has_free = jnp.any(free)
    row = jnp.argmax(free).astype(jnp.int32)

    def store(current: CompletedStateIndex) -> CompletedStateIndex:
        return current.replace(
            contribution_valid=current.contribution_valid.at[row].set(True),
            contribution_state_id=current.contribution_state_id.at[row].set(state_id),
            contribution_follow=current.contribution_follow.at[row].set(follow),
            contribution_violation=current.contribution_violation.at[row].set(
                violation
            ),
            contribution_application_active=(
                current.contribution_application_active.at[row].set(application_active)
            ),
            contribution_output_active=current.contribution_output_active.at[row].set(
                output_active
            ),
            contribution_output_identity_mask=(
                current.contribution_output_identity_mask.at[row].set(
                    output_identity_mask
                )
            ),
            contribution_identity_domains=(
                current.contribution_identity_domains.at[row].set(identity_domains)
            ),
        )

    return lax.cond(has_free, store, lambda current: current, index), ~has_free


def _replay_completed_contributions(
    aggregate: _InterpretationAggregate,
    index: CompletedStateIndex,
    *,
    state_id: jnp.ndarray,
    collect_semantic_output: bool,
    materialize_diagnoses: bool,
) -> _InterpretationAggregate:
    """Apply every saved exact contribution for one completed state.

    Args:
        aggregate: Fixed reducer state accumulated so far.
        index: Completed-state index containing reusable contributions.
        state_id: Exactly matched completed-state row.
        collect_semantic_output: Whether to update semantic result reducers.
        materialize_diagnoses: Whether to retain correlated diagnosis rows.

    Returns:
        The aggregate after replaying every contribution owned by the state.
    """

    def replay(row, current):
        valid = index.contribution_valid[row] & (
            index.contribution_state_id[row] == state_id
        )
        return lax.cond(
            valid,
            lambda value: _retain_completed_contribution(
                value,
                identity_domains=index.contribution_identity_domains[row],
                follow=index.contribution_follow[row],
                violation=index.contribution_violation[row],
                application_active=index.contribution_application_active[row],
                output_active=index.contribution_output_active[row],
                output_identity_mask=index.contribution_output_identity_mask[row],
                collect_semantic_output=collect_semantic_output,
                materialize_diagnoses=materialize_diagnoses,
            ),
            lambda value: value,
            current,
        )

    return lax.fori_loop(0, index.contribution_valid.shape[0], replay, aggregate)


def _stream_verified_frame_candidates(
    program: GuardedTemporalConstraintProgram,
    semantic_program: ExactSemanticProgram,
    static_plan: _ExactStaticPlan,
    frame_id: jnp.ndarray,
    state: SolverState,
    aggregate: _InterpretationAggregate,
    index: CompletedStateIndex,
    enable_relevance_pruning: bool,
    collect_semantic_output: bool,
    materialize_diagnoses: bool,
) -> tuple[_InterpretationAggregate, CompletedStateIndex]:
    """Reuse or stream one completed residual into the fixed reducers.

    Hashes only shortlist completed rows; reuse requires equality across every
    residual Decision domain. A state becomes valid only after all of its exact
    physical contributions are stored. Full or disabled performance pools
    recompute exactly, while correctness-bearing diagnosis overflow remains in
    the ordinary typed-capacity path.

    Args:
        program: Compiled Guarded Temporal Constraint Program.
        semantic_program: Output-distinguishing physical predicates.
        static_plan: Program-static exact reducer structure.
        frame_id: Knowledge Frame verified by the residual solve.
        state: Completely propagated incoming solver route.
        aggregate: Fixed result reducers accumulated so far.
        index: Fixed completed-state, contribution, and route pools.
        enable_relevance_pruning: Whether semantic don't-cares are collapsed.
        collect_semantic_output: Whether to update semantic result reducers.
        materialize_diagnoses: Whether to retain correlated diagnosis rows.

    Returns:
        The updated result aggregate and completed-state index.
    """

    relevant = _future_relevant_decisions(program)
    residual_domains = jnp.where(
        relevant, state.decision_domains, program.decisions.domain_mask
    )
    weights = jnp.arange(
        1, residual_domains.shape[0] + 1, dtype=jnp.uint32
    ) * jnp.uint32(0x9E3779B1)
    residual_hash = jnp.bitwise_xor.reduce(residual_domains * weights)
    index = index.replace(
        completed_branch_count=_saturating_add_count(
            index.completed_branch_count,
            jnp.int32(1),
        )
    )
    if index.state_valid.shape[0] == 0:
        state_matches = jnp.zeros((0,), dtype=jnp.bool_)
        state_hit = jnp.asarray(False)
        matched_state_id = jnp.asarray(0, dtype=jnp.int32)
        has_state_room = jnp.asarray(False)
        free_state_id = jnp.asarray(0, dtype=jnp.int32)
    else:
        state_matches = (
            index.state_valid
            & (index.state_hash == residual_hash)
            & jnp.all(
                index.state_decision_domains == residual_domains[None, :],
                axis=1,
            )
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
            index.route_decision_domains == state.decision_domains[None, :],
            axis=1,
        )
    )
    identical_route = state_hit & jnp.any(route_matches)
    if index.route_valid.shape[0] == 0:
        has_route_room = jnp.asarray(False)
        route_row = jnp.asarray(0, dtype=jnp.int32)
    else:
        free_routes = ~index.route_valid
        has_route_room = jnp.any(free_routes)
        route_row = jnp.argmax(free_routes).astype(jnp.int32)
    reuse_distinct_guard = state_hit & ~identical_route & has_route_room
    recompute_hit = state_hit & ~identical_route & ~has_route_room
    store_state = ~state_hit & has_state_room
    pending_state_id = jnp.where(state_hit, matched_state_id, free_state_id)

    def replay(
        value: tuple[_InterpretationAggregate, CompletedStateIndex],
    ) -> tuple[_InterpretationAggregate, CompletedStateIndex]:
        current_aggregate, current_index = value
        replayed = _replay_completed_contributions(
            current_aggregate,
            current_index,
            state_id=matched_state_id,
            collect_semantic_output=collect_semantic_output,
            materialize_diagnoses=materialize_diagnoses,
        )
        current_index = current_index.replace(
            route_valid=current_index.route_valid.at[route_row].set(True),
            route_state_id=current_index.route_state_id.at[route_row].set(
                matched_state_id
            ),
            route_decision_domains=current_index.route_decision_domains.at[
                route_row
            ].set(state.decision_domains),
            reused_residual_count=_saturating_add_count(
                current_index.reused_residual_count,
                jnp.int32(1),
            ),
            distinct_guard_reuse_count=_saturating_add_count(
                current_index.distinct_guard_reuse_count,
                jnp.int32(1),
            ),
        )
        return replayed, current_index

    solution, knowledge_work = _solve_knowledge_frame_cached(
        program,
        frame_id,
        state,
        index.knowledge_work,
    )
    index = index.replace(knowledge_work=knowledge_work)
    # Knowledge Query answers depend on the residual state, not on which
    # physical semantic cell is being verified below.
    query_answers_hold = _knowledge_query_answers_hold(program, state)
    semantic_card = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
    semantic_axis = jnp.arange(
        semantic_program.physical_card_id.size,
        dtype=jnp.int32,
    )
    semantic_row_valid = semantic_axis < semantic_program.count
    safe_semantic_cards = jnp.maximum(semantic_program.physical_card_id, 0)
    semantic_card = semantic_card.at[safe_semantic_cards].max(
        semantic_row_valid,
        mode="drop",
    )
    semantic_card &= solution.card_valid
    cards = jnp.nonzero(semantic_card, size=MAX_CARDS, fill_value=0)[0]
    card_count = jnp.sum(semantic_card, dtype=jnp.int32)
    assignment = jnp.full((MAX_CARDS,), -1, dtype=jnp.int8)
    remaining_cells = jnp.zeros((MAX_CARDS,), dtype=jnp.uint32)

    def retain_verified(value, verified, physical_identity_domains):
        current_aggregate, current_index, store_failed = value
        if collect_semantic_output:
            (
                leaf_follow,
                leaf_violation,
                leaf_application_active,
                leaf_active,
                leaf_masks,
            ) = _interpretation_reducers(
                program,
                frame_id,
                state,
                physical_identity_domains,
                static_plan=static_plan,
            )
        else:
            leaf_follow = jnp.zeros_like(current_aggregate.follow)
            leaf_violation = jnp.zeros_like(current_aggregate.violation)
            leaf_application_active = jnp.zeros_like(
                current_aggregate.diagnoses.application_active[0]
            )
            leaf_active = jnp.zeros_like(current_aggregate.output_active)
            leaf_masks = jnp.zeros_like(current_aggregate.output_identity_mask)

        def retain(
            current: tuple[_InterpretationAggregate, CompletedStateIndex, jnp.ndarray],
        ):
            retained_aggregate, retained_index, failed = current
            retained_aggregate = _retain_completed_contribution(
                retained_aggregate,
                identity_domains=physical_identity_domains,
                follow=leaf_follow,
                violation=leaf_violation,
                application_active=leaf_application_active,
                output_active=leaf_active,
                output_identity_mask=leaf_masks,
                collect_semantic_output=collect_semantic_output,
                materialize_diagnoses=materialize_diagnoses,
            )

            def store_contribution(current_store):
                stored_index, overflow = _store_completed_contribution(
                    current_store,
                    state_id=pending_state_id,
                    follow=leaf_follow,
                    violation=leaf_violation,
                    application_active=leaf_application_active,
                    output_active=leaf_active,
                    output_identity_mask=leaf_masks,
                    identity_domains=physical_identity_domains,
                )
                return stored_index, failed | overflow

            retained_index, failed = lax.cond(
                store_state & ~failed,
                store_contribution,
                lambda current_store: (current_store, failed),
                retained_index,
            )
            return retained_aggregate, retained_index, failed

        return lax.cond(verified, retain, lambda current: current, value)

    def condition(search_state):
        _, _, _, _, done = search_state
        return ~done

    def body(search_state):
        depth, current_assignment, current_cursors, current_aggregate, _ = search_state

        def retain_candidate(candidate, value):
            current_aggregate, current_index, store_failed = value
            physical_identity_domains = _physical_semantic_partition(
                semantic_program,
                solution.identity_domains,
                candidate,
            )
            constrained, knowledge_work = _solve_knowledge_frame_cached(
                program,
                frame_id,
                state,
                current_index.knowledge_work,
                assumed_identity_domains=physical_identity_domains,
            )
            value = (
                current_aggregate,
                current_index.replace(knowledge_work=knowledge_work),
                store_failed,
            )
            verified = (
                state.consistent
                & constrained.satisfiable
                & _has_verified_frame_candidate(
                    program,
                    frame_id,
                    state,
                    constrained,
                )
                & query_answers_hold
            )
            return retain_verified(
                value,
                verified,
                constrained.identity_domains,
            )

        def empty_frame(_):
            return (
                depth,
                current_assignment,
                current_cursors,
                retain_candidate(current_assignment, current_aggregate),
                jnp.asarray(True),
            )

        def nonempty_frame(_):
            card = cards[depth]
            identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
            bits = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))
            remaining = current_cursors[depth]
            eligible = (remaining & bits) != 0
            has_value = jnp.any(eligible)
            identity = jnp.argmax(eligible).astype(jnp.int8)
            cell = _semantic_cell_for_card(
                semantic_program,
                card_id=card,
                feasible_domain=solution.identity_domains[card],
                representative_identity=identity,
            )

            def choose(_):
                next_assignment = current_assignment.at[card].set(identity)
                next_cursors = current_cursors.at[depth].set(remaining & ~cell)
                leaf = depth + 1 == card_count
                next_aggregate = lax.cond(
                    leaf,
                    lambda value: retain_candidate(next_assignment, value),
                    lambda value: value,
                    current_aggregate,
                )
                next_depth = jnp.where(leaf, depth, depth + 1)
                next_cursors = lax.cond(
                    leaf,
                    lambda value: value,
                    lambda value: value.at[next_depth].set(
                        solution.identity_domains[cards[next_depth]]
                    ),
                    next_cursors,
                )
                return (
                    next_depth,
                    next_assignment,
                    next_cursors,
                    next_aggregate,
                    jnp.asarray(False),
                )

            def backtrack(_):
                next_assignment = current_assignment.at[card].set(-1)
                next_cursors = current_cursors.at[depth].set(0)
                exhausted = depth == 0
                return (
                    jnp.maximum(depth - 1, 0),
                    next_assignment,
                    next_cursors,
                    current_aggregate,
                    exhausted,
                )

            return lax.cond(has_value, choose, backtrack, operand=None)

        return lax.cond(card_count == 0, empty_frame, nonempty_frame, operand=None)

    def prune_irrelevant_residual(value):
        # Feasibility and complete Knowledge Query answers are independently
        # rechecked before the syntactically irrelevant subtree contributes.
        verified = (
            solution.satisfiable
            & _has_verified_frame_candidate(program, frame_id, state, solution)
            & query_answers_hold
        )
        return retain_verified(value, verified, solution.identity_domains)

    def enumerate_identity_residual(value):
        _, _, _, result, _ = lax.while_loop(
            condition,
            body,
            (
                jnp.asarray(0, dtype=jnp.int32),
                assignment,
                remaining_cells.at[0].set(solution.identity_domains[cards[0]]),
                value,
                ~solution.satisfiable,
            ),
        )
        return result

    def compute(
        value: tuple[_InterpretationAggregate, CompletedStateIndex],
    ) -> tuple[_InterpretationAggregate, CompletedStateIndex]:
        current_aggregate, current_index = value
        initial = (
            current_aggregate,
            current_index,
            jnp.asarray(False),
        )
        computed_aggregate, computed_index, store_failed = lax.cond(
            jnp.asarray(enable_relevance_pruning) & ~jnp.asarray(materialize_diagnoses),
            prune_irrelevant_residual,
            enumerate_identity_residual,
            initial,
        )
        cache_misses = _saturating_add_count(
            computed_index.cache_miss_count,
            (~state_hit).astype(jnp.int32),
        )
        store_succeeded = store_state & ~store_failed
        fallback = (
            recompute_hit
            | (~state_hit & ~has_state_room)
            | (store_state & store_failed)
        )
        cache_fallbacks = _saturating_add_count(
            computed_index.cache_fallback_count,
            fallback.astype(jnp.int32),
        )
        pending_contributions = computed_index.contribution_state_id == pending_state_id
        discard_pending = store_state & store_failed
        computed_index = computed_index.replace(
            contribution_valid=(
                computed_index.contribution_valid
                & ~(discard_pending & pending_contributions)
            ),
            cache_miss_count=cache_misses,
            cache_fallback_count=cache_fallbacks,
        )

        def finalize_state(current: CompletedStateIndex) -> CompletedStateIndex:
            return current.replace(
                state_valid=current.state_valid.at[pending_state_id].set(True),
                state_hash=current.state_hash.at[pending_state_id].set(residual_hash),
                state_decision_domains=current.state_decision_domains.at[
                    pending_state_id
                ].set(residual_domains),
            )

        if computed_index.state_valid.shape[0] > 0:
            computed_index = lax.cond(
                store_succeeded,
                finalize_state,
                lambda current: current,
                computed_index,
            )

        def retain_initial_route(
            current: CompletedStateIndex,
        ) -> CompletedStateIndex:
            return current.replace(
                route_valid=current.route_valid.at[route_row].set(True),
                route_state_id=current.route_state_id.at[route_row].set(
                    pending_state_id
                ),
                route_decision_domains=current.route_decision_domains.at[route_row].set(
                    state.decision_domains
                ),
            )

        if computed_index.route_valid.shape[0] > 0:
            computed_index = lax.cond(
                store_succeeded & has_route_room,
                retain_initial_route,
                lambda current: current,
                computed_index,
            )
        return computed_aggregate, computed_index

    if index.state_valid.shape[0] == 0:
        return compute((aggregate, index))
    return lax.cond(
        identical_route,
        lambda value: (
            value[0],
            value[1].replace(
                reused_residual_count=_saturating_add_count(
                    value[1].reused_residual_count,
                    jnp.int32(1),
                )
            ),
        ),
        lambda value: lax.cond(
            reuse_distinct_guard,
            replay,
            compute,
            value,
        ),
        (aggregate, index),
    )


def _enumerate_exact_program(
    program: GuardedTemporalConstraintProgram,
    *,
    frame_id: jnp.ndarray,
    initial_decision_domains: jnp.ndarray,
    semantic_program: ExactSemanticProgram | None = None,
    relevant_decision_mask: jnp.ndarray | None = None,
    reverse_values: bool = False,
    most_constrained_first: bool = False,
    enable_relevance_pruning: bool = True,
    merge_cache_capacity: int = 0,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
    active_work_window: int = 1,
    collect_semantic_output: bool = True,
    materialize_diagnoses: bool = True,
    diagnosis_capacity: int = DEFAULT_DIAGNOSIS_CAPACITY,
    diagnosis_guard_clause_capacity: int = (DEFAULT_DIAGNOSIS_GUARD_CLAUSE_CAPACITY),
) -> ExactSolveResult:
    """Exactly enumerate and aggregate a compiled HSM program.

    Search uses a fixed-depth iterative DFS. Each depth trails the one mutable
    Decision-domain cell it owns; restoring that checkpoint recomputes all
    guards, which reschedules every relation affected by the restored domain.
    Verified assignments stream into fixed reducers and completed contributions
    may remain in bounded reusable storage; no branch tree is retained.

    Args:
        program: Valid compiled Guarded Temporal Constraint Program.
        frame_id: Knowledge Frame whose physical assignments are verified.
        initial_decision_domains: Root finite domains for this solve phase.
        semantic_program: Pre-sliced output-distinguishing physical predicates.
        relevant_decision_mask: Precomputed exact backward slice over Decisions.
        reverse_values: Enumerate each finite domain in descending order. This
            semantics-preserving option supports branch-order invariance checks.
        most_constrained_first: Whether narrower domains precede the canonical
            deterministic tie-break order.
        enable_relevance_pruning: Whether proven semantic don't-cares are
            collapsed into one reducer contribution.
        merge_cache_capacity: Fixed completed-state, contribution, and route
            rows. Zero disables reuse; fullness continues exact recomputation.
        knowledge_cache_capacity: Rows in each request-local exact knowledge
            store. Zero disables reuse; fullness continues exact recomputation.
        active_work_window: Number of resumable DFS advances scheduled per
            bounded work quantum.
        collect_semantic_output: Whether retained candidates update semantic
            reducers.
        materialize_diagnoses: Whether this static executable owns diagnoses.
        diagnosis_capacity: Static maximum number of exact semantic signatures.
        diagnosis_guard_clause_capacity: Static DNF clauses per signature.

    Returns:
        Exact fixed-shape semantic aggregate over every compatible source state.
    """

    relevant = (
        _future_relevant_decisions(program)
        if relevant_decision_mask is None
        else relevant_decision_mask
    )
    semantic_program = (
        _compile_exact_semantic_program(program)
        if semantic_program is None
        else semantic_program
    )
    static_plan = _compile_exact_static_plan(program)
    search_mask = (
        program.decisions.valid
        & (relevant | ~jnp.asarray(enable_relevance_pruning))
        & ~_derived_knowledge_query_decisions(program)
    )
    domain_width = lax.population_count(initial_decision_domains).astype(jnp.int32)
    event_key, rule_key, card_key, kind_key, decision_key = _canonical_decision_keys(
        program
    )
    sentinel = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)

    def masked(key):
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
    represented_decision_count = jnp.sum(program.decisions.valid, dtype=jnp.int32)
    root = _restore_solver_state(program, initial_decision_domains)
    empty_aggregate = _InterpretationAggregate(
        count=jnp.asarray(0, dtype=jnp.int32),
        follow=jnp.zeros((NUM_CLASSIFIERS, MAX_ACTIONS), dtype=jnp.bool_),
        violation=jnp.zeros((NUM_CLASSIFIERS, MAX_ACTIONS), dtype=jnp.bool_),
        final_follow=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        final_violation=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        output_active=jnp.zeros_like(program.output_contributions.valid),
        output_identity_mask=jnp.zeros_like(
            program.output_contributions.identity_mask
        ),
        supported_output_active=jnp.zeros_like(
            program.output_contributions.valid
        ),
        diagnoses=_empty_exact_diagnoses(
            program,
            diagnosis_capacity=diagnosis_capacity,
            guard_clause_capacity=diagnosis_guard_clause_capacity,
        ),
    )
    empty_index = _empty_completed_state_index(
        program,
        capacity=merge_cache_capacity,
        knowledge_cache_capacity=knowledge_cache_capacity,
    )

    def retain_leaf(
        state: SolverState,
        value: tuple[_InterpretationAggregate, CompletedStateIndex],
    ) -> tuple[_InterpretationAggregate, CompletedStateIndex]:
        aggregate, index = value
        solved, knowledge_work = lax.cond(
            program.knowledge_queries.count > 0,
            lambda current: _solve_knowledge_queries_cached(
                program,
                current[0],
                current[1],
            ),
            lambda current: current,
            (state, index.knowledge_work),
        )
        value = (aggregate, index.replace(knowledge_work=knowledge_work))
        return lax.cond(
            solved.consistent,
            lambda current: _stream_verified_frame_candidates(
                program,
                semantic_program,
                static_plan,
                frame_id,
                solved,
                current[0],
                current[1],
                enable_relevance_pruning,
                collect_semantic_output,
                materialize_diagnoses,
            ),
            lambda current: current,
            value,
        )

    (aggregate, completed_index), scheduler = _run_decision_work_arena(
        program,
        root=root,
        decision_ids=decision_ids,
        search_decision_count=search_decision_count,
        aggregate=(empty_aggregate, empty_index),
        retain_leaf=retain_leaf,
        reverse_values=reverse_values,
        active_work_window=active_work_window,
    )
    scheduler = scheduler.replace(
        completed_branch_count=completed_index.completed_branch_count,
        reused_residual_count=completed_index.reused_residual_count,
        distinct_guard_reuse_count=completed_index.distinct_guard_reuse_count,
        cache_miss_count=completed_index.cache_miss_count,
        cache_fallback_count=completed_index.cache_fallback_count,
        knowledge_frame_solve_requests=(
            completed_index.knowledge_work.frame_solve_requests
        ),
        knowledge_frame_cache_hits=completed_index.knowledge_work.frame_cache_hits,
        knowledge_frame_cache_misses=(
            completed_index.knowledge_work.frame_cache_misses
        ),
        knowledge_frame_cache_fallbacks=(
            completed_index.knowledge_work.frame_cache_fallbacks
        ),
        knowledge_query_cache_hits=completed_index.knowledge_work.query_cache_hits,
        knowledge_query_cache_misses=(
            completed_index.knowledge_work.query_cache_misses
        ),
        knowledge_query_cache_fallbacks=(
            completed_index.knowledge_work.query_cache_fallbacks
        ),
        cardinality_passes_avoided=(
            completed_index.knowledge_work.cardinality_passes_avoided
        ),
        cardinality_propagation_passes=(
            completed_index.knowledge_work.cardinality_propagation_passes
        ),
        matching_requests=completed_index.knowledge_work.matching_requests,
        complete_matching_traversals=(
            completed_index.knowledge_work.complete_matching_traversals
        ),
        exact_matching_reused_results=(
            completed_index.knowledge_work.exact_matching_reused_results
        ),
        supported_identity_edges=(
            completed_index.knowledge_work.supported_identity_edges
        ),
        matching_avoided_duplicate_work=(
            completed_index.knowledge_work.matching_avoided_duplicate_work
        ),
    )
    count = aggregate.count
    follow = aggregate.follow
    violation = aggregate.violation
    output_active = aggregate.output_active
    output_masks = aggregate.output_identity_mask
    supported_output_active = aggregate.supported_output_active
    supported_output_masks = jnp.where(
        supported_output_active,
        aggregate.output_identity_mask,
        jnp.uint32(0),
    )
    # Exact device rows retain discovery order. Canonical presentation order is
    # a host concern: sorting shared-manifest-sized diagnosis and guard tables
    # here creates thousands of sequential XLA sorts and changes no semantics.
    diagnoses = aggregate.diagnoses
    final_violation = aggregate.final_violation
    final_follow = aggregate.final_follow
    diagnosis_valid = diagnoses.valid
    consensus_follow = jnp.all(
        jnp.where(
            diagnosis_valid[:, None, None],
            diagnoses.rule_follow_mask,
            True,
        ),
        axis=0,
    )
    consensus_violation = jnp.all(
        jnp.where(
            diagnosis_valid[:, None, None],
            diagnoses.rule_violation_mask,
            True,
        ),
        axis=0,
    )
    consensus_final_follow = jnp.all(
        jnp.where(
            diagnosis_valid[:, None],
            diagnoses.final_follow_mask,
            True,
        ),
        axis=0,
    )
    consensus_final_violation = jnp.all(
        jnp.where(
            diagnosis_valid[:, None],
            diagnoses.final_violation_mask,
            True,
        ),
        axis=0,
    )
    consensus_output_active = jnp.all(
        jnp.where(
            diagnosis_valid[:, None],
            diagnoses.application_active,
            True,
        ),
        axis=0,
    )
    consensus_output_masks = jnp.bitwise_and.reduce(
        jnp.where(
            diagnosis_valid[:, None],
            diagnoses.output_identity_mask,
            jnp.uint32(_FULL_IDENTITY_MASK),
        ),
        axis=0,
    )
    consensus_output_masks = jnp.where(
        consensus_output_active,
        consensus_output_masks,
        jnp.uint32(0),
    )
    has_diagnosis = diagnoses.count > 0
    consensus_follow = consensus_follow & has_diagnosis
    consensus_violation = consensus_violation & has_diagnosis
    consensus_final_follow = consensus_final_follow & has_diagnosis
    consensus_final_violation = consensus_final_violation & has_diagnosis
    consensus_output_active = consensus_output_active & has_diagnosis
    consensus_output_masks = jnp.where(
        has_diagnosis,
        consensus_output_masks,
        jnp.uint32(0),
    )
    counter_max = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
    work_per_interpretation = jnp.maximum(represented_decision_count, jnp.int32(1))
    propagation_count = jnp.where(
        count > counter_max // work_per_interpretation,
        counter_max,
        count * work_per_interpretation,
    )
    return ExactSolveResult(
        satisfiable=count > 0,
        retained_interpretation_count=count,
        rule_follow_mask=follow,
        rule_violation_mask=violation,
        final_follow_mask=final_follow,
        final_violation_mask=final_violation,
        output_active=output_active,
        output_identity_mask=output_masks,
        supported_output_active=supported_output_active,
        supported_output_identity_mask=supported_output_masks,
        action_local_solver_invocation_count=jnp.asarray(0, dtype=jnp.int32),
        decision_count=represented_decision_count,
        propagation_count=propagation_count,
        diagnoses=diagnoses,
        consensus_rule_follow_mask=consensus_follow,
        consensus_rule_violation_mask=consensus_violation,
        consensus_final_follow_mask=consensus_final_follow,
        consensus_final_violation_mask=consensus_final_violation,
        consensus_output_active=consensus_output_active,
        consensus_output_identity_mask=consensus_output_masks,
        scheduler=scheduler,
    )


def _run_decision_work_arena(
    program: GuardedTemporalConstraintProgram,
    *,
    root: SolverState,
    decision_ids: jnp.ndarray,
    search_decision_count: jnp.ndarray,
    aggregate: Any,
    retain_leaf: Callable[[SolverState, Any], Any],
    reverse_values: bool,
    active_work_window: int,
) -> tuple[Any, SchedulerDiagnostics]:
    """Enumerate one exact decision tree into an arbitrary PyTree reducer.

    This is the diagnosis-independent search spine. Callers decide what a
    completed decision state means by supplying ``retain_leaf``; the Work Arena
    itself schedules each exact decision subtree once and never invokes another
    public solver.
    """

    decision_capacity = program.decisions.valid.shape[0]
    decision_axis = jnp.arange(decision_capacity, dtype=jnp.int32)
    search_decision_mask = (
        jnp.zeros((decision_capacity,), dtype=jnp.bool_)
        .at[decision_ids]
        .set(decision_axis < search_decision_count)
    )
    lane_axis = jnp.arange(active_work_window, dtype=jnp.int32)
    initial_arena = WorkArena(
        active=lane_axis == 0,
        base_depth=jnp.zeros((active_work_window,), dtype=jnp.int32),
        depth=jnp.zeros((active_work_window,), dtype=jnp.int32),
        decision_domains=jnp.broadcast_to(
            root.decision_domains,
            (active_work_window,) + root.decision_domains.shape,
        ),
        guard_status=jnp.broadcast_to(
            root.guard_status,
            (active_work_window,) + root.guard_status.shape,
        ),
        consistent=jnp.broadcast_to(root.consistent, (active_work_window,)),
        cursor=jnp.zeros(
            (active_work_window, decision_capacity),
            dtype=jnp.int8,
        ),
        trail_domain=jnp.zeros(
            (active_work_window, decision_capacity),
            dtype=jnp.uint32,
        ),
        peak_active=jnp.asarray(1, dtype=jnp.int32),
        fork_count=jnp.asarray(0, dtype=jnp.int32),
        backpressure_count=jnp.asarray(0, dtype=jnp.int32),
        branch_release_count=jnp.asarray(0, dtype=jnp.int32),
        choice_attempt_count=jnp.asarray(0, dtype=jnp.int32),
        immediately_inconsistent_choice_count=jnp.asarray(0, dtype=jnp.int32),
        completed_residual_count=jnp.asarray(0, dtype=jnp.int32),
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

    def advance_lane(
        lane: jnp.ndarray,
        carry: tuple[WorkArena, Any],
    ) -> tuple[WorkArena, Any]:
        arena, current_aggregate = carry

        def advance_active(value: tuple[WorkArena, Any]) -> tuple[WorkArena, Any]:
            current_arena, active_aggregate = value
            depth = current_arena.depth[lane]
            base_depth = current_arena.base_depth[lane]
            state = SolverState(
                decision_domains=current_arena.decision_domains[lane],
                guard_status=current_arena.guard_status[lane],
                consistent=current_arena.consistent[lane],
            )
            decision_id = decision_ids[depth]
            cursor_by_depth = current_arena.cursor[lane]
            trail_by_depth = current_arena.trail_domain[lane]
            domain = jnp.where(
                cursor_by_depth[depth] == 0,
                state.decision_domains[decision_id],
                trail_by_depth[depth],
            )
            values = jnp.arange(32, dtype=jnp.int32)
            value_order = jnp.where(reverse_values, 31 - values, values)
            bits = jnp.left_shift(jnp.uint32(1), value_order.astype(jnp.uint32))
            eligible = (values >= cursor_by_depth[depth].astype(jnp.int32)) & (
                (domain & bits) != 0
            )
            has_value = jnp.any(eligible)
            cursor = jnp.argmax(eligible).astype(jnp.int8)
            bit = bits[cursor.astype(jnp.int32)]

            def choose(chosen: tuple[WorkArena, Any]) -> tuple[WorkArena, Any]:
                chosen_arena, chosen_aggregate = chosen
                next_cursor = cursor_by_depth.at[depth].set(cursor + 1)
                next_trail = trail_by_depth.at[depth].set(domain)
                chosen_arena = chosen_arena.replace(
                    cursor=chosen_arena.cursor.at[lane].set(next_cursor),
                    trail_domain=chosen_arena.trail_domain.at[lane].set(next_trail),
                )
                child = narrow_decision(state, program, decision_id, bit)
                leaf = depth + 1 == search_decision_count
                choice_attempt_count, choice_overflow = _saturating_add_with_overflow(
                    chosen_arena.choice_attempt_count,
                    jnp.int32(1),
                )
                inconsistent_choice_count, inconsistent_overflow = (
                    _saturating_add_with_overflow(
                        chosen_arena.immediately_inconsistent_choice_count,
                        (~child.consistent).astype(jnp.int32),
                    )
                )
                completed_residual_count, residual_overflow = (
                    _saturating_add_with_overflow(
                        chosen_arena.completed_residual_count,
                        leaf.astype(jnp.int32),
                    )
                )
                decision_choice_attempt, decision_choice_overflow = (
                    _saturating_add_with_overflow(
                        chosen_arena.decision_choice_attempt_count[decision_id],
                        jnp.int32(1),
                    )
                )
                decision_feasible_child, decision_feasible_overflow = (
                    _saturating_add_with_overflow(
                        chosen_arena.decision_feasible_child_count[decision_id],
                        child.consistent.astype(jnp.int32),
                    )
                )
                (
                    decision_contradictory_child,
                    decision_contradictory_overflow,
                ) = _saturating_add_with_overflow(
                    chosen_arena.decision_contradictory_child_count[decision_id],
                    (~child.consistent).astype(jnp.int32),
                )
                residual_increment = (search_decision_mask & leaf).astype(jnp.int32)
                (
                    decision_completed_residual,
                    decision_residual_overflow,
                ) = _saturating_add_with_overflow(
                    chosen_arena.decision_completed_residual_count,
                    residual_increment,
                )
                chosen_arena = chosen_arena.replace(
                    choice_attempt_count=choice_attempt_count,
                    immediately_inconsistent_choice_count=(inconsistent_choice_count),
                    completed_residual_count=completed_residual_count,
                    decision_choice_attempt_count=(
                        chosen_arena.decision_choice_attempt_count.at[decision_id].set(
                            decision_choice_attempt
                        )
                    ),
                    decision_feasible_child_count=(
                        chosen_arena.decision_feasible_child_count.at[decision_id].set(
                            decision_feasible_child
                        )
                    ),
                    decision_contradictory_child_count=(
                        chosen_arena.decision_contradictory_child_count.at[
                            decision_id
                        ].set(decision_contradictory_child)
                    ),
                    decision_completed_residual_count=decision_completed_residual,
                    counter_overflow=(
                        chosen_arena.counter_overflow
                        | choice_overflow
                        | inconsistent_overflow
                        | residual_overflow
                    ),
                    decision_counter_overflow=(
                        chosen_arena.decision_counter_overflow.at[decision_id, 0]
                        .set(
                            chosen_arena.decision_counter_overflow[decision_id, 0]
                            | decision_choice_overflow
                        )
                        .at[decision_id, 1]
                        .set(
                            chosen_arena.decision_counter_overflow[decision_id, 1]
                            | decision_feasible_overflow
                        )
                        .at[decision_id, 2]
                        .set(
                            chosen_arena.decision_counter_overflow[decision_id, 2]
                            | decision_contradictory_overflow
                        )
                        .at[:, 3]
                        .set(
                            chosen_arena.decision_counter_overflow[:, 3]
                            | decision_residual_overflow
                        )
                    ),
                )

                def retain(retained: tuple[WorkArena, Any]) -> tuple[WorkArena, Any]:
                    retained_arena, retained_aggregate = retained
                    return retained_arena, retain_leaf(child, retained_aggregate)

                def schedule(
                    scheduled: tuple[WorkArena, Any],
                ) -> tuple[WorkArena, Any]:
                    scheduled_arena, scheduled_aggregate = scheduled
                    free = ~scheduled_arena.active
                    has_free_lane = jnp.any(free)
                    free_lane = jnp.argmax(free).astype(jnp.int32)

                    def fork(forked: WorkArena) -> WorkArena:
                        child_depth = depth + 1
                        return forked.replace(
                            active=forked.active.at[free_lane].set(True),
                            base_depth=forked.base_depth.at[free_lane].set(child_depth),
                            depth=forked.depth.at[free_lane].set(child_depth),
                            decision_domains=forked.decision_domains.at[free_lane].set(
                                child.decision_domains
                            ),
                            guard_status=forked.guard_status.at[free_lane].set(
                                child.guard_status
                            ),
                            consistent=forked.consistent.at[free_lane].set(
                                child.consistent
                            ),
                            cursor=forked.cursor.at[free_lane].set(
                                jnp.zeros((decision_capacity,), dtype=jnp.int8)
                            ),
                            trail_domain=forked.trail_domain.at[free_lane].set(
                                jnp.zeros((decision_capacity,), dtype=jnp.uint32)
                            ),
                            fork_count=_saturating_add_count(
                                forked.fork_count,
                                jnp.int32(1),
                            ),
                        )

                    def descend(descended: WorkArena) -> WorkArena:
                        child_depth = depth + 1
                        child_cursor = next_cursor.at[child_depth].set(0)
                        return descended.replace(
                            depth=descended.depth.at[lane].set(child_depth),
                            decision_domains=descended.decision_domains.at[lane].set(
                                child.decision_domains
                            ),
                            guard_status=descended.guard_status.at[lane].set(
                                child.guard_status
                            ),
                            consistent=descended.consistent.at[lane].set(
                                child.consistent
                            ),
                            cursor=descended.cursor.at[lane].set(child_cursor),
                            backpressure_count=_saturating_add_count(
                                descended.backpressure_count,
                                jnp.int32(1),
                            ),
                        )

                    return (
                        lax.cond(
                            has_free_lane,
                            fork,
                            descend,
                            scheduled_arena,
                        ),
                        scheduled_aggregate,
                    )

                return lax.cond(
                    leaf,
                    retain,
                    lambda scheduled: lax.cond(
                        child.consistent,
                        schedule,
                        lambda unchanged: unchanged,
                        scheduled,
                    ),
                    (chosen_arena, chosen_aggregate),
                )

            def backtrack(
                exhausted: tuple[WorkArena, Any],
            ) -> tuple[WorkArena, Any]:
                exhausted_arena, exhausted_aggregate = exhausted
                retire = depth == base_depth

                def retire_lane(retired: WorkArena) -> WorkArena:
                    return retired.replace(
                        active=retired.active.at[lane].set(False),
                        base_depth=retired.base_depth.at[lane].set(0),
                        depth=retired.depth.at[lane].set(0),
                        decision_domains=retired.decision_domains.at[lane].set(
                            jnp.zeros_like(retired.decision_domains[lane])
                        ),
                        guard_status=retired.guard_status.at[lane].set(
                            jnp.zeros_like(retired.guard_status[lane])
                        ),
                        consistent=retired.consistent.at[lane].set(False),
                        cursor=retired.cursor.at[lane].set(
                            jnp.zeros((decision_capacity,), dtype=jnp.int8)
                        ),
                        trail_domain=retired.trail_domain.at[lane].set(
                            jnp.zeros((decision_capacity,), dtype=jnp.uint32)
                        ),
                        branch_release_count=_saturating_add_count(
                            retired.branch_release_count,
                            jnp.int32(1),
                        ),
                    )

                def restore_parent(restored: WorkArena) -> WorkArena:
                    parent_depth = depth - 1
                    parent_decision = decision_ids[parent_depth]
                    parent_domain = trail_by_depth[parent_depth]
                    parent_domains = state.decision_domains.at[parent_decision].set(
                        parent_domain
                    )
                    parent = _restore_solver_state(program, parent_domains)
                    next_cursor = cursor_by_depth.at[depth].set(0)
                    return restored.replace(
                        depth=restored.depth.at[lane].set(parent_depth),
                        decision_domains=restored.decision_domains.at[lane].set(
                            parent.decision_domains
                        ),
                        guard_status=restored.guard_status.at[lane].set(
                            parent.guard_status
                        ),
                        consistent=restored.consistent.at[lane].set(parent.consistent),
                        cursor=restored.cursor.at[lane].set(next_cursor),
                    )

                return (
                    lax.cond(retire, retire_lane, restore_parent, exhausted_arena),
                    exhausted_aggregate,
                )

            next_arena, next_aggregate = lax.cond(
                has_value,
                choose,
                backtrack,
                (current_arena, active_aggregate),
            )
            active_count = jnp.sum(next_arena.active, dtype=jnp.int32)
            next_arena = next_arena.replace(
                peak_active=jnp.maximum(next_arena.peak_active, active_count)
            )
            return next_arena, next_aggregate

        return lax.cond(
            arena.active[lane],
            advance_active,
            lambda value: value,
            (arena, current_aggregate),
        )

    def arena_condition(state: tuple[WorkArena, Any]) -> jnp.ndarray:
        return jnp.any(state[0].active)

    def arena_round(state: tuple[WorkArena, Any]) -> tuple[WorkArena, Any]:
        return lax.fori_loop(0, active_work_window, advance_lane, state)

    def enumerate_work_arena(value: Any) -> tuple[Any, SchedulerDiagnostics]:
        final_arena, result = lax.while_loop(
            arena_condition,
            arena_round,
            (initial_arena, value),
        )
        return (
            result,
            SchedulerDiagnostics(
                peak_active=final_arena.peak_active,
                fork_count=final_arena.fork_count,
                backpressure_count=final_arena.backpressure_count,
                completed_branch_count=final_arena.completed_residual_count,
                reused_residual_count=jnp.asarray(0, dtype=jnp.int32),
                distinct_guard_reuse_count=jnp.asarray(0, dtype=jnp.int32),
                cache_miss_count=jnp.asarray(0, dtype=jnp.int32),
                cache_fallback_count=jnp.asarray(0, dtype=jnp.int32),
                branch_release_count=final_arena.branch_release_count,
                knowledge_frame_solve_requests=jnp.asarray(0, dtype=jnp.int32),
                knowledge_frame_cache_hits=jnp.asarray(0, dtype=jnp.int32),
                knowledge_frame_cache_misses=jnp.asarray(0, dtype=jnp.int32),
                knowledge_frame_cache_fallbacks=jnp.asarray(0, dtype=jnp.int32),
                knowledge_query_cache_hits=jnp.asarray(0, dtype=jnp.int32),
                knowledge_query_cache_misses=jnp.asarray(0, dtype=jnp.int32),
                knowledge_query_cache_fallbacks=jnp.asarray(0, dtype=jnp.int32),
                cardinality_passes_avoided=jnp.asarray(0, dtype=jnp.int32),
                cardinality_propagation_passes=jnp.asarray(0, dtype=jnp.int32),
                matching_requests=jnp.asarray(0, dtype=jnp.int32),
                complete_matching_traversals=jnp.asarray(0, dtype=jnp.int32),
                exact_matching_reused_results=jnp.asarray(0, dtype=jnp.int32),
                supported_identity_edges=jnp.asarray(0, dtype=jnp.int32),
                matching_avoided_duplicate_work=jnp.asarray(0, dtype=jnp.int32),
                search_decision_mask=search_decision_mask,
                choice_attempt_count=final_arena.choice_attempt_count,
                immediately_inconsistent_choice_count=(
                    final_arena.immediately_inconsistent_choice_count
                ),
                semantic_cell_attempt_count=jnp.asarray(0, dtype=jnp.int32),
                semantic_cell_verified_count=jnp.asarray(0, dtype=jnp.int32),
                decision_choice_attempt_count=(
                    final_arena.decision_choice_attempt_count
                ),
                decision_feasible_child_count=(
                    final_arena.decision_feasible_child_count
                ),
                decision_contradictory_child_count=(
                    final_arena.decision_contradictory_child_count
                ),
                decision_completed_residual_count=(
                    final_arena.decision_completed_residual_count
                ),
                counter_overflow=final_arena.counter_overflow,
                decision_counter_overflow=(final_arena.decision_counter_overflow),
            ),
        )

    return lax.cond(
        search_decision_count == 0,
        lambda value: (
            retain_leaf(root, value),
            SchedulerDiagnostics(
                peak_active=jnp.asarray(1, dtype=jnp.int32),
                fork_count=jnp.asarray(0, dtype=jnp.int32),
                backpressure_count=jnp.asarray(0, dtype=jnp.int32),
                completed_branch_count=jnp.asarray(1, dtype=jnp.int32),
                reused_residual_count=jnp.asarray(0, dtype=jnp.int32),
                distinct_guard_reuse_count=jnp.asarray(0, dtype=jnp.int32),
                cache_miss_count=jnp.asarray(0, dtype=jnp.int32),
                cache_fallback_count=jnp.asarray(0, dtype=jnp.int32),
                branch_release_count=jnp.asarray(1, dtype=jnp.int32),
                knowledge_frame_solve_requests=jnp.asarray(0, dtype=jnp.int32),
                knowledge_frame_cache_hits=jnp.asarray(0, dtype=jnp.int32),
                knowledge_frame_cache_misses=jnp.asarray(0, dtype=jnp.int32),
                knowledge_frame_cache_fallbacks=jnp.asarray(0, dtype=jnp.int32),
                knowledge_query_cache_hits=jnp.asarray(0, dtype=jnp.int32),
                knowledge_query_cache_misses=jnp.asarray(0, dtype=jnp.int32),
                knowledge_query_cache_fallbacks=jnp.asarray(0, dtype=jnp.int32),
                cardinality_passes_avoided=jnp.asarray(0, dtype=jnp.int32),
                cardinality_propagation_passes=jnp.asarray(0, dtype=jnp.int32),
                matching_requests=jnp.asarray(0, dtype=jnp.int32),
                complete_matching_traversals=jnp.asarray(0, dtype=jnp.int32),
                exact_matching_reused_results=jnp.asarray(0, dtype=jnp.int32),
                supported_identity_edges=jnp.asarray(0, dtype=jnp.int32),
                matching_avoided_duplicate_work=jnp.asarray(0, dtype=jnp.int32),
                search_decision_mask=search_decision_mask,
                choice_attempt_count=jnp.asarray(0, dtype=jnp.int32),
                immediately_inconsistent_choice_count=jnp.asarray(
                    0,
                    dtype=jnp.int32,
                ),
                semantic_cell_attempt_count=jnp.asarray(0, dtype=jnp.int32),
                semantic_cell_verified_count=jnp.asarray(0, dtype=jnp.int32),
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
            ),
        ),
        enumerate_work_arena,
        aggregate,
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
        first = current.count == 0
        return current.replace(
            count=_saturating_add_count(current.count, contribution.count),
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
    active_work_window: int,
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
        active_work_window: Fixed number of concurrent Work Arena lanes.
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
        program,
        selected_action_id,
        frame_id,
    )
    search_mask = (
        program.decisions.valid
        & (selected_relevant | ~jnp.asarray(enable_relevance_pruning))
        & ~_derived_knowledge_query_decisions(program)
    )
    domain_width = lax.population_count(program.decisions.domain_mask).astype(jnp.int32)
    event_key, rule_key, card_key, kind_key, decision_key = _canonical_decision_keys(
        program
    )
    sentinel = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)

    def masked(key):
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
        program,
        selected_action_id=selected_action_id,
    )
    static_plan = (
        _compile_exact_static_plan(program) if collect_outputs else None
    )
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

    def compute_leaf_contribution(
        state: SolverState,
        aggregate: _SelectedInterpretationAggregate,
        work: KnowledgeWorkCache,
    ) -> tuple[_SelectedInterpretationAggregate, KnowledgeWorkCache]:
        """Solve one propagated residual into selected-action reducers."""

        solution, work = _solve_knowledge_frame_cached(
            program,
            frame_id,
            state,
            work,
        )
        query_answers_hold = (
            _knowledge_query_answers_hold(program, state)
            if knowledge_queries_enabled
            else jnp.asarray(True)
        )
        semantic_axis = jnp.arange(
            semantic_program.physical_card_id.size,
            dtype=jnp.int32,
        )
        semantic_row_valid = semantic_axis < semantic_program.count
        safe_physical_cards = jnp.maximum(semantic_program.physical_card_id, 0)
        semantic_card = (
            jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
            .at[safe_physical_cards]
            .max(
                semantic_row_valid,
                mode="drop",
            )
            & solution.card_valid
        )
        cards = jnp.nonzero(semantic_card, size=MAX_CARDS, fill_value=0)[0]
        card_count = jnp.sum(semantic_card, dtype=jnp.int32)
        assignment = jnp.full((MAX_CARDS,), -1, dtype=jnp.int8)
        physical_cursors = jnp.zeros((MAX_CARDS,), dtype=jnp.uint32)

        def retain_candidate(candidate, current):
            current_aggregate, current_work = current
            physical_identity_domains = _physical_semantic_partition(
                semantic_program,
                solution.identity_domains,
                candidate,
            )
            constrained, current_work = _solve_knowledge_frame_cached(
                program,
                frame_id,
                state,
                current_work,
                assumed_identity_domains=physical_identity_domains,
            )
            attempted, attempted_overflow = _saturating_add_with_overflow(
                current_work.semantic_cells_attempted,
                jnp.int32(1),
            )
            verified = (
                state.consistent
                & constrained.satisfiable
                & _has_verified_frame_candidate(
                    program,
                    frame_id,
                    state,
                    constrained,
                )
                & query_answers_hold
            )
            verified_count, verified_overflow = _saturating_add_with_overflow(
                current_work.semantic_cells_verified,
                verified.astype(jnp.int32),
            )
            current_work = current_work.replace(
                semantic_cells_attempted=attempted,
                semantic_cells_verified=verified_count,
                semantic_cell_counter_overflow=(
                    current_work.semantic_cell_counter_overflow
                    | attempted_overflow
                    | verified_overflow
                ),
            )
            rule_follow, rule_violation = _selected_interpretation_reducers(
                program,
                frame_id,
                state,
                selected_action_id,
                constrained.identity_domains,
            )
            if collect_outputs:
                _, _, _, output_active, output_identity_mask = (
                    _interpretation_reducers(
                        program,
                        frame_id,
                        state,
                        constrained.identity_domains,
                        static_plan=static_plan,
                    )
                )
            else:
                output_active = jnp.zeros((0,), dtype=jnp.bool_)
                output_identity_mask = jnp.zeros((0,), dtype=jnp.uint32)
            hierarchy = reduce_hierarchy(rule_follow, rule_violation)

            def retain(value):
                first = value.count == 0
                return value.replace(
                    count=_saturating_add_count(value.count, jnp.int32(1)),
                    rule_follow=jnp.where(
                        first,
                        rule_follow,
                        value.rule_follow & rule_follow,
                    ),
                    rule_violation=value.rule_violation | rule_violation,
                    universal_rule_violation=jnp.where(
                        first,
                        rule_violation,
                        value.universal_rule_violation & rule_violation,
                    ),
                    final_follow=jnp.where(
                        first,
                        hierarchy.follow,
                        value.final_follow & hierarchy.follow,
                    ),
                    final_violation=value.final_violation | hierarchy.violation,
                    universal_final_violation=jnp.where(
                        first,
                        hierarchy.violation,
                        value.universal_final_violation & hierarchy.violation,
                    ),
                    output_active=jnp.where(
                        first,
                        output_active,
                        value.output_active & output_active,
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

            current_aggregate = lax.cond(
                verified,
                retain,
                lambda value: value,
                current_aggregate,
            )
            return current_aggregate, current_work

        def physical_condition(search_state):
            _, _, _, _, done = search_state
            return ~done

        def physical_body(search_state):
            depth, current_assignment, current_cursors, current, _ = search_state

            def empty_semantic_frame(_):
                return (
                    depth,
                    current_assignment,
                    current_cursors,
                    retain_candidate(current_assignment, current),
                    jnp.asarray(True),
                )

            def search_semantic_cards(_):
                card = cards[depth]
                identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
                bits = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))
                remaining = current_cursors[depth]
                eligible = (remaining & bits) != 0
                has_value = jnp.any(eligible)
                identity = jnp.argmax(eligible).astype(jnp.int8)
                cell = _semantic_cell_for_card(
                    semantic_program,
                    card_id=card,
                    feasible_domain=solution.identity_domains[card],
                    representative_identity=identity,
                )

                def choose(_):
                    next_assignment = current_assignment.at[card].set(identity)
                    next_cursors = current_cursors.at[depth].set(remaining & ~cell)
                    leaf = depth + 1 == card_count
                    next_current = lax.cond(
                        leaf,
                        lambda value: retain_candidate(next_assignment, value),
                        lambda value: value,
                        current,
                    )
                    next_depth = jnp.where(leaf, depth, depth + 1)
                    next_cursors = lax.cond(
                        leaf,
                        lambda value: value,
                        lambda value: value.at[next_depth].set(
                            solution.identity_domains[cards[next_depth]]
                        ),
                        next_cursors,
                    )
                    return (
                        next_depth,
                        next_assignment,
                        next_cursors,
                        next_current,
                        jnp.asarray(False),
                    )

                def backtrack(_):
                    return (
                        jnp.maximum(depth - 1, 0),
                        current_assignment.at[card].set(-1),
                        current_cursors.at[depth].set(0),
                        current,
                        depth == 0,
                    )

                return lax.cond(has_value, choose, backtrack, operand=None)

            return lax.cond(
                card_count == 0,
                empty_semantic_frame,
                search_semantic_cards,
                operand=None,
            )

        _, _, _, retained, _ = lax.while_loop(
            physical_condition,
            physical_body,
            (
                jnp.asarray(0, dtype=jnp.int32),
                assignment,
                physical_cursors.at[0].set(solution.identity_domains[cards[0]]),
                (aggregate, work),
                ~solution.satisfiable,
            ),
        )
        return retained

    empty_index = _empty_selected_completed_state_index(
        program,
        capacity=merge_cache_capacity,
        output_capacity=output_capacity,
        knowledge_cache_capacity=knowledge_cache_capacity,
    )
    if initial_knowledge_work is not None:
        empty_index = empty_index.replace(knowledge_work=initial_knowledge_work)

    def retain_leaf(
        state: SolverState,
        value: tuple[_SelectedInterpretationAggregate, SelectedCompletedStateIndex],
    ) -> tuple[_SelectedInterpretationAggregate, SelectedCompletedStateIndex]:
        """Reuse or completely solve one selected-action residual."""

        aggregate, index = value
        if knowledge_queries_enabled:
            solved, knowledge_work = lax.cond(
                program.knowledge_queries.count > 0,
                lambda current: _solve_knowledge_queries_cached(
                    program,
                    current[0],
                    current[1],
                ),
                lambda current: current,
                (state, index.knowledge_work),
            )
        else:
            solved, knowledge_work = state, index.knowledge_work
        index = index.replace(knowledge_work=knowledge_work)
        residual_domains = jnp.where(
            selected_relevant,
            solved.decision_domains,
            program.decisions.domain_mask,
        )
        weights = jnp.arange(
            1, residual_domains.shape[0] + 1, dtype=jnp.uint32
        ) * jnp.uint32(0x9E3779B1)
        residual_hash = jnp.bitwise_xor.reduce(residual_domains * weights)
        index = index.replace(
            completed_branch_count=_saturating_add_count(
                index.completed_branch_count,
                jnp.int32(1),
            )
        )

        def compute(
            current: tuple[
                _SelectedInterpretationAggregate,
                SelectedCompletedStateIndex,
            ],
            *,
            state_hit: jnp.ndarray,
            store_state: jnp.ndarray,
            state_id: jnp.ndarray,
            route_row: jnp.ndarray,
        ) -> tuple[_SelectedInterpretationAggregate, SelectedCompletedStateIndex]:
            current_aggregate, current_index = current
            contribution, knowledge_work = compute_leaf_contribution(
                solved,
                empty,
                current_index.knowledge_work,
            )
            current_index = current_index.replace(
                knowledge_work=knowledge_work,
                cache_miss_count=_saturating_add_count(
                    current_index.cache_miss_count,
                    (~state_hit).astype(jnp.int32),
                ),
                cache_fallback_count=_saturating_add_count(
                    current_index.cache_fallback_count,
                    (~store_state).astype(jnp.int32),
                ),
            )

            def store(
                stored: SelectedCompletedStateIndex,
            ) -> SelectedCompletedStateIndex:
                stored = _store_selected_contribution(
                    stored,
                    state_id,
                    contribution,
                )
                return stored.replace(
                    state_valid=stored.state_valid.at[state_id].set(True),
                    state_hash=stored.state_hash.at[state_id].set(residual_hash),
                    state_decision_domains=stored.state_decision_domains.at[
                        state_id
                    ].set(residual_domains),
                    route_valid=stored.route_valid.at[route_row].set(True),
                    route_state_id=stored.route_state_id.at[route_row].set(state_id),
                    route_decision_domains=stored.route_decision_domains.at[
                        route_row
                    ].set(solved.decision_domains),
                )

            if current_index.state_valid.shape[0] > 0:
                current_index = lax.cond(
                    store_state,
                    store,
                    lambda stored: stored,
                    current_index,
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
            & jnp.all(
                index.state_decision_domains == residual_domains[None, :],
                axis=1,
            )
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
                index.route_decision_domains == solved.decision_domains[None, :],
                axis=1,
            )
        )
        identical_route = state_hit & jnp.any(route_matches)
        free_routes = ~index.route_valid
        has_route_room = jnp.any(free_routes)
        route_row = jnp.argmax(free_routes).astype(jnp.int32)
        reuse_distinct_guard = state_hit & ~identical_route & has_route_room
        store_state = ~state_hit & has_state_room & has_route_room
        pending_state_id = jnp.where(
            state_hit,
            matched_state_id,
            free_state_id,
        )

        def skip_identical(
            current: tuple[
                _SelectedInterpretationAggregate,
                SelectedCompletedStateIndex,
            ],
        ) -> tuple[_SelectedInterpretationAggregate, SelectedCompletedStateIndex]:
            current_aggregate, current_index = current
            return current_aggregate, current_index.replace(
                reused_residual_count=_saturating_add_count(
                    current_index.reused_residual_count,
                    jnp.int32(1),
                )
            )

        def replay(
            current: tuple[
                _SelectedInterpretationAggregate,
                SelectedCompletedStateIndex,
            ],
        ) -> tuple[_SelectedInterpretationAggregate, SelectedCompletedStateIndex]:
            current_aggregate, current_index = current
            contribution = _selected_contribution_row(
                current_index,
                matched_state_id,
            )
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
                    reused_residual_count=_saturating_add_count(
                        current_index.reused_residual_count,
                        jnp.int32(1),
                    ),
                    distinct_guard_reuse_count=_saturating_add_count(
                        current_index.distinct_guard_reuse_count,
                        jnp.int32(1),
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

    (aggregate, completed_index), scheduler = _run_decision_work_arena(
        program,
        root=root,
        decision_ids=decision_ids,
        search_decision_count=search_decision_count,
        aggregate=(empty, empty_index),
        retain_leaf=retain_leaf,
        reverse_values=reverse_values,
        active_work_window=active_work_window,
    )
    scheduler = scheduler.replace(
        completed_branch_count=completed_index.completed_branch_count,
        reused_residual_count=completed_index.reused_residual_count,
        distinct_guard_reuse_count=completed_index.distinct_guard_reuse_count,
        cache_miss_count=completed_index.cache_miss_count,
        cache_fallback_count=completed_index.cache_fallback_count,
        knowledge_frame_solve_requests=(
            completed_index.knowledge_work.frame_solve_requests
        ),
        knowledge_frame_cache_hits=completed_index.knowledge_work.frame_cache_hits,
        knowledge_frame_cache_misses=(
            completed_index.knowledge_work.frame_cache_misses
        ),
        knowledge_frame_cache_fallbacks=(
            completed_index.knowledge_work.frame_cache_fallbacks
        ),
        knowledge_query_cache_hits=completed_index.knowledge_work.query_cache_hits,
        knowledge_query_cache_misses=(
            completed_index.knowledge_work.query_cache_misses
        ),
        knowledge_query_cache_fallbacks=(
            completed_index.knowledge_work.query_cache_fallbacks
        ),
        cardinality_passes_avoided=(
            completed_index.knowledge_work.cardinality_passes_avoided
        ),
        cardinality_propagation_passes=(
            completed_index.knowledge_work.cardinality_propagation_passes
        ),
        matching_requests=completed_index.knowledge_work.matching_requests,
        complete_matching_traversals=(
            completed_index.knowledge_work.complete_matching_traversals
        ),
        exact_matching_reused_results=(
            completed_index.knowledge_work.exact_matching_reused_results
        ),
        supported_identity_edges=(
            completed_index.knowledge_work.supported_identity_edges
        ),
        matching_avoided_duplicate_work=(
            completed_index.knowledge_work.matching_avoided_duplicate_work
        ),
        semantic_cell_attempt_count=(
            completed_index.knowledge_work.semantic_cells_attempted
        ),
        semantic_cell_verified_count=(
            completed_index.knowledge_work.semantic_cells_verified
        ),
        counter_overflow=(
            scheduler.counter_overflow
            | completed_index.knowledge_work.semantic_cell_counter_overflow
        ),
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
            aggregate.output_active,
            aggregate.output_identity_mask,
            jnp.uint32(0),
        ),
        supported_output_active=aggregate.supported_output_active,
        supported_output_identity_mask=jnp.where(
            aggregate.supported_output_active,
            aggregate.output_identity_mask,
            jnp.uint32(0),
        ),
    )
    return result, completed_index.knowledge_work


def _enumerate_selected_program(
    program: GuardedTemporalConstraintProgram,
    *,
    frame_id: jnp.ndarray,
    selected_action_id: jnp.ndarray,
    reverse_values: bool,
    most_constrained_first: bool,
    enable_relevance_pruning: bool,
    active_work_window: int,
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
        active_work_window=active_work_window,
        merge_cache_capacity=merge_cache_capacity,
        knowledge_cache_capacity=knowledge_cache_capacity,
        knowledge_queries_enabled=knowledge_queries_enabled,
    )
    return result.selected


def _compile_root_license_semantic_program(
    licenses: ActionLicenseTable,
    predicate_sets: PhysicalPredicateSetTable,
    predicate_formulas: Any | None = None,
    *,
    root_boundary: jnp.ndarray,
    legal_action_mask: jnp.ndarray,
    license_start: jnp.ndarray,
    license_count: jnp.ndarray,
    license_row_capacity: int | None = None,
    physical_predicate_width: int | None = None,
    physical_predicate_set_capacity: int | None = None,
) -> ExactSemanticProgram:
    """Pack physical predicates that can change one root's legal-action facts."""

    source_capacity, source_predicate_width = licenses.physical_card_ids.shape
    license_row_capacity = (
        source_capacity if license_row_capacity is None else license_row_capacity
    )
    physical_predicate_width = (
        source_predicate_width
        if physical_predicate_width is None
        else physical_predicate_width
    )
    physical_predicate_set_capacity = (
        predicate_sets.valid.size
        if physical_predicate_set_capacity is None
        else physical_predicate_set_capacity
    )
    if not 0 < license_row_capacity <= source_capacity:
        raise ValueError("root Action License capacity is invalid")
    if not 0 < physical_predicate_width <= source_predicate_width:
        raise ValueError("root physical predicate width is invalid")
    if not 0 < physical_predicate_set_capacity <= predicate_sets.valid.size:
        raise ValueError("root physical predicate-set capacity is invalid")

    relative_row = jnp.arange(license_row_capacity, dtype=jnp.int32)
    absolute_row = license_start + relative_row
    absolute_in_range = (absolute_row >= 0) & (absolute_row < source_capacity)
    safe_row = jnp.clip(absolute_row, 0, source_capacity - 1)
    predicate_axis = jnp.arange(physical_predicate_width, dtype=jnp.int32)
    action_id = licenses.action_id[safe_row, None]
    safe_action = jnp.clip(action_id, 0, MAX_ACTIONS - 1)
    physical_card_ids = licenses.physical_card_ids[
        safe_row,
        :physical_predicate_width,
    ]
    physical_identity_masks = licenses.physical_identity_masks[
        safe_row,
        :physical_predicate_width,
    ]
    valid = (
        absolute_in_range[:, None]
        & (relative_row[:, None] < license_count)
        & licenses.valid[safe_row, None]
        & (licenses.root_boundary[safe_row, None] == root_boundary)
        & (action_id >= 0)
        & (action_id < MAX_ACTIONS)
        & legal_action_mask[safe_action]
        & (predicate_axis[None, :] < licenses.physical_predicate_count[safe_row, None])
        & (physical_card_ids >= 0)
        & (physical_identity_masks != 0)
    )
    license_row_valid = jnp.any(valid, axis=1) | (
        absolute_in_range
        & (relative_row < license_count)
        & licenses.valid[safe_row]
        & (licenses.root_boundary[safe_row] == root_boundary)
        & (licenses.action_id[safe_row] >= 0)
        & (licenses.action_id[safe_row] < MAX_ACTIONS)
        & legal_action_mask[
            jnp.clip(licenses.action_id[safe_row], 0, MAX_ACTIONS - 1)
        ]
        & (
            (licenses.physical_predicate_set_count[safe_row] > 0)
            | (licenses.formula_id[safe_row] >= 0)
        )
    )
    referenced_sets = _referenced_physical_predicate_sets(
        predicate_sets,
        (
            (
                license_row_valid,
                licenses.physical_predicate_set_count[safe_row],
                licenses.physical_predicate_set_ids[safe_row],
            ),
        ),
    )
    if predicate_formulas is not None:
        referenced_sets |= _formula_referenced_physical_predicate_sets(
            predicate_sets,
            predicate_formulas,
            (
                (
                    license_row_valid,
                    licenses.formula_id[safe_row],
                ),
            ),
        )
    set_atom_valid, set_atom_cards, set_atom_masks, sets_within_capacity = (
        _physical_predicate_set_semantic_atoms(
            predicate_sets,
            referenced_sets,
            row_capacity=physical_predicate_set_capacity,
        )
    )
    valid = jnp.concatenate((valid.reshape(-1), set_atom_valid))
    capacity = valid.size
    count = jnp.sum(valid, dtype=jnp.int32)
    selected = jnp.nonzero(valid, size=capacity, fill_value=0)[0]
    axis = jnp.arange(capacity, dtype=jnp.int32)
    prefix_valid = axis < count
    cards = jnp.concatenate(
        (physical_card_ids.reshape(-1), set_atom_cards)
    )[selected]
    masks = jnp.concatenate(
        (physical_identity_masks.reshape(-1), set_atom_masks)
    )[selected]
    return ExactSemanticProgram(
        count=count,
        physical_card_id=jnp.where(prefix_valid, cards, -1),
        identity_mask=jnp.where(prefix_valid, masks, jnp.uint32(0)),
        within_capacity=sets_within_capacity,
    )


def _root_license_ranges(
    licenses: ActionLicenseTable,
    root_boundary: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Resolve each packed root-tagged Action License slice once per solve."""

    def resolve(boundary):
        matching = licenses.valid & (licenses.root_boundary == boundary)
        count = jnp.sum(matching, dtype=jnp.int32)
        start = jnp.argmax(matching).astype(jnp.int32)
        return jnp.where(count > 0, start, 0), count

    return jax.vmap(resolve)(root_boundary)


def _active_row_ids(valid: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Pack fixed-capacity row IDs and return their runtime valid count."""

    return (
        jnp.nonzero(valid, size=valid.size, fill_value=0)[0],
        jnp.sum(valid, dtype=jnp.int32),
    )


def _fold_row_ids(
    row_ids: jnp.ndarray,
    row_count: jnp.ndarray,
    body: Callable[[jnp.ndarray, Any], Any],
    initial: Any,
) -> Any:
    """Apply ``body`` only to the runtime-valid prefix of packed row IDs."""

    return lax.fori_loop(
        0,
        row_count,
        lambda offset, state: body(row_ids[offset], state),
        initial,
    )


def _fold_active_rows(
    valid: jnp.ndarray,
    body: Callable[[jnp.ndarray, Any], Any],
    initial: Any,
) -> Any:
    """Fold a fixed-capacity table without visiting its padding rows."""

    row_ids, row_count = _active_row_ids(valid)
    return _fold_row_ids(row_ids, row_count, body, initial)


def _program_without_disabled_sources(
    program: GuardedTemporalConstraintProgram,
    disabled_source_transitions: jnp.ndarray,
) -> GuardedTemporalConstraintProgram:
    """Disable convention-derived Source rows while preserving literal history."""

    sources = program.sources
    transition = sources.source_transition_index.astype(jnp.int32)
    transition_in_range = (transition >= 0) & (transition < MAX_TRANSITIONS)
    safe_transition = jnp.clip(transition, 0, MAX_TRANSITIONS - 1)
    disabled = transition_in_range & disabled_source_transitions[safe_transition]
    return program.replace(
        sources=sources.replace(
            valid=sources.valid & (sources.literal | ~disabled),
        )
    )


def _resolve_multi_root_frames(
    program: GuardedTemporalConstraintProgram,
    *,
    outer_observer: jnp.ndarray,
    root_valid: jnp.ndarray,
    root_boundary: jnp.ndarray,
    root_actor: jnp.ndarray,
    root_legal_action_mask: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Resolve every root to the immutable outer observer's ONTIC frame."""

    frames = program.knowledge_frames

    def resolve(boundary: jnp.ndarray):
        matches = (
            frames.valid
            & (frames.kind == int(KnowledgeFrameKind.ONTIC))
            & (frames.boundary == boundary)
            & (frames.observer_player == outer_observer)
        )
        return jnp.any(matches), jnp.argmax(matches).astype(jnp.int32)

    frame_exists, frame_id = jax.vmap(resolve)(root_boundary)
    exact_root_valid = (
        root_valid
        & (root_boundary >= 0)
        & (root_actor >= 0)
        & jnp.any(root_legal_action_mask, axis=1)
        & frame_exists
    )
    return exact_root_valid, frame_id


def _multi_root_rule_violation(
    program: GuardedTemporalConstraintProgram,
    licenses: ActionLicenseTable,
    *,
    frame_id: jnp.ndarray,
    root_boundary: jnp.ndarray,
    legal_action_mask: jnp.ndarray,
    source_transition_mask: jnp.ndarray,
    disabled_source_transitions: jnp.ndarray,
    license_start: jnp.ndarray,
    license_count: jnp.ndarray,
    state: SolverState,
    physical_identity_domains: jnp.ndarray,
) -> jnp.ndarray:
    """Reduce one exact semantic cell to its root-local rule violations."""

    empty = jnp.zeros((NUM_CLASSIFIERS, MAX_ACTIONS), dtype=jnp.bool_)
    end = jnp.minimum(license_start + license_count, licenses.valid.size)
    transition_count = source_transition_mask.shape[0]
    predicate_set_truth = physical_predicate_set_truth(
        program.physical_predicate_sets,
        physical_identity_domains,
    )
    formula_truth = predicate_formula_truth(
        program,
        frame_id,
        state,
        physical_identity_domains,
        predicate_set_truth=predicate_set_truth,
    )

    def reduce_license(row_id, reducers):
        asserted, retracted = reducers
        guard_id = licenses.guard_id[row_id]
        safe_guard = jnp.maximum(guard_id, 0)
        guard_active = (guard_id < 0) | (
            program.guards.valid[safe_guard]
            & (state.guard_status[safe_guard] == int(GuardStatus.TRUE))
        )
        decision_id = licenses.decision_id[row_id]
        safe_decision = jnp.maximum(decision_id, 0)
        decision_active = (decision_id < 0) | (
            program.decisions.valid[safe_decision]
            & (state.decision_domains[safe_decision] == jnp.uint32(2))
        )
        source_id = licenses.source_id[row_id]
        safe_source = jnp.maximum(source_id, 0)
        source_transition = program.sources.source_transition_index[safe_source].astype(
            jnp.int32
        )
        transition_in_range = (source_transition >= 0) & (
            source_transition < transition_count
        )
        safe_transition = jnp.clip(source_transition, 0, transition_count - 1)
        chronological_source = (
            transition_in_range
            & source_transition_mask[safe_transition]
            & ~disabled_source_transitions[safe_transition]
        )
        source_active = (source_id < 0) | (
            _source_is_active(program, state, source_id, frame_id)
            & (program.sources.literal[safe_source] | chronological_source)
        )
        required_source_ids = licenses.required_source_ids[row_id]
        required_source_count = licenses.required_source_count[row_id]
        required_slot = (
            jnp.arange(required_source_ids.shape[0], dtype=jnp.int32)
            < required_source_count
        )
        safe_required_source = jnp.clip(
            required_source_ids,
            0,
            program.sources.valid.shape[0] - 1,
        )
        required_transition = program.sources.source_transition_index[
            safe_required_source
        ].astype(jnp.int32)
        required_transition_in_range = (required_transition >= 0) & (
            required_transition < transition_count
        )
        safe_required_transition = jnp.clip(
            required_transition,
            0,
            transition_count - 1,
        )
        required_chronological_source = program.sources.literal[
            safe_required_source
        ] | (
            required_transition_in_range
            & source_transition_mask[safe_required_transition]
            & ~disabled_source_transitions[safe_required_transition]
        )
        required_sources_active = _required_sources_are_active(
            program,
            state,
            required_source_ids,
            required_source_count,
            frame_id,
        ) & jnp.all(~required_slot | required_chronological_source)
        physical_active = _physical_predicate_conjunction_holds(
            licenses.physical_predicate_count[row_id],
            licenses.physical_card_ids[row_id],
            licenses.physical_identity_masks[row_id],
            physical_identity_domains,
        )
        predicate_sets_active = _physical_predicate_set_conjunction_truth(
            program.physical_predicate_sets,
            licenses.physical_predicate_set_count[row_id],
            licenses.physical_predicate_set_ids[row_id],
            licenses.physical_predicate_set_expected[row_id],
            physical_identity_domains,
            predicate_set_truth,
        )[1]
        formula_active = _predicate_formula_gate_holds(
            formula_truth,
            licenses.formula_id[row_id],
            licenses.formula_expected[row_id],
        )
        action_id = licenses.action_id[row_id]
        classifier_id = licenses.classifier_id[row_id]
        safe_action = jnp.clip(action_id, 0, MAX_ACTIONS - 1)
        safe_classifier = jnp.clip(
            classifier_id,
            0,
            NUM_CLASSIFIERS - 1,
        )
        active = (
            licenses.valid[row_id]
            & (licenses.root_boundary[row_id] == root_boundary)
            & (action_id >= 0)
            & (action_id < MAX_ACTIONS)
            & legal_action_mask[safe_action]
            & (classifier_id >= 0)
            & (classifier_id < NUM_CLASSIFIERS)
            & guard_active
            & decision_active
            & source_active
            & required_sources_active
            & physical_active
            & predicate_sets_active
            & formula_active
            & (licenses.kind[row_id] == int(LicenseKind.VIOLATION))
        )
        asserted = asserted.at[safe_classifier, safe_action].max(
            active & licenses.positive[row_id]
        )
        retracted = retracted.at[safe_classifier, safe_action].max(
            active & ~licenses.positive[row_id]
        )
        return asserted, retracted

    asserted, retracted = lax.fori_loop(
        license_start,
        end,
        reduce_license,
        (empty, empty),
    )
    return jnp.any((asserted & ~retracted) & legal_action_mask[None, :], axis=1)


def _stream_multi_root_symbolic_cells(
    program: GuardedTemporalConstraintProgram,
    licenses: ActionLicenseTable,
    *,
    root_id: jnp.ndarray,
    frame_id: jnp.ndarray,
    root_boundary: jnp.ndarray,
    legal_action_mask: jnp.ndarray,
    source_transition_mask: jnp.ndarray,
    disabled_source_transitions: jnp.ndarray,
    license_start: jnp.ndarray,
    license_count: jnp.ndarray,
    semantic_program: ExactSemanticProgram,
    state: SolverState,
    aggregate: _MultiRootInterpretationAggregate,
    work: KnowledgeWorkCache,
    knowledge_queries_enabled: bool,
) -> tuple[_MultiRootInterpretationAggregate, KnowledgeWorkCache]:
    """Stream one root's exact symbolic physical cells into fused reducers."""

    solution, work = _solve_knowledge_frame_cached(
        program,
        frame_id,
        state,
        work,
    )
    query_answers_hold = (
        _knowledge_query_answers_hold(program, state)
        if knowledge_queries_enabled
        else jnp.asarray(True)
    )
    semantic_axis = jnp.arange(
        semantic_program.physical_card_id.size,
        dtype=jnp.int32,
    )
    semantic_row_valid = semantic_axis < semantic_program.count
    safe_physical_cards = jnp.maximum(semantic_program.physical_card_id, 0)
    semantic_card = (
        jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
        .at[safe_physical_cards]
        .max(semantic_row_valid, mode="drop")
        & solution.card_valid
    )
    cards = jnp.nonzero(semantic_card, size=MAX_CARDS, fill_value=0)[0]
    card_count = jnp.sum(semantic_card, dtype=jnp.int32)
    assignment = jnp.full((MAX_CARDS,), -1, dtype=jnp.int8)
    physical_cursors = jnp.zeros((MAX_CARDS,), dtype=jnp.uint32)

    def retain_candidate(
        candidate: jnp.ndarray,
        current: tuple[_MultiRootInterpretationAggregate, KnowledgeWorkCache],
    ) -> tuple[_MultiRootInterpretationAggregate, KnowledgeWorkCache]:
        current_aggregate, current_work = current
        physical_identity_domains = _physical_semantic_partition(
            semantic_program,
            solution.identity_domains,
            candidate,
        )
        constrained, current_work = _solve_knowledge_frame_cached(
            program,
            frame_id,
            state,
            current_work,
            assumed_identity_domains=physical_identity_domains,
        )
        attempted, attempted_overflow = _saturating_add_with_overflow(
            current_work.semantic_cells_attempted,
            jnp.int32(1),
        )
        verified = (
            state.consistent
            & constrained.satisfiable
            & _has_verified_frame_candidate(
                program,
                frame_id,
                state,
                constrained,
            )
            & query_answers_hold
        )
        verified_count, verified_overflow = _saturating_add_with_overflow(
            current_work.semantic_cells_verified,
            verified.astype(jnp.int32),
        )
        current_work = current_work.replace(
            semantic_cells_attempted=attempted,
            semantic_cells_verified=verified_count,
            semantic_cell_counter_overflow=(
                current_work.semantic_cell_counter_overflow
                | attempted_overflow
                | verified_overflow
            ),
        )
        rule_violation = _multi_root_rule_violation(
            program,
            licenses,
            frame_id=frame_id,
            root_boundary=root_boundary,
            legal_action_mask=legal_action_mask,
            source_transition_mask=source_transition_mask,
            disabled_source_transitions=disabled_source_transitions,
            license_start=license_start,
            license_count=license_count,
            state=state,
            physical_identity_domains=constrained.identity_domains,
        )
        final_violation = reduce_hierarchy(
            jnp.zeros_like(rule_violation),
            rule_violation,
        ).violation

        def retain(
            value: _MultiRootInterpretationAggregate,
        ) -> _MultiRootInterpretationAggregate:
            first = value.count[root_id] == 0
            return value.replace(
                count=value.count.at[root_id].set(
                    _saturating_add_count(value.count[root_id], jnp.int32(1))
                ),
                universal_rule_violation=value.universal_rule_violation.at[root_id].set(
                    jnp.where(
                        first,
                        rule_violation,
                        value.universal_rule_violation[root_id] & rule_violation,
                    )
                ),
                universal_final_violation=value.universal_final_violation.at[
                    root_id
                ].set(
                    jnp.where(
                        first,
                        final_violation,
                        value.universal_final_violation[root_id] & final_violation,
                    )
                ),
            )

        current_aggregate = lax.cond(
            verified,
            retain,
            lambda value: value,
            current_aggregate,
        )
        return current_aggregate, current_work

    def physical_condition(search_state):
        _, _, _, _, done = search_state
        return ~done

    def physical_body(search_state):
        depth, current_assignment, current_cursors, current, _ = search_state

        def empty_semantic_frame(_):
            return (
                depth,
                current_assignment,
                current_cursors,
                retain_candidate(current_assignment, current),
                jnp.asarray(True),
            )

        def search_semantic_cards(_):
            card = cards[depth]
            identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
            bits = jnp.left_shift(
                jnp.uint32(1),
                identities.astype(jnp.uint32),
            )
            remaining = current_cursors[depth]
            eligible = (remaining & bits) != 0
            has_value = jnp.any(eligible)
            identity = jnp.argmax(eligible).astype(jnp.int8)
            cell = _semantic_cell_for_card(
                semantic_program,
                card_id=card,
                feasible_domain=solution.identity_domains[card],
                representative_identity=identity,
            )

            def choose(_):
                next_assignment = current_assignment.at[card].set(identity)
                next_cursors = current_cursors.at[depth].set(remaining & ~cell)
                leaf = depth + 1 == card_count
                next_current = lax.cond(
                    leaf,
                    lambda value: retain_candidate(next_assignment, value),
                    lambda value: value,
                    current,
                )
                next_depth = jnp.where(leaf, depth, depth + 1)
                next_cursors = lax.cond(
                    leaf,
                    lambda value: value,
                    lambda value: value.at[next_depth].set(
                        solution.identity_domains[cards[next_depth]]
                    ),
                    next_cursors,
                )
                return (
                    next_depth,
                    next_assignment,
                    next_cursors,
                    next_current,
                    jnp.asarray(False),
                )

            def backtrack(_):
                return (
                    jnp.maximum(depth - 1, 0),
                    current_assignment.at[card].set(-1),
                    current_cursors.at[depth].set(0),
                    current,
                    depth == 0,
                )

            return lax.cond(has_value, choose, backtrack, operand=None)

        return lax.cond(
            card_count == 0,
            empty_semantic_frame,
            search_semantic_cards,
            operand=None,
        )

    _, _, _, retained, _ = lax.while_loop(
        physical_condition,
        physical_body,
        (
            jnp.asarray(0, dtype=jnp.int32),
            assignment,
            physical_cursors.at[0].set(solution.identity_domains[cards[0]]),
            (aggregate, work),
            ~solution.satisfiable,
        ),
    )
    return retained


def _enumerate_multi_root_program(
    program: GuardedTemporalConstraintProgram,
    *,
    outer_observer: jnp.ndarray,
    root_valid: jnp.ndarray,
    root_boundary: jnp.ndarray,
    root_actor: jnp.ndarray,
    root_legal_action_mask: jnp.ndarray,
    root_source_transition_mask: jnp.ndarray,
    disabled_source_transitions: jnp.ndarray,
    reverse_values: bool,
    most_constrained_first: bool,
    enable_relevance_pruning: bool,
    active_work_window: int,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
    knowledge_queries_enabled: bool = True,
    license_row_capacity: int | None = None,
    physical_predicate_width: int | None = None,
    physical_predicate_set_capacity: int | None = None,
) -> MultiRootExactSummary:
    """Run one shared decision traversal for every exact semantic root.

    Args:
        program: One shared chronological guarded program.
        outer_observer: Immutable observer whose physical worlds are evaluated.
        root_valid: Compiler-owned valid semantic-root rows.
        root_boundary: Replay Boundary for each root.
        root_actor: Historical semantic actor for each root.
        root_legal_action_mask: Legal Canonical Actions for every root.
        root_source_transition_mask: Historical Sources available per root.
        disabled_source_transitions: Mistaken Action Sources disabled this pass.
        reverse_values: Whether finite values are enumerated in reverse.
        most_constrained_first: Whether narrower domains sort first.
        enable_relevance_pruning: Whether semantic don't-cares collapse.
        active_work_window: Positive shared Work Arena lane count.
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
        Per-root satisfiability, universal violations, and knowledge work.
    """

    licenses = program.action_licenses
    exact_root_valid, frame_ids = _resolve_multi_root_frames(
        program,
        outer_observer=outer_observer,
        root_valid=root_valid,
        root_boundary=root_boundary,
        root_actor=root_actor,
        root_legal_action_mask=root_legal_action_mask,
    )
    active_root_ids, active_root_count = _active_row_ids(exact_root_valid)
    frame_capacity = program.knowledge_frames.valid.size
    frame_in_range = (frame_ids >= 0) & (frame_ids < frame_capacity)
    safe_frame_ids = jnp.clip(frame_ids, 0, frame_capacity - 1)
    active_frames = (
        jnp.zeros_like(program.knowledge_frames.valid)
        .at[safe_frame_ids]
        .max(exact_root_valid & frame_in_range)
    )
    root_boundary_in_range = (root_boundary >= 0) & (root_boundary <= MAX_TRANSITIONS)
    safe_root_boundary = jnp.clip(root_boundary, 0, MAX_TRANSITIONS)
    active_root_boundaries = (
        jnp.zeros(
            (MAX_TRANSITIONS + 1,),
            dtype=jnp.bool_,
        )
        .at[safe_root_boundary]
        .max(exact_root_valid & root_boundary_in_range)
    )
    license_boundary = licenses.root_boundary.astype(jnp.int32)
    license_boundary_in_range = (license_boundary >= 0) & (
        license_boundary <= MAX_TRANSITIONS
    )
    safe_license_boundary = jnp.clip(license_boundary, 0, MAX_TRANSITIONS)
    active_licenses = (
        licenses.valid
        & license_boundary_in_range
        & active_root_boundaries[safe_license_boundary]
    )
    shared_predicate_set_capacity = (
        program.physical_predicate_sets.valid.size
        if physical_predicate_set_capacity is None
        else min(
            program.physical_predicate_sets.valid.size,
            root_valid.size * physical_predicate_set_capacity,
        )
    )
    program, shared_predicate_sets_within_capacity = (
        _compact_referenced_physical_predicate_sets(
            program,
            row_capacity=shared_predicate_set_capacity,
            license_row_requested=active_licenses,
            output_row_requested=jnp.zeros_like(
                program.output_contributions.valid
            ),
            connection_row_requested=jnp.zeros_like(
                program.play_connections.valid
            ),
        )
    )
    licenses = program.action_licenses
    license_start, license_count = _root_license_ranges(
        licenses,
        root_boundary,
    )
    semantic_programs = lax.map(
        lambda coordinate: _compile_root_license_semantic_program(
            licenses,
            program.physical_predicate_sets,
            program.predicate_formulas,
            root_boundary=coordinate[0],
            legal_action_mask=coordinate[1],
            license_start=coordinate[2],
            license_count=coordinate[3],
            license_row_capacity=license_row_capacity,
            physical_predicate_width=physical_predicate_width,
            physical_predicate_set_capacity=physical_predicate_set_capacity,
        ),
        (
            root_boundary,
            root_legal_action_mask,
            license_start,
            license_count,
        ),
    )
    root_semantics_within_capacity = semantic_programs.within_capacity
    semantic_working_sets_within_capacity = (
        shared_predicate_sets_within_capacity
        & jnp.all(~exact_root_valid | root_semantics_within_capacity)
    )
    exact_root_valid &= root_semantics_within_capacity
    active_root_ids, active_root_count = _active_row_ids(exact_root_valid)
    relevant = _scoped_relevant_decisions(
        program,
        active_frames=active_frames,
        active_licenses=active_licenses,
    )
    search_mask = (
        program.decisions.valid
        & (relevant | ~jnp.asarray(enable_relevance_pruning))
        & ~_derived_knowledge_query_decisions(program)
    )
    domain_width = lax.population_count(program.decisions.domain_mask).astype(jnp.int32)
    event_key, rule_key, card_key, kind_key, decision_key = _canonical_decision_keys(
        program
    )
    sentinel = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)

    def masked(key):
        return jnp.where(search_mask, key, sentinel)

    width_key = jnp.where(
        search_mask & jnp.asarray(most_constrained_first),
        domain_width,
        0,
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
    root = initialize_solver_state(program)
    empty = _MultiRootInterpretationAggregate(
        count=jnp.zeros_like(root_valid, dtype=jnp.int32),
        universal_rule_violation=jnp.zeros(
            root_valid.shape + (NUM_CLASSIFIERS,),
            dtype=jnp.bool_,
        ),
        universal_final_violation=jnp.zeros_like(root_valid),
    )

    def retain_leaf(
        state: SolverState,
        value: tuple[_MultiRootInterpretationAggregate, KnowledgeWorkCache],
    ) -> tuple[_MultiRootInterpretationAggregate, KnowledgeWorkCache]:
        aggregate, work = value
        if knowledge_queries_enabled:
            solved, work = lax.cond(
                program.knowledge_queries.count > 0,
                lambda current: _solve_knowledge_queries_cached(
                    program,
                    current[0],
                    current[1],
                ),
                lambda current: current,
                (state, work),
            )
        else:
            solved = state

        def retain_root(
            root_id: jnp.ndarray,
            current: tuple[_MultiRootInterpretationAggregate, KnowledgeWorkCache],
        ) -> tuple[_MultiRootInterpretationAggregate, KnowledgeWorkCache]:
            return lax.cond(
                exact_root_valid[root_id] & solved.consistent,
                lambda value: _stream_multi_root_symbolic_cells(
                    program,
                    licenses,
                    root_id=root_id,
                    frame_id=frame_ids[root_id],
                    root_boundary=root_boundary[root_id],
                    legal_action_mask=root_legal_action_mask[root_id],
                    source_transition_mask=root_source_transition_mask[root_id],
                    disabled_source_transitions=disabled_source_transitions,
                    license_start=license_start[root_id],
                    license_count=license_count[root_id],
                    semantic_program=ExactSemanticProgram(
                        count=semantic_programs.count[root_id],
                        physical_card_id=semantic_programs.physical_card_id[root_id],
                        identity_mask=semantic_programs.identity_mask[root_id],
                        within_capacity=semantic_programs.within_capacity[root_id],
                    ),
                    state=solved,
                    aggregate=value[0],
                    work=value[1],
                    knowledge_queries_enabled=knowledge_queries_enabled,
                ),
                lambda value: value,
                current,
            )

        return _fold_row_ids(
            active_root_ids,
            active_root_count,
            retain_root,
            (aggregate, work),
        )

    (aggregate, work), scheduler = _run_decision_work_arena(
        program,
        root=root,
        decision_ids=decision_ids,
        search_decision_count=search_decision_count,
        aggregate=(
            empty,
            empty_knowledge_work_cache(
                program,
                capacity=knowledge_cache_capacity,
            ),
        ),
        retain_leaf=retain_leaf,
        reverse_values=reverse_values,
        active_work_window=active_work_window,
    )
    satisfiable = exact_root_valid & (aggregate.count > 0)
    work_counts = knowledge_work_counts(work).replace(
        decision_choice_attempts=scheduler.choice_attempt_count,
        immediately_inconsistent_choices=(
            scheduler.immediately_inconsistent_choice_count
        ),
        completed_residuals=scheduler.completed_branch_count,
        retained_interpretations=_saturating_sum_counts(aggregate.count),
        completed_state_reuses=scheduler.reused_residual_count,
        cache_misses=scheduler.cache_miss_count,
        cache_fallbacks=scheduler.cache_fallback_count,
        parallel_lane_forks=scheduler.fork_count,
        backpressure_descents=scheduler.backpressure_count,
        peak_active_lanes=scheduler.peak_active,
        search_decision_mask=_pad_profile_decision_axis(scheduler.search_decision_mask),
        per_decision_choice_attempts=_pad_profile_decision_axis(
            scheduler.decision_choice_attempt_count
        ),
        per_decision_feasible_children=_pad_profile_decision_axis(
            scheduler.decision_feasible_child_count
        ),
        per_decision_contradictory_children=_pad_profile_decision_axis(
            scheduler.decision_contradictory_child_count
        ),
        per_decision_completed_residuals=_pad_profile_decision_axis(
            scheduler.decision_completed_residual_count
        ),
        search_counter_overflow=(
            scheduler.counter_overflow | work.semantic_cell_counter_overflow
        ),
        per_decision_counter_overflow=_pad_profile_decision_axis(
            scheduler.decision_counter_overflow
        ),
    )
    return MultiRootExactSummary(
        root_valid=exact_root_valid,
        satisfiable=satisfiable,
        universal_final_violation=(satisfiable & aggregate.universal_final_violation),
        universal_rule_violation_mask=(
            satisfiable[:, None] & aggregate.universal_rule_violation
        ),
        within_capacity=semantic_working_sets_within_capacity,
        knowledge_work=work_counts,
    )


def slice_full_diagnostic_program(
    compiled: CompiledFullDiagnosticProgram,
    *,
    physical_predicate_set_capacity: int | None = None,
) -> FullDiagnosticProgramSlice:
    """Retain only roots that can affect full-diagnostic semantics."""

    predicate_set_capacity = (
        compiled.program.physical_predicate_sets.valid.size
        if physical_predicate_set_capacity is None
        else physical_predicate_set_capacity
    )
    compact_program, predicate_sets_within_capacity = (
        _compact_referenced_physical_predicate_sets(
            compiled.program,
            row_capacity=predicate_set_capacity,
        )
    )
    semantic_program = _compile_exact_semantic_program(
        compact_program,
        physical_predicate_set_capacity=predicate_set_capacity,
    )
    return FullDiagnosticProgramSlice(
        program=compact_program,
        frame_id=compiled.frame_id,
        semantic_program=semantic_program.replace(
            within_capacity=(
                semantic_program.within_capacity
                & predicate_sets_within_capacity
            )
        ),
        relevant_decision_mask=_future_relevant_decisions(compact_program),
    )


def propagate_and_canonicalize_full_diagnostic(
    sliced: FullDiagnosticProgramSlice,
) -> FullDiagnosticExactRoot:
    """Propagate the sliced guarded program into one canonical exact root."""

    state = initialize_solver_state(sliced.program)
    state = lax.cond(
        sliced.program.knowledge_queries.count > 0,
        lambda value: solve_knowledge_queries(sliced.program, value),
        lambda value: value,
        state,
    )
    return FullDiagnosticExactRoot(sliced=sliced, solver_state=state)


def solve_full_diagnostic_exact(
    root: FullDiagnosticExactRoot,
    *,
    active_work_window: int = 1,
    merge_cache_capacity: int = DEFAULT_COMPLETED_STATE_CAPACITY,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
    diagnosis_capacity: int = DEFAULT_DIAGNOSIS_CAPACITY,
    diagnosis_guard_clause_capacity: int = DEFAULT_DIAGNOSIS_GUARD_CLAUSE_CAPACITY,
    reverse_values: bool = False,
    most_constrained_first: bool = True,
    enable_relevance_pruning: bool = True,
    materialize_diagnoses: bool = True,
) -> ExactSolveResult:
    """Run the resumable symbolic-cell solver over one propagated exact root.

    Completed residuals become reusable only after their full exact contribution
    is available. The performance index is fixed-shape and collision-safe; zero
    or full capacity falls back to exact recomputation.

    Args:
        root: Propagated full-diagnostic program slice and solver state.
        active_work_window: Positive fixed number of concurrent Work Arena lanes.
        merge_cache_capacity: Completed-state, contribution, and route rows.
        knowledge_cache_capacity: Rows in each request-local exact knowledge
            store. Zero disables reuse; fullness continues exact recomputation.
        diagnosis_capacity: Correctness-bearing HSM Diagnosis row capacity.
        diagnosis_guard_clause_capacity: Exact clauses per diagnosis signature.
        reverse_values: Whether to reverse finite-domain traversal order.
        most_constrained_first: Whether narrower domains are searched first.
        enable_relevance_pruning: Whether proven semantic don't-cares collapse.
        materialize_diagnoses: Whether this executable owns diagnosis storage.

    Returns:
        The fixed-shape exact aggregate and scheduler diagnostics.

    Raises:
        ValueError: If a performance capacity is negative or the active-work
            window is outside its reviewed static bounds.
    """

    _validate_active_work_window(active_work_window)
    if merge_cache_capacity < 0 or knowledge_cache_capacity < 0:
        raise ValueError("performance cache capacities must be non-negative")
    result = _enumerate_exact_program(
        root.sliced.program,
        frame_id=root.sliced.frame_id,
        initial_decision_domains=root.solver_state.decision_domains,
        semantic_program=root.sliced.semantic_program,
        relevant_decision_mask=root.sliced.relevant_decision_mask,
        reverse_values=reverse_values,
        most_constrained_first=most_constrained_first,
        enable_relevance_pruning=enable_relevance_pruning,
        merge_cache_capacity=merge_cache_capacity,
        knowledge_cache_capacity=knowledge_cache_capacity,
        active_work_window=active_work_window,
        collect_semantic_output=True,
        diagnosis_capacity=diagnosis_capacity,
        diagnosis_guard_clause_capacity=diagnosis_guard_clause_capacity,
        materialize_diagnoses=materialize_diagnoses,
    )
    return result.replace(
        diagnoses=result.diagnoses.replace(
            capacity_exceeded=(
                result.diagnoses.capacity_exceeded
                | ~root.sliced.semantic_program.within_capacity
            )
        )
    )


def _solve_exact_program(
    program: GuardedTemporalConstraintProgram,
    *,
    frame_id: jnp.ndarray,
    reverse_values: bool = False,
    most_constrained_first: bool = True,
    enable_relevance_pruning: bool = True,
    merge_cache_capacity: int = DEFAULT_COMPLETED_STATE_CAPACITY,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
    active_work_window: int = 1,
    diagnosis_capacity: int = DEFAULT_DIAGNOSIS_CAPACITY,
    diagnosis_guard_clause_capacity: int = (DEFAULT_DIAGNOSIS_GUARD_CLAUSE_CAPACITY),
    materialize_diagnoses: bool = True,
    physical_predicate_set_capacity: int | None = None,
) -> ExactSolveResult:
    """Solve every compatible source state without ranking explanations.

    Args:
        program: Valid compiled Guarded Temporal Constraint Program.
        frame_id: Knowledge Frame whose physical assignments are verified.
        reverse_values: Whether finite values are enumerated in reverse order.
        most_constrained_first: Choose narrower finite domains before canonical
            source-event, rule, Stable Card ID, Decision-kind, and row-ID ties.
        enable_relevance_pruning: Collapse decisions proven syntactically
            irrelevant to feasibility, knowledge, provenance, and every
            requested output.
        merge_cache_capacity: Fixed completed-state, contribution, and route
            rows. Zero disables reuse; fullness continues exact recomputation.
        knowledge_cache_capacity: Rows in each request-local exact knowledge
            store. Zero disables reuse; fullness continues exact recomputation.
        active_work_window: Positive concurrency window for resumable search.
            The iterative DFS retains unstarted siblings in parent cursor
            continuations, so saturation changes scheduling but cannot drop work.
        diagnosis_capacity: Static exact semantic-signature publication capacity.
        diagnosis_guard_clause_capacity: Static exact DNF clauses per diagnosis.
        materialize_diagnoses: Whether this executable owns diagnosis storage.

    Returns:
        Exact fixed-shape aggregate. An inconsistent literal program returns
        ``satisfiable=False`` and must not be projected into an HSM Result.

    Raises:
        ValueError: If a performance capacity is negative or the active-work
            window is not positive.
    """

    if merge_cache_capacity < 0 or knowledge_cache_capacity < 0:
        raise ValueError("performance cache capacities must be non-negative")
    _validate_active_work_window(active_work_window)
    if diagnosis_capacity <= 0:
        raise ValueError("diagnosis capacity must be positive")
    if diagnosis_guard_clause_capacity <= 0:
        raise ValueError("diagnosis guard-clause capacity must be positive")

    compiled = CompiledFullDiagnosticProgram(program=program, frame_id=frame_id)
    sliced = slice_full_diagnostic_program(
        compiled,
        physical_predicate_set_capacity=physical_predicate_set_capacity,
    )
    root = propagate_and_canonicalize_full_diagnostic(sliced)
    return solve_full_diagnostic_exact(
        root,
        active_work_window=active_work_window,
        merge_cache_capacity=merge_cache_capacity,
        knowledge_cache_capacity=knowledge_cache_capacity,
        diagnosis_capacity=diagnosis_capacity,
        diagnosis_guard_clause_capacity=diagnosis_guard_clause_capacity,
        reverse_values=reverse_values,
        most_constrained_first=most_constrained_first,
        enable_relevance_pruning=enable_relevance_pruning,
        materialize_diagnoses=materialize_diagnoses,
    )


@partial(
    jax.jit,
    static_argnames=(
        "merge_cache_capacity",
        "knowledge_cache_capacity",
        "active_work_window",
        "diagnosis_capacity",
        "diagnosis_guard_clause_capacity",
        "physical_predicate_set_capacity",
    ),
)
def solve_exact_program(
    program: GuardedTemporalConstraintProgram,
    *,
    frame_id: jnp.ndarray,
    reverse_values: bool = False,
    most_constrained_first: bool = True,
    enable_relevance_pruning: bool = True,
    merge_cache_capacity: int = DEFAULT_COMPLETED_STATE_CAPACITY,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
    active_work_window: int = 1,
    diagnosis_capacity: int = DEFAULT_DIAGNOSIS_CAPACITY,
    diagnosis_guard_clause_capacity: int = (DEFAULT_DIAGNOSIS_GUARD_CLAUSE_CAPACITY),
    physical_predicate_set_capacity: int | None = None,
) -> ExactSolveResult:
    """Materialize every exact correlated diagnosis for full diagnostics.

    The completed-state index is enabled by default. Hashes only shortlist
    entries, distinct Physical Guards replay saved contributions, and disabled
    or full performance storage recomputes exactly.

    Args:
        program: Valid compiled Guarded Temporal Constraint Program.
        frame_id: Knowledge Frame whose physical assignments are verified.
        reverse_values: Whether to reverse finite-domain traversal order.
        most_constrained_first: Whether narrower domains are searched first.
        enable_relevance_pruning: Whether proven semantic don't-cares collapse.
        merge_cache_capacity: Completed-state, contribution, and route rows.
        knowledge_cache_capacity: Rows in each request-local exact knowledge
            store. Zero disables reuse; fullness continues exact recomputation.
        active_work_window: Positive fixed number of Work Arena lanes.
        diagnosis_capacity: Correctness-bearing HSM Diagnosis row capacity.
        diagnosis_guard_clause_capacity: Exact clauses per diagnosis signature.
        physical_predicate_set_capacity: Request-local referenced physical-set
            rows. ``None`` retains the global table capacity.

    Returns:
        The exact fixed-shape full-diagnostic aggregate.

    Raises:
        ValueError: If a supplied capacity is invalid.
    """

    return _solve_exact_program(
        program,
        frame_id=frame_id,
        reverse_values=reverse_values,
        most_constrained_first=most_constrained_first,
        enable_relevance_pruning=enable_relevance_pruning,
        merge_cache_capacity=merge_cache_capacity,
        knowledge_cache_capacity=knowledge_cache_capacity,
        active_work_window=active_work_window,
        diagnosis_capacity=diagnosis_capacity,
        diagnosis_guard_clause_capacity=diagnosis_guard_clause_capacity,
        materialize_diagnoses=True,
        physical_predicate_set_capacity=physical_predicate_set_capacity,
    )


@partial(
    jax.jit,
    static_argnames=(
        "merge_cache_capacity",
        "knowledge_cache_capacity",
        "active_work_window",
        "diagnosis_capacity",
        "diagnosis_guard_clause_capacity",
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
    active_work_window: int = 1,
    diagnosis_capacity: int = 1,
    diagnosis_guard_clause_capacity: int = 1,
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
        active_work_window: Positive fixed number of Work Arena lanes.
        diagnosis_capacity: Inactive compatibility storage for this
            diagnosis-free result.
        diagnosis_guard_clause_capacity: Inactive compatibility clause storage.

    Returns:
        One fixed-shape aggregate of independent exact action results.
    """

    if merge_cache_capacity < 0 or knowledge_cache_capacity < 0:
        raise ValueError("performance cache capacities must be non-negative")
    _validate_active_work_window(active_work_window)
    if diagnosis_capacity <= 0 or diagnosis_guard_clause_capacity <= 0:
        raise ValueError("inactive diagnosis capacities must be positive")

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
    empty_diagnoses = _empty_exact_diagnoses(
        program,
        diagnosis_capacity=diagnosis_capacity,
        guard_clause_capacity=diagnosis_guard_clause_capacity,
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
        output_identity_mask=jnp.zeros_like(
            program.output_contributions.identity_mask
        ),
        supported_output_active=jnp.zeros_like(
            program.output_contributions.valid
        ),
        supported_output_identity_mask=jnp.zeros_like(
            program.output_contributions.identity_mask
        ),
        action_local_solver_invocation_count=jnp.asarray(0, dtype=jnp.int32),
        decision_count=jnp.sum(program.decisions.valid, dtype=jnp.int32),
        propagation_count=jnp.asarray(0, dtype=jnp.int32),
        diagnoses=empty_diagnoses,
        consensus_rule_follow_mask=jnp.zeros(
            (NUM_CLASSIFIERS, MAX_ACTIONS),
            dtype=jnp.bool_,
        ),
        consensus_rule_violation_mask=jnp.zeros(
            (NUM_CLASSIFIERS, MAX_ACTIONS),
            dtype=jnp.bool_,
        ),
        consensus_final_follow_mask=jnp.zeros(
            (MAX_ACTIONS,),
            dtype=jnp.bool_,
        ),
        consensus_final_violation_mask=jnp.zeros(
            (MAX_ACTIONS,),
            dtype=jnp.bool_,
        ),
        consensus_output_active=jnp.zeros_like(
            program.output_contributions.valid
        ),
        consensus_output_identity_mask=jnp.zeros_like(
            program.output_contributions.identity_mask
        ),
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
        def solve(
            active_state: tuple[ExactSolveResult, KnowledgeWorkCache],
        ) -> tuple[ExactSolveResult, KnowledgeWorkCache]:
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
                active_work_window=active_work_window,
                initial_knowledge_work=knowledge_work,
            )
            selected = selected_with_outputs.selected
            retained, retained_overflow = _saturating_add_with_overflow(
                active.retained_interpretation_count,
                selected.retained_interpretation_count,
            )
            propagation, propagation_overflow = _saturating_add_with_overflow(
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
        "active_work_window",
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
    active_work_window: int = 1,
) -> ExactSelectedSolveResult:
    """Solve one selected action without diagnosis materialization.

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
        active_work_window: Positive fixed number of Work Arena lanes.

    Returns:
        The exact fixed-shape selected-action aggregate.

    Raises:
        ValueError: If a performance capacity is invalid.
    """

    if merge_cache_capacity < 0 or knowledge_cache_capacity < 0:
        raise ValueError("performance cache capacities must be non-negative")
    _validate_active_work_window(active_work_window)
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
        active_work_window=active_work_window,
    )


@partial(
    jax.jit,
    static_argnames=(
        "active_work_window",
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
    active_work_window: int = 1,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
    knowledge_queries_enabled: bool = True,
    license_row_capacity: int | None = None,
    physical_predicate_width: int | None = None,
    physical_predicate_set_capacity: int | None = None,
) -> MultiRootExactSummary:
    """Solve all historical semantic roots in one diagnosis-free exact pass.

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
        active_work_window: Positive shared Work Arena lane count.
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
        ValueError: If a root axis, transition axis, or Work Arena size is
            inconsistent with the compiled schema.
    """

    _validate_active_work_window(active_work_window)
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
        active_work_window=active_work_window,
        knowledge_cache_capacity=knowledge_cache_capacity,
        knowledge_queries_enabled=knowledge_queries_enabled,
        license_row_capacity=license_row_capacity,
        physical_predicate_width=physical_predicate_width,
        physical_predicate_set_capacity=physical_predicate_set_capacity,
    )
