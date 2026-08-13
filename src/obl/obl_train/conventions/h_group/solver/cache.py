"""Provide bounded caches for repeated exact knowledge-solving states.

The cache records key immutable solver inputs and fixed-shape results without
changing semantic meaning. Lookup and insertion preserve explicit miss,
collision, completion, and capacity behavior under JAX tracing.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct
from jax import lax

from ..replay.limits import MAX_CARDS, NUM_IDENTITIES, STANDARD_IDENTITY_COPY_COUNTS
from ..rules.meaning import NUM_CLASSIFIERS
from .executable import GuardedTemporalConstraintProgram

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

from .results import FrameSolution, _SelectedInterpretationAggregate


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
class KnowledgeFrameCache:
    """Fixed-capacity complete answers for exact Knowledge Frame keys.

    The cache belongs to one HSM request. ``frame_hash`` is only a shortlist;
    reuse additionally requires equality across the frame identity, complete
    Decision context, and every assumed identity
    domain. Historical actor frames therefore remain distinct even when their
    stored shapes happen to be equal.

    Attributes:
        valid: Rows containing complete exact answers.
        frame_hash: Non-authoritative shortlist hash for each key.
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
        frame_id: Knowledge Frame identity component of each key.
        decision_domains: Complete finite-decision context per key.
        input_identity_domains: Complete input Candidate Identity Masks.
        output_identity_domains: Complete propagated Candidate Identity Masks.
        consistent: Whether each stored fixed point is satisfiable.
        propagation_passes: Passes used to compute each stored fixed point.
    """

    valid: jnp.ndarray
    cardinality_hash: jnp.ndarray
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
        """Store the complete frame solution in the selected free row."""

        return value.replace(
            valid=value.valid.at[row].set(True),
            frame_hash=value.frame_hash.at[row].set(frame_hash),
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
    frame_id: jnp.ndarray,
    decision_domains: jnp.ndarray,
    input_identity_domains: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Look up a cardinality result using hash then complete key equality.

    Args:
        cache: Request-local cardinality storage.
        cardinality_hash: Non-authoritative key shortlist.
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
        """Store one complete cardinality fixed point in the selected row."""

        return value.replace(
            valid=value.valid.at[row].set(True),
            cardinality_hash=value.cardinality_hash.at[row].set(cardinality_hash),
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
        """Store one exact knowledge-query answer in the selected free row."""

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


def _knowledge_key_hash(*values: jnp.ndarray) -> jnp.ndarray:
    """Return a cheap non-authoritative shortlist hash for packed key fields."""

    result = jnp.asarray(0x811C9DC5, dtype=jnp.uint32)
    multiplier = jnp.asarray(0x9E3779B1, dtype=jnp.uint32)
    for value in values:
        flat = jnp.ravel(value).astype(jnp.uint32)
        weights = jnp.arange(1, flat.size + 1, dtype=jnp.uint32) * multiplier
        result ^= jnp.bitwise_xor.reduce(flat * weights)
    return result
