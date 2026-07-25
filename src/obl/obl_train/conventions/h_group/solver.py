"""Exact fixed-shape identity feasibility for compiled HSM programs."""

from __future__ import annotations

from enum import IntEnum
from functools import partial

from flax import struct
import jax
import jax.numpy as jnp
from jax import lax
import numpy as np

from .contract import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_DIAGNOSES,
    MAX_DIAGNOSIS_GUARD_CLAUSES,
    MAX_TRANSITIONS,
    NUM_CLASSIFIERS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
    ExactStatus,
)
from .program import (
    GuardedTemporalConstraintProgram,
    KnowledgeQueryKind,
    LicenseKind,
)

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
DEFAULT_DIAGNOSIS_CAPACITY = MAX_DIAGNOSES
DEFAULT_DIAGNOSIS_GUARD_CLAUSE_CAPACITY = MAX_DIAGNOSIS_GUARD_CLAUSES
_COPY_SLOT_IDENTITIES = jnp.asarray(
    [
        identity
        for identity, count in enumerate(STANDARD_IDENTITY_COPY_COUNTS)
        for _ in range(count)
    ],
    dtype=jnp.int8,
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
        kind: Knowledge Query kind component of each key.
        frame_id: Owning Knowledge Frame component of each key.
        card_id: Stable Card ID component of each key.
        identity_mask: Candidate Identity Mask component of each key.
        decision_domains: Complete decision context component of each key.
        answer: Exact Boolean answer stored for each valid row.
    """

    valid: jnp.ndarray
    kind: jnp.ndarray
    frame_id: jnp.ndarray
    card_id: jnp.ndarray
    identity_mask: jnp.ndarray
    decision_domains: jnp.ndarray
    answer: jnp.ndarray


@struct.dataclass
class ResidualMergeCache:
    """Collision-safe fixed-capacity keys for syntactic residual merging.

    Attributes:
        valid: Rows containing an exact residual key.
        residual_hash: Fast hash used only to shortlist possible matches.
        decision_domains: Complete future-relevant Decision domains.
        source_cost: Unique relaxed-source-event cost for the residual.
    """

    valid: jnp.ndarray
    residual_hash: jnp.ndarray
    decision_domains: jnp.ndarray
    source_cost: jnp.ndarray


@struct.dataclass
class FrameSolution:
    """Exact feasible identity edges for one Knowledge Frame.

    Attributes:
        satisfiable: Whether the frame has at least one complete assignment.
        card_valid: Stable Cards represented in the selected frame.
        identity_domains: Identity edges belonging to complete assignments.
    """

    satisfiable: jnp.ndarray
    card_valid: jnp.ndarray
    identity_domains: jnp.ndarray


@struct.dataclass
class ExactDiagnosisTable:
    """Complete fixed-capacity semantic signatures and exact DNF guards.

    The compiler-owned action-license and output-contribution tables define the
    semantic signature. The rule-agnostic solver compares every signature field
    exactly; it does not rank or discard a compatible interpretation.

    Each guard clause stores one complete Decision-domain residual plus the
    exact Knowledge-Frame identity domains proven feasible for that residual.
    Clauses are a disjunction, while values inside one clause remain conjoined
    with the compiled program. Independent masks are therefore never widened
    into a false Cartesian product.

    Attributes:
        count: Number of materialized semantic signatures.
        valid: Valid diagnosis rows.
        guard_clause_count: Exact DNF clauses owned by each diagnosis.
        guard_clause_valid: Valid clause rows for each diagnosis.
        guard_decision_domain: Complete compact Decision-domain residuals.
        guard_identity_domain: Exact feasible identity domains per clause.
        rule_follow_mask: Per-diagnosis compiler-declared Follow rows.
        rule_violation_mask: Per-diagnosis compiler-declared Violation rows.
        final_follow_mask: Per-diagnosis hierarchy-resolved Follow actions.
        final_violation_mask: Per-diagnosis hierarchy-resolved violations.
        output_active: Per-diagnosis compiler-declared active output rows.
        output_identity_mask: Per-diagnosis output identity values.
        source_applicable: Exact per-diagnosis source-application assignment.
        relaxed_source_valid: Per-diagnosis untrusted source-event provenance.
        signature_hash: Non-authoritative shortlist hash for exact comparisons.
        capacity_exceeded: Sticky exact-materialization overflow indicator.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    guard_clause_count: jnp.ndarray
    guard_clause_valid: jnp.ndarray
    guard_decision_domain: jnp.ndarray
    guard_identity_domain: jnp.ndarray
    rule_follow_mask: jnp.ndarray
    rule_violation_mask: jnp.ndarray
    final_follow_mask: jnp.ndarray
    final_violation_mask: jnp.ndarray
    output_active: jnp.ndarray
    output_identity_mask: jnp.ndarray
    source_applicable: jnp.ndarray
    relaxed_source_valid: jnp.ndarray
    signature_hash: jnp.ndarray
    capacity_exceeded: jnp.ndarray


@struct.dataclass
class ExactSolveResult:
    """Fixed-shape aggregate produced by exact streamed interpretation search.

    Attributes:
        satisfiable: Whether at least one independently verified interpretation
            was retained.
        exact_status: Whether any complete diagnosis uses an untrusted source.
        retained_interpretation_count: Saturating diagnostic count of verified
            interpretations consumed by the reducers.
        rule_follow_mask: Per-rule actions supported by every interpretation.
        rule_violation_mask: Per-rule actions supported by any interpretation.
        final_follow_mask: Hierarchy-resolved universal follow actions.
        final_violation_mask: Hierarchy-resolved existential violations.
        output_active: Output rows active in every retained interpretation.
        output_identity_mask: Identity support shared across interpretations.
        relaxed_source_valid: Source events untrusted in any diagnosis.
        relaxed_source_transition_index: Canonically ordered untrusted events.
        minimum_relaxed_source_count: Minimum untrusted events observed without
            filtering any compatible higher-count diagnosis.
        decision_count: Number of finite decisions represented by the solve.
        propagation_count: Saturating diagnostic propagation-work count.
        diagnoses: Every distinct compiler-declared semantic signature.
        consensus_rule_follow_mask: Follow rows shared by every diagnosis.
        consensus_rule_violation_mask: Violation rows shared by every diagnosis.
        consensus_final_follow_mask: Final Follow shared by every diagnosis.
        consensus_final_violation_mask: Final violation shared by every diagnosis.
        consensus_output_active: Output claims shared by every diagnosis.
        consensus_output_identity_mask: Identity values shared by every diagnosis.
    """

    satisfiable: jnp.ndarray
    exact_status: jnp.ndarray
    retained_interpretation_count: jnp.ndarray
    rule_follow_mask: jnp.ndarray
    rule_violation_mask: jnp.ndarray
    final_follow_mask: jnp.ndarray
    final_violation_mask: jnp.ndarray
    output_active: jnp.ndarray
    output_identity_mask: jnp.ndarray
    relaxed_source_valid: jnp.ndarray
    relaxed_source_transition_index: jnp.ndarray
    minimum_relaxed_source_count: jnp.ndarray
    decision_count: jnp.ndarray
    propagation_count: jnp.ndarray
    diagnoses: ExactDiagnosisTable
    consensus_rule_follow_mask: jnp.ndarray
    consensus_rule_violation_mask: jnp.ndarray
    consensus_final_follow_mask: jnp.ndarray
    consensus_final_violation_mask: jnp.ndarray
    consensus_output_active: jnp.ndarray
    consensus_output_identity_mask: jnp.ndarray


@struct.dataclass
class ExactSelectedSolveResult:
    """Exact aggregate for the selected executable with no diagnosis storage."""

    satisfiable: jnp.ndarray
    exact_status: jnp.ndarray
    retained_interpretation_count: jnp.ndarray
    rule_follow_mask: jnp.ndarray
    rule_violation_mask: jnp.ndarray
    final_follow_mask: jnp.ndarray
    final_violation_mask: jnp.ndarray
    output_active: jnp.ndarray
    output_identity_mask: jnp.ndarray
    relaxed_source_valid: jnp.ndarray
    relaxed_source_transition_index: jnp.ndarray
    minimum_relaxed_source_count: jnp.ndarray
    decision_count: jnp.ndarray
    propagation_count: jnp.ndarray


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
    relaxed_events: jnp.ndarray
    minimum_source_cost: jnp.ndarray
    diagnoses: ExactDiagnosisTable


def _saturating_add_count(left: jnp.ndarray, right: jnp.ndarray) -> jnp.ndarray:
    """Add nonnegative interpretation counts without diagnostic overflow."""

    maximum = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
    return jnp.where(left > maximum - right, maximum, left + right)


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
        guard_decision_domain=jnp.zeros(
            (
                diagnosis_capacity,
                guard_clause_capacity,
                program.decisions.valid.size,
            ),
            dtype=jnp.uint32,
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
        output_active=jnp.zeros((diagnosis_capacity, output_capacity), dtype=jnp.bool_),
        output_identity_mask=jnp.zeros(
            (diagnosis_capacity, output_capacity), dtype=jnp.uint32
        ),
        source_applicable=jnp.zeros(
            (diagnosis_capacity, program.sources.valid.size), dtype=jnp.bool_
        ),
        relaxed_source_valid=jnp.zeros(
            (diagnosis_capacity, MAX_TRANSITIONS), dtype=jnp.bool_
        ),
        signature_hash=jnp.zeros((diagnosis_capacity,), dtype=jnp.uint32),
        capacity_exceeded=jnp.asarray(False),
    )


def _diagnosis_signature_hash(
    follow: jnp.ndarray,
    violation: jnp.ndarray,
    output_active: jnp.ndarray,
    output_identity_mask: jnp.ndarray,
    source_applicable: jnp.ndarray,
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
        + jnp.sum(source_applicable.astype(jnp.uint32), dtype=jnp.uint32)
    )


def _diagnosis_signature_matches(
    diagnoses: ExactDiagnosisTable,
    follow: jnp.ndarray,
    violation: jnp.ndarray,
    output_active: jnp.ndarray,
    output_identity_mask: jnp.ndarray,
    source_applicable: jnp.ndarray,
) -> jnp.ndarray:
    """Compare complete compiler-declared signatures without hash authority."""

    signature_hash = _diagnosis_signature_hash(
        follow,
        violation,
        output_active,
        output_identity_mask,
        source_applicable,
    )
    return (
        diagnoses.valid
        & (diagnoses.signature_hash == signature_hash)
        & jnp.all(diagnoses.rule_follow_mask == follow[None, ...], axis=(1, 2))
        & jnp.all(diagnoses.rule_violation_mask == violation[None, ...], axis=(1, 2))
        & jnp.all(diagnoses.output_active == output_active[None, ...], axis=1)
        & jnp.all(
            diagnoses.output_identity_mask == output_identity_mask[None, ...],
            axis=1,
        )
        & jnp.all(
            diagnoses.source_applicable == source_applicable[None, ...],
            axis=1,
        )
    )


def _retain_exact_diagnosis(
    diagnoses: ExactDiagnosisTable,
    program: GuardedTemporalConstraintProgram,
    state: SolverState,
    identity_domains: jnp.ndarray,
    follow: jnp.ndarray,
    violation: jnp.ndarray,
    output_active: jnp.ndarray,
    output_identity_mask: jnp.ndarray,
    source_applicable: jnp.ndarray,
    relaxed_events: jnp.ndarray,
) -> ExactDiagnosisTable:
    """Merge one verified interpretation by exact signature and exact clause."""

    matches = _diagnosis_signature_matches(
        diagnoses,
        follow,
        violation,
        output_active,
        output_identity_mask,
        source_applicable,
    )
    signature_hash = _diagnosis_signature_hash(
        follow,
        violation,
        output_active,
        output_identity_mask,
        source_applicable,
    )
    final_violation = jnp.any(violation, axis=0)
    final_follow = jnp.any(follow, axis=0) & ~final_violation
    found = jnp.any(matches)
    diagnosis_capacity = diagnoses.valid.size
    target = jnp.where(found, jnp.argmax(matches), diagnoses.count)
    diagnosis_room = found | (diagnoses.count < diagnosis_capacity)
    safe_target = jnp.clip(target, 0, diagnosis_capacity - 1)

    guard_decisions = state.decision_domains
    existing_clause = (
        diagnoses.guard_clause_valid[safe_target]
        & jnp.all(
            diagnoses.guard_decision_domain[safe_target] == guard_decisions[None, :],
            axis=1,
        )
        & jnp.all(
            diagnoses.guard_identity_domain[safe_target] == identity_domains[None, :],
            axis=1,
        )
    )
    clause_found = found & jnp.any(existing_clause)
    clause_index = diagnoses.guard_clause_count[safe_target]
    clause_room = clause_found | (clause_index < diagnoses.guard_clause_valid.shape[1])
    safe_clause = jnp.clip(
        clause_index,
        0,
        diagnoses.guard_clause_valid.shape[1] - 1,
    )
    overflow = ~diagnosis_room | ~clause_room

    def store_new_signature(table: ExactDiagnosisTable) -> ExactDiagnosisTable:
        return table.replace(
            count=table.count + jnp.int32(1),
            valid=table.valid.at[safe_target].set(True),
            rule_follow_mask=table.rule_follow_mask.at[safe_target].set(follow),
            rule_violation_mask=table.rule_violation_mask.at[safe_target].set(
                violation
            ),
            final_follow_mask=table.final_follow_mask.at[safe_target].set(final_follow),
            final_violation_mask=table.final_violation_mask.at[safe_target].set(
                final_violation
            ),
            output_active=table.output_active.at[safe_target].set(output_active),
            output_identity_mask=table.output_identity_mask.at[safe_target].set(
                output_identity_mask
            ),
            source_applicable=table.source_applicable.at[safe_target].set(
                source_applicable
            ),
            relaxed_source_valid=table.relaxed_source_valid.at[safe_target].set(
                relaxed_events
            ),
            signature_hash=table.signature_hash.at[safe_target].set(signature_hash),
        )

    updated = lax.cond(
        ~found & diagnosis_room,
        store_new_signature,
        lambda table: table,
        diagnoses,
    )
    updated = lax.cond(
        found,
        lambda table: table.replace(
            relaxed_source_valid=table.relaxed_source_valid.at[safe_target].set(
                table.relaxed_source_valid[safe_target] | relaxed_events
            )
        ),
        lambda table: table,
        updated,
    )

    def store_new_clause(table: ExactDiagnosisTable) -> ExactDiagnosisTable:
        return table.replace(
            guard_clause_count=table.guard_clause_count.at[safe_target].add(1),
            guard_clause_valid=table.guard_clause_valid.at[
                safe_target, safe_clause
            ].set(True),
            guard_decision_domain=table.guard_decision_domain.at[
                safe_target, safe_clause
            ].set(guard_decisions),
            guard_identity_domain=table.guard_identity_domain.at[
                safe_target, safe_clause
            ].set(identity_domains),
        )

    updated = lax.cond(
        diagnosis_room & ~clause_found & clause_room,
        store_new_clause,
        lambda table: table,
        updated,
    )
    return updated.replace(capacity_exceeded=updated.capacity_exceeded | overflow)


def _canonicalize_exact_diagnoses(
    diagnoses: ExactDiagnosisTable,
) -> ExactDiagnosisTable:
    """Order clauses and diagnoses by exact physical residual, not discovery."""

    def stable_lexicographic_order(
        valid: jnp.ndarray,
        decision_domains: jnp.ndarray,
        identity_domains: jnp.ndarray,
    ) -> jnp.ndarray:
        """Sort rows exactly without exceeding XLA's variadic sort limit."""

        order = jnp.arange(valid.size, dtype=jnp.int32)

        def sort_identity(offset, current):
            column = identity_domains.shape[1] - 1 - offset
            local = jnp.argsort(identity_domains[current, column], stable=True)
            return current[local]

        if identity_domains.shape[1]:
            order = lax.fori_loop(
                0,
                identity_domains.shape[1],
                sort_identity,
                order,
            )

        def sort_decision(offset, current):
            column = decision_domains.shape[1] - 1 - offset
            local = jnp.argsort(decision_domains[current, column], stable=True)
            return current[local]

        if decision_domains.shape[1]:
            order = lax.fori_loop(
                0,
                decision_domains.shape[1],
                sort_decision,
                order,
            )
        local = jnp.argsort(~valid[order], stable=True)
        return order[local]

    def sort_clauses(valid, decision_domains, identity_domains):
        order = stable_lexicographic_order(
            valid,
            decision_domains,
            identity_domains,
        )
        return valid[order], decision_domains[order], identity_domains[order]

    clause_valid, clause_decisions, clause_identities = jax.vmap(sort_clauses)(
        diagnoses.guard_clause_valid,
        diagnoses.guard_decision_domain,
        diagnoses.guard_identity_domain,
    )
    diagnoses = diagnoses.replace(
        guard_clause_valid=clause_valid,
        guard_decision_domain=clause_decisions,
        guard_identity_domain=clause_identities,
    )
    semantic_signature = jnp.concatenate(
        (
            diagnoses.rule_follow_mask.reshape((diagnoses.valid.size, -1)).astype(
                jnp.uint32
            ),
            diagnoses.rule_violation_mask.reshape((diagnoses.valid.size, -1)).astype(
                jnp.uint32
            ),
            diagnoses.output_active.astype(jnp.uint32),
            diagnoses.output_identity_mask,
            diagnoses.source_applicable.astype(jnp.uint32),
        ),
        axis=1,
    )
    order = stable_lexicographic_order(
        diagnoses.valid,
        semantic_signature,
        jnp.zeros((diagnoses.valid.size, 0), dtype=jnp.uint32),
    )
    return diagnoses.replace(
        valid=diagnoses.valid[order],
        guard_clause_count=diagnoses.guard_clause_count[order],
        guard_clause_valid=diagnoses.guard_clause_valid[order],
        guard_decision_domain=diagnoses.guard_decision_domain[order],
        guard_identity_domain=diagnoses.guard_identity_domain[order],
        rule_follow_mask=diagnoses.rule_follow_mask[order],
        rule_violation_mask=diagnoses.rule_violation_mask[order],
        final_follow_mask=diagnoses.final_follow_mask[order],
        final_violation_mask=diagnoses.final_violation_mask[order],
        output_active=diagnoses.output_active[order],
        output_identity_mask=diagnoses.output_identity_mask[order],
        source_applicable=diagnoses.source_applicable[order],
        relaxed_source_valid=diagnoses.relaxed_source_valid[order],
        signature_hash=diagnoses.signature_hash[order],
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
        kind=jnp.zeros((capacity,), dtype=jnp.uint8),
        frame_id=jnp.zeros((capacity,), dtype=jnp.int32),
        card_id=jnp.zeros((capacity,), dtype=jnp.int32),
        identity_mask=jnp.zeros((capacity,), dtype=jnp.uint32),
        decision_domains=jnp.zeros((capacity, decision_capacity), dtype=jnp.uint32),
        answer=jnp.zeros((capacity,), dtype=jnp.bool_),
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
        source_cost=jnp.zeros((capacity,), dtype=jnp.int16),
    )


def residual_cache_lookup(
    cache: ResidualMergeCache,
    *,
    residual_hash: jnp.ndarray,
    decision_domains: jnp.ndarray,
    source_cost: jnp.ndarray,
) -> jnp.ndarray:
    """Accept a merge only after hash and every future field are equal.

    Args:
        cache: Fixed-capacity residual cache.
        residual_hash: Hash of the future-relevant residual fields.
        decision_domains: Complete future-relevant Decision domains.
        source_cost: Unique relaxed-source-event cost.

    Returns:
        Whether an exactly equal residual key is already cached.
    """

    if cache.valid.shape[0] == 0:
        return jnp.asarray(False)
    matches = (
        cache.valid
        & (cache.residual_hash == residual_hash)
        & (cache.source_cost == source_cost)
        & jnp.all(cache.decision_domains == decision_domains[None, :], axis=1)
    )
    return jnp.any(matches)


def residual_cache_store(
    cache: ResidualMergeCache,
    *,
    residual_hash: jnp.ndarray,
    decision_domains: jnp.ndarray,
    source_cost: jnp.ndarray,
) -> ResidualMergeCache:
    """Store one exact residual key, or continue unchanged when full.

    Args:
        cache: Fixed-capacity residual cache.
        residual_hash: Hash of the future-relevant residual fields.
        decision_domains: Complete future-relevant Decision domains.
        source_cost: Unique relaxed-source-event cost.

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
            source_cost=value.source_cost.at[row].set(source_cost),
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
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return a cached answer only after collision-safe exact-key equality.

    Args:
        cache: Fixed-capacity Knowledge Query cache.
        kind: Requested Knowledge Query kind.
        frame_id: Requested owning Knowledge Frame.
        card_id: Requested Stable Card ID.
        identity_mask: Requested Candidate Identity Mask.
        decision_domains: Complete current decision context.

    Returns:
        A pair containing the exact-key hit flag and cached answer.
    """

    if cache.valid.shape[0] == 0:
        return jnp.asarray(False), jnp.asarray(False)
    matches = (
        cache.valid
        & (cache.kind == kind)
        & (cache.frame_id == frame_id)
        & (cache.card_id == card_id)
        & (cache.identity_mask == identity_mask)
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
        answer: Exact Boolean query answer.

    Returns:
        The updated cache, or the original cache when no row is free.
    """

    if cache.valid.shape[0] == 0:
        return cache
    free = ~cache.valid
    has_free = jnp.any(free)
    row = jnp.argmax(free).astype(jnp.int32)

    def store(value):
        return value.replace(
            valid=value.valid.at[row].set(True),
            kind=value.kind.at[row].set(kind),
            frame_id=value.frame_id.at[row].set(frame_id),
            card_id=value.card_id.at[row].set(card_id),
            identity_mask=value.identity_mask.at[row].set(identity_mask),
            decision_domains=value.decision_domains.at[row].set(decision_domains),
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


def _has_complete_copy_assignment(
    identity_domains: jnp.ndarray,
    card_valid: jnp.ndarray,
) -> jnp.ndarray:
    """Return whether all valid cards fit standard deck multiplicities."""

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

    _, satisfiable = lax.fori_loop(0, MAX_CARDS, match_card, (matching, satisfiable))
    return satisfiable


def enforce_copy_feasibility(
    identity_domains: jnp.ndarray,
    card_valid: jnp.ndarray,
) -> FrameSolution:
    """Enforce generalized arc consistency for standard Hanabi copies.

    Each retained card--Identity edge is independently forced and kept only
    when a complete capacitated matching exists. This detects copy exhaustion,
    multiplicity conflicts, and Hall sets without relying on scalar counts.

    Args:
        identity_domains: Candidate Identity Mask for every Stable Card row.
        card_valid: Stable Cards participating in the selected frame.

    Returns:
        Frame feasibility and exactly supported card--Identity edges.
    """

    base_satisfiable = _has_complete_copy_assignment(identity_domains, card_valid)
    edge_axis = jnp.arange(MAX_CARDS * NUM_IDENTITIES, dtype=jnp.int32)

    def edge_supported(edge):
        card = edge // NUM_IDENTITIES
        identity = edge % NUM_IDENTITIES
        bit = jnp.left_shift(jnp.uint32(1), identity.astype(jnp.uint32))
        eligible = card_valid[card] & ((identity_domains[card] & bit) != 0)
        forced = identity_domains.at[card].set(bit)
        return lax.cond(
            eligible,
            lambda: _has_complete_copy_assignment(forced, card_valid),
            lambda: jnp.asarray(False, dtype=jnp.bool_),
        )

    supported = lax.map(edge_supported, edge_axis).reshape((MAX_CARDS, NUM_IDENTITIES))
    identity_bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    )
    filtered = jnp.bitwise_or.reduce(
        jnp.where(supported, identity_bits[None, :], jnp.uint32(0)), axis=1
    )
    filtered = jnp.where(card_valid & base_satisfiable, filtered, jnp.uint32(0))
    return FrameSolution(
        satisfiable=base_satisfiable,
        card_valid=card_valid,
        identity_domains=filtered,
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
    """Resolve boundary availability and source trust for one frame."""

    safe_source = jnp.maximum(source_id, 0)
    source_valid = program.sources.valid[safe_source]
    trust_decision = program.sources.trust_decision_id[safe_source]
    safe_trust = jnp.maximum(trust_decision, 0)
    trust_domain = state.decision_domains[safe_trust]
    trusted = program.sources.literal[safe_source] | (
        (trust_decision >= 0) & (trust_domain == jnp.uint32(2))
    )
    available = program.sources.available_from_boundary[safe_source] <= _frame_boundary(
        program, frame_id
    )
    return (source_id < 0) | (source_valid & trusted & available)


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

    return lax.fori_loop(0, table.valid.shape[0], activate, active)


def _propagate_cardinalities(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    identity_domains: jnp.ndarray,
    state: SolverState,
) -> tuple[jnp.ndarray, jnp.ndarray]:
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
            table.valid.shape[0],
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

    _, domains, consistent, _ = lax.while_loop(
        condition,
        body,
        (
            jnp.asarray(0, dtype=jnp.int32),
            identity_domains,
            jnp.asarray(True, dtype=jnp.bool_),
            jnp.asarray(True, dtype=jnp.bool_),
        ),
    )
    return domains, consistent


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
    ):
        cards = getattr(table, card_field)
        masks = getattr(table, mask_field)
        decision_ids = getattr(table, decision_field)

        def apply_row(index, domains):
            card = cards[index]
            safe_card = jnp.maximum(card, 0)
            decision = decision_ids[index]
            safe_decision = jnp.maximum(decision, 0)
            relation_mask = masks[index] & jnp.where(
                decision >= 0,
                state.decision_domains[safe_decision],
                jnp.uint32(_FULL_IDENTITY_MASK),
            )
            provenance_id = (
                jnp.asarray(-1, dtype=jnp.int32)
                if provenance_field is None
                else getattr(table, provenance_field)[index]
            )
            safe_provenance = jnp.maximum(provenance_id, 0)
            active = (
                table.valid[index]
                & card_valid[safe_card]
                & _guard_is_true(program, state.decision_domains, table.guard_id[index])
                & _source_is_active(program, state, table.source_id[index], frame_id)
                & ((provenance_id < 0) | provenance_active[safe_provenance])
            )
            narrowed = domains[safe_card] & relation_mask
            return domains.at[safe_card].set(
                jnp.where(active, narrowed, domains[safe_card])
            )

        return lax.fori_loop(0, table.valid.shape[0], apply_row, identity_domains)

    identity_domains = apply_table(
        program.play_connections,
        "focus_card_id",
        "focus_identity_mask",
        "identity_decision_id",
    )
    identity_domains = apply_table(
        program.play_prerequisites,
        "card_id",
        "identity_mask",
        "identity_decision_id",
    )
    identity_domains = apply_table(
        program.witnesses,
        "card_id",
        "identity_mask",
        "identity_decision_id",
        "provenance_id",
    )
    return identity_domains


def solve_knowledge_frame(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    state: SolverState | None = None,
    *,
    assumed_card_id: jnp.ndarray | None = None,
    assumed_identity_mask: jnp.ndarray | None = None,
) -> FrameSolution:
    """Solve exact Physical Card Identity feasibility for one frame.

    Args:
        program: Compiled Guarded Temporal Constraint Program.
        frame_id: Knowledge Frame row to solve.
        state: Optional already-narrowed Solver State.
        assumed_card_id: Optional Stable Card constrained by a subsolve.
        assumed_identity_mask: Candidate Identity Mask required by the subsolve.

    Returns:
        Frame satisfiability and exactly supported identity domains.
    """

    if state is None:
        state = initialize_solver_state(program)
    if assumed_card_id is None:
        assumed_card_id = jnp.asarray(-1, dtype=jnp.int32)
    if assumed_identity_mask is None:
        assumed_identity_mask = jnp.asarray(_FULL_IDENTITY_MASK, dtype=jnp.uint32)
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
        restrictions.valid.shape[0],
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
    domains = _apply_identity_relations(program, frame_id, state, domains, card_valid)
    nonempty = jnp.all(jnp.where(card_valid, domains != 0, True))
    domains, cardinalities_consistent = _propagate_cardinalities(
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


def solve_knowledge_queries(
    program: GuardedTemporalConstraintProgram,
    state: SolverState,
) -> SolverState:
    """Resolve acyclic POSSIBLE and KNOWN rows by exact subsolves.

    Args:
        program: Compiled Guarded Temporal Constraint Program.
        state: Solver State supplying the owning frame context.

    Returns:
        State narrowed by every active exact query answer.
    """

    queries = program.knowledge_queries

    def solve_query(index, current_state):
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
                value,
                assumed_card_id=queries.card_id[index],
                assumed_identity_mask=assumption,
            )
            satisfiable = subsolve.satisfiable & _has_verified_frame_candidate(
                program, queries.frame_id[index], value, subsolve
            )
            answer = jnp.where(is_possible, satisfiable, ~satisfiable)
            answer_domain = jnp.where(answer, jnp.uint32(2), jnp.uint32(1))
            return narrow_decision(
                value,
                program,
                queries.result_decision_id[index],
                answer_domain,
            )

        return lax.cond(active, resolve, lambda value: value, current_state)

    def condition(loop_state):
        iteration, _, changed = loop_state
        return (iteration < queries.count) & changed

    def body(loop_state):
        iteration, current_state, _ = loop_state
        next_state = lax.fori_loop(
            0, queries.valid.shape[0], solve_query, current_state
        )
        changed = jnp.any(next_state.decision_domains != current_state.decision_domains)
        return iteration + 1, next_state, changed

    _, solved, _ = lax.while_loop(
        condition,
        body,
        (
            jnp.asarray(0, dtype=jnp.int32),
            state,
            jnp.asarray(True, dtype=jnp.bool_),
        ),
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
            add_decision(int(program.sources.trust_decision_id[source_id]))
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


def _verify_candidate_with_state(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    identity_assignment: jnp.ndarray,
    state: SolverState,
) -> jnp.ndarray:
    """Independently verify one completed frame assignment from raw rows.

    This path deliberately does not trust propagated identity domains. It
    re-evaluates guard activation, restrictions, cardinalities, exact query
    decisions, and standard-deck multiplicities from the compiled program.
    """

    restrictions = program.identity_restrictions
    restriction_active = (
        restrictions.valid
        & (restrictions.frame_id == frame_id)
        & jax.vmap(
            lambda guard_id: _guard_is_true(program, state.decision_domains, guard_id)
        )(restrictions.guard_id)
        & jax.vmap(
            lambda source_id: _source_is_active(program, state, source_id, frame_id)
        )(restrictions.source_id)
        & jax.vmap(
            lambda evidence_id: _evidence_is_available(
                program, state, evidence_id, frame_id
            )
        )(restrictions.evidence_id)
    )
    safe_restriction_cards = jnp.maximum(restrictions.card_id, 0)
    assigned_identities = identity_assignment[safe_restriction_cards]
    assigned_bits = jnp.left_shift(
        jnp.uint32(1), jnp.maximum(assigned_identities, 0).astype(jnp.uint32)
    )
    restrictions_hold = jnp.all(
        ~restriction_active
        | (
            (assigned_identities >= 0)
            & ((assigned_bits & restrictions.allowed_identity_mask) != 0)
        )
    )

    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)
    card_valid = jnp.any(
        restriction_active[:, None]
        & (safe_restriction_cards[:, None] == card_axis[None, :]),
        axis=0,
    )
    assignment_shape_holds = jnp.all(
        jnp.where(
            card_valid,
            (identity_assignment >= 0) & (identity_assignment < NUM_IDENTITIES),
            identity_assignment < 0,
        )
    )
    safe_assignment = jnp.maximum(identity_assignment, 0).astype(jnp.int32)
    copy_counts = jnp.bincount(
        jnp.where(card_valid, safe_assignment, NUM_IDENTITIES),
        length=NUM_IDENTITIES + 1,
    )[:NUM_IDENTITIES]
    copy_limits_hold = jnp.all(
        copy_counts <= jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS)
    )

    provenance_active = _provenance_activation(program, state, frame_id)

    def relations_hold(
        table,
        card_field: str,
        mask_field: str,
        decision_field: str,
        provenance_field: str | None = None,
    ):
        cards = getattr(table, card_field)
        safe_cards = jnp.maximum(cards, 0)
        decisions = getattr(table, decision_field)
        safe_decisions = jnp.maximum(decisions, 0)
        allowed = getattr(table, mask_field) & jnp.where(
            decisions >= 0,
            state.decision_domains[safe_decisions],
            jnp.uint32(_FULL_IDENTITY_MASK),
        )
        assigned = identity_assignment[safe_cards]
        bits = jnp.left_shift(
            jnp.uint32(1), jnp.maximum(assigned, 0).astype(jnp.uint32)
        )
        active = (
            table.valid
            & card_valid[safe_cards]
            & jax.vmap(
                lambda guard_id: _guard_is_true(
                    program, state.decision_domains, guard_id
                )
            )(table.guard_id)
            & jax.vmap(
                lambda source_id: _source_is_active(program, state, source_id, frame_id)
            )(table.source_id)
        )
        if provenance_field is not None:
            provenance_ids = getattr(table, provenance_field)
            safe_provenance = jnp.maximum(provenance_ids, 0)
            active = active & (
                (provenance_ids < 0) | provenance_active[safe_provenance]
            )
        return jnp.all(~active | ((assigned >= 0) & ((bits & allowed) != 0)))

    typed_relations_hold = (
        relations_hold(
            program.play_connections,
            "focus_card_id",
            "focus_identity_mask",
            "identity_decision_id",
        )
        & relations_hold(
            program.play_prerequisites,
            "card_id",
            "identity_mask",
            "identity_decision_id",
        )
        & relations_hold(
            program.witnesses,
            "card_id",
            "identity_mask",
            "identity_decision_id",
            "provenance_id",
        )
    )

    cardinalities = program.cardinalities
    member_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)

    def verify_cardinality(index, currently_valid):
        members = cardinalities.member_card_ids[index]
        member_valid = member_axis < cardinalities.member_count[index]
        safe_members = jnp.maximum(members, 0)
        identities = identity_assignment[safe_members]
        bits = jnp.left_shift(
            jnp.uint32(1), jnp.maximum(identities, 0).astype(jnp.uint32)
        )
        count = jnp.sum(
            member_valid & ((bits & cardinalities.identity_mask[index]) != 0),
            dtype=jnp.int32,
        )
        applies = (
            cardinalities.valid[index]
            & (cardinalities.frame_id[index] == frame_id)
            & _guard_is_true(
                program, state.decision_domains, cardinalities.guard_id[index]
            )
            & _source_is_active(
                program, state, cardinalities.source_id[index], frame_id
            )
        )
        row_holds = (count >= cardinalities.minimum_count[index]) & (
            count <= cardinalities.maximum_count[index]
        )
        return currently_valid & (~applies | row_holds)

    cardinalities_hold = lax.fori_loop(
        0,
        cardinalities.valid.shape[0],
        verify_cardinality,
        jnp.asarray(True, dtype=jnp.bool_),
    )
    return (
        state.consistent
        & restrictions_hold
        & assignment_shape_holds
        & copy_limits_hold
        & typed_relations_hold
        & cardinalities_hold
    )


def _has_verified_frame_candidate(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    state: SolverState,
    solution: FrameSolution,
) -> jnp.ndarray:
    """Search fixed storage for the first independently verified assignment."""

    cards = jnp.nonzero(solution.card_valid, size=MAX_CARDS, fill_value=0)[0]
    card_count = jnp.sum(solution.card_valid, dtype=jnp.int32)
    assignment = jnp.full((MAX_CARDS,), -1, dtype=jnp.int8)
    cursors = jnp.zeros((MAX_CARDS,), dtype=jnp.int8)

    def condition(search_state):
        _, _, _, found, done = search_state
        return ~found & ~done

    def body(search_state):
        # Each depth owns a next-identity cursor. Choosing advances the cursor
        # before descending; exhaustion clears the card and returns to the
        # parent, so restoration needs no Python stack or dynamic allocation.
        depth, current_assignment, current_cursors, _, _ = search_state

        def empty_frame(_):
            found = _verify_candidate_with_state(
                program, frame_id, current_assignment, state
            )
            return depth, current_assignment, current_cursors, found, ~found

        def nonempty_frame(_):
            card = cards[depth]
            identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
            bits = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))
            eligible = (identities >= current_cursors[depth].astype(jnp.int32)) & (
                (solution.identity_domains[card] & bits) != 0
            )
            has_value = jnp.any(eligible)
            identity = jnp.argmax(eligible).astype(jnp.int8)

            def choose(_):
                next_assignment = current_assignment.at[card].set(identity)
                next_cursors = current_cursors.at[depth].set(identity + 1)
                leaf = depth + 1 == card_count
                found = lax.cond(
                    leaf,
                    lambda: _verify_candidate_with_state(
                        program, frame_id, next_assignment, state
                    ),
                    lambda: jnp.asarray(False),
                )
                next_depth = jnp.where(leaf, depth, depth + 1)
                next_cursors = lax.cond(
                    leaf,
                    lambda value: value,
                    lambda value: value.at[next_depth].set(0),
                    next_cursors,
                )
                return (
                    next_depth,
                    next_assignment,
                    next_cursors,
                    found,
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
                    jnp.asarray(False),
                    exhausted,
                )

            return lax.cond(has_value, choose, backtrack, operand=None)

        return lax.cond(card_count == 0, empty_frame, nonempty_frame, operand=None)

    _, _, _, found, _ = lax.while_loop(
        condition,
        body,
        (
            jnp.asarray(0, dtype=jnp.int32),
            assignment,
            cursors,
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
                program, queries.frame_id[index], verification_state, subsolve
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
        queries.valid.shape[0],
        verify_query,
        jnp.asarray(True, dtype=jnp.bool_),
    )


def verify_candidate(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    identity_assignment: jnp.ndarray,
    state: SolverState | None = None,
) -> jnp.ndarray:
    """Independently verify one completed candidate from raw program rows.

    Args:
        program: Compiled Guarded Temporal Constraint Program.
        frame_id: Knowledge Frame owning the candidate.
        identity_assignment: Completed Physical Card Identity assignment.
        state: Optional already-narrowed Solver State.

    Returns:
        Whether the assignment and every active exact query independently hold.
    """

    if state is None:
        state = initialize_solver_state(program)
        state = lax.cond(
            program.knowledge_queries.count > 0,
            lambda value: solve_knowledge_queries(program, value),
            lambda value: value,
            state,
        )
    return _verify_candidate_with_state(
        program, frame_id, identity_assignment, state
    ) & _knowledge_query_answers_hold(program, state)


def _interpretation_reducers(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    state: SolverState,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Evaluate one verified interpretation's fixed-shape reducer inputs."""

    licenses = program.action_licenses
    safe_guards = jnp.maximum(licenses.guard_id, 0)
    guard_active = (licenses.guard_id < 0) | (
        program.guards.valid[safe_guards]
        & (state.guard_status[safe_guards] == int(GuardStatus.TRUE))
    )
    source_active = jax.vmap(
        lambda source_id: _source_is_active(program, state, source_id, frame_id)
    )(licenses.source_id)
    safe_decisions = jnp.maximum(licenses.decision_id, 0)
    decision_active = (licenses.decision_id < 0) | (
        state.decision_domains[safe_decisions] == jnp.uint32(2)
    )
    active = licenses.valid & guard_active & source_active & decision_active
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
    output_contribution_active = (
        outputs.valid
        & output_guard_active
        & output_source_active
        & output_provenance_active
    )
    safe_identity_decisions = jnp.maximum(outputs.identity_decision_id, 0)
    selected_identity_mask = jnp.where(
        outputs.identity_decision_id >= 0,
        state.decision_domains[safe_identity_decisions],
        outputs.identity_mask,
    )
    contributed_identity_mask = outputs.identity_mask & selected_identity_mask

    # Sort once by destination, reduce each contiguous group, then scatter the
    # result back to compiler row order. This avoids quadratic pairwise row
    # comparisons at every retained interpretation.
    row_ids = jnp.arange(outputs.valid.shape[0], dtype=jnp.int32)
    order = jnp.lexsort(
        (
            row_ids,
            outputs.auxiliary_index,
            outputs.target_index,
            outputs.kind.astype(jnp.int32),
            ~outputs.valid,
        )
    )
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
    return (
        scatter_kind(LicenseKind.FOLLOW),
        scatter_kind(LicenseKind.VIOLATION),
        output_active,
        output_identity_mask,
    )


def _relaxed_source_events(
    program: GuardedTemporalConstraintProgram,
    state: SolverState,
) -> jnp.ndarray:
    """Return the unique Canonical Transition events distrusted at one leaf."""

    sources = program.sources
    safe_trust_decisions = jnp.maximum(sources.trust_decision_id, 0)
    source_relaxed = (
        sources.valid
        & ~sources.literal
        & (sources.trust_decision_id >= 0)
        & (state.decision_domains[safe_trust_decisions] == jnp.uint32(1))
    )
    event_axis = jnp.arange(MAX_TRANSITIONS, dtype=jnp.int16)
    return jnp.any(
        source_relaxed[:, None]
        & (sources.source_transition_index[:, None] == event_axis[None, :]),
        axis=0,
    )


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
        (program.sources, "trust_decision_id"),
        (program.provenance, "inherited_decision_id"),
        (program.output_contributions, "identity_decision_id"),
    )
    for table, field in references:
        relevant = include(relevant, table, field)
    return relevant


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
    event = scatter_min(
        event,
        sources.trust_decision_id,
        sources.source_transition_index.astype(jnp.int32),
        sources.valid,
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


def _stream_verified_frame_candidates(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    state: SolverState,
    aggregate: _InterpretationAggregate,
    cache: ResidualMergeCache,
    required_source_cost: jnp.ndarray,
    enable_relevance_pruning: bool,
    collect_semantic_output: bool,
    materialize_diagnoses: bool,
) -> tuple[_InterpretationAggregate, ResidualMergeCache]:
    """Stream every complete frame assignment into the shared reducers."""

    relevant = _future_relevant_decisions(program)
    residual_domains = jnp.where(
        relevant, state.decision_domains, program.decisions.domain_mask
    )
    source_cost = jnp.sum(_relaxed_source_events(program, state), dtype=jnp.int16)
    weights = jnp.arange(
        1, residual_domains.shape[0] + 1, dtype=jnp.uint32
    ) * jnp.uint32(0x9E3779B1)
    residual_hash = jnp.bitwise_xor.reduce(
        residual_domains * weights
    ) ^ source_cost.astype(jnp.uint32)
    cache_hit = residual_cache_lookup(
        cache,
        residual_hash=residual_hash,
        decision_domains=residual_domains,
        source_cost=source_cost,
    )
    next_cache = residual_cache_store(
        cache,
        residual_hash=residual_hash,
        decision_domains=residual_domains,
        source_cost=source_cost,
    )
    solution = solve_knowledge_frame(program, frame_id, state)
    cards = jnp.nonzero(solution.card_valid, size=MAX_CARDS, fill_value=0)[0]
    card_count = jnp.sum(solution.card_valid, dtype=jnp.int32)
    assignment = jnp.full((MAX_CARDS,), -1, dtype=jnp.int8)
    cursors = jnp.zeros((MAX_CARDS,), dtype=jnp.int8)

    def retain_verified(value, verified):
        leaf_relaxed_events = _relaxed_source_events(program, state)
        leaf_source_cost = jnp.sum(leaf_relaxed_events, dtype=jnp.int16)
        source_axis = jnp.arange(program.sources.valid.size, dtype=jnp.int32)
        leaf_source_applicable = program.sources.valid & jax.vmap(
            lambda source_id: _source_is_active(program, state, source_id, frame_id)
        )(source_axis)
        cost_matches = (required_source_cost < 0) | (
            leaf_source_cost == required_source_cost
        )
        verified = verified & cost_matches

        if collect_semantic_output:
            leaf_follow, leaf_violation, leaf_active, leaf_masks = (
                _interpretation_reducers(program, frame_id, state)
            )
        else:
            leaf_follow = jnp.zeros_like(value.follow)
            leaf_violation = jnp.zeros_like(value.violation)
            leaf_active = jnp.zeros_like(value.output_active)
            leaf_masks = jnp.zeros_like(value.output_identity_mask)
        leaf_final_violation = jnp.any(leaf_violation, axis=0)
        leaf_final_follow = jnp.any(leaf_follow, axis=0) & ~leaf_final_violation

        def retain(current):
            first = current.count == 0
            next_count = _saturating_add_count(current.count, jnp.int32(1))
            if not collect_semantic_output:
                return current.replace(count=next_count)
            next_diagnoses = (
                _retain_exact_diagnosis(
                    current.diagnoses,
                    program,
                    state,
                    solution.identity_domains,
                    leaf_follow,
                    leaf_violation,
                    leaf_active,
                    leaf_masks,
                    leaf_source_applicable,
                    leaf_relaxed_events,
                )
                if materialize_diagnoses
                else current.diagnoses
            )
            return current.replace(
                count=next_count,
                follow=jnp.where(first, leaf_follow, current.follow & leaf_follow),
                violation=current.violation | leaf_violation,
                final_follow=jnp.where(
                    first,
                    leaf_final_follow,
                    current.final_follow & leaf_final_follow,
                ),
                final_violation=current.final_violation | leaf_final_violation,
                output_active=jnp.where(
                    first, leaf_active, current.output_active & leaf_active
                ),
                # Identity masks preserve every supported possibility across
                # retained worlds while row survival remains universal.
                output_identity_mask=jnp.where(
                    first,
                    leaf_masks,
                    current.output_identity_mask | leaf_masks,
                ),
                relaxed_events=current.relaxed_events | leaf_relaxed_events,
                minimum_source_cost=jnp.minimum(
                    current.minimum_source_cost,
                    leaf_source_cost,
                ),
                diagnoses=next_diagnoses,
            )

        return lax.cond(verified, retain, lambda current: current, value)

    def condition(search_state):
        _, _, _, _, done = search_state
        return ~done

    def body(search_state):
        depth, current_assignment, current_cursors, current_aggregate, _ = search_state

        def retain_candidate(candidate, value):
            return retain_verified(
                value,
                verify_candidate(program, frame_id, candidate, state),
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
            eligible = (identities >= current_cursors[depth].astype(jnp.int32)) & (
                (solution.identity_domains[card] & bits) != 0
            )
            has_value = jnp.any(eligible)
            identity = jnp.argmax(eligible).astype(jnp.int8)

            def choose(_):
                next_assignment = current_assignment.at[card].set(identity)
                next_cursors = current_cursors.at[depth].set(identity + 1)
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
                    lambda value: value.at[next_depth].set(0),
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
            & _knowledge_query_answers_hold(program, state)
        )
        return retain_verified(value, verified)

    def enumerate_identity_residual(value):
        _, _, _, result, _ = lax.while_loop(
            condition,
            body,
            (
                jnp.asarray(0, dtype=jnp.int32),
                assignment,
                cursors,
                value,
                ~solution.satisfiable,
            ),
        )
        return result

    retained = lax.cond(
        cache_hit,
        lambda value: value,
        lambda value: lax.cond(
            jnp.asarray(enable_relevance_pruning),
            prune_irrelevant_residual,
            enumerate_identity_residual,
            value,
        ),
        aggregate,
    )
    return retained, next_cache


def _enumerate_exact_program(
    program: GuardedTemporalConstraintProgram,
    *,
    frame_id: jnp.ndarray,
    initial_decision_domains: jnp.ndarray,
    required_source_cost: jnp.ndarray,
    reverse_values: bool = False,
    most_constrained_first: bool = False,
    enable_relevance_pruning: bool = True,
    merge_cache_capacity: int = 0,
    collect_semantic_output: bool = True,
    materialize_diagnoses: bool = True,
    diagnosis_capacity: int = DEFAULT_DIAGNOSIS_CAPACITY,
    diagnosis_guard_clause_capacity: int = (DEFAULT_DIAGNOSIS_GUARD_CLAUSE_CAPACITY),
) -> ExactSolveResult:
    """Exactly enumerate and aggregate a compiled HSM program.

    Search uses a fixed-depth iterative DFS. Each depth trails the one mutable
    Decision-domain cell it owns; restoring that checkpoint recomputes all
    guards, which reschedules every relation affected by the restored domain.
    Verified frame assignments stream directly into reducers and are discarded.

    Args:
        program: Valid compiled Guarded Temporal Constraint Program.
        frame_id: Knowledge Frame whose physical assignments are verified.
        initial_decision_domains: Root finite domains for this solve phase.
        required_source_cost: Exact unique relaxed-source-event cost to retain.
        reverse_values: Enumerate each finite domain in descending order. This
            semantics-preserving option supports branch-order invariance checks.
        most_constrained_first: Whether narrower domains precede the canonical
            deterministic tie-break order.
        enable_relevance_pruning: Whether proven semantic don't-cares are
            collapsed into one reducer contribution.
        merge_cache_capacity: Fixed collision-safe residual cache capacity.
        collect_semantic_output: Whether retained candidates update semantic
            reducers; false is used by relaxation phase one.
        materialize_diagnoses: Whether this static executable owns diagnoses.
        diagnosis_capacity: Static maximum number of exact semantic signatures.
        diagnosis_guard_clause_capacity: Static DNF clauses per signature.

    Returns:
        Exact fixed-shape semantic aggregate over every compatible source state.
    """

    decision_capacity = program.decisions.valid.shape[0]
    relevant = _future_relevant_decisions(program)
    search_mask = program.decisions.valid & (
        relevant | ~jnp.asarray(enable_relevance_pruning)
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
    cursors = jnp.zeros((decision_capacity,), dtype=jnp.int8)
    trail_domains = jnp.zeros((decision_capacity,), dtype=jnp.uint32)
    empty_aggregate = _InterpretationAggregate(
        count=jnp.asarray(0, dtype=jnp.int32),
        follow=jnp.zeros((NUM_CLASSIFIERS, MAX_ACTIONS), dtype=jnp.bool_),
        violation=jnp.zeros((NUM_CLASSIFIERS, MAX_ACTIONS), dtype=jnp.bool_),
        final_follow=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        final_violation=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        output_active=jnp.zeros_like(program.output_contributions.valid),
        output_identity_mask=jnp.zeros_like(program.output_contributions.identity_mask),
        relaxed_events=jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_),
        minimum_source_cost=jnp.asarray(
            jnp.iinfo(jnp.int16).max,
            dtype=jnp.int16,
        ),
        diagnoses=_empty_exact_diagnoses(
            program,
            diagnosis_capacity=diagnosis_capacity,
            guard_clause_capacity=diagnosis_guard_clause_capacity,
        ),
    )
    empty_cache = empty_residual_merge_cache(program, capacity=merge_cache_capacity)

    def condition(search_state):
        _, _, _, _, _, _, done = search_state
        return ~done

    def body(search_state):
        depth, state, current_cursors, current_trail, aggregate, cache, _ = search_state

        def leaf_without_decisions(_):
            solved = lax.cond(
                program.knowledge_queries.count > 0,
                lambda value: solve_knowledge_queries(program, value),
                lambda value: value,
                state,
            )
            retained, next_cache = lax.cond(
                solved.consistent,
                lambda value: _stream_verified_frame_candidates(
                    program,
                    frame_id,
                    solved,
                    value[0],
                    value[1],
                    required_source_cost,
                    enable_relevance_pruning,
                    collect_semantic_output,
                    materialize_diagnoses,
                ),
                lambda value: value,
                (aggregate, cache),
            )
            return (
                depth,
                state,
                current_cursors,
                current_trail,
                retained,
                next_cache,
                True,
            )

        def search_decisions(_):
            decision_id = decision_ids[depth]
            domain = current_trail[depth]
            domain = jnp.where(
                current_cursors[depth] == 0, state.decision_domains[decision_id], domain
            )
            values = jnp.arange(32, dtype=jnp.int32)
            value_order = jnp.where(reverse_values, 31 - values, values)
            bits = jnp.left_shift(jnp.uint32(1), value_order.astype(jnp.uint32))
            eligible = (values >= current_cursors[depth].astype(jnp.int32)) & (
                (domain & bits) != 0
            )
            has_value = jnp.any(eligible)
            cursor = jnp.argmax(eligible).astype(jnp.int8)
            bit = bits[cursor.astype(jnp.int32)]

            def choose(_):
                checkpointed_trail = current_trail.at[depth].set(domain)
                next_cursors = current_cursors.at[depth].set(cursor + 1)
                child = narrow_decision(state, program, decision_id, bit)
                leaf = depth + 1 == search_decision_count

                def retain(value):
                    solved = lax.cond(
                        program.knowledge_queries.count > 0,
                        lambda node: solve_knowledge_queries(program, node),
                        lambda node: node,
                        child,
                    )
                    return lax.cond(
                        solved.consistent,
                        lambda current: _stream_verified_frame_candidates(
                            program,
                            frame_id,
                            solved,
                            current[0],
                            current[1],
                            required_source_cost,
                            enable_relevance_pruning,
                            collect_semantic_output,
                            materialize_diagnoses,
                        ),
                        lambda current: current,
                        value,
                    )

                next_aggregate, next_cache = lax.cond(
                    leaf,
                    retain,
                    lambda value: value,
                    (aggregate, cache),
                )
                next_depth = jnp.where(leaf, depth, depth + 1)
                restored_domains = child.decision_domains.at[decision_id].set(domain)
                restored_child = _restore_solver_state(program, restored_domains)
                next_state = lax.cond(leaf, lambda: restored_child, lambda: child)
                next_cursors = lax.cond(
                    leaf,
                    lambda value: value,
                    lambda value: value.at[next_depth].set(0),
                    next_cursors,
                )
                return (
                    next_depth,
                    next_state,
                    next_cursors,
                    checkpointed_trail,
                    next_aggregate,
                    next_cache,
                    jnp.asarray(False),
                )

            def backtrack(_):
                restored_domains = state.decision_domains.at[decision_id].set(domain)
                restored = _restore_solver_state(program, restored_domains)
                next_cursors = current_cursors.at[depth].set(0)
                exhausted = depth == 0
                parent_depth = jnp.maximum(depth - 1, 0)
                parent_decision = decision_ids[parent_depth]
                parent_domain = current_trail[parent_depth]
                parent_domains = restored.decision_domains.at[parent_decision].set(
                    parent_domain
                )
                parent = _restore_solver_state(program, parent_domains)
                return (
                    parent_depth,
                    lax.cond(exhausted, lambda: restored, lambda: parent),
                    next_cursors,
                    current_trail,
                    aggregate,
                    cache,
                    exhausted,
                )

            return lax.cond(has_value, choose, backtrack, operand=None)

        return lax.cond(
            search_decision_count == 0,
            leaf_without_decisions,
            search_decisions,
            operand=None,
        )

    _, _, _, _, aggregate, _, _ = lax.while_loop(
        condition,
        body,
        (
            jnp.asarray(0, dtype=jnp.int32),
            root,
            cursors,
            trail_domains,
            empty_aggregate,
            empty_cache,
            jnp.asarray(False),
        ),
    )
    count = aggregate.count
    follow = aggregate.follow
    violation = aggregate.violation
    output_active = aggregate.output_active
    output_masks = aggregate.output_identity_mask
    relaxed_events = aggregate.relaxed_events
    diagnoses = (
        _canonicalize_exact_diagnoses(aggregate.diagnoses)
        if materialize_diagnoses
        else aggregate.diagnoses
    )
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
            diagnoses.output_active,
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
        exact_status=jnp.where(
            jnp.any(relaxed_events),
            jnp.asarray(int(ExactStatus.EXACT_RELAXED), dtype=jnp.uint8),
            jnp.asarray(int(ExactStatus.EXACT_TRUSTED), dtype=jnp.uint8),
        ),
        retained_interpretation_count=count,
        rule_follow_mask=follow,
        rule_violation_mask=violation,
        final_follow_mask=final_follow,
        final_violation_mask=final_violation,
        output_active=output_active,
        output_identity_mask=output_masks,
        relaxed_source_valid=jnp.arange(MAX_TRANSITIONS, dtype=jnp.int16)
        < jnp.sum(relaxed_events, dtype=jnp.int16),
        relaxed_source_transition_index=jnp.where(
            jnp.arange(MAX_TRANSITIONS, dtype=jnp.int16)
            < jnp.sum(relaxed_events, dtype=jnp.int16),
            jnp.nonzero(relaxed_events, size=MAX_TRANSITIONS, fill_value=-1)[0].astype(
                jnp.int16
            ),
            jnp.asarray(-1, dtype=jnp.int16),
        ),
        minimum_relaxed_source_count=jnp.where(
            count > 0,
            aggregate.minimum_source_cost,
            jnp.asarray(0, dtype=jnp.int16),
        ),
        decision_count=represented_decision_count,
        propagation_count=propagation_count,
        diagnoses=diagnoses,
        consensus_rule_follow_mask=consensus_follow,
        consensus_rule_violation_mask=consensus_violation,
        consensus_final_follow_mask=consensus_final_follow,
        consensus_final_violation_mask=consensus_final_violation,
        consensus_output_active=consensus_output_active,
        consensus_output_identity_mask=consensus_output_masks,
    )


def _solve_exact_program(
    program: GuardedTemporalConstraintProgram,
    *,
    frame_id: jnp.ndarray,
    reverse_values: bool = False,
    most_constrained_first: bool = True,
    enable_relevance_pruning: bool = True,
    merge_cache_capacity: int = 0,
    active_work_window: int = 1,
    diagnosis_capacity: int = DEFAULT_DIAGNOSIS_CAPACITY,
    diagnosis_guard_clause_capacity: int = (DEFAULT_DIAGNOSIS_GUARD_CLAUSE_CAPACITY),
    materialize_diagnoses: bool = True,
) -> ExactSolveResult:
    """Solve every compatible source state without ranking explanations.

    Args:
        program: Valid compiled Guarded Temporal Constraint Program.
        frame_id: Knowledge Frame whose physical assignments are verified.
        reverse_values: Whether finite values are enumerated in reverse order.
        most_constrained_first: Choose narrower finite domains before canonical
            source-event, rule, Stable Card ID, Decision-kind, and row-ID ties.
        enable_relevance_pruning: Collapse decisions proven syntactically
            irrelevant to feasibility, knowledge, source cost, provenance, and
            every requested output.
        merge_cache_capacity: Optional fixed residual-key rows. Zero disables
            merging; cache fullness continues exact uncached enumeration.
        active_work_window: Positive concurrency window for resumable search.
            The iterative DFS retains unstarted siblings in parent cursor
            continuations, so saturation changes scheduling but cannot drop work.
        diagnosis_capacity: Static exact semantic-signature publication capacity.
        diagnosis_guard_clause_capacity: Static exact DNF clauses per diagnosis.
        materialize_diagnoses: Whether this executable owns diagnosis storage.

    Returns:
        Exact Trusted or Exact Relaxed fixed-shape aggregate. An inconsistent
        literal program returns ``satisfiable=False`` and must not be projected
        into an HSM Result.

    Raises:
        ValueError: If a performance capacity is negative or the active-work
            window is not positive.
    """

    if merge_cache_capacity < 0:
        raise ValueError("merge cache capacity must be non-negative")
    if active_work_window <= 0:
        raise ValueError("active-work window must be positive")
    if diagnosis_capacity <= 0:
        raise ValueError("diagnosis capacity must be positive")
    if diagnosis_guard_clause_capacity <= 0:
        raise ValueError("diagnosis guard-clause capacity must be positive")

    def enumerate_with(domains, source_cost, *, collect_semantic_output=True):
        """Run one solve phase with the shared deterministic search options."""

        return _enumerate_exact_program(
            program,
            frame_id=frame_id,
            initial_decision_domains=domains,
            required_source_cost=source_cost,
            reverse_values=reverse_values,
            most_constrained_first=most_constrained_first,
            enable_relevance_pruning=enable_relevance_pruning,
            merge_cache_capacity=merge_cache_capacity,
            collect_semantic_output=collect_semantic_output,
            diagnosis_capacity=diagnosis_capacity,
            diagnosis_guard_clause_capacity=diagnosis_guard_clause_capacity,
            materialize_diagnoses=materialize_diagnoses,
        )

    # Source Trust is ordinary semantic uncertainty. Trusted-first or
    # minimum-relaxation phases would rank explanations and remove compatible
    # signatures, violating the full-diagnostic contract. One unrestricted
    # solve retains every exact interpretation; per-diagnosis provenance still
    # reports which source events are untrusted.
    return enumerate_with(
        program.decisions.domain_mask,
        jnp.asarray(-1, dtype=jnp.int16),
    )


@partial(
    jax.jit,
    static_argnames=(
        "merge_cache_capacity",
        "active_work_window",
        "diagnosis_capacity",
        "diagnosis_guard_clause_capacity",
    ),
)
def solve_exact_program(
    program: GuardedTemporalConstraintProgram,
    *,
    frame_id: jnp.ndarray,
    reverse_values: bool = False,
    most_constrained_first: bool = True,
    enable_relevance_pruning: bool = True,
    merge_cache_capacity: int = 0,
    active_work_window: int = 1,
    diagnosis_capacity: int = DEFAULT_DIAGNOSIS_CAPACITY,
    diagnosis_guard_clause_capacity: int = (DEFAULT_DIAGNOSIS_GUARD_CLAUSE_CAPACITY),
) -> ExactSolveResult:
    """Materialize every exact correlated diagnosis for full diagnostics."""

    return _solve_exact_program(
        program,
        frame_id=frame_id,
        reverse_values=reverse_values,
        most_constrained_first=most_constrained_first,
        enable_relevance_pruning=enable_relevance_pruning,
        merge_cache_capacity=merge_cache_capacity,
        active_work_window=active_work_window,
        diagnosis_capacity=diagnosis_capacity,
        diagnosis_guard_clause_capacity=diagnosis_guard_clause_capacity,
        materialize_diagnoses=True,
    )


@partial(
    jax.jit,
    static_argnames=("merge_cache_capacity", "active_work_window"),
)
def solve_exact_selected_program(
    program: GuardedTemporalConstraintProgram,
    *,
    frame_id: jnp.ndarray,
    reverse_values: bool = False,
    most_constrained_first: bool = True,
    enable_relevance_pruning: bool = True,
    merge_cache_capacity: int = 0,
    active_work_window: int = 1,
) -> ExactSelectedSolveResult:
    """Solve the same semantics without allocating or returning diagnoses."""

    result = _solve_exact_program(
        program,
        frame_id=frame_id,
        reverse_values=reverse_values,
        most_constrained_first=most_constrained_first,
        enable_relevance_pruning=enable_relevance_pruning,
        merge_cache_capacity=merge_cache_capacity,
        active_work_window=active_work_window,
        diagnosis_capacity=1,
        diagnosis_guard_clause_capacity=1,
        materialize_diagnoses=False,
    )
    return ExactSelectedSolveResult(
        satisfiable=result.satisfiable,
        exact_status=result.exact_status,
        retained_interpretation_count=result.retained_interpretation_count,
        rule_follow_mask=result.rule_follow_mask,
        rule_violation_mask=result.rule_violation_mask,
        final_follow_mask=result.final_follow_mask,
        final_violation_mask=result.final_violation_mask,
        output_active=result.output_active,
        output_identity_mask=result.output_identity_mask,
        relaxed_source_valid=result.relaxed_source_valid,
        relaxed_source_transition_index=result.relaxed_source_transition_index,
        minimum_relaxed_source_count=result.minimum_relaxed_source_count,
        decision_count=result.decision_count,
        propagation_count=result.propagation_count,
    )
