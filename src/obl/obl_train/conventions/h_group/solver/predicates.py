"""Evaluate physical predicates and acyclic semantic formulas exactly.

Predicate truth is gated by Replay Boundary, Source, Guard, and provenance
availability. Formula evaluation preserves three-valued possible/proven truth
and the canonical topological order encoded by the executable program.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct
from jax import lax

from ..replay.limits import MAX_CARDS, NUM_IDENTITIES, STANDARD_IDENTITY_COPY_COUNTS
from .limits import MAX_PHYSICAL_PREDICATE_ATOMS, MAX_PHYSICAL_PREDICATE_CLAUSES
from .executable import GuardedTemporalConstraintProgram
from .license_schema import ActionLicenseTable
from .predicate_schema import PhysicalPredicateSetTable
from .vocabulary import (
    PhysicalPredicatePolarity,
    PredicateFormulaKind,
)

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_COPY_SLOT_IDENTITIES = jnp.asarray(
    [
        identity
        for identity, count in enumerate(STANDARD_IDENTITY_COPY_COUNTS)
        for _ in range(count)
    ],
    dtype=jnp.int8,
)

from .state import SolverState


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
    """Three-valued truth for every shared Predicate Formula row.

    Attributes:
        possible: Per-formula flag that at least one represented world satisfies it.
        proven: Per-formula flag that every represented world satisfies it.
    """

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
        """Evaluate one topologically ordered formula from prior row truth."""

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
        valid_count & jnp.all(~declared | (in_range & reference_possible), axis=-1),
        valid_count & jnp.all(~declared | (in_range & reference_proven), axis=-1),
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
        """Activate one provenance row after all earlier parents are known."""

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
