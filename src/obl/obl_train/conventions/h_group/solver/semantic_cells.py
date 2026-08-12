"""Semantic Cells ownership for exact H-Group solving."""

from __future__ import annotations


from typing import Any


import jax
import jax.numpy as jnp
from jax import lax


from .hierarchy import reduce_hierarchy
from ..replay.limits import (
    MAX_CARDS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)

from .limits import (
    MAX_PHYSICAL_PREDICATE_ATOMS,
    MAX_PHYSICAL_PREDICATE_CLAUSES,
)
from ..rules.meaning import NUM_CLASSIFIERS
from ..program import (
    GuardedTemporalConstraintProgram,
    LicenseKind,
    PhysicalPredicatePolarity,
    PhysicalPredicateSetTable,
    PredicateFormulaKind,
)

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

from .predicates import (
    _license_required_sources_are_active,
    _physical_predicate_conjunction_holds,
    _physical_predicate_set_conjunction_truth,
    _predicate_formula_gate_holds,
    _source_is_active,
    physical_predicate_set_truth,
    predicate_formula_truth,
)
from .results import ExactSemanticProgram
from .state import (
    GuardStatus,
    SolverState,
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
        active = referenced[row_id] & formulas.valid[row_id] & (row_id < formulas.count)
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
    physical_in_range = (physical_ids >= 0) & (physical_ids < predicate_sets.valid.size)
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
    old_to_new = (
        jnp.full(
            predicate_sets.valid.shape,
            -1,
            dtype=jnp.int32,
        )
        .at[jnp.where(row_valid, packed_set_ids, predicate_sets.valid.size)]
        .set(
            jnp.where(row_valid, row_axis, -1),
            mode="drop",
        )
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
    clause_active = set_active[:, None] & (clause_axis[None, :] < clause_count[:, None])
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
        # The selected executable has no profiler output surface.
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
