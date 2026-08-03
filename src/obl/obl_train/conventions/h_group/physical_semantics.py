"""Compiler-internal packing for canonical physical semantic predicates."""

from __future__ import annotations

from flax import struct
import jax.numpy as jnp

from .canonical_semantics import CanonicalSignedDNF
from .contract import (
    MAX_PHYSICAL_PREDICATE_ATOMS,
    MAX_PHYSICAL_PREDICATE_CLAUSES,
)
from .program import (
    NULL_ROW_ID,
    PhysicalPredicatePolarity,
    PhysicalPredicateSetTable,
)


@struct.dataclass
class PhysicalPredicateSetOpportunities:
    """Flat canonical signed-DNF opportunities awaiting table row IDs.

    Attributes:
        set_valid: Opportunities that should own a physical predicate set.
        clauses: Canonical signed clauses on matching opportunity, clause, and
            atom axes. Clause and atom validity may contain holes.
    """

    set_valid: jnp.ndarray
    clauses: CanonicalSignedDNF


@struct.dataclass
class PackedPhysicalPredicateSets:
    """Packed physical predicates and their originating opportunity mapping.

    Attributes:
        table: Canonical valid-prefix physical predicate table.
        opportunity_set_id: Destination row for each valid opportunity, or -1.
        within_capacity: Whether every valid opportunity fit in ``table``.
    """

    table: PhysicalPredicateSetTable
    opportunity_set_id: jnp.ndarray
    within_capacity: jnp.ndarray


def _validate_shapes(
    template: PhysicalPredicateSetTable,
    opportunities: PhysicalPredicateSetOpportunities,
) -> None:
    """Validate static axes required by the fixed-shape packer.

    Args:
        template: Destination table supplying the row capacity.
        opportunities: Flat signed-DNF opportunities.

    Raises:
        ValueError: If any static axis disagrees with the canonical schema.
    """

    if opportunities.set_valid.ndim != 1:
        raise ValueError("physical predicate opportunities must use one flat axis")
    opportunity_count = opportunities.set_valid.shape[0]
    clause_shape = (opportunity_count, MAX_PHYSICAL_PREDICATE_CLAUSES)
    atom_shape = clause_shape + (MAX_PHYSICAL_PREDICATE_ATOMS,)
    if opportunities.clauses.clause_valid.shape != clause_shape:
        raise ValueError("physical predicate clauses use an invalid shape")
    for atoms in (
        opportunities.clauses.atom_valid,
        opportunities.clauses.atom_card_id,
        opportunities.clauses.atom_identity_mask,
        opportunities.clauses.atom_is_match,
    ):
        if atoms.shape != atom_shape:
            raise ValueError("physical predicate atoms use an invalid shape")

    capacity = template.valid.shape[0]
    expected_clause_shape = (capacity, MAX_PHYSICAL_PREDICATE_CLAUSES)
    expected_atom_shape = expected_clause_shape + (
        MAX_PHYSICAL_PREDICATE_ATOMS,
    )
    if capacity <= 0:
        raise ValueError("physical predicate destination capacity must be positive")
    if template.clause_count.shape != (capacity,):
        raise ValueError("physical predicate template clause counts are misaligned")
    if template.atom_count.shape != expected_clause_shape:
        raise ValueError("physical predicate template atom counts are misaligned")
    for atoms in (
        template.physical_card_ids,
        template.identity_masks,
        template.polarity,
    ):
        if atoms.shape != expected_atom_shape:
            raise ValueError("physical predicate template atoms are misaligned")


def _empty_table(template: PhysicalPredicateSetTable) -> PhysicalPredicateSetTable:
    """Return canonical empty storage retaining the template's capacity."""

    return template.replace(
        count=jnp.asarray(0, dtype=jnp.int32),
        valid=jnp.zeros_like(template.valid, dtype=jnp.bool_),
        clause_count=jnp.zeros_like(template.clause_count, dtype=jnp.int32),
        atom_count=jnp.zeros_like(template.atom_count, dtype=jnp.int32),
        physical_card_ids=jnp.full_like(
            template.physical_card_ids,
            NULL_ROW_ID,
            dtype=jnp.int32,
        ),
        identity_masks=jnp.zeros_like(template.identity_masks, dtype=jnp.uint32),
        polarity=jnp.full_like(
            template.polarity,
            int(PhysicalPredicatePolarity.MATCH),
            dtype=jnp.uint8,
        ),
    )


def pack_physical_predicate_sets(
    template: PhysicalPredicateSetTable,
    opportunities: PhysicalPredicateSetOpportunities,
) -> PackedPhysicalPredicateSets:
    """Pack sparse canonical signed DNFs into program table prefixes.

    Valid opportunities retain their original order. Within each set, valid
    clauses and atoms are independently compacted in original-axis order so
    arbitrary holes become the prefix-count representation required by the
    program schema. Canonical ``atom_is_match`` booleans are translated to the
    program's MATCH/EXCLUDE enum only at this representation boundary.

    Overflow is all-or-nothing: no row is published, every opportunity maps to
    -1, and ``within_capacity`` is false. All operations after static shape
    validation are JAX-array operations.

    Args:
        template: Empty destination table supplying fixed row capacity.
        opportunities: Flat signed-DNF opportunities to materialize.

    Returns:
        Packed table, opportunity-to-row mapping, and capacity status.

    Raises:
        ValueError: If an input does not use the canonical fixed axes.
    """

    _validate_shapes(template, opportunities)
    opportunity_count = opportunities.set_valid.shape[0]
    capacity = template.valid.shape[0]
    if opportunity_count == 0:
        return PackedPhysicalPredicateSets(
            table=_empty_table(template),
            opportunity_set_id=jnp.full((0,), -1, dtype=jnp.int32),
            within_capacity=jnp.asarray(True, dtype=jnp.bool_),
        )

    set_valid = opportunities.set_valid.astype(jnp.bool_)
    required_count = jnp.sum(set_valid, dtype=jnp.int32)
    within_capacity = required_count <= capacity
    set_rank = jnp.cumsum(set_valid.astype(jnp.int32)) - 1
    opportunity_set_id = jnp.where(
        set_valid & within_capacity,
        set_rank,
        -1,
    ).astype(jnp.int32)

    packed_opportunity = jnp.nonzero(
        set_valid,
        size=capacity,
        fill_value=0,
    )[0]
    selected_clause_valid = opportunities.clauses.clause_valid[
        packed_opportunity
    ]
    clause_axis = jnp.arange(
        MAX_PHYSICAL_PREDICATE_CLAUSES,
        dtype=jnp.int32,
    )
    clause_sort_key = jnp.where(
        selected_clause_valid,
        clause_axis[None, :],
        MAX_PHYSICAL_PREDICATE_CLAUSES + clause_axis[None, :],
    )
    packed_clause = jnp.argsort(clause_sort_key, axis=-1, stable=True)
    clause_count = jnp.sum(selected_clause_valid, axis=-1, dtype=jnp.int32)

    def pack_clause_axis(values: jnp.ndarray) -> jnp.ndarray:
        """Gather one opportunity/clause/atom field by packed clause order."""

        gather_clause = jnp.broadcast_to(
            packed_clause[..., None],
            values.shape,
        )
        return jnp.take_along_axis(values, gather_clause, axis=1)

    selected_atom_valid = opportunities.clauses.atom_valid[packed_opportunity]
    selected_card_ids = opportunities.clauses.atom_card_id[packed_opportunity]
    selected_identity_masks = opportunities.clauses.atom_identity_mask[
        packed_opportunity
    ]
    selected_is_match = opportunities.clauses.atom_is_match[packed_opportunity]
    atom_count = pack_clause_axis(
        jnp.sum(selected_atom_valid, axis=-1, dtype=jnp.int32)[..., None]
    )[..., 0]
    selected_atom_valid = pack_clause_axis(selected_atom_valid)
    selected_card_ids = pack_clause_axis(selected_card_ids)
    selected_identity_masks = pack_clause_axis(selected_identity_masks)
    selected_is_match = pack_clause_axis(selected_is_match)

    atom_axis = jnp.arange(MAX_PHYSICAL_PREDICATE_ATOMS, dtype=jnp.int32)
    atom_sort_key = jnp.where(
        selected_atom_valid,
        atom_axis[None, None, :],
        MAX_PHYSICAL_PREDICATE_ATOMS + atom_axis[None, None, :],
    )
    packed_atom = jnp.argsort(atom_sort_key, axis=-1, stable=True)
    selected_card_ids = jnp.take_along_axis(
        selected_card_ids,
        packed_atom,
        axis=-1,
    )
    selected_identity_masks = jnp.take_along_axis(
        selected_identity_masks,
        packed_atom,
        axis=-1,
    )
    selected_is_match = jnp.take_along_axis(
        selected_is_match,
        packed_atom,
        axis=-1,
    )

    row_axis = jnp.arange(capacity, dtype=jnp.int32)
    row_active = within_capacity & (row_axis < required_count)
    clause_active = row_active[:, None] & (
        clause_axis[None, :] < clause_count[:, None]
    )
    atom_active = clause_active[:, :, None] & (
        atom_axis[None, None, :] < atom_count[:, :, None]
    )
    published_count = jnp.where(within_capacity, required_count, 0)
    table = template.replace(
        count=published_count.astype(jnp.int32),
        valid=row_active,
        clause_count=jnp.where(row_active, clause_count, 0),
        atom_count=jnp.where(clause_active, atom_count, 0),
        physical_card_ids=jnp.where(
            atom_active,
            selected_card_ids,
            NULL_ROW_ID,
        ).astype(jnp.int32),
        identity_masks=jnp.where(
            atom_active,
            selected_identity_masks,
            jnp.uint32(0),
        ).astype(jnp.uint32),
        polarity=jnp.where(
            atom_active,
            jnp.where(
                selected_is_match,
                int(PhysicalPredicatePolarity.MATCH),
                int(PhysicalPredicatePolarity.EXCLUDE),
            ),
            int(PhysicalPredicatePolarity.MATCH),
        ).astype(jnp.uint8),
    )
    return PackedPhysicalPredicateSets(
        table=table,
        opportunity_set_id=opportunity_set_id,
        within_capacity=within_capacity,
    )
