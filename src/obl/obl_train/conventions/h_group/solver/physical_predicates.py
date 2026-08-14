"""Own bounded packing of canonical physical predicate opportunities.

The module converts rule-owned signed-DNF opportunities into the solver's
valid-prefix physical predicate relation. It owns compaction order, overflow
atomicity, padding, and the opportunity-to-row identity mapping.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from flax import struct

from ..replay.limits import MAX_CARDS
from .limits import MAX_PHYSICAL_PREDICATE_ATOMS, MAX_PHYSICAL_PREDICATE_CLAUSES
from .predicate_schema import PhysicalPredicateSetTable
from .vocabulary import (
    NULL_ROW_ID,
    PhysicalPredicatePolarity,
)


class CanonicalSignedDNF(NamedTuple):
    """Fixed-shape disjunction of signed physical-identity clauses.

    Attributes:
        clause_valid: Valid prefix mask on the disjunction's clause axis.
        atom_valid: Per-clause mask selecting participating atom rows.
        atom_card_id: Stable Card ID referenced by each valid atom.
        atom_identity_mask: Candidate identities tested by each atom.
        atom_is_match: Whether each atom requires membership; false means
            exclusion. Invalid atoms and clauses are structural padding.
    """

    clause_valid: jnp.ndarray
    atom_valid: jnp.ndarray
    atom_card_id: jnp.ndarray
    atom_identity_mask: jnp.ndarray
    atom_is_match: jnp.ndarray


class CanonicalSignedDNFTruth(NamedTuple):
    """Possible and proven truth of a signed DNF under observer domains."""

    clause_possible: jnp.ndarray
    clause_proven: jnp.ndarray
    possible: jnp.ndarray
    proven: jnp.ndarray


def signed_dnf_truth(
    clauses: CanonicalSignedDNF,
    outer_identity_domains: jnp.ndarray,
) -> CanonicalSignedDNFTruth:
    """Evaluate signed identity clauses without selecting hidden identities."""

    expected_clause_shape = (MAX_PHYSICAL_PREDICATE_CLAUSES,)
    expected_atom_shape = (
        MAX_PHYSICAL_PREDICATE_CLAUSES,
        MAX_PHYSICAL_PREDICATE_ATOMS,
    )
    if clauses.clause_valid.shape[-1:] != expected_clause_shape:
        raise ValueError("signed DNF must use the canonical clause width")
    for atoms in (
        clauses.atom_valid,
        clauses.atom_card_id,
        clauses.atom_identity_mask,
        clauses.atom_is_match,
    ):
        if atoms.shape[-2:] != expected_atom_shape:
            raise ValueError("signed DNF must use the canonical atom shape")
    if outer_identity_domains.shape[-1:] != (MAX_CARDS,):
        raise ValueError("outer identity domains must use the Stable Card axis")

    safe_card_ids = jnp.clip(clauses.atom_card_id, 0, MAX_CARDS - 1)
    expanded_domains = jnp.broadcast_to(
        outer_identity_domains[..., None, None, :],
        clauses.atom_card_id.shape + (MAX_CARDS,),
    )
    atom_domains = jnp.take_along_axis(
        expanded_domains, safe_card_ids[..., None], axis=-1
    )[..., 0]
    atom_reference_valid = (
        (clauses.atom_card_id >= 0)
        & (clauses.atom_card_id < MAX_CARDS)
        & (clauses.atom_identity_mask != 0)
    )
    domain_nonempty = atom_domains != 0
    inside_mask = atom_domains & clauses.atom_identity_mask
    outside_mask = atom_domains & ~clauses.atom_identity_mask
    signed_possible = atom_reference_valid & jnp.where(
        clauses.atom_is_match,
        inside_mask != 0,
        outside_mask != 0,
    )
    signed_proven = atom_reference_valid & jnp.where(
        clauses.atom_is_match,
        domain_nonempty & (outside_mask == 0),
        domain_nonempty & (inside_mask == 0),
    )
    clause_has_atom = jnp.any(clauses.atom_valid, axis=-1)
    clause_possible = (
        clauses.clause_valid
        & clause_has_atom
        & jnp.all(~clauses.atom_valid | signed_possible, axis=-1)
    )
    clause_proven = (
        clauses.clause_valid
        & clause_has_atom
        & jnp.all(~clauses.atom_valid | signed_proven, axis=-1)
    )
    return CanonicalSignedDNFTruth(
        clause_possible=clause_possible,
        clause_proven=clause_proven,
        possible=jnp.any(clause_possible, axis=-1),
        proven=jnp.any(clause_proven, axis=-1),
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
    selected_clause_valid = opportunities.clauses.clause_valid[packed_opportunity]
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
    clause_active = row_active[:, None] & (clause_axis[None, :] < clause_count[:, None])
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
