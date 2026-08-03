"""Canonical physical-semantic packing tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.canonical_semantics import (
    CanonicalSignedDNF,
)
from obl.obl_train.conventions.h_group.contract import (
    MAX_PHYSICAL_PREDICATE_ATOMS,
    MAX_PHYSICAL_PREDICATE_CLAUSES,
)
from obl.obl_train.conventions.h_group.physical_semantics import (
    PhysicalPredicateSetOpportunities,
    pack_physical_predicate_sets,
)
from obl.obl_train.conventions.h_group.program import (
    NULL_ROW_ID,
    PhysicalPredicatePolarity,
    PhysicalPredicateSetTable,
)


def _empty_predicate_sets(capacity: int) -> PhysicalPredicateSetTable:
    """Return canonical empty storage with the requested row capacity."""

    atom_shape = (
        capacity,
        MAX_PHYSICAL_PREDICATE_CLAUSES,
        MAX_PHYSICAL_PREDICATE_ATOMS,
    )
    return PhysicalPredicateSetTable(
        count=jnp.asarray(0, dtype=jnp.int32),
        valid=jnp.zeros((capacity,), dtype=jnp.bool_),
        clause_count=jnp.zeros((capacity,), dtype=jnp.int32),
        atom_count=jnp.zeros(
            (capacity, MAX_PHYSICAL_PREDICATE_CLAUSES),
            dtype=jnp.int32,
        ),
        physical_card_ids=jnp.full(atom_shape, NULL_ROW_ID, dtype=jnp.int32),
        identity_masks=jnp.zeros(atom_shape, dtype=jnp.uint32),
        polarity=jnp.full(
            atom_shape,
            int(PhysicalPredicatePolarity.MATCH),
            dtype=jnp.uint8,
        ),
    )


def test_pack_physical_predicate_sets_compacts_holes_and_maps_ids() -> None:
    """Sparse canonical clauses become ordered valid-prefix program rows."""

    opportunity_count = 3
    clause_shape = (opportunity_count, MAX_PHYSICAL_PREDICATE_CLAUSES)
    atom_shape = clause_shape + (MAX_PHYSICAL_PREDICATE_ATOMS,)
    clause_valid = jnp.zeros(clause_shape, dtype=jnp.bool_)
    clause_valid = clause_valid.at[1, jnp.asarray((1, 4))].set(True)
    clause_valid = clause_valid.at[2, 2].set(True)
    atom_valid = jnp.zeros(atom_shape, dtype=jnp.bool_)
    atom_valid = atom_valid.at[1, 1, jnp.asarray((2, 7))].set(True)
    atom_valid = atom_valid.at[1, 4, 3].set(True)
    atom_valid = atom_valid.at[2, 2, 9].set(True)
    card_ids = jnp.full(atom_shape, -1, dtype=jnp.int32)
    card_ids = card_ids.at[1, 1, 2].set(12).at[1, 1, 7].set(17)
    card_ids = card_ids.at[1, 4, 3].set(23).at[2, 2, 9].set(30)
    masks = jnp.zeros(atom_shape, dtype=jnp.uint32)
    masks = masks.at[1, 1, 2].set(jnp.uint32(1 << 0))
    masks = masks.at[1, 1, 7].set(jnp.uint32(1 << 5))
    masks = masks.at[1, 4, 3].set(jnp.uint32(1 << 10))
    masks = masks.at[2, 2, 9].set(jnp.uint32(1 << 15))
    atom_is_match = jnp.ones(atom_shape, dtype=jnp.bool_)
    atom_is_match = atom_is_match.at[1, 1, 7].set(False)
    atom_is_match = atom_is_match.at[1, 4, 3].set(False)
    opportunities = PhysicalPredicateSetOpportunities(
        set_valid=jnp.asarray((False, True, True)),
        clauses=CanonicalSignedDNF(
            clause_valid=clause_valid,
            atom_valid=atom_valid,
            atom_card_id=card_ids,
            atom_identity_mask=masks,
            atom_is_match=atom_is_match,
        ),
    )

    packed = pack_physical_predicate_sets(
        _empty_predicate_sets(3),
        opportunities,
    )

    assert bool(packed.within_capacity)
    assert packed.opportunity_set_id.tolist() == [-1, 0, 1]
    assert int(packed.table.count) == 2
    assert packed.table.valid.tolist() == [True, True, False]
    assert packed.table.clause_count.tolist() == [2, 1, 0]
    assert packed.table.atom_count[0].tolist() == [2, 1, 0, 0, 0]
    assert packed.table.atom_count[1].tolist() == [1, 0, 0, 0, 0]
    assert packed.table.physical_card_ids[0, 0, :3].tolist() == [12, 17, -1]
    assert packed.table.physical_card_ids[0, 1, :2].tolist() == [23, -1]
    assert packed.table.physical_card_ids[1, 0, :2].tolist() == [30, -1]
    assert packed.table.identity_masks[0, 0, :3].tolist() == [1 << 0, 1 << 5, 0]
    assert packed.table.polarity[0, 0, :3].tolist() == [
        int(PhysicalPredicatePolarity.MATCH),
        int(PhysicalPredicatePolarity.EXCLUDE),
        int(PhysicalPredicatePolarity.MATCH),
    ]
    assert packed.table.polarity[0, 1, :2].tolist() == [
        int(PhysicalPredicatePolarity.EXCLUDE),
        int(PhysicalPredicatePolarity.MATCH),
    ]
    assert bool(jnp.all(packed.table.physical_card_ids[2] == NULL_ROW_ID))
    assert not bool(jnp.any(packed.table.identity_masks[2]))

    jitted = jax.jit(pack_physical_predicate_sets)(
        _empty_predicate_sets(3),
        opportunities,
    )
    assert jitted.opportunity_set_id.tolist() == [-1, 0, 1]
    assert jitted.table.physical_card_ids[0, 0, :3].tolist() == [12, 17, -1]


def test_pack_physical_predicate_sets_overflow_publishes_no_partial_table() -> None:
    """Overflow reports failure and leaves every destination row invalid."""

    clause_shape = (2, MAX_PHYSICAL_PREDICATE_CLAUSES)
    atom_shape = clause_shape + (MAX_PHYSICAL_PREDICATE_ATOMS,)
    clause_valid = jnp.zeros(clause_shape, dtype=jnp.bool_).at[:, 0].set(True)
    atom_valid = jnp.zeros(atom_shape, dtype=jnp.bool_).at[:, 0, 0].set(True)
    card_ids = jnp.full(atom_shape, -1, dtype=jnp.int32)
    card_ids = card_ids.at[0, 0, 0].set(4).at[1, 0, 0].set(9)
    masks = jnp.zeros(atom_shape, dtype=jnp.uint32).at[:, 0, 0].set(
        jnp.uint32(1)
    )
    opportunities = PhysicalPredicateSetOpportunities(
        set_valid=jnp.asarray((True, True)),
        clauses=CanonicalSignedDNF(
            clause_valid=clause_valid,
            atom_valid=atom_valid,
            atom_card_id=card_ids,
            atom_identity_mask=masks,
            atom_is_match=jnp.ones(atom_shape, dtype=jnp.bool_),
        ),
    )

    packed = pack_physical_predicate_sets(
        _empty_predicate_sets(1),
        opportunities,
    )

    assert not bool(packed.within_capacity)
    assert packed.opportunity_set_id.tolist() == [-1, -1]
    assert int(packed.table.count) == 0
    assert not bool(jnp.any(packed.table.valid))
    assert not bool(jnp.any(packed.table.clause_count))
    assert not bool(jnp.any(packed.table.atom_count))
    assert bool(jnp.all(packed.table.physical_card_ids == NULL_ROW_ID))
    assert not bool(jnp.any(packed.table.identity_masks))
    assert bool(
        jnp.all(
            packed.table.polarity == int(PhysicalPredicatePolarity.MATCH)
        )
    )
