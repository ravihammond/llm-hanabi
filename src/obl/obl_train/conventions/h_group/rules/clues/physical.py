"""Compile clue-owned physical predicates from observer-legal evidence."""

from __future__ import annotations

import jax.numpy as jnp

from ...solver.physical_predicates import CanonicalSignedDNF
from ...solver.predicate_schema import PhysicalPredicateSetTable
from ...replay.limits import MAX_PLAYERS, NUM_IDENTITIES
from ...solver.limits import (
    MAX_PHYSICAL_PREDICATE_ATOMS,
    MAX_PHYSICAL_PREDICATE_CLAUSES,
)
from ...solver.vocabulary import (
    NULL_ROW_ID,
    PhysicalPredicatePolarity,
)

MAX_HISTORICAL_FOCUS_LANES = 5
PHYSICAL_SEMANTIC_VARIANT_COUNT = MAX_PLAYERS + 1
TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT = MAX_PLAYERS
ROOT_PHYSICAL_SEMANTIC_SET_COUNT = (
    MAX_HISTORICAL_FOCUS_LANES * PHYSICAL_SEMANTIC_VARIANT_COUNT
)
from ..relationships.physical import finesse_physical_predicates
from ..relationships.schema import CanonicalPlayConnectionProjection
from .focused_saves import two_save_visible_copy_dnf


def _append_physical_predicate_sets(
    table: PhysicalPredicateSetTable,
    *,
    set_valid: jnp.ndarray,
    clauses: CanonicalSignedDNF,
) -> tuple[PhysicalPredicateSetTable, jnp.ndarray, jnp.ndarray]:
    """Write rule-owned signed DNFs directly into the executable relation."""

    opportunity_count = set_valid.size
    expected_clause_shape = (
        opportunity_count,
        MAX_PHYSICAL_PREDICATE_CLAUSES,
    )
    expected_atom_shape = expected_clause_shape + (MAX_PHYSICAL_PREDICATE_ATOMS,)
    if clauses.clause_valid.shape != expected_clause_shape:
        raise ValueError("clue physical clauses must use the canonical shape")
    for atoms in (
        clauses.atom_valid,
        clauses.atom_card_id,
        clauses.atom_identity_mask,
        clauses.atom_is_match,
    ):
        if atoms.shape != expected_atom_shape:
            raise ValueError("clue physical atoms must use the canonical shape")

    capacity = table.valid.size
    start = table.count.astype(jnp.int32)
    required_count = jnp.sum(set_valid, dtype=jnp.int32)
    within_capacity = start + required_count <= capacity
    set_rank = jnp.cumsum(set_valid.astype(jnp.int32)) - 1
    predicate_set_ids = jnp.where(
        set_valid & within_capacity,
        start + set_rank,
        -1,
    ).astype(jnp.int32)
    packed_opportunity = jnp.nonzero(
        set_valid,
        size=opportunity_count,
        fill_value=0,
    )[0]
    selected_clause_valid = clauses.clause_valid[packed_opportunity]
    clause_axis = jnp.arange(MAX_PHYSICAL_PREDICATE_CLAUSES, dtype=jnp.int32)
    clause_sort_key = jnp.where(
        selected_clause_valid,
        clause_axis[None, :],
        MAX_PHYSICAL_PREDICATE_CLAUSES + clause_axis[None, :],
    )
    packed_clause = jnp.argsort(clause_sort_key, axis=-1, stable=True)
    clause_count = jnp.sum(selected_clause_valid, axis=-1, dtype=jnp.int32)

    def pack_clause_axis(values: jnp.ndarray) -> jnp.ndarray:
        """Gather one local clause field into canonical valid-prefix order."""

        gather_clause = jnp.broadcast_to(packed_clause[..., None], values.shape)
        return jnp.take_along_axis(values, gather_clause, axis=1)

    selected_atom_valid = clauses.atom_valid[packed_opportunity]
    selected_card_ids = clauses.atom_card_id[packed_opportunity]
    selected_identity_masks = clauses.atom_identity_mask[packed_opportunity]
    selected_is_match = clauses.atom_is_match[packed_opportunity]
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
    selected_card_ids = jnp.take_along_axis(selected_card_ids, packed_atom, axis=-1)
    selected_identity_masks = jnp.take_along_axis(
        selected_identity_masks, packed_atom, axis=-1
    )
    selected_is_match = jnp.take_along_axis(selected_is_match, packed_atom, axis=-1)

    local_axis = jnp.arange(opportunity_count, dtype=jnp.int32)
    write = within_capacity & (local_axis < required_count)
    destination = start + local_axis
    target = jnp.where(write, destination, capacity)
    clause_active = write[:, None] & (clause_axis[None, :] < clause_count[:, None])
    atom_active = clause_active[:, :, None] & (
        atom_axis[None, None, :] < atom_count[:, :, None]
    )
    return (
        table.replace(
            count=jnp.where(within_capacity, start + required_count, start),
            valid=table.valid.at[target].set(write, mode="drop"),
            clause_count=table.clause_count.at[target].set(
                jnp.where(write, clause_count, 0), mode="drop"
            ),
            atom_count=table.atom_count.at[target].set(
                jnp.where(clause_active, atom_count, 0), mode="drop"
            ),
            physical_card_ids=table.physical_card_ids.at[target].set(
                jnp.where(atom_active, selected_card_ids, NULL_ROW_ID), mode="drop"
            ),
            identity_masks=table.identity_masks.at[target].set(
                jnp.where(atom_active, selected_identity_masks, jnp.uint32(0)),
                mode="drop",
            ),
            polarity=table.polarity.at[target].set(
                jnp.where(
                    atom_active,
                    jnp.where(
                        selected_is_match,
                        int(PhysicalPredicatePolarity.MATCH),
                        int(PhysicalPredicatePolarity.EXCLUDE),
                    ),
                    int(PhysicalPredicatePolarity.MATCH),
                ).astype(jnp.uint8),
                mode="drop",
            ),
        ),
        predicate_set_ids,
        within_capacity,
    )


def _combine_physical_semantic_variants(
    *,
    owner_clause_valid: jnp.ndarray,
    owner_atom_valid: jnp.ndarray,
    owner_atom_card_id: jnp.ndarray,
    owner_atom_identity_mask: jnp.ndarray,
    owner_atom_is_match: jnp.ndarray,
    finesse_valid: jnp.ndarray,
    two_save_clauses: CanonicalSignedDNF,
    two_save_valid: jnp.ndarray,
) -> tuple[CanonicalSignedDNF, jnp.ndarray]:
    """Interleave owner-Finesse and visible-copy lanes in Program row order."""

    clause_shape = (
        MAX_HISTORICAL_FOCUS_LANES,
        PHYSICAL_SEMANTIC_VARIANT_COUNT,
        MAX_PHYSICAL_PREDICATE_CLAUSES,
    )
    atom_shape = clause_shape + (MAX_PHYSICAL_PREDICATE_ATOMS,)
    clause_valid = jnp.zeros(clause_shape, dtype=jnp.bool_)
    atom_valid = jnp.zeros(atom_shape, dtype=jnp.bool_)
    atom_card_id = jnp.full(atom_shape, -1, dtype=jnp.int32)
    atom_identity_mask = jnp.zeros(atom_shape, dtype=jnp.uint32)
    atom_is_match = jnp.ones(atom_shape, dtype=jnp.bool_)
    clause_valid = clause_valid.at[:, :MAX_PLAYERS].set(owner_clause_valid)
    atom_valid = atom_valid.at[:, :MAX_PLAYERS].set(owner_atom_valid)
    atom_card_id = atom_card_id.at[:, :MAX_PLAYERS].set(owner_atom_card_id)
    atom_identity_mask = atom_identity_mask.at[:, :MAX_PLAYERS].set(
        owner_atom_identity_mask
    )
    atom_is_match = atom_is_match.at[:, :MAX_PLAYERS].set(owner_atom_is_match)
    clause_valid = clause_valid.at[:, TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT].set(
        two_save_clauses.clause_valid & two_save_valid[:, None]
    )
    atom_valid = atom_valid.at[:, TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT].set(
        two_save_clauses.atom_valid & two_save_valid[:, None, None]
    )
    atom_card_id = atom_card_id.at[:, TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT].set(
        two_save_clauses.atom_card_id
    )
    atom_identity_mask = atom_identity_mask.at[
        :, TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT
    ].set(two_save_clauses.atom_identity_mask)
    atom_is_match = atom_is_match.at[:, TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT].set(
        two_save_clauses.atom_is_match
    )
    clauses = CanonicalSignedDNF(
        clause_valid=clause_valid.reshape(
            ROOT_PHYSICAL_SEMANTIC_SET_COUNT, MAX_PHYSICAL_PREDICATE_CLAUSES
        ),
        atom_valid=atom_valid.reshape(
            ROOT_PHYSICAL_SEMANTIC_SET_COUNT,
            MAX_PHYSICAL_PREDICATE_CLAUSES,
            MAX_PHYSICAL_PREDICATE_ATOMS,
        ),
        atom_card_id=atom_card_id.reshape(
            ROOT_PHYSICAL_SEMANTIC_SET_COUNT,
            MAX_PHYSICAL_PREDICATE_CLAUSES,
            MAX_PHYSICAL_PREDICATE_ATOMS,
        ),
        atom_identity_mask=atom_identity_mask.reshape(
            ROOT_PHYSICAL_SEMANTIC_SET_COUNT,
            MAX_PHYSICAL_PREDICATE_CLAUSES,
            MAX_PHYSICAL_PREDICATE_ATOMS,
        ),
        atom_is_match=atom_is_match.reshape(
            ROOT_PHYSICAL_SEMANTIC_SET_COUNT,
            MAX_PHYSICAL_PREDICATE_CLAUSES,
            MAX_PHYSICAL_PREDICATE_ATOMS,
        ),
    )
    set_valid = jnp.concatenate(
        (finesse_valid, two_save_valid[:, None]), axis=1
    ).reshape(ROOT_PHYSICAL_SEMANTIC_SET_COUNT)
    return clauses, set_valid


def compile_clue_physical_semantics(
    *,
    table: PhysicalPredicateSetTable,
    active: jnp.ndarray,
    focus_card_id: jnp.ndarray,
    focus_identity_domain: jnp.ndarray,
    clue_identity_bits: jnp.ndarray,
    giver: jnp.ndarray,
    recipient: jnp.ndarray,
    num_players: jnp.ndarray,
    connection_projection: CanonicalPlayConnectionProjection,
    blocked_finesse_owner: jnp.ndarray,
    outer_identity_domains: jnp.ndarray,
    giver_visible_card_ids: jnp.ndarray,
    giver_visible_is_chop: jnp.ndarray,
    two_save_structural: jnp.ndarray,
) -> tuple[
    PhysicalPredicateSetTable,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
]:
    """Compile guarded Finesse-owner and visible-copy 2-Save packages.

    Canonical meaning builders own the predicates. This owner selects the five
    identities named by the clue, adds the focused-card identity to each
    owner-specific Finesse clause, and writes the resulting signed DNFs into
    the sole executable physical-predicate relation.

    Args:
        table: Canonical physical-predicate relation receiving signed DNFs.
        active: Whether this is a visible historical clue branch.
        focus_card_id: Focused Stable Card.
        focus_identity_domain: Outer-observer identity domain of the focus.
        clue_identity_bits: Five singleton identities named by the clue.
        giver: Historical clue giver.
        recipient: Historical clue recipient.
        num_players: Active topology player count.
        connection_projection: Canonical connection facts for all identities.
        blocked_finesse_owner: Owners with surviving Finesse obligations.
        outer_identity_domains: Outer-observer domains by Stable Card.
        giver_visible_card_ids: Canonical non-giver visible-card axis.
        giver_visible_is_chop: Chop membership aligned with visible cards.
        two_save_structural: 2-Save truth excluding visible-copy eligibility.

    Returns:
        The updated canonical physical-predicate table, clue relationship
        facts referencing its row IDs, and a scalar capacity proof.
    """
    finesse = finesse_physical_predicates(
        active=active,
        focus_card_id=focus_card_id,
        focus_identity_domain=focus_identity_domain,
        clue_identity_bits=clue_identity_bits,
        giver=giver,
        recipient=recipient,
        num_players=num_players,
        connection_projection=connection_projection,
        blocked_finesse_owner=blocked_finesse_owner,
        outer_identity_domains=outer_identity_domains,
    )
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    clue_lane_identity = jnp.argmax(
        clue_identity_bits[:, None] & identity_bits[None, :] != 0, axis=1
    ).astype(jnp.int32)
    lane_bits = clue_identity_bits.astype(jnp.uint32)
    lane_focus_possible = focus_identity_domain & lane_bits != 0
    two_save_projection = two_save_visible_copy_dnf(
        focus_card_id=jnp.broadcast_to(focus_card_id, (MAX_HISTORICAL_FOCUS_LANES,)),
        identity_mask=lane_bits,
        giver_visible_card_ids=giver_visible_card_ids,
        giver_visible_is_chop=giver_visible_is_chop,
        outer_identity_domains=outer_identity_domains,
    )
    lane_two_save_structural = two_save_structural[clue_lane_identity]
    two_save_valid = (
        active
        & lane_focus_possible
        & lane_two_save_structural
        & two_save_projection.possible
        & ~two_save_projection.proven
    )
    clauses, set_valid = _combine_physical_semantic_variants(
        owner_clause_valid=finesse.clauses.clause_valid,
        owner_atom_valid=finesse.clauses.atom_valid,
        owner_atom_card_id=finesse.clauses.atom_card_id,
        owner_atom_identity_mask=finesse.clauses.atom_identity_mask,
        owner_atom_is_match=finesse.clauses.atom_is_match,
        finesse_valid=finesse.valid,
        two_save_clauses=two_save_projection.clauses,
        two_save_valid=two_save_valid,
    )
    table, predicate_set_ids, within_capacity = _append_physical_predicate_sets(
        table,
        set_valid=set_valid,
        clauses=clauses,
    )
    return (
        table,
        predicate_set_ids.reshape(
            MAX_HISTORICAL_FOCUS_LANES,
            PHYSICAL_SEMANTIC_VARIANT_COUNT,
        ),
        finesse.valid,
        two_save_valid,
        within_capacity,
    )
