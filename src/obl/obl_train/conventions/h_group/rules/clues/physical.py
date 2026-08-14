"""Compile clue-owned physical predicates from observer-legal evidence."""

from __future__ import annotations

import jax.numpy as jnp

from ..canonical import canonical_hidden_source_finesse_uniqueness
from ...solver.physical_predicates import CanonicalSignedDNF
from ...solver.predicate_schema import PhysicalPredicateSetTable
from ...replay.limits import (
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    NUM_IDENTITIES,
)
from ...solver.limits import (
    MAX_PHYSICAL_PREDICATE_ATOMS,
    MAX_PHYSICAL_PREDICATE_CLAUSES,
)
from ..meaning import Classifier

from ...solver.vocabulary import (
    LicenseKind,
    NULL_ROW_ID,
    PhysicalPredicatePolarity,
)

_MAX_PLAY_PREREQUISITES = MAX_HAND_SIZE
MAX_HISTORICAL_FOCUS_LANES = 5
PHYSICAL_SEMANTIC_VARIANT_COUNT = MAX_PLAYERS + 1
TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT = MAX_PLAYERS
ROOT_PHYSICAL_SEMANTIC_SET_COUNT = (
    MAX_HISTORICAL_FOCUS_LANES * PHYSICAL_SEMANTIC_VARIANT_COUNT
)
GUARDED_CLUE_LICENSE_ROWS_PER_SET = 3
GUARDED_CLUE_LICENSE_COUNT = (
    ROOT_PHYSICAL_SEMANTIC_SET_COUNT * GUARDED_CLUE_LICENSE_ROWS_PER_SET
)
from ..relationships.projection import CanonicalPlayConnectionProjection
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
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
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
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    clue_lane_identity = jnp.argmax(
        clue_identity_bits[:, None] & identity_bits[None, :] != 0, axis=1
    ).astype(jnp.int32)
    lane_bits = clue_identity_bits.astype(jnp.uint32)
    lane_focus_possible = focus_identity_domain & lane_bits != 0
    lane_prerequisite_count = connection_projection.prerequisite_count[
        clue_lane_identity
    ]
    lane_prerequisite_identities = connection_projection.prerequisite_identities[
        clue_lane_identity
    ]
    lane_prerequisite_bits = jnp.left_shift(
        jnp.uint32(1),
        jnp.clip(lane_prerequisite_identities, 0, NUM_IDENTITIES - 1).astype(
            jnp.uint32
        ),
    )
    lane_prompt_owner_count = connection_projection.prompt_owner_count[
        clue_lane_identity
    ]
    lane_candidate_counts = connection_projection.candidate_counts[clue_lane_identity]
    lane_candidate_cards = connection_projection.candidate_card_ids[clue_lane_identity]
    finesse_cards = jnp.broadcast_to(
        connection_projection.finesse_card_by_owner,
        (MAX_HISTORICAL_FOCUS_LANES, MAX_PLAYERS),
    )
    first_prerequisite_bits = lane_prerequisite_bits[:, 0]
    finesse_projection = canonical_hidden_source_finesse_uniqueness(
        giver=giver,
        recipient=recipient,
        num_players=num_players,
        finesse_card_by_owner=finesse_cards,
        blocked_owner_mask=jnp.broadcast_to(blocked_finesse_owner, finesse_cards.shape),
        required_identity_mask=first_prerequisite_bits,
        prompt_candidate_exists=lane_prompt_owner_count[:, 0] != 0,
        outer_identity_domains=outer_identity_domains,
    )
    prerequisite_axis = jnp.arange(_MAX_PLAY_PREREQUISITES, dtype=jnp.int32)
    later_prerequisite = (prerequisite_axis[None, :] > 0) & (
        prerequisite_axis[None, :] < lane_prerequisite_count[:, None]
    )
    later_prompt_unique = jnp.all(
        ~later_prerequisite | (lane_candidate_counts == 1), axis=1
    )
    finesse_valid = (
        active
        & lane_focus_possible[:, None]
        & (lane_prerequisite_count[:, None] > 0)
        & later_prompt_unique[:, None]
        & finesse_projection.possible_owner_mask
        & ~finesse_projection.proven_owner_mask
    )
    owner_atom_valid = finesse_projection.clauses.atom_valid
    owner_atom_axis = jnp.arange(MAX_PHYSICAL_PREDICATE_ATOMS, dtype=jnp.int32)
    owner_atom_sort_key = jnp.where(
        owner_atom_valid,
        owner_atom_axis,
        MAX_PHYSICAL_PREDICATE_ATOMS + owner_atom_axis,
    )
    packed_owner_atom = jnp.argsort(owner_atom_sort_key, axis=-1, stable=True)[
        ..., :MAX_PLAYERS
    ]
    packed_owner_valid = jnp.take_along_axis(
        owner_atom_valid, packed_owner_atom, axis=-1
    )
    packed_owner_cards = jnp.take_along_axis(
        finesse_projection.clauses.atom_card_id, packed_owner_atom, axis=-1
    )
    packed_owner_masks = jnp.take_along_axis(
        finesse_projection.clauses.atom_identity_mask, packed_owner_atom, axis=-1
    )
    packed_owner_matches = jnp.take_along_axis(
        finesse_projection.clauses.atom_is_match, packed_owner_atom, axis=-1
    )
    owner_clause_shape = (
        MAX_HISTORICAL_FOCUS_LANES,
        MAX_PLAYERS,
        MAX_PHYSICAL_PREDICATE_CLAUSES,
    )
    owner_atom_shape = owner_clause_shape + (MAX_PHYSICAL_PREDICATE_ATOMS,)
    owner_clause_valid = (
        jnp.zeros(owner_clause_shape, dtype=jnp.bool_).at[:, :, 0].set(finesse_valid)
    )
    owner_atoms_valid = jnp.zeros(owner_atom_shape, dtype=jnp.bool_)
    owner_atom_cards = jnp.full(owner_atom_shape, -1, dtype=jnp.int32)
    owner_atom_masks = jnp.zeros(owner_atom_shape, dtype=jnp.uint32)
    owner_atom_matches = jnp.ones(owner_atom_shape, dtype=jnp.bool_)
    owner_atoms_valid = owner_atoms_valid.at[:, :, 0, 0].set(finesse_valid)
    owner_atom_cards = owner_atom_cards.at[:, :, 0, 0].set(focus_card_id)
    owner_atom_masks = owner_atom_masks.at[:, :, 0, 0].set(lane_bits[:, None])
    owner_atoms_valid = owner_atoms_valid.at[:, :, 0, 1 : 1 + MAX_PLAYERS].set(
        finesse_valid[..., None] & packed_owner_valid
    )
    owner_atom_cards = owner_atom_cards.at[:, :, 0, 1 : 1 + MAX_PLAYERS].set(
        packed_owner_cards
    )
    owner_atom_masks = owner_atom_masks.at[:, :, 0, 1 : 1 + MAX_PLAYERS].set(
        packed_owner_masks
    )
    owner_atom_matches = owner_atom_matches.at[:, :, 0, 1 : 1 + MAX_PLAYERS].set(
        packed_owner_matches
    )
    later_atom_start = 1 + MAX_PLAYERS
    later_cards = lane_candidate_cards[:, 1:, 0]
    later_masks = lane_prerequisite_bits[:, 1:]
    later_valid = later_prerequisite[:, 1:] & (later_cards >= 0)
    owner_atoms_valid = owner_atoms_valid.at[
        :, :, 0, later_atom_start : later_atom_start + _MAX_PLAY_PREREQUISITES - 1
    ].set(finesse_valid[..., None] & later_valid[:, None, :])
    owner_atom_cards = owner_atom_cards.at[
        :, :, 0, later_atom_start : later_atom_start + _MAX_PLAY_PREREQUISITES - 1
    ].set(
        jnp.broadcast_to(
            later_cards[:, None, :], finesse_valid.shape + later_cards.shape[-1:]
        )
    )
    owner_atom_masks = owner_atom_masks.at[
        :, :, 0, later_atom_start : later_atom_start + _MAX_PLAY_PREREQUISITES - 1
    ].set(
        jnp.broadcast_to(
            later_masks[:, None, :], finesse_valid.shape + later_masks.shape[-1:]
        )
    )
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
    finesse_prerequisite_cards = jnp.broadcast_to(
        lane_candidate_cards[:, :, 0][:, None, :],
        (MAX_HISTORICAL_FOCUS_LANES, MAX_PLAYERS, _MAX_PLAY_PREREQUISITES),
    )
    finesse_prerequisite_cards = finesse_prerequisite_cards.at[:, :, 0].set(
        finesse_cards
    )
    finesse_prerequisite_masks = jnp.broadcast_to(
        lane_prerequisite_bits[:, None, :], finesse_prerequisite_cards.shape
    )
    prerequisite_valid = (
        prerequisite_axis[None, None, :] < lane_prerequisite_count[:, None, None]
    )
    finesse_prerequisite_cards = jnp.where(
        finesse_valid[..., None] & prerequisite_valid, finesse_prerequisite_cards, -1
    ).astype(jnp.int8)
    finesse_prerequisite_masks = jnp.where(
        finesse_valid[..., None] & prerequisite_valid,
        finesse_prerequisite_masks,
        jnp.uint32(0),
    )
    clauses, set_valid = _combine_physical_semantic_variants(
        owner_clause_valid=owner_clause_valid,
        owner_atom_valid=owner_atoms_valid,
        owner_atom_card_id=owner_atom_cards,
        owner_atom_identity_mask=owner_atom_masks,
        owner_atom_is_match=owner_atom_matches,
        finesse_valid=finesse_valid,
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
        lane_bits,
        focus_card_id.astype(jnp.int8),
        finesse_valid,
        jnp.where(
            finesse_valid, jnp.arange(MAX_PLAYERS, dtype=jnp.int8)[None, :], -1
        ),
        jnp.where(finesse_valid, finesse_cards, -1).astype(jnp.int8),
        jnp.where(
            finesse_valid, lane_prerequisite_count[:, None], 0
        ).astype(jnp.int8),
        finesse_prerequisite_cards,
        finesse_prerequisite_masks,
        two_save_valid,
        within_capacity,
    )


def guarded_clue_license_rows(
    *,
    predicate_set_ids: jnp.ndarray,
    action_id: jnp.ndarray,
    save_principle_by_lane: jnp.ndarray,
) -> tuple[jnp.ndarray, ...]:
    """Compile classifier rows that share guarded clue predicate sets.

    Each package asserts focused-clue Follow and retracts the base projected
    Violation in exactly the same physical worlds. A third contribution
    asserts Save Principle when the canonical non-copy conditions hold.

    Args:
        predicate_set_ids: Canonical physical-predicate rows for one clue.
        action_id: Canonical clue action owned by the root.
        save_principle_by_lane: Save Principle truth when the guarded package
            supplies the protective focused meaning.

    Returns:
        Canonical Action License column arrays ready for direct table emission.
    """

    row_axis = jnp.arange(GUARDED_CLUE_LICENSE_COUNT, dtype=jnp.int32)
    set_handle = row_axis // GUARDED_CLUE_LICENSE_ROWS_PER_SET
    contribution = row_axis % GUARDED_CLUE_LICENSE_ROWS_PER_SET
    lane = set_handle // PHYSICAL_SEMANTIC_VARIANT_COUNT
    predicate_set_id = predicate_set_ids.reshape(-1)[set_handle]
    set_valid = predicate_set_id >= 0
    save_row = contribution == 2
    valid = set_valid & (~save_row | save_principle_by_lane[lane])
    positive = contribution != 1
    kind = jnp.where(
            contribution == 1,
            int(LicenseKind.VIOLATION),
            int(LicenseKind.FOLLOW),
        ).astype(jnp.uint8)
    action_ids = jnp.where(valid, action_id, -1).astype(jnp.int8)
    classifier_ids = jnp.where(
            valid,
            jnp.where(
                save_row,
                int(Classifier.SAVE_PRINCIPLE),
                int(Classifier.FOCUSED_CLUE),
            ),
            -1,
        ).astype(jnp.int8)
    physical_predicate_set_count = valid.astype(jnp.int32)
    physical_predicate_set_ids = (
            jnp.full(
                (GUARDED_CLUE_LICENSE_COUNT, MAX_HAND_SIZE),
                -1,
                dtype=jnp.int32,
            )
            .at[:, 0]
            .set(jnp.where(valid, predicate_set_id, -1))
        )
    physical_predicate_set_expected = jnp.ones(
            (GUARDED_CLUE_LICENSE_COUNT, MAX_HAND_SIZE),
            dtype=jnp.bool_,
        )
    return (
        valid,
        positive,
        kind,
        action_ids,
        classifier_ids,
        physical_predicate_set_count,
        physical_predicate_set_ids,
        physical_predicate_set_expected,
    )
