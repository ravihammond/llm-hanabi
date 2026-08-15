"""Own observer-relative physical predicates for Finesse selection."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from ...replay.limits import MAX_CARDS, MAX_HAND_SIZE, MAX_PLAYERS, NUM_IDENTITIES
from ...solver.limits import (
    MAX_PHYSICAL_PREDICATE_ATOMS,
    MAX_PHYSICAL_PREDICATE_CLAUSES,
)
from ...solver.physical_predicates import CanonicalSignedDNF, signed_dnf_truth
from .schema import CanonicalPlayConnectionProjection

_FOCUS_LANE_COUNT = 5


class FinesseUniqueness(NamedTuple):
    """Physical clauses and observer-relative owner truth for one Finesse.

    Attributes:
        clauses: Signed DNF on owner/clause and bounded physical-atom axes.
        possible_owner_mask: ``[..., MAX_PLAYERS]`` observer-possible owners.
        proven_owner_mask: Same-shape owners true in every physical world.
    """

    clauses: CanonicalSignedDNF
    possible_owner_mask: jnp.ndarray
    proven_owner_mask: jnp.ndarray


class FinessePhysicalPredicates(NamedTuple):
    """Guarded physical predicates for each focus lane and possible owner.

    Attributes:
        clauses: Signed DNF on ``[5, MAX_PLAYERS, clause, atom]`` trailing axes.
        valid: ``[5, MAX_PLAYERS]`` lane/owner validity; false rows are padding.
    """

    clauses: CanonicalSignedDNF
    valid: jnp.ndarray


def finesse_uniqueness(
    *,
    giver: jnp.ndarray,
    recipient: jnp.ndarray,
    num_players: jnp.ndarray,
    finesse_card_by_owner: jnp.ndarray,
    blocked_owner_mask: jnp.ndarray,
    required_identity_mask: jnp.ndarray,
    prompt_candidate_exists: jnp.ndarray,
    outer_identity_domains: jnp.ndarray,
) -> FinesseUniqueness:
    """Build exact signed uniqueness clauses for a hidden Finesse.

    This is the sole physical implementation of intervening-seat ordering and
    Finesse-owner uniqueness. It consumes observer-relative identity domains;
    hidden Physical Card Identities are never read.

    Args:
        giver: Scalar or batched clue-giver seat.
        recipient: Matching clue-recipient seat.
        num_players: Active roster size.
        finesse_card_by_owner: ``[..., MAX_PLAYERS]`` Stable Cards, or ``-1``.
        blocked_owner_mask: Same-shaped unresolved-owner exclusion mask.
        required_identity_mask: Required Finesse identity domain.
        prompt_candidate_exists: Whether Prompt already owns the prerequisite.
        outer_identity_domains: ``[..., MAX_CARDS]`` observer identity domains.

    Returns:
        Canonical signed DNF and possible/proven owner masks. Eligible owners
        are strictly between giver and recipient, Prompt precedes Finesse, and
        padding cannot become physically active.

    Raises:
        ValueError: If player or Stable Card trailing axes are not canonical.
    """

    if finesse_card_by_owner.shape[-1:] != (MAX_PLAYERS,):
        raise ValueError("finesse cards must use the fixed player axis")
    if blocked_owner_mask.shape[-1:] != (MAX_PLAYERS,):
        raise ValueError("blocked owners must use the fixed player axis")
    if outer_identity_domains.shape[-1:] != (MAX_CARDS,):
        raise ValueError("outer identity domains must use the Stable Card axis")

    player_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
    safe_num_players = jnp.clip(num_players, 1, MAX_PLAYERS).astype(jnp.int8)
    turn_distance = (player_axis - giver[..., None]) % safe_num_players[..., None]
    recipient_distance = (recipient - giver) % safe_num_players
    topology_valid = (
        (num_players >= 2)
        & (num_players <= MAX_PLAYERS)
        & (giver >= 0)
        & (giver < num_players)
        & (recipient >= 0)
        & (recipient < num_players)
        & (giver != recipient)
    )
    strictly_between = (turn_distance > 0) & (
        turn_distance < recipient_distance[..., None]
    )
    eligible_owner_mask = (
        topology_valid[..., None]
        & (player_axis < num_players[..., None])
        & (player_axis != giver[..., None])
        & (player_axis != recipient[..., None])
        & strictly_between
        & ~blocked_owner_mask
        & (finesse_card_by_owner >= 0)
        & (finesse_card_by_owner < MAX_CARDS)
    )
    clause_valid = eligible_owner_mask & ~prompt_candidate_exists[..., None]

    atom_axis = jnp.arange(MAX_PHYSICAL_PREDICATE_ATOMS, dtype=jnp.int32)
    atom_owner = jnp.clip(atom_axis, 0, MAX_PLAYERS - 1)
    atom_has_owner = atom_axis < MAX_PLAYERS
    eligible_atom_owner = eligible_owner_mask[..., atom_owner] & atom_has_owner
    card_by_atom = finesse_card_by_owner[..., atom_owner]
    atom_valid = clause_valid[..., :, None] & eligible_atom_owner[..., None, :]
    atom_is_match = jnp.broadcast_to(
        player_axis[:, None] == atom_owner[None, :], atom_valid.shape
    )
    clauses = CanonicalSignedDNF(
        clause_valid=clause_valid,
        atom_valid=atom_valid,
        atom_card_id=jnp.where(
            atom_valid, card_by_atom[..., None, :], -1
        ).astype(jnp.int32),
        atom_identity_mask=jnp.where(
            atom_valid,
            required_identity_mask[..., None, None],
            jnp.uint32(0),
        ).astype(jnp.uint32),
        atom_is_match=atom_is_match,
    )
    truth = signed_dnf_truth(clauses, outer_identity_domains)
    return FinesseUniqueness(
        clauses=clauses,
        possible_owner_mask=truth.clause_possible,
        proven_owner_mask=truth.clause_proven,
    )


def finesse_physical_predicates(
    *,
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
) -> FinessePhysicalPredicates:
    """Build the sole guarded-Finesse physical predicate package.

    Args:
        active: Scalar clue-root validity.
        focus_card_id: Scalar focus Stable Card ID, or ``-1``.
        focus_identity_domain: Observer-legal focus identities.
        clue_identity_bits: Five singleton clue-identity lane masks.
        giver: Scalar clue-giver seat.
        recipient: Scalar clue-recipient seat.
        num_players: Scalar active roster size.
        connection_projection: Creation-time candidates and owner geometry.
        blocked_finesse_owner: ``[MAX_PLAYERS]`` unresolved-owner mask.
        outer_identity_domains: ``[MAX_CARDS]`` observer identity domains.

    Returns:
        Five-lane/by-player predicate validity and canonical signed DNF. Rows
        are valid only for active, focus-possible, waiting Finesses with a
        unique eligible owner; invalid clause/atom padding cannot constrain a
        solve or expose hidden physical identity.
    """

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    clue_lane_identity = jnp.argmax(
        clue_identity_bits[:, None] & identity_bits[None, :] != 0,
        axis=1,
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
        jnp.clip(
            lane_prerequisite_identities,
            0,
            NUM_IDENTITIES - 1,
        ).astype(jnp.uint32),
    )
    lane_prompt_owner_count = connection_projection.prompt_owner_count[
        clue_lane_identity
    ]
    lane_candidate_counts = connection_projection.candidate_counts[
        clue_lane_identity
    ]
    lane_candidate_cards = connection_projection.candidate_card_ids[
        clue_lane_identity
    ]
    finesse_cards = jnp.broadcast_to(
        connection_projection.finesse_card_by_owner,
        (_FOCUS_LANE_COUNT, MAX_PLAYERS),
    )
    uniqueness = finesse_uniqueness(
        giver=giver,
        recipient=recipient,
        num_players=num_players,
        finesse_card_by_owner=finesse_cards,
        blocked_owner_mask=jnp.broadcast_to(
            blocked_finesse_owner,
            finesse_cards.shape,
        ),
        required_identity_mask=lane_prerequisite_bits[:, 0],
        prompt_candidate_exists=lane_prompt_owner_count[:, 0] != 0,
        outer_identity_domains=outer_identity_domains,
    )
    prerequisite_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    later_prerequisite = (prerequisite_axis[None, :] > 0) & (
        prerequisite_axis[None, :] < lane_prerequisite_count[:, None]
    )
    later_prompt_unique = jnp.all(
        ~later_prerequisite | (lane_candidate_counts == 1),
        axis=1,
    )
    valid = (
        active
        & lane_focus_possible[:, None]
        & (lane_prerequisite_count[:, None] > 0)
        & later_prompt_unique[:, None]
        & uniqueness.possible_owner_mask
        & ~uniqueness.proven_owner_mask
    )
    owner_atom_axis = jnp.arange(MAX_PHYSICAL_PREDICATE_ATOMS, dtype=jnp.int32)
    owner_atom_sort_key = jnp.where(
        uniqueness.clauses.atom_valid,
        owner_atom_axis,
        MAX_PHYSICAL_PREDICATE_ATOMS + owner_atom_axis,
    )
    packed_owner_atom = jnp.argsort(owner_atom_sort_key, axis=-1, stable=True)[
        ..., :MAX_PLAYERS
    ]
    packed_owner_valid = jnp.take_along_axis(
        uniqueness.clauses.atom_valid,
        packed_owner_atom,
        axis=-1,
    )
    packed_owner_cards = jnp.take_along_axis(
        uniqueness.clauses.atom_card_id,
        packed_owner_atom,
        axis=-1,
    )
    packed_owner_masks = jnp.take_along_axis(
        uniqueness.clauses.atom_identity_mask,
        packed_owner_atom,
        axis=-1,
    )
    packed_owner_matches = jnp.take_along_axis(
        uniqueness.clauses.atom_is_match,
        packed_owner_atom,
        axis=-1,
    )
    clause_shape = (
        _FOCUS_LANE_COUNT,
        MAX_PLAYERS,
        MAX_PHYSICAL_PREDICATE_CLAUSES,
    )
    atom_shape = clause_shape + (MAX_PHYSICAL_PREDICATE_ATOMS,)
    clause_valid = jnp.zeros(clause_shape, dtype=jnp.bool_).at[:, :, 0].set(valid)
    atom_valid = jnp.zeros(atom_shape, dtype=jnp.bool_)
    atom_card_id = jnp.full(atom_shape, -1, dtype=jnp.int32)
    atom_identity_mask = jnp.zeros(atom_shape, dtype=jnp.uint32)
    atom_is_match = jnp.ones(atom_shape, dtype=jnp.bool_)
    atom_valid = atom_valid.at[:, :, 0, 0].set(valid)
    atom_card_id = atom_card_id.at[:, :, 0, 0].set(focus_card_id)
    atom_identity_mask = atom_identity_mask.at[:, :, 0, 0].set(lane_bits[:, None])
    atom_valid = atom_valid.at[:, :, 0, 1 : 1 + MAX_PLAYERS].set(
        valid[..., None] & packed_owner_valid
    )
    atom_card_id = atom_card_id.at[:, :, 0, 1 : 1 + MAX_PLAYERS].set(
        packed_owner_cards
    )
    atom_identity_mask = atom_identity_mask.at[
        :, :, 0, 1 : 1 + MAX_PLAYERS
    ].set(packed_owner_masks)
    atom_is_match = atom_is_match.at[:, :, 0, 1 : 1 + MAX_PLAYERS].set(
        packed_owner_matches
    )
    later_atom_start = 1 + MAX_PLAYERS
    later_cards = lane_candidate_cards[:, 1:, 0]
    later_masks = lane_prerequisite_bits[:, 1:]
    later_valid = later_prerequisite[:, 1:] & (later_cards >= 0)
    later_slice = slice(
        later_atom_start,
        later_atom_start + MAX_HAND_SIZE - 1,
    )
    atom_valid = atom_valid.at[:, :, 0, later_slice].set(
        valid[..., None] & later_valid[:, None, :]
    )
    atom_card_id = atom_card_id.at[:, :, 0, later_slice].set(
        jnp.broadcast_to(later_cards[:, None, :], valid.shape + later_cards.shape[-1:])
    )
    atom_identity_mask = atom_identity_mask.at[:, :, 0, later_slice].set(
        jnp.broadcast_to(later_masks[:, None, :], valid.shape + later_masks.shape[-1:])
    )
    return FinessePhysicalPredicates(
        clauses=CanonicalSignedDNF(
            clause_valid=clause_valid,
            atom_valid=atom_valid,
            atom_card_id=atom_card_id,
            atom_identity_mask=atom_identity_mask,
            atom_is_match=atom_is_match,
        ),
        valid=valid,
    )
