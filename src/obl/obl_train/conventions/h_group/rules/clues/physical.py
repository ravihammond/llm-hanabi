"""Compile clue-owned physical predicates from observer-legal evidence."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp

from ..canonical import (
    canonical_hidden_source_finesse_uniqueness,
    canonical_two_save_visible_copy_dnf,
)
from ...solver.physical_predicates import CanonicalSignedDNF
from ...replay.hand_geometry import select_chop_slot
from ...replay.limits import (
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from ...solver.capacities import license_contribution_count
from ...solver.limits import (
    MAX_PHYSICAL_PREDICATE_ATOMS,
    MAX_PHYSICAL_PREDICATE_CLAUSES,
)
from ..meaning import Classifier

if TYPE_CHECKING:
    pass
from ...solver.physical_predicates import PhysicalPredicateSetOpportunities
from ...solver.vocabulary import (
    KnowledgeFrameKind,
    LicenseKind,
)

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_RANK_ZERO_IDENTITY_MASK = sum(1 << identity for identity in range(0, 25, 5))
_FRAME_KIND_COUNT = len(KnowledgeFrameKind)
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.uint8)
_LICENSE_CONTRIBUTION_COUNT = license_contribution_count(MAX_HAND_SIZE)
_MAX_PLAY_PREREQUISITES = MAX_HAND_SIZE
_MAX_HISTORICAL_FOCUS_LANES = 5
_PHYSICAL_SEMANTIC_VARIANT_COUNT = MAX_PLAYERS + 1
from ...solver.license_opportunities import (
    GUARDED_CLUE_LICENSE_COUNT,
    GUARDED_CLUE_LICENSE_ROWS_PER_SET,
    ROOT_PHYSICAL_SEMANTIC_SET_COUNT,
    TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT,
    CluePhysicalSemanticOpportunities,
    GuardedClueLicenseOpportunities,
)
from ..relationships.projection import CanonicalPlayConnectionProjection


def empty_clue_physical_semantic_opportunities() -> CluePhysicalSemanticOpportunities:
    """Return canonical padding for one clue branch's guarded meanings."""

    set_count = ROOT_PHYSICAL_SEMANTIC_SET_COUNT
    clause_shape = (set_count, MAX_PHYSICAL_PREDICATE_CLAUSES)
    atom_shape = clause_shape + (MAX_PHYSICAL_PREDICATE_ATOMS,)
    clauses = CanonicalSignedDNF(
        clause_valid=jnp.zeros(clause_shape, dtype=jnp.bool_),
        atom_valid=jnp.zeros(atom_shape, dtype=jnp.bool_),
        atom_card_id=jnp.full(atom_shape, -1, dtype=jnp.int32),
        atom_identity_mask=jnp.zeros(atom_shape, dtype=jnp.uint32),
        atom_is_match=jnp.ones(atom_shape, dtype=jnp.bool_),
    )
    return CluePhysicalSemanticOpportunities(
        focus_identity_mask=jnp.zeros(
            (_MAX_HISTORICAL_FOCUS_LANES,),
            dtype=jnp.uint32,
        ),
        set_opportunities=PhysicalPredicateSetOpportunities(
            set_valid=jnp.zeros((set_count,), dtype=jnp.bool_),
            clauses=clauses,
        ),
        focus_card_id=jnp.asarray(-1, dtype=jnp.int8),
        finesse_valid=jnp.zeros(
            (_MAX_HISTORICAL_FOCUS_LANES, MAX_PLAYERS),
            dtype=jnp.bool_,
        ),
        finesse_owner=jnp.full(
            (_MAX_HISTORICAL_FOCUS_LANES, MAX_PLAYERS),
            -1,
            dtype=jnp.int8,
        ),
        finesse_card_id=jnp.full(
            (_MAX_HISTORICAL_FOCUS_LANES, MAX_PLAYERS),
            -1,
            dtype=jnp.int8,
        ),
        finesse_prerequisite_count=jnp.zeros(
            (_MAX_HISTORICAL_FOCUS_LANES, MAX_PLAYERS),
            dtype=jnp.int8,
        ),
        finesse_prerequisite_card_ids=jnp.full(
            (
                _MAX_HISTORICAL_FOCUS_LANES,
                MAX_PLAYERS,
                _MAX_PLAY_PREREQUISITES,
            ),
            -1,
            dtype=jnp.int8,
        ),
        finesse_prerequisite_identity_masks=jnp.zeros(
            (
                _MAX_HISTORICAL_FOCUS_LANES,
                MAX_PLAYERS,
                _MAX_PLAY_PREREQUISITES,
            ),
            dtype=jnp.uint32,
        ),
        two_save_valid=jnp.zeros(
            (_MAX_HISTORICAL_FOCUS_LANES,),
            dtype=jnp.bool_,
        ),
        save_principle_valid=jnp.zeros(
            (
                _MAX_HISTORICAL_FOCUS_LANES,
                _PHYSICAL_SEMANTIC_VARIANT_COUNT,
            ),
            dtype=jnp.bool_,
        ),
    )


def empty_guarded_clue_license_opportunities() -> GuardedClueLicenseOpportunities:
    """Return canonical padding for guarded clue classifier rows."""

    shape = (GUARDED_CLUE_LICENSE_COUNT,)
    return GuardedClueLicenseOpportunities(
        valid=jnp.zeros(shape, dtype=jnp.bool_),
        positive=jnp.zeros(shape, dtype=jnp.bool_),
        kind=jnp.zeros(shape, dtype=jnp.uint8),
        action_id=jnp.full(shape, -1, dtype=jnp.int8),
        classifier_id=jnp.full(shape, -1, dtype=jnp.int8),
        physical_predicate_set_count=jnp.zeros(shape, dtype=jnp.int32),
        physical_predicate_set_handle=jnp.full(
            shape + (MAX_HAND_SIZE,),
            -1,
            dtype=jnp.int32,
        ),
        physical_predicate_set_expected=jnp.ones(
            shape + (MAX_HAND_SIZE,),
            dtype=jnp.bool_,
        ),
    )


def giver_visible_hand_geometry(
    hand_card_ids: jnp.ndarray,
    giver: jnp.ndarray,
    already_gotten_by_card: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return the canonical twenty-card view visible to a clue giver.

    Args:
        hand_card_ids: Stable Cards on fixed player and hand-slot axes.
        giver: Seat giving the clue.
        already_gotten_by_card: Canonical gotten membership by Stable Card.

    Returns:
        Flattened non-giver Stable Cards and whether each is its owner's chop.
    """

    player_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
    visible_players = jnp.nonzero(
        player_axis != giver,
        size=MAX_PLAYERS - 1,
        fill_value=0,
    )[0]
    visible_hands = hand_card_ids[visible_players]
    safe_visible_hands = jnp.clip(visible_hands, 0, MAX_CARDS - 1)
    visible_gotten = (visible_hands >= 0) & already_gotten_by_card[safe_visible_hands]
    chop_slot = select_chop_slot(visible_hands >= 0, visible_gotten)
    chop_card = jnp.take_along_axis(
        visible_hands,
        jnp.clip(chop_slot, 0, MAX_HAND_SIZE - 1)[:, None],
        axis=1,
    )[:, 0]
    visible_is_chop = (visible_hands >= 0) & (visible_hands == chop_card[:, None])
    return visible_hands.reshape(-1), visible_is_chop.reshape(-1)


def compile_clue_physical_semantic_opportunities(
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
    giver_visible_card_ids: jnp.ndarray,
    giver_visible_is_chop: jnp.ndarray,
    two_save_structural: jnp.ndarray,
) -> CluePhysicalSemanticOpportunities:
    """Compile guarded Finesse-owner and visible-copy 2-Save packages.

    Canonical meaning builders own the predicates. This adapter only selects
    the five identities named by the clue, adds the focused-card identity to
    owner-specific Finesse clauses, and lays every package onto the single
    compiler opportunity axis consumed by the physical-set packer.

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
        One canonical physical semantic opportunity carrier.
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
        (_MAX_HISTORICAL_FOCUS_LANES, MAX_PLAYERS),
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
        _MAX_HISTORICAL_FOCUS_LANES,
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
    two_save_projection = canonical_two_save_visible_copy_dnf(
        focus_card_id=jnp.broadcast_to(focus_card_id, (_MAX_HISTORICAL_FOCUS_LANES,)),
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
    clause_valid = jnp.zeros(
        (
            _MAX_HISTORICAL_FOCUS_LANES,
            _PHYSICAL_SEMANTIC_VARIANT_COUNT,
            MAX_PHYSICAL_PREDICATE_CLAUSES,
        ),
        dtype=jnp.bool_,
    )
    atom_valid = jnp.zeros(
        clause_valid.shape + (MAX_PHYSICAL_PREDICATE_ATOMS,), dtype=jnp.bool_
    )
    atom_card_id = jnp.full(atom_valid.shape, -1, dtype=jnp.int32)
    atom_identity_mask = jnp.zeros(atom_valid.shape, dtype=jnp.uint32)
    atom_is_match = jnp.ones(atom_valid.shape, dtype=jnp.bool_)
    clause_valid = clause_valid.at[:, :MAX_PLAYERS].set(owner_clause_valid)
    atom_valid = atom_valid.at[:, :MAX_PLAYERS].set(owner_atoms_valid)
    atom_card_id = atom_card_id.at[:, :MAX_PLAYERS].set(owner_atom_cards)
    atom_identity_mask = atom_identity_mask.at[:, :MAX_PLAYERS].set(owner_atom_masks)
    atom_is_match = atom_is_match.at[:, :MAX_PLAYERS].set(owner_atom_matches)
    clause_valid = clause_valid.at[:, TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT].set(
        two_save_projection.clauses.clause_valid & two_save_valid[:, None]
    )
    atom_valid = atom_valid.at[:, TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT].set(
        two_save_projection.clauses.atom_valid & two_save_valid[:, None, None]
    )
    atom_card_id = atom_card_id.at[:, TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT].set(
        two_save_projection.clauses.atom_card_id
    )
    atom_identity_mask = atom_identity_mask.at[
        :, TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT
    ].set(two_save_projection.clauses.atom_identity_mask)
    atom_is_match = atom_is_match.at[:, TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT].set(
        two_save_projection.clauses.atom_is_match
    )
    finesse_prerequisite_cards = jnp.broadcast_to(
        lane_candidate_cards[:, :, 0][:, None, :],
        (_MAX_HISTORICAL_FOCUS_LANES, MAX_PLAYERS, _MAX_PLAY_PREREQUISITES),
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
    return CluePhysicalSemanticOpportunities(
        focus_identity_mask=lane_bits,
        set_opportunities=PhysicalPredicateSetOpportunities(
            set_valid=set_valid, clauses=clauses
        ),
        focus_card_id=focus_card_id.astype(jnp.int8),
        finesse_valid=finesse_valid,
        finesse_owner=jnp.where(
            finesse_valid, jnp.arange(MAX_PLAYERS, dtype=jnp.int8)[None, :], -1
        ),
        finesse_card_id=jnp.where(finesse_valid, finesse_cards, -1).astype(jnp.int8),
        finesse_prerequisite_count=jnp.where(
            finesse_valid, lane_prerequisite_count[:, None], 0
        ).astype(jnp.int8),
        finesse_prerequisite_card_ids=finesse_prerequisite_cards,
        finesse_prerequisite_identity_masks=finesse_prerequisite_masks,
        two_save_valid=two_save_valid,
        save_principle_valid=jnp.zeros(
            (_MAX_HISTORICAL_FOCUS_LANES, _PHYSICAL_SEMANTIC_VARIANT_COUNT),
            dtype=jnp.bool_,
        ),
    )


def compile_guarded_clue_license_opportunities(
    *,
    clue_semantics: CluePhysicalSemanticOpportunities,
    action_id: jnp.ndarray,
    save_principle_by_lane: jnp.ndarray,
) -> GuardedClueLicenseOpportunities:
    """Compile classifier rows that share guarded clue predicate sets.

    Each package asserts focused-clue Follow and retracts the base projected
    Violation in exactly the same physical worlds. A third contribution
    asserts Save Principle when the canonical non-copy conditions hold.

    Args:
        clue_semantics: Guarded meaning packages for one root clue.
        action_id: Canonical clue action owned by the root.
        save_principle_by_lane: Save Principle truth when the guarded package
            supplies the protective focused meaning.

    Returns:
        Fixed sparse classifier contributions using local physical-set handles.
    """

    row_axis = jnp.arange(GUARDED_CLUE_LICENSE_COUNT, dtype=jnp.int32)
    set_handle = row_axis // GUARDED_CLUE_LICENSE_ROWS_PER_SET
    contribution = row_axis % GUARDED_CLUE_LICENSE_ROWS_PER_SET
    lane = set_handle // _PHYSICAL_SEMANTIC_VARIANT_COUNT
    set_valid = clue_semantics.set_opportunities.set_valid[set_handle]
    save_row = contribution == 2
    valid = set_valid & (~save_row | save_principle_by_lane[lane])
    positive = contribution != 1
    return GuardedClueLicenseOpportunities(
        valid=valid,
        positive=positive,
        kind=jnp.where(
            contribution == 1,
            int(LicenseKind.VIOLATION),
            int(LicenseKind.FOLLOW),
        ).astype(jnp.uint8),
        action_id=jnp.where(valid, action_id, -1).astype(jnp.int8),
        classifier_id=jnp.where(
            valid,
            jnp.where(
                save_row,
                int(Classifier.SAVE_PRINCIPLE),
                int(Classifier.FOCUSED_CLUE),
            ),
            -1,
        ).astype(jnp.int8),
        physical_predicate_set_count=valid.astype(jnp.int32),
        physical_predicate_set_handle=(
            jnp.full(
                (GUARDED_CLUE_LICENSE_COUNT, MAX_HAND_SIZE),
                -1,
                dtype=jnp.int32,
            )
            .at[:, 0]
            .set(jnp.where(valid, set_handle, -1))
        ),
        physical_predicate_set_expected=jnp.ones(
            (GUARDED_CLUE_LICENSE_COUNT, MAX_HAND_SIZE),
            dtype=jnp.bool_,
        ),
    )
