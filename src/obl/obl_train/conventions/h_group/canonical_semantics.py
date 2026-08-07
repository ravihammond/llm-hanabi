"""Canonical, phase-independent H-Group semantic predicates."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from .archive import ObserverReplayProjection
from .contract import (
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PHYSICAL_PREDICATE_ATOMS,
    MAX_PHYSICAL_PREDICATE_CLAUSES,
    MAX_PLAYERS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
    ObligationKind,
)
from .focused_clues import select_chop_slot

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_COPY_COUNTS_BY_COLOR_RANK = jnp.asarray(
    STANDARD_IDENTITY_COPY_COUNTS,
    dtype=jnp.int16,
).reshape(5, 5)


def canonical_gtp(
    clue_valid: jnp.ndarray,
    actual_bad_touch: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Classify Good Touch independently from focused-clue meaning.

    Args:
        clue_valid: Whether each candidate is an authority-valid clue.
        actual_bad_touch: Whether the clue touches any card badly under the
            observer-relative Good Touch predicates.

    Returns:
        A pair of Good Touch follow and violation masks.
    """

    return clue_valid & ~actual_bad_touch, clue_valid & actual_bad_touch


def canonical_gtp_identity_domain(
    candidate_identity_mask: jnp.ndarray,
    trash_identity_mask: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Partition card identities by future usefulness for Good Touch.

    Correlated duplicate and already-gotten predicates remain card-level facts;
    this identity partition deliberately depends only on reachability.

    Args:
        candidate_identity_mask: Observer-relative identities for each card.
        trash_identity_mask: Identities already played or permanently
            unreachable at the evaluated Replay Boundary.

    Returns:
        A pair containing useful-later and Trash identity domains.
    """

    useful_mask = useful_later_identity_mask(trash_identity_mask)
    return (
        candidate_identity_mask & useful_mask,
        candidate_identity_mask & trash_identity_mask,
)


class CanonicalFocusedSaveMeanings(NamedTuple):
    """Phase-independent focused Save meanings for one identity domain."""

    five_save: jnp.ndarray
    two_save: jnp.ndarray
    critical_save: jnp.ndarray


class CanonicalGTPDuplicateProjection(NamedTuple):
    """Observer-safe unary and correlated Good Touch duplicate facts.

    Attributes:
        unary_identity_mask: Duplicate identities established by the clue
            giver's own knowledge, packed per newly touched candidate card.
        correlated_valid: Valid unresolved two-card clauses, ending in
            candidate-slot, outer-observer-slot, and clue-identity axes.
        correlated_new_card_id: Newly touched Stable Card in each clause.
        correlated_gotten_card_id: Effectively gotten Stable Card in each
            clause.
        correlated_identity_mask: Singleton identity shared by both cards.
    """

    unary_identity_mask: jnp.ndarray
    correlated_valid: jnp.ndarray
    correlated_new_card_id: jnp.ndarray
    correlated_gotten_card_id: jnp.ndarray
    correlated_identity_mask: jnp.ndarray


class CanonicalSignedDNF(NamedTuple):
    """Fixed-shape disjunction of signed physical-identity clauses.

    ``atom_is_match=True`` means the referenced card must have an identity in
    ``atom_identity_mask``. ``False`` is the complementary EXCLUDE polarity:
    the card must have an identity outside that mask. Invalid atoms are padding
    and do not participate in their clause; invalid clauses do not participate
    in the disjunction.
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


class CanonicalFinesseUniquenessProjection(NamedTuple):
    """Signed uniqueness clauses and owner-relative outer-observer truth."""

    clauses: CanonicalSignedDNF
    eligible_owner_mask: jnp.ndarray
    possible_owner_mask: jnp.ndarray
    proven_owner_mask: jnp.ndarray


class CanonicalTwoSaveVisibleCopyProjection(NamedTuple):
    """Signed visible-copy clauses and their outer-observer truth."""

    clauses: CanonicalSignedDNF
    clause_possible: jnp.ndarray
    clause_proven: jnp.ndarray
    possible: jnp.ndarray
    proven: jnp.ndarray


def canonical_clue_identity_bits(
    clue_value: jnp.ndarray,
    clue_is_color: jnp.ndarray,
) -> jnp.ndarray:
    """Return the five singleton identities compatible with one clue.

    Args:
        clue_value: Zero-based color or rank named by the clue.
        clue_is_color: Whether ``clue_value`` names a color.

    Returns:
        Five singleton identity masks on a final clue-component axis.
    """

    component = jnp.arange(5, dtype=jnp.int32)
    safe_value = jnp.clip(clue_value, 0, 4).astype(jnp.int32)
    identity = jnp.where(
        clue_is_color[..., None],
        safe_value[..., None] * 5 + component,
        component * 5 + safe_value[..., None],
    )
    return jnp.left_shift(jnp.uint32(1), identity.astype(jnp.uint32))


def canonical_gtp_unary_duplicate_identity_masks(
    *,
    source_identity_domains: jnp.ndarray,
    outer_identity_domains: jnp.ndarray,
    card_in_hand: jnp.ndarray,
    card_owner: jnp.ndarray,
    already_gotten_after_clue: jnp.ndarray,
    candidate_card_ids: jnp.ndarray,
    giver: jnp.ndarray,
) -> jnp.ndarray:
    """Pack duplicate identities established by the historical giver.

    A giver treats a possible identity in their own hidden hand as duplicate
    knowledge. Cards in every other hand are visible to the giver, but a card
    hidden from the selected outer observer is not resolved from physical
    truth here; only an outer-singleton domain is packed as unary evidence.

    Args:
        source_identity_domains: Post-clue domains from the giver's knowledge,
            ending in the Stable Card axis.
        outer_identity_domains: Observer-legal domains for the selected outer
            observer, ending in the Stable Card axis.
        card_in_hand: In-hand mask on the Stable Card axis.
        card_owner: Owner seat on the Stable Card axis.
        already_gotten_after_clue: Literal and effective gotten state after
            applying this clue.
        candidate_card_ids: Newly touched candidate Stable Cards on a final
            candidate axis.
        giver: Historical clue-giver seat.

    Returns:
        A packed unary duplicate-identity mask per candidate card.
    """

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis)
    safe_candidates = jnp.clip(candidate_card_ids, 0, MAX_CARDS - 1)
    candidate_domains = jnp.take_along_axis(
        source_identity_domains,
        safe_candidates,
        axis=-1,
    )
    candidate_possible = (
        candidate_domains[..., :, None] & identity_bits
    ) != 0
    other_possible = (
        card_in_hand[..., :, None]
        & already_gotten_after_clue[..., :, None]
        & ((source_identity_domains[..., :, None] & identity_bits) != 0)
    )
    outer_domain_is_exact = (outer_identity_domains != 0) & (
        outer_identity_domains
        & (outer_identity_domains - jnp.uint32(1))
        == 0
    )
    outer_proves_identity = (
        outer_domain_is_exact[..., :, None]
        & (outer_identity_domains[..., :, None] == identity_bits)
    )
    hidden_from_giver = card_owner == giver[..., None]
    unary_other_identity = hidden_from_giver[..., :, None] | (
        ~hidden_from_giver[..., :, None] & outer_proves_identity
    )
    card_axis = jnp.arange(MAX_CARDS, dtype=candidate_card_ids.dtype)
    distinct_card = candidate_card_ids[..., :, None] != card_axis
    candidate_valid = (candidate_card_ids >= 0) & (
        candidate_card_ids < MAX_CARDS
    )
    unary_relation = (
        candidate_valid[..., :, None, None]
        & distinct_card[..., :, :, None]
        & candidate_possible[..., :, None, :]
        & other_possible[..., None, :, :]
        & unary_other_identity[..., None, :, :]
    )
    duplicate_by_identity = jnp.any(unary_relation, axis=-2)
    return jnp.bitwise_or.reduce(
        jnp.where(
            duplicate_by_identity,
            identity_bits,
            jnp.uint32(0),
        ),
        axis=-1,
    )


def canonical_gtp_duplicate_projection(
    *,
    source_identity_domains: jnp.ndarray,
    outer_identity_domains: jnp.ndarray,
    card_in_hand: jnp.ndarray,
    card_owner: jnp.ndarray,
    already_gotten_after_clue: jnp.ndarray,
    newly_touched_by_card: jnp.ndarray,
    candidate_card_ids: jnp.ndarray,
    outer_hand_card_ids: jnp.ndarray,
    clue_identity_bits: jnp.ndarray,
    giver: jnp.ndarray,
    outer_observer: jnp.ndarray,
) -> CanonicalGTPDuplicateProjection:
    """Project every Good Touch duplicate without using hidden truth.

    Unary identities cover the giver's hidden-hand knowledge and cards whose
    identity is already exact for the outer observer. The only remaining
    source-visible yet outer-hidden cards are in the outer observer's own
    hand, so correlated clauses use candidate-slot by outer-slot by
    clue-identity axes. Two cards newly touched by the same clue use Stable
    Card order to retain exactly one orientation.

    Args:
        source_identity_domains: Post-clue giver-relative domains by Stable
            Card.
        outer_identity_domains: Outer-observer domains by Stable Card.
        card_in_hand: In-hand mask by Stable Card.
        card_owner: Owner seat by Stable Card.
        already_gotten_after_clue: Literal and effective gotten state after
            applying the clue.
        newly_touched_by_card: Cards newly gotten by this clue.
        candidate_card_ids: Recipient Stable Cards on a final slot axis.
        outer_hand_card_ids: Outer observer's Stable Cards on a final slot
            axis at the source boundary.
        clue_identity_bits: Five clue-compatible singleton identity masks.
        giver: Historical clue-giver seat.
        outer_observer: Selected outer observer seat.

    Returns:
        Canonical unary identity masks and sparse correlated duplicate rows.
    """

    unary_identity_mask = canonical_gtp_unary_duplicate_identity_masks(
        source_identity_domains=source_identity_domains,
        outer_identity_domains=outer_identity_domains,
        card_in_hand=card_in_hand,
        card_owner=card_owner,
        already_gotten_after_clue=already_gotten_after_clue,
        candidate_card_ids=candidate_card_ids,
        giver=giver,
    )
    safe_candidates = jnp.clip(candidate_card_ids, 0, MAX_CARDS - 1)
    safe_outer_cards = jnp.clip(outer_hand_card_ids, 0, MAX_CARDS - 1)
    candidate_domains = jnp.take_along_axis(
        source_identity_domains,
        safe_candidates,
        axis=-1,
    )
    outer_source_domains = jnp.take_along_axis(
        source_identity_domains,
        safe_outer_cards,
        axis=-1,
    )
    outer_domains = jnp.take_along_axis(
        outer_identity_domains,
        safe_outer_cards,
        axis=-1,
    )
    candidate_new = jnp.take_along_axis(
        newly_touched_by_card,
        safe_candidates,
        axis=-1,
    )
    outer_new = jnp.take_along_axis(
        newly_touched_by_card,
        safe_outer_cards,
        axis=-1,
    )
    candidate_in_hand = jnp.take_along_axis(
        card_in_hand,
        safe_candidates,
        axis=-1,
    )
    outer_in_hand = jnp.take_along_axis(
        card_in_hand,
        safe_outer_cards,
        axis=-1,
    )
    outer_gotten = jnp.take_along_axis(
        already_gotten_after_clue,
        safe_outer_cards,
        axis=-1,
    )
    outer_domain_is_unresolved = (outer_domains != 0) & (
        outer_domains & (outer_domains - jnp.uint32(1)) != 0
    )
    candidate_valid = (candidate_card_ids >= 0) & (
        candidate_card_ids < MAX_CARDS
    )
    outer_valid = (outer_hand_card_ids >= 0) & (
        outer_hand_card_ids < MAX_CARDS
    )
    distinct_card = (
        candidate_card_ids[..., :, None] != outer_hand_card_ids[..., None, :]
    )
    canonical_orientation = ~outer_new[..., None, :] | (
        candidate_card_ids[..., :, None] < outer_hand_card_ids[..., None, :]
    )
    identity_bits = clue_identity_bits[..., None, None, :]
    correlated_valid = (
        (giver != outer_observer)[..., None, None, None]
        & candidate_valid[..., :, None, None]
        & outer_valid[..., None, :, None]
        & candidate_new[..., :, None, None]
        & candidate_in_hand[..., :, None, None]
        & outer_in_hand[..., None, :, None]
        & outer_gotten[..., None, :, None]
        & outer_domain_is_unresolved[..., None, :, None]
        & distinct_card[..., :, :, None]
        & canonical_orientation[..., :, :, None]
        & ((candidate_domains[..., :, None, None] & identity_bits) != 0)
        & ((outer_source_domains[..., None, :, None] & identity_bits) != 0)
    )
    correlated_shape = correlated_valid.shape
    return CanonicalGTPDuplicateProjection(
        unary_identity_mask=unary_identity_mask,
        correlated_valid=correlated_valid,
        correlated_new_card_id=jnp.broadcast_to(
            candidate_card_ids[..., :, None, None],
            correlated_shape,
        ),
        correlated_gotten_card_id=jnp.broadcast_to(
            outer_hand_card_ids[..., None, :, None],
            correlated_shape,
        ),
        correlated_identity_mask=jnp.broadcast_to(
            identity_bits,
            correlated_shape,
        ),
    )


def canonical_gtp_payload(
    *,
    candidate_identity_mask: jnp.ndarray,
    newly_touched: jnp.ndarray,
    duplicate_or_already_gotten_identity_mask: jnp.ndarray,
    trash_identity_mask: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Build the shared Good Touch facts for one clue projection.

    Args:
        candidate_identity_mask: Post-clue observer-relative identity domains,
            ending in a hand-slot axis.
        newly_touched: Cards newly gotten by this clue.
        duplicate_or_already_gotten_identity_mask: Identities already gotten
            on another in-hand card, packed per candidate card.
        trash_identity_mask: Identities already played or unreachable.

    Returns:
        ``(actual_bad_touch, bad_touch_by_card, useful_domains,
        bad_identity_domains)``. A newly touched card is Bad Touch when any
        remaining identity is Trash, its domain is empty, or the same identity
        is already gotten elsewhere. Useful domains exclude both kinds of Bad
        Touch; bad identity domains include Trash and duplicate identities.
    """

    reachable_domains, trash_domains = canonical_gtp_identity_domain(
        candidate_identity_mask,
        trash_identity_mask[..., None],
    )
    duplicate_domains = (
        candidate_identity_mask & duplicate_or_already_gotten_identity_mask
    )
    bad_identity_domains = trash_domains | duplicate_domains
    useful_domains = reachable_domains & ~duplicate_domains
    entirely_useful = (candidate_identity_mask != 0) & (
        bad_identity_domains == 0
    )
    bad_touch_by_card = newly_touched & ~entirely_useful
    return (
        jnp.any(bad_touch_by_card, axis=-1),
        bad_touch_by_card,
        useful_domains,
        bad_identity_domains,
    )


def canonical_duplicate_identity_masks(
    *,
    observer_identity_domains: jnp.ndarray,
    card_in_hand: jnp.ndarray,
    already_gotten_after_clue: jnp.ndarray,
    candidate_card_ids: jnp.ndarray,
) -> jnp.ndarray:
    """Return identities possibly gotten on another in-hand card.

    This is the conservative catalogue projection of the canonical duplicate
    relation. Inputs share arbitrary leading axes; their final axes are Stable
    Cards, except ``candidate_card_ids`` whose final axis enumerates the cards
    being classified.

    Args:
        observer_identity_domains: Source-observer identity domains by Stable
            Card ID.
        card_in_hand: Whether each Stable Card is currently in a hand.
        already_gotten_after_clue: Canonical gotten state after applying the
            candidate clue.
        candidate_card_ids: Stable Card IDs whose duplicate identity domains
            should be calculated.

    Returns:
        A packed possible-duplicate identity mask per candidate card.
    """

    possible_relation, _ = canonical_duplicate_identity_relations(
        observer_identity_domains=observer_identity_domains,
        card_in_hand=card_in_hand,
        already_gotten_after_clue=already_gotten_after_clue,
        candidate_card_ids=candidate_card_ids,
    )
    return _pack_duplicate_identity_relation(possible_relation)


def canonical_proven_duplicate_identity_masks(
    *,
    observer_identity_domains: jnp.ndarray,
    card_in_hand: jnp.ndarray,
    already_gotten_after_clue: jnp.ndarray,
    candidate_card_ids: jnp.ndarray,
) -> jnp.ndarray:
    """Return identities proven on another gotten in-hand Stable Card.

    Replay and recipient-facing notes use this existential projection so a
    symbolic possible duplicate does not become a universal historical error.
    Exact licensing may supply outer-visible physical domains to partition the
    candidate card instead.

    Args:
        observer_identity_domains: Source-observer identity domains by Stable
            Card ID.
        card_in_hand: Whether each Stable Card is currently in a hand.
        already_gotten_after_clue: Canonical gotten state after applying the
            candidate clue.
        candidate_card_ids: Stable Card IDs whose proven duplicate domains
            should be calculated.

    Returns:
        A packed proven-duplicate identity mask per candidate card.
    """

    _, proven_relation = canonical_duplicate_identity_relations(
        observer_identity_domains=observer_identity_domains,
        card_in_hand=card_in_hand,
        already_gotten_after_clue=already_gotten_after_clue,
        candidate_card_ids=candidate_card_ids,
    )
    return _pack_duplicate_identity_relation(proven_relation)


def canonical_duplicate_identity_relations(
    *,
    observer_identity_domains: jnp.ndarray,
    card_in_hand: jnp.ndarray,
    already_gotten_after_clue: jnp.ndarray,
    candidate_card_ids: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Build possible and proven duplicate relations without losing cards.

    Returns relation tensors ending in candidate-card, other-card, and
    identity axes. Keeping the Stable Card relation canonical lets catalogue,
    replay, exact licensing, and notes choose the projection appropriate to
    their observer without redefining duplication.

    Args:
        observer_identity_domains: Source-observer identity domains by Stable
            Card ID.
        card_in_hand: Whether each Stable Card is currently in a hand.
        already_gotten_after_clue: Canonical gotten state after applying the
            candidate clue.
        candidate_card_ids: Stable Card IDs whose pairwise duplicate relations
            should be retained.

    Returns:
        Possible and proven duplicate relation tensors.
    """

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis)
    gotten_identity_possible = (
        card_in_hand[..., :, None]
        & already_gotten_after_clue[..., :, None]
        & ((observer_identity_domains[..., :, None] & identity_bits) != 0)
    )
    domain_is_exact = (observer_identity_domains != 0) & (
        observer_identity_domains
        & (observer_identity_domains - jnp.uint32(1))
        == 0
    )
    card_axis = jnp.arange(MAX_CARDS, dtype=candidate_card_ids.dtype)
    distinct_card = (
        candidate_card_ids[..., :, None, None]
        != card_axis.reshape((1,) * candidate_card_ids.ndim + (MAX_CARDS, 1))
    )
    possible_relation = gotten_identity_possible[..., None, :, :] & distinct_card
    proven_relation = possible_relation & domain_is_exact[..., None, :, None]
    return possible_relation, proven_relation


def _pack_duplicate_identity_relation(relation: jnp.ndarray) -> jnp.ndarray:
    """Pack a candidate/other-card/identity relation into identity masks.

    Args:
        relation: Boolean relation ending in candidate-card, other-card, and
            identity axes.

    Returns:
        Identity masks ending in the candidate-card axis.
    """

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis)
    duplicate_by_identity = jnp.any(
        relation,
        axis=-2,
    )
    return jnp.bitwise_or.reduce(
        jnp.where(
            duplicate_by_identity,
            identity_bits,
            jnp.uint32(0),
        ),
        axis=-1,
    )


def canonical_signed_dnf_truth(
    clauses: CanonicalSignedDNF,
    outer_identity_domains: jnp.ndarray,
) -> CanonicalSignedDNFTruth:
    """Evaluate signed identity clauses without selecting hidden identities.

    MATCH atoms are possible when their mask overlaps the observer domain and
    proven when the nonempty domain is a subset of that mask. EXCLUDE atoms are
    possible when some domain identity lies outside the mask and proven when
    the nonempty domain is disjoint from it. Atoms conjoin within a clause;
    clauses disjoin. This helper intentionally owns polarity semantics for all
    canonical builders and does not depend on the executable program schema.

    Args:
        clauses: Fixed-shape signed DNF whose final axes are clause and atom.
        outer_identity_domains: Observer-relative domains on the final Stable
            Card axis.

    Returns:
        Per-clause and aggregate possible/proven truth.

    Raises:
        ValueError: If the DNF does not use the canonical fixed shape.
    """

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
        expanded_domains,
        safe_card_ids[..., None],
        axis=-1,
    )[..., 0]
    atom_reference_valid = (
        (clauses.atom_card_id >= 0)
        & (clauses.atom_card_id < MAX_CARDS)
        & (clauses.atom_identity_mask != 0)
    )
    domain_nonempty = atom_domains != 0
    inside_mask = atom_domains & clauses.atom_identity_mask
    outside_mask = atom_domains & ~clauses.atom_identity_mask
    match_possible = inside_mask != 0
    match_proven = domain_nonempty & (outside_mask == 0)
    exclude_possible = outside_mask != 0
    exclude_proven = domain_nonempty & (inside_mask == 0)
    signed_possible = atom_reference_valid & jnp.where(
        clauses.atom_is_match,
        match_possible,
        exclude_possible,
    )
    signed_proven = atom_reference_valid & jnp.where(
        clauses.atom_is_match,
        match_proven,
        exclude_proven,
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


def canonical_finesse_qualifying_owner_mask(
    *,
    finesse_card_by_owner: jnp.ndarray,
    finesse_identity_mask_by_owner: jnp.ndarray,
    prerequisite_identity: jnp.ndarray,
    blocked_owner_mask: jnp.ndarray,
) -> jnp.ndarray:
    """Qualify finesse-position owners from shared domains and obligations.

    Args:
        finesse_card_by_owner: Each owner's finesse-position Stable Card ID.
        finesse_identity_mask_by_owner: Observer-safe identity domain of each
            finesse-position card.
        prerequisite_identity: Required connector identity for each meaning.
        blocked_owner_mask: Owners who already have an unresolved Finesse.

    Returns:
        A mask of owners whose finesse-position card can be the connector.
    """

    prerequisite_bits = jnp.left_shift(
        jnp.uint32(1),
        prerequisite_identity.astype(jnp.uint32),
    )
    return (
        (finesse_card_by_owner >= 0)
        & ((finesse_identity_mask_by_owner & prerequisite_bits[..., None]) != 0)
        & ~blocked_owner_mask
    )


def canonical_prefer_exact_identity_candidates(
    candidate_match: jnp.ndarray,
    candidate_identity_domains: jnp.ndarray,
    required_identity_bits: jnp.ndarray,
) -> jnp.ndarray:
    """Prefer known-exact connectors over merely possible candidates.

    A surviving Prompt/Finesse obligation can make one candidate's owner
    domain an exact invisible clue. When that happens, another owner's broad
    domain that merely contains the connector must not fabricate ambiguous
    Prompt ownership. If no exact candidate exists, every observer-possible
    candidate remains available for the ordinary uniqueness check.

    Args:
        candidate_match: Eligible possible candidates on a final Stable Card
            axis.
        candidate_identity_domains: Owner-relative identity domains on the
            Stable Card axis.
        required_identity_bits: Required singleton masks aligned with every
            leading candidate axis.

    Returns:
        Candidate matches restricted to exact identities whenever any exact
        eligible connector exists for the same prerequisite.
    """

    exact_match = candidate_match & (
        candidate_identity_domains == required_identity_bits[..., None]
    )
    exact_candidate_exists = jnp.any(exact_match, axis=-1, keepdims=True)
    return jnp.where(exact_candidate_exists, exact_match, candidate_match)


def useful_later_identity_mask(trash_identity_mask: jnp.ndarray) -> jnp.ndarray:
    """Return identities that can still become useful without prior clue support.

    An identity remains useful based on physical reachability, not on whether
    the team has already clued every lower card in its suit. Duplicate and
    already-gotten checks are card-correlated predicates applied by callers.

    Args:
        trash_identity_mask: Identities already played or permanently
            unreachable at the evaluated Replay Boundary.

    Returns:
        The complement containing every identity that can still be played.
    """

    return jnp.bitwise_and(
        jnp.bitwise_not(trash_identity_mask),
        jnp.asarray(_FULL_IDENTITY_MASK, dtype=jnp.uint32),
    )


def canonical_trash_identity_mask(
    fireworks: jnp.ndarray,
    discard_counts: jnp.ndarray,
) -> jnp.ndarray:
    """Return identities that can no longer be played.

    In addition to ranks below each firework, every rank above an exhausted
    unplayed predecessor is permanently unreachable. Both inputs may carry
    arbitrary matching leading axes.

    Args:
        fireworks: Next playable rank for each color on a final axis of five.
        discard_counts: Public discarded-copy counts on a final identity axis.

    Returns:
        A packed identity bit mask for every leading batch element.
    """

    rank_axis = jnp.arange(5, dtype=jnp.int16)
    discarded_by_color_rank = discard_counts.astype(jnp.int16).reshape(
        discard_counts.shape[:-1] + (5, 5)
    )
    predecessor_exhausted = (
        discarded_by_color_rank >= _COPY_COUNTS_BY_COLOR_RANK
    ) & (rank_axis >= fireworks[..., :, None])
    exhausted_at_or_below = jnp.cumsum(
        predecessor_exhausted.astype(jnp.int8),
        axis=-1,
    )
    exhausted_below = exhausted_at_or_below - predecessor_exhausted.astype(jnp.int8)
    already_played = rank_axis < fireworks[..., :, None]
    trash_by_color_rank = already_played | (exhausted_below > 0)

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis)
    return jnp.bitwise_or.reduce(
        jnp.where(
            trash_by_color_rank.reshape(
                trash_by_color_rank.shape[:-2] + (NUM_IDENTITIES,)
            ),
            identity_bits,
            jnp.uint32(0),
        ),
        axis=-1,
    )


def known_duplicate_trash_identity_mask(
    archive: ObserverReplayProjection,
    boundary: jnp.ndarray,
    observer: jnp.ndarray,
    observer_hand_masks: jnp.ndarray,
    known_identity_masks_by_card: jnp.ndarray,
    already_gotten_by_card: jnp.ndarray,
) -> jnp.ndarray:
    """Return identities represented by two known, already-gotten copies.

    The observer's own hand remains symbolic while other hands use visible
    Physical Card Identities. Counting exact singleton masks preserves copy
    correlation without treating Candidate Identity Masks as probabilities.

    Args:
        archive: Observer Replay Projection containing current hand geometry.
        boundary: Replay Boundary whose hands and evidence are inspected.
        observer: Player whose own hand remains hidden.
        observer_hand_masks: Candidate Identity Masks for that hidden hand.
        known_identity_masks_by_card: Card-indexed identity masks from this
            observer's information perspective.
        already_gotten_by_card: Stable-Card-indexed gotten mask.

    Returns:
        Packed identities having at least two known gotten copies.
    """

    hands = archive.hand_card_ids[boundary]
    valid = hands >= 0
    safe_hands = jnp.clip(hands, 0, MAX_CARDS - 1)
    gotten = valid & already_gotten_by_card[safe_hands]
    visible_masks = known_identity_masks_by_card[safe_hands]
    player_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
    known_masks = jnp.where(
        player_axis[:, None] == observer,
        observer_hand_masks[None, :],
        visible_masks,
    )
    exact = (known_masks != 0) & ((known_masks & (known_masks - 1)) == 0)
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis)
    known_gotten_copies = jnp.sum(
        gotten[:, :, None]
        & exact[:, :, None]
        & (known_masks[:, :, None] == identity_bits[None, None, :]),
        axis=(0, 1),
        dtype=jnp.int8,
    )
    return jnp.bitwise_or.reduce(
        jnp.where(known_gotten_copies >= 2, identity_bits, jnp.uint32(0))
    )


def canonical_finesse_owner(
    *,
    giver: jnp.ndarray,
    recipient: jnp.ndarray,
    num_players: jnp.ndarray,
    qualifying_owner_mask: jnp.ndarray,
    prompt_candidate_exists: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Select the unique qualifying owner strictly between giver and recipient.

    Prompt candidates take precedence over a Finesse. The fixed player axis
    keeps this predicate JAX-safe for every supported topology while excluding
    padded seats, the giver, and the clue recipient.

    Args:
        giver: Player giving the clue.
        recipient: Player receiving the clue.
        num_players: Number of seats in the active topology.
        qualifying_owner_mask: Candidate owners on a final axis of
            ``MAX_PLAYERS``.
        prompt_candidate_exists: Whether any Prompt candidate exists for the
            same connector.

    Returns:
        The unique owner, or -1, and whether a Finesse was established.
    """

    player_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
    turn_distance = (
        player_axis - giver[..., None]
    ) % num_players.astype(jnp.int8)
    recipient_distance = (recipient - giver) % num_players.astype(jnp.int8)
    strictly_between = (
        (player_axis < num_players)
        & (turn_distance > 0)
        & (turn_distance < recipient_distance[..., None])
    )
    qualifying = qualifying_owner_mask & strictly_between
    established = (~prompt_candidate_exists) & (
        jnp.sum(qualifying, axis=-1, dtype=jnp.int8) == 1
    )
    owner = jnp.argmax(qualifying, axis=-1).astype(jnp.int8)
    return jnp.where(established, owner, -1).astype(jnp.int8), established


def canonical_hidden_source_finesse_uniqueness(
    *,
    giver: jnp.ndarray,
    recipient: jnp.ndarray,
    num_players: jnp.ndarray,
    finesse_card_by_owner: jnp.ndarray,
    blocked_owner_mask: jnp.ndarray,
    required_identity_mask: jnp.ndarray,
    prompt_candidate_exists: jnp.ndarray,
    outer_identity_domains: jnp.ndarray,
) -> CanonicalFinesseUniquenessProjection:
    """Build exact uniqueness clauses for a source-visible hidden Finesse.

    Every structurally eligible owner strictly between giver and recipient
    owns one clause. That clause MATCHes the required connector on the chosen
    owner's finesse-position card and EXCLUDEs it from every other eligible
    owner's card. Prompt precedence suppresses all clauses. The clause axis is
    aligned with player seats, so its possible/proven masks are owner masks.

    Args:
        giver: Historical clue-giver seat.
        recipient: Historical clue-recipient seat.
        num_players: Active player count.
        finesse_card_by_owner: Finesse-position Stable Card for each fixed
            player seat, or -1.
        blocked_owner_mask: Seats with an unresolved Finesse obligation.
        required_identity_mask: Singleton connector identity mask.
        prompt_candidate_exists: Whether Prompt precedence applies.
        outer_identity_domains: Outer-observer domains by Stable Card ID.

    Returns:
        Fixed signed clauses, structural eligibility, and possible/proven
        unique-owner masks.

    Raises:
        ValueError: If a fixed player or Stable Card axis has the wrong width.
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
    strictly_between = (
        (turn_distance > 0)
        & (turn_distance < recipient_distance[..., None])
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
    eligible_atom_owner = (
        eligible_owner_mask[..., atom_owner] & atom_has_owner
    )
    card_by_atom = finesse_card_by_owner[..., atom_owner]
    atom_valid = (
        clause_valid[..., :, None]
        & eligible_atom_owner[..., None, :]
    )
    atom_is_match = jnp.broadcast_to(
        player_axis[:, None] == atom_owner[None, :],
        atom_valid.shape,
    )
    clauses = CanonicalSignedDNF(
        clause_valid=clause_valid,
        atom_valid=atom_valid,
        atom_card_id=jnp.where(
            atom_valid,
            card_by_atom[..., None, :],
            -1,
        ).astype(jnp.int32),
        atom_identity_mask=jnp.where(
            atom_valid,
            required_identity_mask[..., None, None],
            jnp.uint32(0),
        ).astype(jnp.uint32),
        atom_is_match=atom_is_match,
    )
    truth = canonical_signed_dnf_truth(clauses, outer_identity_domains)
    return CanonicalFinesseUniquenessProjection(
        clauses=clauses,
        eligible_owner_mask=eligible_owner_mask,
        possible_owner_mask=truth.clause_possible,
        proven_owner_mask=truth.clause_proven,
    )


def canonical_two_save_eligible(
    visible_copy_count: jnp.ndarray,
    every_visible_copy_is_chop: jnp.ndarray,
) -> jnp.ndarray:
    """Apply ordinary and double-chop visible-copy 2-Save eligibility.

    Args:
        visible_copy_count: Number of copies visible to the clue giver.
        every_visible_copy_is_chop: Whether each such copy occupies chop.

    Returns:
        Whether the identity is eligible for an H-Group 2-Save.
    """

    return (visible_copy_count == 1) | (
        (visible_copy_count == 2) & every_visible_copy_is_chop
    )


def canonical_two_save_visible_copy_eligibility(
    matching_visible_copies: jnp.ndarray,
    visible_card_ids: jnp.ndarray,
    already_gotten: jnp.ndarray,
) -> jnp.ndarray:
    """Evaluate 2-Save copy eligibility from shared visible-hand geometry.

    ``matching_visible_copies`` may add identity or candidate axes between the
    leading Replay Boundary axes and the final player/hand-slot axes.

    Args:
        matching_visible_copies: Visible copies of each evaluated identity,
            ending in player and hand-slot axes.
        visible_card_ids: Stable Card IDs ending in the same player and
            hand-slot axes.
        already_gotten: Canonical gotten state aligned with
            ``visible_card_ids``.

    Returns:
        Whether each evaluated identity satisfies ordinary or double-chop
        2-Save visibility.
    """

    visible_chop_slot = select_chop_slot(visible_card_ids >= 0, already_gotten)
    visible_chop_card = jnp.take_along_axis(
        visible_card_ids,
        jnp.clip(visible_chop_slot, 0, MAX_HAND_SIZE - 1)[..., None],
        axis=-1,
    )[..., 0]
    visible_copy_is_chop = visible_card_ids == visible_chop_card[..., None]
    added_axes = matching_visible_copies.ndim - visible_card_ids.ndim
    expanded_chop_shape = (
        visible_copy_is_chop.shape[:-2]
        + (1,) * added_axes
        + visible_copy_is_chop.shape[-2:]
    )
    every_visible_copy_is_chop = jnp.all(
        ~matching_visible_copies
        | visible_copy_is_chop.reshape(expanded_chop_shape),
        axis=(-2, -1),
    )
    visible_copy_count = jnp.sum(
        matching_visible_copies,
        axis=(-2, -1),
    )
    return canonical_two_save_eligible(
        visible_copy_count,
        every_visible_copy_is_chop,
    )


def canonical_two_save_visible_copy_dnf(
    *,
    focus_card_id: jnp.ndarray,
    identity_mask: jnp.ndarray,
    giver_visible_card_ids: jnp.ndarray,
    giver_visible_is_chop: jnp.ndarray,
    outer_identity_domains: jnp.ndarray,
) -> CanonicalTwoSaveVisibleCopyProjection:
    """Build exact visible-copy clauses for one possible 2-Save identity.

    Clause zero encodes the ordinary case: the focus MATCHes the identity and
    every other giver-visible card EXCLUDEs it. Each remaining clause chooses
    one other visible chop, MATCHes both it and the focused chop, and EXCLUDEs
    every other visible card. Consequently a second off-chop copy and any third
    copy make the DNF false. The input is the canonical twenty-card view visible
    outside the giver's own hand, padded with -1 Stable Card IDs.

    Args:
        focus_card_id: Focused Stable Card ID.
        identity_mask: Singleton 2-Save identity mask.
        giver_visible_card_ids: Giver-visible Stable Cards on the fixed atom
            axis, padded with -1.
        giver_visible_is_chop: Chop geometry aligned with visible cards.
        outer_identity_domains: Outer-observer domains by Stable Card ID.

    Returns:
        Fixed signed clauses plus per-clause and aggregate possible/proven
        truth.

    Raises:
        ValueError: If a fixed visible-card or Stable Card axis has the wrong
            width.
    """

    expected_visible_shape = (MAX_PHYSICAL_PREDICATE_ATOMS,)
    if giver_visible_card_ids.shape[-1:] != expected_visible_shape:
        raise ValueError("visible cards must use the canonical atom axis")
    if giver_visible_is_chop.shape[-1:] != expected_visible_shape:
        raise ValueError("visible chop flags must use the canonical atom axis")
    if outer_identity_domains.shape[-1:] != (MAX_CARDS,):
        raise ValueError("outer identity domains must use the Stable Card axis")

    visible_valid = (
        (giver_visible_card_ids >= 0)
        & (giver_visible_card_ids < MAX_CARDS)
    )
    focus_atom = visible_valid & (
        giver_visible_card_ids == focus_card_id[..., None]
    )
    focus_visible_once = (
        jnp.sum(focus_atom, axis=-1, dtype=jnp.int8) == 1
    )
    focus_is_chop = jnp.any(focus_atom & giver_visible_is_chop, axis=-1)
    other_visible_chop = (
        visible_valid & giver_visible_is_chop & ~focus_atom
    )
    other_chop_count = jnp.sum(other_visible_chop, axis=-1, dtype=jnp.int8)
    other_chop_position = (
        jnp.cumsum(other_visible_chop.astype(jnp.int8), axis=-1) - 1
    )
    double_clause_axis = jnp.arange(
        MAX_PHYSICAL_PREDICATE_CLAUSES - 1,
        dtype=jnp.int8,
    )
    selected_other_chop = (
        other_visible_chop[..., None, :]
        & (
            other_chop_position[..., None, :]
            == double_clause_axis[:, None]
        )
    )
    double_clause_valid = (
        focus_visible_once[..., None]
        & focus_is_chop[..., None]
        & (other_chop_count <= MAX_PHYSICAL_PREDICATE_CLAUSES - 1)[..., None]
        & jnp.any(selected_other_chop, axis=-1)
    )
    clause_valid = jnp.concatenate(
        (focus_visible_once[..., None], double_clause_valid),
        axis=-1,
    )
    matched_atoms = jnp.concatenate(
        (
            focus_atom[..., None, :],
            focus_atom[..., None, :] | selected_other_chop,
        ),
        axis=-2,
    )
    atom_valid = clause_valid[..., :, None] & visible_valid[..., None, :]
    clauses = CanonicalSignedDNF(
        clause_valid=clause_valid,
        atom_valid=atom_valid,
        atom_card_id=jnp.where(
            atom_valid,
            giver_visible_card_ids[..., None, :],
            -1,
        ).astype(jnp.int32),
        atom_identity_mask=jnp.where(
            atom_valid,
            identity_mask[..., None, None],
            jnp.uint32(0),
        ).astype(jnp.uint32),
        atom_is_match=matched_atoms,
    )
    truth = canonical_signed_dnf_truth(clauses, outer_identity_domains)
    return CanonicalTwoSaveVisibleCopyProjection(
        clauses=clauses,
        clause_possible=truth.clause_possible,
        clause_proven=truth.clause_proven,
        possible=truth.possible,
        proven=truth.proven,
    )


def canonical_focused_save_meanings(
    *,
    focus_on_chop: jnp.ndarray,
    clue_is_color: jnp.ndarray,
    clue_value: jnp.ndarray,
    focus_rank: jnp.ndarray,
    focus_ready: jnp.ndarray,
    focus_critical: jnp.ndarray,
    focus_trash: jnp.ndarray,
    focus_firework_rank: jnp.ndarray,
    two_save_visible_copy_eligible: jnp.ndarray,
    clue_matches_focus: jnp.ndarray,
) -> CanonicalFocusedSaveMeanings:
    """Classify 5-, 2-, and Critical-Save meanings once for every phase.

    A permanently unreachable identity is Trash rather than a Save target.
    The caller supplies the canonical visible-copy 2-Save predicate because
    that calculation retains correlated hand geometry; all remaining Save
    conditions live here so catalogue, replay, and exact licensing cannot
    drift apart.

    Args:
        focus_on_chop: Whether the focused card is the recipient's chop.
        clue_is_color: Whether the source clue names a color.
        clue_value: Zero-based color or rank named by the source clue.
        focus_rank: Zero-based rank of each evaluated focus identity.
        focus_ready: Whether each evaluated identity is immediately playable.
        focus_critical: Whether only one copy of each identity remains.
        focus_trash: Whether each identity is played or unreachable.
        focus_firework_rank: Current firework rank for each identity's color.
        two_save_visible_copy_eligible: Shared ordinary/double-chop 2-Save
            visible-copy eligibility.
        clue_matches_focus: Whether the clue matches each evaluated identity.

    Returns:
        Canonical focused 5-Save, 2-Save, and Critical-Save predicates.
    """

    save_eligible = focus_on_chop & ~focus_trash
    rank_clue = ~clue_is_color
    five_save = (
        save_eligible
        & rank_clue
        & (clue_value == 4)
        & (focus_rank == 4)
        & ~focus_ready
    )
    two_save = (
        save_eligible
        & rank_clue
        & (clue_value == 1)
        & (focus_rank == 1)
        & ~focus_critical
        & (focus_firework_rank < 1)
        & two_save_visible_copy_eligible
    )
    critical_save = (
        save_eligible
        & focus_critical
        & (focus_rank != 4)
        & ~focus_ready
        & clue_matches_focus
    )
    return CanonicalFocusedSaveMeanings(
        five_save=five_save,
        two_save=two_save,
        critical_save=critical_save,
    )


def canonical_visible_copy_matches(
    *,
    visible_to_giver: jnp.ndarray,
    visible_identity_domains: jnp.ndarray,
    visible_card_ids: jnp.ndarray,
    identity_bits: jnp.ndarray,
    focus_card_id: jnp.ndarray,
    focus_can_be_identity: jnp.ndarray,
) -> jnp.ndarray:
    """Match giver-visible copies without choosing an ambiguous identity.

    Inputs may add arbitrary predicate axes before the final player/hand axes;
    callers explicitly broadcast source or identity axes. The focused card is
    allowed to remain a guarded identity possibility for an outer observer who
    cannot see the source actor's historically visible card.

    Args:
        visible_to_giver: Cards visible to the clue giver.
        visible_identity_domains: Observer-safe domains for visible cards.
        visible_card_ids: Stable Card IDs ending in player and hand-slot axes.
        identity_bits: Singleton identity predicates to match.
        focus_card_id: Focused Stable Card ID for each predicate.
        focus_can_be_identity: Whether the focus domain admits each predicate.

    Returns:
        Cards that are exact visible copies or guarded focused-copy matches.
    """

    exact_match = visible_identity_domains == identity_bits[..., None, None]
    guarded_focus_match = (
        (visible_card_ids == focus_card_id[..., None, None])
        & focus_can_be_identity[..., None, None]
    )
    return visible_to_giver & (exact_match | guarded_focus_match)


def canonical_save_principle(
    *,
    clue_valid: jnp.ndarray,
    focus_on_chop: jnp.ndarray,
    focus_newly_gotten: jnp.ndarray,
    focus_bad_touch: jnp.ndarray,
    focus_already_gotten: jnp.ndarray,
    focus_known_trash: jnp.ndarray,
    recipient_has_known_trash: jnp.ndarray,
    protective_meaning: jnp.ndarray,
) -> jnp.ndarray:
    """Classify the H-Group Save Principle with one phase-independent rule.

    Args:
        clue_valid: Whether each candidate is an authority-valid clue.
        focus_on_chop: Whether the clue focuses the recipient's chop.
        focus_newly_gotten: Whether the focus becomes gotten by this clue.
        focus_bad_touch: Whether the focus itself is Bad Touch.
        focus_already_gotten: Whether the focus was already effectively gotten.
        focus_known_trash: Whether the recipient knows the focus is Trash.
        recipient_has_known_trash: Whether another known-Trash discard is
            available to the recipient.
        protective_meaning: Whether Play or Save semantics protect the focus.

    Returns:
        Whether the clue establishes Save Principle follow evidence.
    """

    return (
        clue_valid
        & focus_on_chop
        & focus_newly_gotten
        & ~focus_bad_touch
        & ~focus_already_gotten
        & ~focus_known_trash
        & ~recipient_has_known_trash
        & protective_meaning
    )


def canonical_already_gotten(
    literal_gotten_by_card: jnp.ndarray,
    *,
    obligation_valid: jnp.ndarray,
    obligation_kind: jnp.ndarray,
    obligation_candidate_card_ids: jnp.ndarray,
    obligation_current_candidate_index: jnp.ndarray,
) -> jnp.ndarray:
    """Combine literal clues with surviving Prompt/Finesse obligations.

    Each active obligation contributes only its current candidate. Prompt
    alternatives that have not become current remain hypotheses rather than
    additional gotten cards. Inputs may carry arbitrary matching leading axes.

    Args:
        literal_gotten_by_card: Literal clue-touch mask on a final card axis.
        obligation_valid: Validity mask on a final obligation axis.
        obligation_kind: :class:`ObligationKind` values for those rows.
        obligation_candidate_card_ids: Candidate Stable Card IDs with final
            obligation and hand-slot axes.
        obligation_current_candidate_index: Current slot for each obligation.

    Returns:
        The canonical effectively-gotten mask on the Stable Card axis.
    """

    safe_candidate_index = jnp.clip(
        obligation_current_candidate_index,
        0,
        MAX_HAND_SIZE - 1,
    )
    current_candidate = jnp.take_along_axis(
        obligation_candidate_card_ids,
        safe_candidate_index[..., None],
        axis=-1,
    )[..., 0]
    supported_kind = (
        obligation_kind == int(ObligationKind.PROMPT)
    ) | (obligation_kind == int(ObligationKind.FINESSE))
    active_candidate = obligation_valid & supported_kind & (current_candidate >= 0)
    card_axis = jnp.arange(MAX_CARDS, dtype=current_candidate.dtype)
    obligated = jnp.any(
        active_candidate[..., :, None]
        & (current_candidate[..., :, None] == card_axis),
        axis=-2,
    )
    return literal_gotten_by_card | obligated


def canonical_successful_play_identity_outcome(
    successful_play: jnp.ndarray,
    candidate_identity_domain: jnp.ndarray,
    expected_identity: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return the identity outcomes proved by a successful public play.

    A nonempty subset of the expected singleton proves a match. A disjoint
    domain proves a nonmatch. A domain that overlaps both the expected
    identity and another identity proves neither outcome, so callers retain
    the unresolved observer-relative guard.

    Args:
        successful_play: Whether each candidate was played successfully.
        candidate_identity_domain: Observer-legal identity evidence for each
            played candidate.
        expected_identity: Required singleton Physical Card Identity index.

    Returns:
        A pair containing proved-match and proved-nonmatch masks.
    """

    expected_bit = jnp.left_shift(
        jnp.uint32(1),
        jnp.clip(
            expected_identity,
            0,
            NUM_IDENTITIES - 1,
        ).astype(jnp.uint32),
    )
    nonempty = candidate_identity_domain != 0
    proved_match = (
        successful_play
        & nonempty
        & ((candidate_identity_domain & ~expected_bit) == 0)
    )
    proved_nonmatch = (
        successful_play
        & nonempty
        & ((candidate_identity_domain & expected_bit) == 0)
    )
    return proved_match, proved_nonmatch
