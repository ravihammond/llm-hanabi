"""Own phase-independent Level-1 H-Group semantic predicates.

These pure predicates define Good Touch, Finesse uniqueness, copy evidence,
and Save Principle meaning independently of replay storage and solver traversal.
Inputs are observer-relative masks and fixed-shape rule facts; no function reads
archive truth or mutates solver state.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from ..replay.limits import MAX_CARDS, MAX_PLAYERS, NUM_IDENTITIES
from ..solver.limits import (
    MAX_PHYSICAL_PREDICATE_ATOMS,
    MAX_PHYSICAL_PREDICATE_CLAUSES,
)
from ..solver.physical_predicates import CanonicalSignedDNF, signed_dnf_truth

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1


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


class CanonicalFinesseUniquenessProjection(NamedTuple):
    """Signed uniqueness clauses and owner-relative outer-observer truth.

    Attributes:
        clauses: Signed physical uniqueness conditions indexed by owner candidate.
        eligible_owner_mask: Seats structurally eligible to own the Finesse response.
        possible_owner_mask: Eligible seats supported in at least one outer world.
        proven_owner_mask: Eligible seats supported in every outer world.
    """

    clauses: CanonicalSignedDNF
    eligible_owner_mask: jnp.ndarray
    possible_owner_mask: jnp.ndarray
    proven_owner_mask: jnp.ndarray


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
    candidate_possible = (candidate_domains[..., :, None] & identity_bits) != 0
    other_possible = (
        card_in_hand[..., :, None]
        & already_gotten_after_clue[..., :, None]
        & ((source_identity_domains[..., :, None] & identity_bits) != 0)
    )
    outer_domain_is_exact = (outer_identity_domains != 0) & (
        outer_identity_domains & (outer_identity_domains - jnp.uint32(1)) == 0
    )
    outer_proves_identity = outer_domain_is_exact[..., :, None] & (
        outer_identity_domains[..., :, None] == identity_bits
    )
    hidden_from_giver = card_owner == giver[..., None]
    unary_other_identity = hidden_from_giver[..., :, None] | (
        ~hidden_from_giver[..., :, None] & outer_proves_identity
    )
    card_axis = jnp.arange(MAX_CARDS, dtype=candidate_card_ids.dtype)
    distinct_card = candidate_card_ids[..., :, None] != card_axis
    candidate_valid = (candidate_card_ids >= 0) & (candidate_card_ids < MAX_CARDS)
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
    candidate_valid = (candidate_card_ids >= 0) & (candidate_card_ids < MAX_CARDS)
    outer_valid = (outer_hand_card_ids >= 0) & (outer_hand_card_ids < MAX_CARDS)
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
    entirely_useful = (candidate_identity_mask != 0) & (bad_identity_domains == 0)
    bad_touch_by_card = newly_touched & ~entirely_useful
    return (
        jnp.any(bad_touch_by_card, axis=-1),
        bad_touch_by_card,
        useful_domains,
        bad_identity_domains,
    )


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
    truth = signed_dnf_truth(clauses, outer_identity_domains)
    return CanonicalFinesseUniquenessProjection(
        clauses=clauses,
        eligible_owner_mask=eligible_owner_mask,
        possible_owner_mask=truth.clause_possible,
        proven_owner_mask=truth.clause_proven,
    )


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
