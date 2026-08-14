"""Compile exact Play Connection and live response-state semantics.

This module owns ordered Prompt candidates, Finesse-owner selection, live
Connection Obligation candidates, effective-gotten membership, and public-play
identity evidence. All helpers preserve fixed Hanabi axes for JAX compilation.
"""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from ...replay.limits import MAX_CARDS, MAX_HAND_SIZE, MAX_PLAYERS, NUM_IDENTITIES
from .state import ObligationKind


@struct.dataclass
class PromptConnectionPlan:
    """Action-local prerequisite geometry and Prompt candidates.

    Every field has a leading focus-identity axis. Prerequisite fields add a
    fixed ``MAX_HAND_SIZE`` axis, and ``candidate_card_ids`` adds a final
    fixed candidate axis in visible left-to-right order. Structurally unused
    candidate entries contain ``-1``.

    Attributes:
        prerequisite_count: Number of lower same-color plays still required.
        prerequisite_identities: Ordered required Physical Card Identities.
        prerequisite_needed: Structurally active ordered prerequisite rows.
        candidate_card_ids: Candidate Stable Card IDs in left-to-right order.
        candidate_counts: Number of candidates for each prerequisite.
        prompt_owner_count: Number of supported owners for each prerequisite.
        prompt_owner: Unique owner when ``prompt_owner_count`` is one.
        prompt_found: Whether each prerequisite has one supported owner.
    """

    prerequisite_count: jnp.ndarray
    prerequisite_identities: jnp.ndarray
    prerequisite_needed: jnp.ndarray
    candidate_card_ids: jnp.ndarray
    candidate_counts: jnp.ndarray
    prompt_owner_count: jnp.ndarray
    prompt_owner: jnp.ndarray
    prompt_found: jnp.ndarray


def select_finesse_position_slot(
    card_valid: jnp.ndarray,
    already_gotten: jnp.ndarray,
) -> jnp.ndarray:
    """Select the newest valid card that has not already been gotten.

    Args:
        card_valid: Whether each corresponding hand slot contains a card.
        already_gotten: Whether each card has a literal clue or a surviving
            Prompt/Finesse obligation.

    Returns:
        The finesse-position slot, or negative one when no candidate remains.
    """

    slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    return jnp.max(jnp.where(card_valid & ~already_gotten, slot_axis, -1), axis=-1)


def finesse_qualifying_owner_mask(
    *,
    finesse_card_by_owner: jnp.ndarray,
    finesse_identity_mask_by_owner: jnp.ndarray,
    prerequisite_identity: jnp.ndarray,
    blocked_owner_mask: jnp.ndarray,
) -> jnp.ndarray:
    """Qualify exact Finesse-position owners for one prerequisite.

    Args:
        finesse_card_by_owner: Finesse-position Stable Card IDs on a final
            ``MAX_PLAYERS`` owner axis.
        finesse_identity_mask_by_owner: Observer-legal Candidate Identity
            Masks with the same owner axis and broadcast-compatible leading
            axes.
        prerequisite_identity: Required connector identity on the shared
            leading axes, without an owner axis.
        blocked_owner_mask: Owners with an unresolved Finesse already, using
            the same shape as ``finesse_card_by_owner``.

    Returns:
        A Boolean mask with the broadcast leading axes and final owner axis.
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


def select_finesse_owner(
    *,
    giver: jnp.ndarray,
    recipient: jnp.ndarray,
    num_players: jnp.ndarray,
    qualifying_owner_mask: jnp.ndarray,
    prompt_candidate_exists: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Select the unique intervening owner after applying Prompt precedence.

    Args:
        giver: Clue giver seat.
        recipient: Clue recipient seat.
        num_players: Number of active seats.
        qualifying_owner_mask: Candidate Finesse owners on a final
            ``MAX_PLAYERS`` axis; leading axes identify prerequisite meanings.
        prompt_candidate_exists: Whether Prompt already owns each prerequisite,
            with the same leading axes and no owner axis.

    Returns:
        A pair containing the selected owner (or ``-1``) and the established
        mask, both on the prerequisite leading axes.
    """

    player_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
    turn_distance = (player_axis - giver[..., None]) % num_players.astype(jnp.int8)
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


def effective_gotten(
    literal_gotten_by_card: jnp.ndarray,
    *,
    obligation_valid: jnp.ndarray,
    obligation_kind: jnp.ndarray,
    obligation_candidate_card_ids: jnp.ndarray,
    obligation_current_candidate_index: jnp.ndarray,
) -> jnp.ndarray:
    """Combine literal clues with each surviving obligation's live candidate.

    Args:
        literal_gotten_by_card: Literal clue-touch membership on a final Stable
            Card axis.
        obligation_valid: Surviving rows on a final obligation axis.
        obligation_kind: Prompt/Finesse kind on the obligation axis.
        obligation_candidate_card_ids: Ordered Stable Card IDs with final
            obligation and ``MAX_HAND_SIZE`` candidate axes.
        obligation_current_candidate_index: Live candidate index on the
            obligation axis. Inputs may carry matching leading axes.

    Returns:
        Effective-gotten membership on the final Stable Card axis.
    """

    current_candidate = current_obligation_candidate_card_ids(
        obligation_valid=obligation_valid,
        obligation_candidate_card_ids=obligation_candidate_card_ids,
        obligation_current_candidate_index=obligation_current_candidate_index,
    )
    supported_kind = (obligation_kind == int(ObligationKind.PROMPT)) | (
        obligation_kind == int(ObligationKind.FINESSE)
    )
    active_candidate = supported_kind & (current_candidate >= 0)
    card_axis = jnp.arange(MAX_CARDS, dtype=current_candidate.dtype)
    obligated = jnp.any(
        active_candidate[..., :, None] & (current_candidate[..., :, None] == card_axis),
        axis=-2,
    )
    return literal_gotten_by_card | obligated


def successful_play_identity_outcome(
    successful_play: jnp.ndarray,
    candidate_identity_domain: jnp.ndarray,
    expected_identity: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return exact match/nonmatch evidence from a successful public play.

    Inputs may carry arbitrary broadcast-compatible axes. A nonempty domain
    contained by the expected singleton proves a match, while a disjoint
    domain proves a nonmatch. A domain overlapping the singleton and another
    identity proves neither outcome.

    Args:
        successful_play: Whether each candidate played successfully.
        candidate_identity_domain: Observer-legal post-play Candidate Identity
            Mask aligned with ``successful_play``.
        expected_identity: Required singleton Physical Card Identity index,
            broadcast-compatible with the candidate axes.

    Returns:
        A pair of proven-match and proven-nonmatch masks with the broadcast
        input shape.
    """

    expected_bit = jnp.left_shift(
        jnp.uint32(1),
        jnp.clip(expected_identity, 0, NUM_IDENTITIES - 1).astype(jnp.uint32),
    )
    nonempty = candidate_identity_domain != 0
    proved_match = (
        successful_play & nonempty & ((candidate_identity_domain & ~expected_bit) == 0)
    )
    proved_nonmatch = (
        successful_play & nonempty & ((candidate_identity_domain & expected_bit) == 0)
    )
    return proved_match, proved_nonmatch


def current_obligation_candidate_card_ids(
    *,
    obligation_valid: jnp.ndarray,
    obligation_candidate_card_ids: jnp.ndarray,
    obligation_current_candidate_index: jnp.ndarray,
) -> jnp.ndarray:
    """Return each surviving Connection Obligation's live Stable Card ID.

    Args:
        obligation_valid: Surviving rows on a final obligation axis.
        obligation_candidate_card_ids: Ordered Stable Card IDs with final
            obligation and ``MAX_HAND_SIZE`` candidate axes.
        obligation_current_candidate_index: Live candidate index on the final
            obligation axis. Inputs may carry matching leading axes.

    Returns:
        Stable Card IDs on the obligation axis, with ``-1`` for invalid rows or
        structurally absent candidates.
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
    return jnp.where(
        obligation_valid & (current_candidate >= 0),
        current_candidate,
        jnp.asarray(-1, dtype=current_candidate.dtype),
    )


def _prefer_exact_identity_candidates(
    candidate_match: jnp.ndarray,
    candidate_identity_domains: jnp.ndarray,
    required_identity_bits: jnp.ndarray,
) -> jnp.ndarray:
    """Prefer exact invisible-clue candidates over broad possible domains.

    The final axis of ``candidate_match`` and ``candidate_identity_domains``
    identifies Stable Card IDs. ``required_identity_bits`` supplies one
    singleton identity mask for every leading prerequisite row. When any
    eligible card has that exact domain, broad domains for the same row are
    excluded; otherwise the original possible-domain matches are preserved.

    Args:
        candidate_match: Eligible candidates with a final Stable Card axis.
        candidate_identity_domains: Identity masks on the Stable Card axis.
        required_identity_bits: Singleton masks aligned with every leading
            prerequisite axis.

    Returns:
        Candidate matches with the same shape as ``candidate_match``.
    """

    exact_match = candidate_match & (
        candidate_identity_domains == required_identity_bits[..., None]
    )
    return jnp.where(
        jnp.any(exact_match, axis=-1, keepdims=True),
        exact_match,
        candidate_match,
    )


def compile_prompt_connections(
    *,
    focus_identity: jnp.ndarray,
    focus_card_id: jnp.ndarray,
    fireworks: jnp.ndarray,
    card_in_hand: jnp.ndarray,
    card_owner: jnp.ndarray,
    card_slot: jnp.ndarray,
    literal_gotten_by_card: jnp.ndarray,
    prompt_identity_domains: jnp.ndarray,
) -> PromptConnectionPlan:
    """Compile ordered Play prerequisites and exact Prompt ownership.

    A Prompt prerequisite is supported only when at least one already-gotten,
    in-hand card can have the required identity. All candidates for one owner
    are retained in left-to-right hand order. Exactly one supported owner is
    required; zero owners fails the prerequisite and multiple owners remain
    ambiguous without a hidden-truth or ranking tie-breaker.

    Args:
        focus_identity: Candidate focused identities on one leading axis.
        focus_card_id: Focused Stable Card ID aligned with ``focus_identity``.
        fireworks: Next playable rank by color.
        card_in_hand: In-hand membership by Stable Card ID.
        card_owner: Current owner by Stable Card ID.
        card_slot: Current HSM Hand Slot by Stable Card ID.
        literal_gotten_by_card: Literal clue-touch membership by card. Deferred
            effective-gotten state must not establish Prompt ownership.
        prompt_identity_domains: Owner-relative identity domains by card.

    Returns:
        Fixed-shape connection geometry and Prompt ownership facts.
    """

    prerequisite_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int16)
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int16)
    owner_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
    focus_color = focus_identity // 5
    focus_rank = focus_identity % 5
    playable_rank = fireworks[focus_color].astype(jnp.int16)
    prerequisite_count = jnp.maximum(
        focus_rank.astype(jnp.int16) - playable_rank,
        0,
    )
    prerequisite_needed = prerequisite_axis[None, :] < prerequisite_count[:, None]
    prerequisite_identities = (
        focus_color[:, None].astype(jnp.int16) * 5
        + playable_rank[:, None]
        + prerequisite_axis[None, :]
    )
    prerequisite_bits = jnp.left_shift(
        jnp.uint32(1),
        jnp.clip(
            prerequisite_identities,
            0,
            NUM_IDENTITIES - 1,
        ).astype(jnp.uint32),
    )
    candidate_match = (
        prerequisite_needed[:, :, None]
        & literal_gotten_by_card[None, None, :]
        & card_in_hand[None, None, :]
        & (card_owner[None, None, :] >= 0)
        & (prompt_identity_domains[None, None, :] & prerequisite_bits[:, :, None] != 0)
        & (card_axis[None, None, :] != focus_card_id[:, None, None])
    )
    candidate_match = _prefer_exact_identity_candidates(
        candidate_match,
        prompt_identity_domains,
        prerequisite_bits,
    )
    prompt_owner_has_candidate = jnp.any(
        candidate_match[:, :, None, :]
        & (card_owner[None, None, None, :] == owner_axis[None, None, :, None]),
        axis=3,
    )
    prompt_owner_count = jnp.sum(
        prompt_owner_has_candidate,
        axis=2,
        dtype=jnp.int8,
    )
    prompt_owner = jnp.argmax(prompt_owner_has_candidate, axis=2).astype(jnp.int8)
    prompt_found = prompt_owner_count == 1
    selected_candidate = (
        candidate_match
        & prompt_found[:, :, None]
        & (card_owner[None, None, :] == prompt_owner[:, :, None])
    )
    # HSM slot zero is the oldest/rightmost card, so descending slot order is
    # the owner's visible left-to-right candidate order.
    candidate_sort_key = jnp.where(
        selected_candidate,
        MAX_HAND_SIZE - 1 - card_slot[None, None, :],
        MAX_HAND_SIZE + card_axis[None, None, :],
    )
    candidate_card_ids = jnp.argsort(candidate_sort_key, axis=2)[
        :, :, :MAX_HAND_SIZE
    ].astype(jnp.int8)
    candidate_counts = jnp.sum(selected_candidate, axis=2, dtype=jnp.int8)
    candidate_card_ids = jnp.where(
        jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8)[None, None, :]
        < candidate_counts[:, :, None],
        candidate_card_ids,
        jnp.asarray(-1, dtype=jnp.int8),
    )
    return PromptConnectionPlan(
        prerequisite_count=prerequisite_count,
        prerequisite_identities=prerequisite_identities,
        prerequisite_needed=prerequisite_needed,
        candidate_card_ids=candidate_card_ids,
        candidate_counts=candidate_counts,
        prompt_owner_count=prompt_owner_count,
        prompt_owner=prompt_owner,
        prompt_found=prompt_found,
    )
