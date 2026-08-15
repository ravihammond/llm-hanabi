"""Own Play Connection prerequisite, Prompt, and Finesse construction.

This module owns ordered Prompt candidates, Finesse-owner selection, creation-
time Connection Obligation candidates, and public-play identity evidence. All
helpers preserve fixed Hanabi axes for JAX compilation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp
from flax import struct

from ...replay.limits import MAX_CARDS, MAX_HAND_SIZE, MAX_PLAYERS, NUM_IDENTITIES
from ...replay.preparation import PreparedReplayBoundary
from ...replay.projection import HSMEvaluationRequest
from ...replay.state import CardZone
from .identity import play_connection_identity
from .obligations import unresolved_finesse_owner_mask
from .schema import (
    CanonicalPlayConnectionProjection,
    HistoricalSemanticReplay,
    HistoricalSourceFacts,
    ObligationKind,
)

if TYPE_CHECKING:
    from ..clues.context import ActionLocalClueContext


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


def create_play_connections(
    *,
    source_boundary: jnp.ndarray,
    action_id: jnp.ndarray,
    focus_identity: jnp.ndarray,
    focus_card_id: jnp.ndarray,
    giver: jnp.ndarray,
    recipient: jnp.ndarray,
    num_players: jnp.ndarray,
    fireworks: jnp.ndarray,
    hand_card_ids: jnp.ndarray,
    card_in_hand: jnp.ndarray,
    card_owner: jnp.ndarray,
    card_slot: jnp.ndarray,
    already_gotten_by_card: jnp.ndarray,
    prompt_candidate_gotten_by_card: jnp.ndarray,
    prompt_identity_domains: jnp.ndarray,
    finesse_identity_domains: jnp.ndarray,
    blocked_finesse_owner: jnp.ndarray,
) -> CanonicalPlayConnectionProjection:
    """Create canonical Prompt/Finesse relationships for focused identities.

    Current candidates and accepted historical actions enter through this one
    owner. Every returned row receives its immutable relationship identity at
    creation, before classification, replay, solving, or reporting.

    Args:
        source_boundary: Scalar creation Replay Boundary.
        action_id: Scalar Canonical clue Action ID.
        focus_identity: Five candidate focused identities.
        focus_card_id: Matching focus Stable Card IDs.
        giver: Scalar clue-giver seat.
        recipient: Five-lane clue-recipient seats.
        num_players: Scalar roster size.
        fireworks: ``[5]`` public completed-rank counts.
        hand_card_ids: ``[MAX_PLAYERS, MAX_HAND_SIZE]`` Stable Cards.
        card_in_hand: ``[MAX_CARDS]`` public hand-zone mask.
        card_owner: ``[MAX_CARDS]`` public owner seats.
        card_slot: ``[MAX_CARDS]`` public hand slots.
        already_gotten_by_card: Effective gotten mask used for Finesse position.
        prompt_candidate_gotten_by_card: Literal gotten mask used by Prompt.
        prompt_identity_domains: Owner-visible Prompt identity domains.
        finesse_identity_domains: Outer-observer Finesse identity domains.
        blocked_finesse_owner: ``[MAX_PLAYERS]`` unresolved Finesse-owner mask.

    Returns:
        Five-lane canonical relationship projection. Prompt selection precedes
        Finesse selection; candidate and prerequisite axes are bounded by
        ``MAX_HAND_SIZE``, missing Stable Cards use ``-1``, and all hidden-card
        predicates consume observer domains rather than physical truth.
    """

    prompt = compile_prompt_connections(
        focus_identity=focus_identity,
        focus_card_id=focus_card_id,
        fireworks=fireworks,
        card_in_hand=card_in_hand,
        card_owner=card_owner,
        card_slot=card_slot,
        literal_gotten_by_card=prompt_candidate_gotten_by_card,
        prompt_identity_domains=prompt_identity_domains,
    )
    prerequisite_count = prompt.prerequisite_count
    prerequisite_needed = prompt.prerequisite_needed
    prerequisite_identities = prompt.prerequisite_identities
    candidate_card_ids = prompt.candidate_card_ids
    candidate_counts = prompt.candidate_counts
    prompt_owner_count = prompt.prompt_owner_count
    prompt_owner = prompt.prompt_owner
    prompt_found = prompt.prompt_found

    safe_hands = jnp.clip(hand_card_ids, 0, MAX_CARDS - 1)
    finesse_slot = select_finesse_position_slot(
        hand_card_ids >= 0,
        already_gotten_by_card[safe_hands],
    )
    finesse_card_by_owner = jnp.take_along_axis(
        hand_card_ids,
        jnp.clip(finesse_slot, 0, MAX_HAND_SIZE - 1)[:, None],
        axis=1,
    )[:, 0]
    safe_finesse_card = jnp.clip(finesse_card_by_owner, 0, MAX_CARDS - 1)
    qualifying_finesse_owner = finesse_qualifying_owner_mask(
        finesse_card_by_owner=finesse_card_by_owner[None, :],
        finesse_identity_mask_by_owner=(
            finesse_identity_domains[safe_finesse_card][None, :]
        ),
        prerequisite_identity=prerequisite_identities[:, 0],
        blocked_owner_mask=blocked_finesse_owner[None, :],
    )
    finesse_owner, finesse_established = select_finesse_owner(
        giver=giver,
        recipient=recipient,
        num_players=num_players,
        qualifying_owner_mask=qualifying_finesse_owner,
        prompt_candidate_exists=prompt_owner_count[:, 0] != 0,
    )
    finesse_card = finesse_card_by_owner[
        jnp.clip(finesse_owner, 0, MAX_PLAYERS - 1)
    ]
    prerequisite_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int16)
    finesse_found = (
        prerequisite_needed
        & (prerequisite_axis[None, :] == 0)
        & finesse_established[:, None]
    )
    candidate_slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8)
    candidate_card_ids = jnp.where(
        finesse_found[:, :, None] & (candidate_slot_axis[None, None, :] == 0),
        finesse_card[:, None, None],
        candidate_card_ids,
    )
    candidate_counts = jnp.where(
        finesse_found,
        jnp.asarray(1, dtype=jnp.int8),
        candidate_counts,
    )
    candidate_card_ids = jnp.where(
        candidate_slot_axis[None, None, :] < candidate_counts[:, :, None],
        candidate_card_ids,
        jnp.asarray(-1, dtype=jnp.int8),
    )
    prerequisite_card_ids = jnp.where(
        prerequisite_needed & (candidate_counts > 0),
        candidate_card_ids[:, :, 0],
        jnp.asarray(MAX_CARDS, dtype=jnp.int8),
    )
    found = prompt_found | finesse_found
    waiting_play = (prerequisite_count > 0) & jnp.all(
        ~prerequisite_needed | found,
        axis=1,
    )
    return CanonicalPlayConnectionProjection(
        relationship_id=play_connection_identity(
            source_boundary,
            action_id,
            focus_identity,
        ),
        prerequisite_count=prerequisite_count,
        prerequisite_identities=prerequisite_identities,
        candidate_card_ids=candidate_card_ids,
        candidate_counts=candidate_counts,
        prerequisite_card_ids=prerequisite_card_ids,
        prompt_owner_count=prompt_owner_count,
        prompt_owner=prompt_owner,
        finesse_card_by_owner=finesse_card_by_owner,
        finesse_owner=finesse_owner,
        finesse_found=finesse_found,
        waiting_play=waiting_play,
        prompt_connection=waiting_play & (prompt_owner_count[:, 0] == 1),
        finesse_connection=waiting_play & finesse_found[:, 0],
    )


def identity_lanes(
    identity_domain: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Expand a clue-compatible domain into five singleton identity lanes."""

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int16)
    identity_bits = jnp.left_shift(
        jnp.uint32(1), identity_axis.astype(jnp.uint32)
    )
    possible = (identity_domain & identity_bits) != 0
    identity_count = jnp.sum(possible, dtype=jnp.int8)
    identities = jnp.nonzero(possible, size=5, fill_value=0)[0].astype(jnp.int16)
    lane_valid = jnp.arange(5, dtype=jnp.int8) < identity_count
    identity_masks = jnp.where(
        lane_valid,
        jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32)),
        jnp.uint32(0),
    )
    return lane_valid, identities, identity_masks


def project_clue_play_connections(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    historical_replay: HistoricalSemanticReplay,
    clue: ActionLocalClueContext,
) -> tuple[CanonicalPlayConnectionProjection, jnp.ndarray]:
    """Project identity-lane connections from one action-local clue context."""

    archive = boundary.replay
    target = historical_replay.target
    owner_has_unresolved_finesse = unresolved_finesse_owner_mask(
        target.obligation_valid,
        target.obligation_kind,
        target.obligation_owner,
    )
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    transition = request.target_boundary.astype(jnp.int32)
    projection = create_play_connections(
        source_boundary=request.target_boundary,
        action_id=clue.action_id,
        focus_identity=identity_axis,
        focus_card_id=jnp.broadcast_to(clue.focus_card_id, identity_axis.shape),
        giver=clue.giver,
        recipient=jnp.broadcast_to(clue.recipient, identity_axis.shape),
        num_players=archive.num_players,
        fireworks=archive.fireworks[transition],
        hand_card_ids=archive.hand_card_ids[transition],
        card_in_hand=archive.card_zone[transition] == int(CardZone.HAND),
        card_owner=archive.card_owner_seat[transition],
        card_slot=archive.card_slot[transition],
        already_gotten_by_card=clue.already_gotten_by_card,
        prompt_candidate_gotten_by_card=archive.literal_gotten_before[transition],
        prompt_identity_domains=(
            boundary.actors.literal_owner_identity_domains[transition]
        ),
        finesse_identity_domains=clue.source_identity_domains,
        blocked_finesse_owner=owner_has_unresolved_finesse,
    )
    return projection, owner_has_unresolved_finesse


def materialize_historical_relationship_source(
    projection: CanonicalPlayConnectionProjection,
    *,
    clue_valid: jnp.ndarray,
    focus_card_id: jnp.ndarray,
    lane_valid: jnp.ndarray,
    identity_masks: jnp.ndarray,
    play_meaning: jnp.ndarray,
    good_touch: jnp.ndarray,
    focus_useful_domain: jnp.ndarray,
) -> HistoricalSourceFacts:
    """Attach one accepted clue's relationship facts to stable identities."""

    prerequisite_count = projection.prerequisite_count
    prompt_found = projection.prompt_owner_count == 1
    selected_owner = jnp.where(
        prompt_found,
        projection.prompt_owner,
        projection.finesse_owner[:, None],
    )
    prerequisite_kind = jnp.where(
        prompt_found,
        int(ObligationKind.PROMPT),
        int(ObligationKind.FINESSE),
    ).astype(jnp.uint8)
    prerequisite_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int16)
    prerequisite_valid = prerequisite_axis < prerequisite_count[:, None]
    bounded_candidate_count = jnp.where(
        prerequisite_valid,
        projection.candidate_counts,
        jnp.asarray(0, dtype=projection.candidate_counts.dtype),
    )
    candidate_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8)
    candidate_valid = (
        candidate_axis[None, None, :]
        < bounded_candidate_count[:, :, None]
    )
    return HistoricalSourceFacts(
        relationship_id=jnp.where(
            lane_valid,
            projection.relationship_id,
            jnp.int32(-1),
        ),
        active=clue_valid & lane_valid,
        play_established=clue_valid & lane_valid & play_meaning,
        good_touch_accepted=(
            clue_valid
            & lane_valid
            & good_touch
            & ((focus_useful_domain & identity_masks) != 0)
        ),
        focus_card_id=jnp.where(
            lane_valid,
            focus_card_id.astype(jnp.int8),
            jnp.int8(-1),
        ),
        focus_identity_mask=identity_masks,
        prerequisite_count=jnp.where(
            lane_valid,
            prerequisite_count,
            jnp.int16(0),
        ),
        prerequisite_identities=jnp.where(
            lane_valid[:, None] & prerequisite_valid,
            projection.prerequisite_identities,
            jnp.int16(-1),
        ),
        prerequisite_kinds=jnp.where(
            lane_valid[:, None] & prerequisite_valid,
            prerequisite_kind,
            jnp.uint8(0),
        ),
        prerequisite_owners=jnp.where(
            lane_valid[:, None] & prerequisite_valid,
            selected_owner,
            jnp.int8(-1),
        ),
        candidate_card_ids=jnp.where(
            lane_valid[:, None, None] & candidate_valid,
            projection.candidate_card_ids,
            jnp.int8(-1),
        ),
        candidate_counts=jnp.where(
            lane_valid[:, None],
            bounded_candidate_count,
            jnp.int8(0),
        ),
    )
