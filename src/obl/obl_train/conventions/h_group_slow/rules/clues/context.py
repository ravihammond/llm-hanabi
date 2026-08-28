"""Prepare one observer-relative action-local clue context."""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from ...replay.hand_geometry import select_chop_slot, select_focus_slot
from ...replay.limits import MAX_CARDS, MAX_HAND_SIZE, MAX_PLAYERS, NUM_IDENTITIES
from ...replay.preparation import PreparedReplayBoundary
from ...replay.projection import ObserverReplayProjection
from ...replay.state import ActionKind, CardZone
from .focused_saves import (
    clue_identity_mask,
    focused_save_meanings,
    two_save_visible_copy_eligibility,
    visible_copy_matches,
)

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1


def _apply_effective_identity_restrictions(
    effective_identity_domains: jnp.ndarray,
    observer_identity_domains: jnp.ndarray,
) -> jnp.ndarray:
    """Intersect relationship restrictions with observer-legal domains."""

    return jnp.where(
        effective_identity_domains != 0,
        effective_identity_domains & observer_identity_domains,
        observer_identity_domains,
    )


@struct.dataclass
class ActionLocalClueContext:
    """Complete literal, physical, and focused-meaning input for one clue.

    The leading dimensions, if any, identify independent clue actions. The
    final hand, card, player, and identity axes retain their canonical fixed
    widths. Current candidates and accepted historical actions construct this
    same value; only their action, actor, and pre-action Replay Boundary differ.

    Attributes:
        valid: Whether the clue action is structurally active.
        source_boundary: Pre-action Replay Boundary supplying literal evidence.
        action_id: Canonical Action ID of the clue.
        giver: Seat ID of the clue giver.
        recipient: Seat ID of the clue recipient.
        clue_value: Zero-based color or rank component named by the clue.
        clue_is_color: Whether the clue names color rather than rank.
        clue_identity_mask: Candidate Identity Mask named by the clue.
        hand_card_ids: Recipient Stable Card IDs on the HSM Hand Slot axis.
        hand_valid: Valid recipient HSM Hand Slots.
        safe_hand_card_ids: Clipped Stable Card IDs for indexed operations.
        hand_identity_domains: Giver-visible identity domains for the hand.
        touched: Slot-local literal clue touches.
        touched_by_card: Literal clue touches on the Stable Card axis.
        already_gotten: Pre-clue effective gotten state by recipient slot.
        already_gotten_by_card: Pre-clue effective gotten state by Stable Card.
        newly_touched: Recipient slots newly gotten by this clue.
        focus_slot: Focused HSM Hand Slot, or the invalid sentinel.
        focus_card_id: Focused Stable Card ID, or the invalid sentinel.
        safe_focus_card_id: Clipped focus ID for indexed operations.
        source_focus_identity_domain: Giver-relative pre-clue focus domain.
        outer_focus_identity_domain: Outer-observer pre-clue focus domain.
        source_focus_post_clue_identity_domain: Giver-relative focus domain after
            applying the literal clue.
        outer_focus_post_clue_identity_domain: Outer-observer focus domain after
            applying the literal clue.
        chop_slot: Recipient chop HSM Hand Slot before the clue.
        focus_on_chop: Whether the clue focuses the recipient chop.
        visible_card_ids: Stable Cards visible to each player.
        visible_identity_domains: Giver-relative domains aligned with visible cards.
        visible_to_giver: Visibility mask excluding the giver's own hand.
        visible_already_gotten: Effective gotten state aligned with visible cards.
        giver_visible_card_ids: Flattened non-giver Stable Card axis.
        giver_visible_is_chop: Chop membership aligned with giver-visible cards.
        identity_bits: Singleton Candidate Identity Masks in canonical order.
        identity_ready: Whether each identity is immediately playable.
        identity_five_save: Five-Save meaning by focus identity.
        identity_two_save: Observer-proven Two-Save meaning by focus identity.
        identity_critical_save: Critical-Save meaning by focus identity.
        identity_two_save_structural: Two-Save meaning before visible-copy proof.
        source_identity_domains: Effective giver-relative domains before the clue.
        outer_identity_domains: Effective outer-observer domains before the clue.
        source_post_clue_identity_domains: Giver-relative domains after the clue.
        outer_post_clue_identity_domains: Outer-observer domains after the clue.
    """

    valid: jnp.ndarray
    source_boundary: jnp.ndarray
    action_id: jnp.ndarray
    giver: jnp.ndarray
    recipient: jnp.ndarray
    clue_value: jnp.ndarray
    clue_is_color: jnp.ndarray
    clue_identity_mask: jnp.ndarray
    hand_card_ids: jnp.ndarray
    hand_valid: jnp.ndarray
    safe_hand_card_ids: jnp.ndarray
    hand_identity_domains: jnp.ndarray
    touched: jnp.ndarray
    touched_by_card: jnp.ndarray
    already_gotten: jnp.ndarray
    already_gotten_by_card: jnp.ndarray
    newly_touched: jnp.ndarray
    focus_slot: jnp.ndarray
    focus_card_id: jnp.ndarray
    safe_focus_card_id: jnp.ndarray
    source_focus_identity_domain: jnp.ndarray
    outer_focus_identity_domain: jnp.ndarray
    source_focus_post_clue_identity_domain: jnp.ndarray
    outer_focus_post_clue_identity_domain: jnp.ndarray
    chop_slot: jnp.ndarray
    focus_on_chop: jnp.ndarray
    visible_card_ids: jnp.ndarray
    visible_identity_domains: jnp.ndarray
    visible_to_giver: jnp.ndarray
    visible_already_gotten: jnp.ndarray
    giver_visible_card_ids: jnp.ndarray
    giver_visible_is_chop: jnp.ndarray
    identity_bits: jnp.ndarray
    identity_ready: jnp.ndarray
    identity_five_save: jnp.ndarray
    identity_two_save: jnp.ndarray
    identity_critical_save: jnp.ndarray
    identity_two_save_structural: jnp.ndarray
    source_identity_domains: jnp.ndarray
    outer_identity_domains: jnp.ndarray
    source_post_clue_identity_domains: jnp.ndarray
    outer_post_clue_identity_domains: jnp.ndarray


@struct.dataclass
class LiteralClueAction:
    """Canonical literal coordinates decoded from one clue action.

    Attributes:
        valid: Whether the Canonical Action is an active clue.
        recipient: Seat ID receiving the clue.
        clue_value: Zero-based color or rank component named by the clue.
        clue_is_color: Whether the clue names color rather than rank.
    """

    valid: jnp.ndarray
    recipient: jnp.ndarray
    clue_value: jnp.ndarray
    clue_is_color: jnp.ndarray


def prepare_literal_clue_action(
    replay: ObserverReplayProjection,
    target_boundary: jnp.ndarray,
    noop_action_id: jnp.ndarray,
    source_boundary: jnp.ndarray,
    action_id: jnp.ndarray,
    giver: jnp.ndarray,
    active: jnp.ndarray,
) -> LiteralClueAction:
    """Decode one Canonical Action ID into literal clue coordinates."""

    hand_size = replay.hand_size.astype(jnp.int32)
    clue_start = 2 * hand_size
    color_span = 5 * (replay.num_players.astype(jnp.int32) - 1)
    clue_end = noop_action_id.astype(jnp.int32)
    clue_is_color = action_id < clue_start + color_span
    clue_local = jnp.where(
        clue_is_color,
        action_id - clue_start,
        action_id - clue_start - color_span,
    )
    recipient = (
        giver.astype(jnp.int32) + clue_local // 5 + 1
    ) % replay.num_players.astype(jnp.int32)
    clue_value = clue_local % 5
    valid = (
        active
        & (action_id >= clue_start)
        & (action_id < clue_end)
        & (giver >= 0)
        & (giver < replay.num_players)
        & (source_boundary >= 0)
        & (source_boundary <= target_boundary)
    )
    return LiteralClueAction(
        valid=valid,
        recipient=recipient,
        clue_value=clue_value,
        clue_is_color=clue_is_color,
    )


def _current_touch_geometry(
    *,
    hand_valid: jnp.ndarray,
    hand_identity_domains: jnp.ndarray,
    clue_value: jnp.ndarray,
    clue_is_color: jnp.ndarray,
    valid: jnp.ndarray,
) -> jnp.ndarray:
    """Derive hypothetical touches from giver-visible identity domains."""

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    identity_matches = jnp.where(
        clue_is_color,
        identity_axis // 5 == clue_value,
        identity_axis % 5 == clue_value,
    )
    possible_match = jnp.any(
        ((hand_identity_domains[:, None] & identity_bits[None, :]) != 0)
        & identity_matches[None, :],
        axis=1,
    )
    return valid & hand_valid & possible_match


def _touches_by_card(
    hand_card_ids: jnp.ndarray,
    hand_valid: jnp.ndarray,
    touched: jnp.ndarray,
) -> jnp.ndarray:
    """Project slot-local touch geometry onto Stable Card IDs."""

    return (
        jnp.zeros((MAX_CARDS + 1,), dtype=jnp.bool_)
        .at[jnp.where(hand_valid, hand_card_ids, MAX_CARDS)]
        .set(touched)
    )[:MAX_CARDS]


def prepare_clue_context(
    boundary: PreparedReplayBoundary,
    *,
    target_boundary: jnp.ndarray,
    noop_action_id: jnp.ndarray,
    source_boundary: jnp.ndarray,
    action_id: jnp.ndarray,
    giver: jnp.ndarray,
    active: jnp.ndarray,
    already_gotten_by_card: jnp.ndarray,
    effective_identity_domains: jnp.ndarray,
) -> ActionLocalClueContext:
    """Prepare every direct/focused clue input exactly once for one action."""

    replay = boundary.replay
    literal = prepare_literal_clue_action(
        replay,
        target_boundary,
        noop_action_id,
        source_boundary,
        action_id,
        giver,
        active,
    )
    valid = literal.valid
    recipient = literal.recipient
    clue_value = literal.clue_value
    clue_is_color = literal.clue_is_color
    hand_card_ids = replay.hand_card_ids[source_boundary, recipient]
    hand_valid = hand_card_ids >= 0
    safe_hand_card_ids = jnp.clip(hand_card_ids, 0, MAX_CARDS - 1)
    actor_identity_domains = boundary.actors.identity_domains[source_boundary]
    outer_identity_domains = boundary.actors.outer_identity_domains[source_boundary]
    source_identity_domains = _apply_effective_identity_restrictions(
        effective_identity_domains,
        actor_identity_domains,
    )
    narrowed_outer_identity_domains = _apply_effective_identity_restrictions(
        effective_identity_domains,
        outer_identity_domains,
    )
    hand_identity_domains = actor_identity_domains[safe_hand_card_ids]
    current_touched = _current_touch_geometry(
        hand_valid=hand_valid,
        hand_identity_domains=hand_identity_domains,
        clue_value=clue_value,
        clue_is_color=clue_is_color,
        valid=valid,
    )
    action_kind = replay.transition_action_kind[source_boundary]
    archived_clue = (
        (source_boundary < boundary.replay.target_boundary)
        & (replay.transition_action_id[source_boundary] == action_id)
        & (replay.transition_actor[source_boundary] == giver)
        & (
            (action_kind == int(ActionKind.REVEAL_COLOR))
            | (action_kind == int(ActionKind.REVEAL_RANK))
        )
    )
    archived_touched = (
        replay.touched_card_mask[source_boundary, safe_hand_card_ids]
        & hand_valid
        & valid
    )
    touched = jnp.where(archived_clue, archived_touched, current_touched)
    current_touched_by_card = _touches_by_card(
        hand_card_ids, hand_valid, current_touched
    )
    touched_by_card = jnp.where(
        archived_clue,
        replay.touched_card_mask[source_boundary],
        current_touched_by_card,
    ) & valid
    already_gotten = already_gotten_by_card[safe_hand_card_ids] & hand_valid
    newly_touched = touched & ~already_gotten
    focus_slot = select_focus_slot(
        touched,
        already_gotten,
        hand_valid,
        replay.hand_size,
    )
    safe_focus_slot = jnp.clip(focus_slot, 0, MAX_HAND_SIZE - 1)
    focus_card_id = hand_card_ids[safe_focus_slot]
    safe_focus_card_id = jnp.clip(focus_card_id, 0, MAX_CARDS - 1)
    source_focus_identity_domain = actor_identity_domains[safe_focus_card_id]
    outer_focus_identity_domain = narrowed_outer_identity_domains[safe_focus_card_id]
    named_identity_mask = clue_identity_mask(clue_value, clue_is_color)
    literal_recipient_domains = replay.literal_identity_mask_before[
        source_boundary, recipient
    ]
    literal_hand_domains = literal_recipient_domains[safe_hand_card_ids]
    literal_post_clue_hand_domains = literal_hand_domains & jnp.where(
        touched,
        named_identity_mask,
        jnp.bitwise_xor(named_identity_mask, jnp.uint32(_FULL_IDENTITY_MASK)),
    )
    source_focus_post_clue_identity_domain = (
        source_focus_identity_domain & literal_post_clue_hand_domains[safe_focus_slot]
    )
    chop_slot = select_chop_slot(hand_valid, already_gotten)
    focus_on_chop = (
        valid
        & (focus_card_id >= 0)
        & (chop_slot < replay.hand_size)
        & (focus_slot == chop_slot)
    )

    visible_card_ids = replay.hand_card_ids[source_boundary]
    visible_valid = visible_card_ids >= 0
    visible_safe_card_ids = jnp.clip(visible_card_ids, 0, MAX_CARDS - 1)
    visible_identity_domains = actor_identity_domains[visible_safe_card_ids]
    visible_to_giver = visible_valid & (
        jnp.arange(MAX_PLAYERS, dtype=jnp.int8)[:, None] != giver
    )
    visible_already_gotten = (
        already_gotten_by_card[visible_safe_card_ids] & visible_valid
    )
    visible_chop_slot = select_chop_slot(visible_valid, visible_already_gotten)
    visible_chop_card_id = jnp.take_along_axis(
        visible_card_ids,
        jnp.clip(visible_chop_slot, 0, MAX_HAND_SIZE - 1)[:, None],
        axis=1,
    )[:, 0]
    visible_is_chop = (
        visible_to_giver
        & (visible_card_ids == visible_chop_card_id[:, None])
    )
    visible_players = jnp.nonzero(
        jnp.arange(MAX_PLAYERS, dtype=jnp.int8) != giver,
        size=MAX_PLAYERS - 1,
        fill_value=0,
    )[0]
    giver_visible_card_ids = visible_card_ids[visible_players].reshape(-1)
    giver_visible_is_chop = visible_is_chop[visible_players].reshape(-1)

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    identity_colors = identity_axis // 5
    identity_ranks = identity_axis % 5
    fireworks = replay.fireworks[source_boundary]
    identity_ready = fireworks[identity_colors] == identity_ranks
    identity_possible = (outer_focus_identity_domain & identity_bits) != 0
    matching_visible = visible_copy_matches(
        visible_to_giver=visible_to_giver[None, :, :],
        visible_identity_domains=visible_identity_domains[None, :, :],
        visible_card_ids=visible_card_ids[None, :, :],
        identity_bits=identity_bits,
        focus_card_id=jnp.broadcast_to(focus_card_id, (NUM_IDENTITIES,)),
        focus_can_be_identity=identity_possible,
    )
    two_save_eligible = two_save_visible_copy_eligibility(
        matching_visible,
        visible_card_ids,
        visible_already_gotten,
    )
    focus_critical = (
        boundary.actors.unplayed_identity_counts[source_boundary] == 1
    )
    focus_trash = boundary.actors.trash_identity_membership[source_boundary]
    clue_matches_identity = jnp.where(
        clue_is_color,
        identity_colors == clue_value,
        identity_ranks == clue_value,
    )
    meanings = focused_save_meanings(
        focus_on_chop=focus_on_chop,
        clue_is_color=clue_is_color,
        clue_value=clue_value,
        focus_rank=identity_ranks,
        focus_ready=identity_ready,
        focus_critical=focus_critical,
        focus_trash=focus_trash,
        focus_firework_rank=fireworks[identity_colors],
        two_save_visible_copy_eligible=two_save_eligible,
        clue_matches_focus=clue_matches_identity,
    )
    structural_meanings = focused_save_meanings(
        focus_on_chop=focus_on_chop,
        clue_is_color=clue_is_color,
        clue_value=clue_value,
        focus_rank=identity_ranks,
        focus_ready=identity_ready,
        focus_critical=focus_critical,
        focus_trash=focus_trash,
        focus_firework_rank=fireworks[identity_colors],
        two_save_visible_copy_eligible=jnp.ones((NUM_IDENTITIES,), dtype=jnp.bool_),
        clue_matches_focus=clue_matches_identity,
    )

    card_in_hand = replay.card_zone[source_boundary] == int(CardZone.HAND)
    recipient_hand_card = card_in_hand & (
        replay.card_owner_seat[source_boundary] == recipient
    )
    clue_restriction = jnp.where(
        touched_by_card,
        named_identity_mask,
        jnp.bitwise_xor(named_identity_mask, jnp.uint32(_FULL_IDENTITY_MASK)),
    )
    source_post_clue_identity_domains = source_identity_domains & jnp.where(
        recipient_hand_card,
        clue_restriction,
        jnp.uint32(_FULL_IDENTITY_MASK),
    )
    outer_post_clue_identity_domains = narrowed_outer_identity_domains & jnp.where(
        recipient_hand_card,
        clue_restriction,
        jnp.uint32(_FULL_IDENTITY_MASK),
    )
    outer_focus_post_clue_identity_domain = outer_post_clue_identity_domains[
        safe_focus_card_id
    ]
    return ActionLocalClueContext(
        valid=valid,
        source_boundary=source_boundary,
        action_id=action_id.astype(jnp.int8),
        giver=giver,
        recipient=recipient,
        clue_value=clue_value,
        clue_is_color=clue_is_color,
        clue_identity_mask=named_identity_mask,
        hand_card_ids=hand_card_ids,
        hand_valid=hand_valid,
        safe_hand_card_ids=safe_hand_card_ids,
        hand_identity_domains=hand_identity_domains,
        touched=touched,
        touched_by_card=touched_by_card,
        already_gotten=already_gotten,
        already_gotten_by_card=already_gotten_by_card,
        newly_touched=newly_touched,
        focus_slot=focus_slot,
        focus_card_id=focus_card_id,
        safe_focus_card_id=safe_focus_card_id,
        source_focus_identity_domain=source_focus_identity_domain,
        outer_focus_identity_domain=outer_focus_identity_domain,
        source_focus_post_clue_identity_domain=(
            source_focus_post_clue_identity_domain
        ),
        outer_focus_post_clue_identity_domain=(
            outer_focus_post_clue_identity_domain
        ),
        chop_slot=chop_slot,
        focus_on_chop=focus_on_chop,
        visible_card_ids=visible_card_ids,
        visible_identity_domains=visible_identity_domains,
        visible_to_giver=visible_to_giver,
        visible_already_gotten=visible_already_gotten,
        giver_visible_card_ids=giver_visible_card_ids,
        giver_visible_is_chop=giver_visible_is_chop,
        identity_bits=identity_bits,
        identity_ready=identity_ready,
        identity_five_save=meanings.five_save,
        identity_two_save=meanings.two_save,
        identity_critical_save=meanings.critical_save,
        identity_two_save_structural=structural_meanings.two_save,
        source_identity_domains=source_identity_domains,
        outer_identity_domains=narrowed_outer_identity_domains,
        source_post_clue_identity_domains=source_post_clue_identity_domains,
        outer_post_clue_identity_domains=outer_post_clue_identity_domains,
    )
