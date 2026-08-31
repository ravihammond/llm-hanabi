"""Documented focused Saves and action-local Save Principle."""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from .good_touch_semantics import GoodTouchProjection
from .types import (
    MAX_CARDS,
    NUM_IDENTITIES,
    ActionKind,
    _PreAction,
    _SafeProjection,
)
from .route_state import card_owner_and_slot
from .trash_semantics import trash_identity_membership


@struct.dataclass
class SaveProjection:
    """Independent identity lanes accepted by Save Principle."""

    valid: jnp.ndarray
    supported: jnp.ndarray
    protective: jnp.ndarray
    five_save: jnp.ndarray
    two_save: jnp.ndarray
    critical_save: jnp.ndarray


def _focus_on_chop(summary: _SafeProjection, pre: _PreAction) -> jnp.ndarray:
    """Return whether focus is the recipient's ordinary pre-clue chop."""

    batch = jnp.arange(summary.early_game.shape[0], dtype=jnp.int32)
    hand_size = summary.hand_card_ids.shape[2]
    target = jnp.clip(
        pre.target_player.astype(jnp.int32), 0, summary.hand_card_ids.shape[1] - 1
    )
    hands = summary.hand_card_ids[batch, target]
    safe_cards = jnp.clip(hands, 0, MAX_CARDS - 1)
    gotten = summary.gotten[batch[:, None], safe_cards]
    slots = jnp.arange(hand_size, dtype=jnp.int32)
    chop_slot = jnp.min(
        jnp.where((hands >= 0) & ~gotten, slots[None, :], hand_size), axis=1
    )
    chop_card = jnp.take_along_axis(
        hands, jnp.clip(chop_slot, 0, hand_size - 1)[:, None], axis=1
    )[:, 0]
    return (chop_slot < hand_size) & (pre.focus_card_id == chop_card)


def _remaining_copies(summary: _SafeProjection) -> jnp.ndarray:
    """Return public remaining-copy counts for every physical identity."""

    identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    colors = identities // 5
    ranks = identities % 5
    copies = jnp.asarray([3, 2, 2, 2, 1], dtype=jnp.int8)
    played = summary.public_fireworks[:, colors] > ranks[None, :]
    return copies[ranks][None, :] - summary.public_discards - played.astype(jnp.int8)


def critical_identity_membership(
    summary: _SafeProjection, trash: jnp.ndarray
) -> jnp.ndarray:
    """Return identities currently critical under the shared Save rule."""

    identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    colors = identities // 5
    ranks = identities % 5
    playable = summary.public_fireworks[:, colors] == ranks[None, :]
    return (
        (_remaining_copies(summary) == 1) & (ranks[None, :] != 4) & ~playable & ~trash
    )


def _two_save_eligible(
    summary: _SafeProjection,
    pre: _PreAction,
    identity_bits: jnp.ndarray,
) -> jnp.ndarray:
    """Apply the exact-visible-copy and documented double-chop exception."""

    batch = jnp.arange(summary.early_game.shape[0], dtype=jnp.int32)
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)
    card_owner, _ = card_owner_and_slot(summary.hand_card_ids)
    other_live = (card_owner >= 0) & (card_axis[None, :] != pre.focus_card_id[:, None])
    support = summary.identity_masks[:, :, None] == identity_bits[None, None, :]
    visible_other = other_live[:, :, None] & support

    hands = summary.hand_card_ids
    hand_size = hands.shape[2]
    safe_cards = jnp.clip(hands, 0, MAX_CARDS - 1)
    gotten = summary.gotten[batch[:, None, None], safe_cards]
    slots = jnp.arange(hand_size, dtype=jnp.int32)
    chop_slots = jnp.min(
        jnp.where((hands >= 0) & ~gotten, slots[None, None, :], hand_size),
        axis=2,
    )
    chop_cards = jnp.take_along_axis(
        hands,
        jnp.clip(chop_slots, 0, hand_size - 1)[..., None],
        axis=2,
    )[..., 0]
    card_is_chop = jnp.any(card_axis[None, None, :] == chop_cards[:, :, None], axis=1)
    duplicate_on_chop = jnp.any(visible_other & card_is_chop[:, :, None], axis=1)
    duplicate_off_chop = jnp.any(visible_other & ~card_is_chop[:, :, None], axis=1)
    visible_duplicate = jnp.any(visible_other, axis=1)
    return ~visible_duplicate | (duplicate_on_chop & ~duplicate_off_chop)


def save_principle_lanes(
    summary: _SafeProjection,
    pre: _PreAction,
    play_lanes: jnp.ndarray,
    good_touch: GoodTouchProjection,
) -> SaveProjection:
    """Classify complete per-identity Save Principle support."""

    identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    bits = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))
    supported = (pre.focus_visible_identity_mask[:, None] & bits[None, :]) != 0
    colors = identities // 5
    ranks = identities % 5
    heights = summary.public_fireworks[:, colors]
    playable = heights == ranks[None, :]
    trash = trash_identity_membership(summary, pre)
    remaining = _remaining_copies(summary)
    critical = critical_identity_membership(summary, trash)
    five_save = (
        (ranks[None, :] == 4)
        & ~playable
        & (pre.action_kind[:, None] == int(ActionKind.REVEAL_RANK))
        & (pre.clue_value[:, None] == 4)
    )
    two_save = (
        (ranks[None, :] == 1)
        & (remaining == 2)
        & (heights < 1)
        & _two_save_eligible(summary, pre, bits)
        & (pre.action_kind[:, None] == int(ActionKind.REVEAL_RANK))
        & (pre.clue_value[:, None] == 1)
    )
    protective = play_lanes | five_save | two_save | critical
    base = (
        (pre.action_kind >= int(ActionKind.REVEAL_COLOR))
        & _focus_on_chop(summary, pre)
        & ~good_touch.focus_bad
        & ~jnp.any(good_touch.known_trash_by_card, axis=-1)
    )
    eligible = base[:, None] & supported & ~trash
    valid = eligible & protective
    return SaveProjection(
        valid=valid,
        supported=supported,
        protective=protective,
        five_save=eligible & five_save,
        two_save=eligible & two_save,
        critical_save=eligible & critical,
    )
