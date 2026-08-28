"""Trash, chop, and bounded Early-Game discard semantics."""

from __future__ import annotations

import jax.numpy as jnp

from .types import (
    MAX_CARDS,
    NUM_IDENTITIES,
    ActionKind,
    _PreAction,
    HSMState,
)
from .route_state import effective_gotten
from .trash_semantics import trash_identity_membership


def _known_trash_by_slot(
    summary: HSMState,
    pre: _PreAction,
    owners: jnp.ndarray,
    hands: jnp.ndarray,
) -> jnp.ndarray:
    """Return owner-literal known-Trash truth for each supplied hand slot."""

    batch = jnp.arange(summary.early_game.shape[0], dtype=jnp.int32)
    safe_cards = jnp.clip(hands, 0, MAX_CARDS - 1)
    batch_index = batch.reshape((-1,) + (1,) * (hands.ndim - 1))
    masks = summary.literal_identity_masks[batch_index, owners, safe_cards]
    identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    bits = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))
    supported = (masks[..., None] & bits) != 0
    trash = trash_identity_membership(summary, pre)
    query = trash.reshape(
        (trash.shape[0],) + (1,) * (hands.ndim - 1) + (NUM_IDENTITIES,)
    )
    return (
        (hands >= 0)
        & jnp.any(supported, axis=-1)
        & jnp.all(~supported | query, axis=-1)
    )


def classify_discard(
    summary: HSMState, pre: _PreAction
) -> tuple[jnp.ndarray, ...]:
    """Classify known Trash or the ordinary chop from literal domains."""

    batch = jnp.arange(summary.early_game.shape[0], dtype=jnp.int32)
    hand_size = summary.hand_card_ids.shape[2]
    actor = jnp.clip(
        pre.actor.astype(jnp.int32), 0, summary.hand_card_ids.shape[1] - 1
    )
    hands = summary.hand_card_ids[batch, actor]
    owners = jnp.broadcast_to(actor[:, None], hands.shape)
    known_trash = _known_trash_by_slot(summary, pre, owners, hands)
    safe_cards = jnp.clip(hands, 0, MAX_CARDS - 1)
    gotten = effective_gotten(summary)[batch[:, None], safe_cards]
    slots = jnp.arange(hand_size, dtype=jnp.int32)
    chop_slot = jnp.min(
        jnp.where(
            (hands >= 0) & ~gotten & ~known_trash,
            slots[None, :],
            hand_size,
        ),
        axis=1,
    )
    safe_selected = jnp.clip(pre.card_id.astype(jnp.int32), 0, MAX_CARDS - 1)
    selected_slot = summary.card_slot[batch, safe_selected]
    selected_known_trash = known_trash[
        batch, jnp.clip(selected_slot, 0, hand_size - 1)
    ]
    selected_chop = (selected_slot == chop_slot) & (chop_slot < hand_size)
    target = jnp.where(
        jnp.any(known_trash, axis=1), selected_known_trash, selected_chop
    )
    is_discard = pre.action_kind == int(ActionKind.DISCARD)
    eligible = (
        pre.active
        & is_discard
        & (selected_slot >= 0)
        & ~summary.capacity_overflow
    )
    return (
        eligible & target,
        eligible & ~target,
        eligible & selected_known_trash,
        eligible & selected_chop,
    )
