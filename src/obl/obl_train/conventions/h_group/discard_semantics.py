"""Trash, chop, and bounded Early-Game discard semantics."""

from __future__ import annotations

import jax.numpy as jnp

from .types import (
    MAX_CARDS,
    ActionKind,
    _PreAction,
    _SafeProjection,
)
from .route_state import card_owner_and_slot
from .trash_semantics import known_trash_by_slot


def classify_discard(
    summary: _SafeProjection, pre: _PreAction
) -> tuple[jnp.ndarray, ...]:
    """Classify known Trash or the ordinary chop from semantic support."""

    batch = jnp.arange(summary.early_game.shape[0], dtype=jnp.int32)
    hand_size = summary.hand_card_ids.shape[2]
    actor = jnp.clip(pre.actor.astype(jnp.int32), 0, summary.hand_card_ids.shape[1] - 1)
    hands = summary.hand_card_ids[batch, actor]
    known_trash = known_trash_by_slot(summary)[batch, actor]
    safe_cards = jnp.clip(hands, 0, MAX_CARDS - 1)
    gotten = summary.gotten[batch[:, None], safe_cards]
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
    _, card_slot = card_owner_and_slot(summary.hand_card_ids)
    selected_slot = card_slot[batch, safe_selected]
    selected_known_trash = known_trash[batch, jnp.clip(selected_slot, 0, hand_size - 1)]
    selected_chop = (selected_slot == chop_slot) & (chop_slot < hand_size)
    target = jnp.where(
        jnp.any(known_trash, axis=1), selected_known_trash, selected_chop
    )
    is_discard = pre.action_kind == int(ActionKind.DISCARD)
    eligible = pre.active & is_discard & (selected_slot >= 0)
    return (
        eligible & target,
        eligible & ~target,
        eligible & selected_known_trash,
        eligible & selected_chop,
    )
