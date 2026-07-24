"""Shared Level-1 focused-clue geometry."""

from __future__ import annotations

import jax.numpy as jnp

from .contract import MAX_HAND_SIZE


def select_focus_slot(
    touched: jnp.ndarray,
    previously_touched: jnp.ndarray,
    card_valid: jnp.ndarray,
    hand_size: jnp.ndarray,
) -> jnp.ndarray:
    """Select clue focus with the accepted four-case rule.

    Args:
        touched: Boolean hand-slot axis, optionally with leading batch axes.
        previously_touched: Whether each corresponding card was touched earlier.
        card_valid: Whether each corresponding hand slot contains a card.
        hand_size: Standard hand size for the current topology.

    Returns:
        The focused HSM Hand Slot for every leading batch element.
    """

    newly_touched = touched & ~previously_touched
    new_count = jnp.sum(newly_touched, axis=-1)
    slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    chop_slot = jnp.min(
        jnp.where(card_valid & ~previously_touched, slot_axis, MAX_HAND_SIZE),
        axis=-1,
    )
    safe_chop = jnp.clip(chop_slot, 0, MAX_HAND_SIZE - 1)
    chop_is_newly_touched = (chop_slot < hand_size) & jnp.take_along_axis(
        newly_touched, safe_chop[..., None], axis=-1
    )[..., 0]
    last_touched = jnp.max(jnp.where(touched, slot_axis, -1), axis=-1)
    last_new = jnp.max(jnp.where(newly_touched, slot_axis, -1), axis=-1)

    # No new cards focuses the leftmost re-touch; one new card focuses it;
    # multiple new cards prefer chop and otherwise the leftmost new card.
    return jnp.where(
        new_count == 0,
        last_touched,
        jnp.where(
            new_count == 1,
            last_new,
            jnp.where(chop_is_newly_touched, chop_slot, last_new),
        ),
    )
