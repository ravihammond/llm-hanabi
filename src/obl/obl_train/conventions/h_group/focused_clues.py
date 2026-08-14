"""Retained Level-1 Finesse-position geometry."""

from __future__ import annotations

import jax.numpy as jnp

from .contract import MAX_HAND_SIZE

__all__ = [
    "select_finesse_position_slot",
]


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
