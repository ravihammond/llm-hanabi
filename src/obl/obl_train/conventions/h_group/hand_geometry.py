"""Shared positional chop and clue-focus selection."""

import jax
import jax.numpy as jnp


def select_chop_slots(
    hand_card_ids: jax.Array, literally_clued: jax.Array
) -> jax.Array:
    """Return the lowest-numbered occupied, literally unclued slot.

    Args:
        hand_card_ids: Card IDs with a final slot axis; -1 denotes absence.
        literally_clued: Positive literal clue flags in the same shape.

    Returns:
        One index per hand, or hand size when there is no chop.
    """
    hand_size = hand_card_ids.shape[-1]
    slots = jnp.arange(hand_size, dtype=jnp.int32)
    eligible = (hand_card_ids >= 0) & ~literally_clued
    return jnp.min(jnp.where(eligible, slots, hand_size), axis=-1)


def select_focus_slots(
    touched: jax.Array, gotten: jax.Array, chop: jax.Array
) -> jax.Array:
    """Select clue focus while keeping newness separate from positional chop.

    Args:
        touched: Touched occupied slots with a final hand-slot axis.
        gotten: Literal or conventional newness protection for each slot.
        chop: Positional chop indices with the final slot axis removed.

    Returns:
        Focus indices, or -1 when the clue touches no card.
    """
    hand_size = touched.shape[-1]
    slots = jnp.arange(hand_size, dtype=jnp.int32)
    newly_touched = touched & ~gotten
    new_count = jnp.sum(newly_touched, axis=-1)
    safe_chop = jnp.clip(chop, 0, hand_size - 1)
    chop_new = (chop < hand_size) & jnp.take_along_axis(
        newly_touched, safe_chop[..., None], axis=-1
    )[..., 0]
    leftmost_touched = jnp.max(jnp.where(touched, slots, -1), axis=-1)
    leftmost_new = jnp.max(jnp.where(newly_touched, slots, -1), axis=-1)
    return jnp.where(
        new_count == 0,
        leftmost_touched,
        jnp.where((new_count >= 2) & chop_new, chop, leftmost_new),
    )
