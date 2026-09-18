# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Choose Chop and the focus card of a clue from hand slots.

Find Chop from occupied cards that have no positive literal clue. For a proposed
clue, use the touched cards, gotten cards, and Chop to choose which card the
clue is about.
"""

import jax
import jax.numpy as jnp


def select_chop_slots(
    hand_card_ids: jax.Array, literally_clued: jax.Array
) -> jax.Array:
    """Find the first occupied slot without a positive literal clue.

    Check each slot for a present card that has not received a positive literal
    clue. Return the lowest eligible slot number for each hand, or the hand size
    if no slot qualifies.

    Args:
        hand_card_ids: Card IDs with a final slot axis; -1 denotes absence.
        literally_clued: Positive literal clue flags in the same shape.

    Returns:
        One index per hand, or hand size when there is no chop.
    """

    # Check each slot for a present card that has not received a positive literal clue.
    hand_size = hand_card_ids.shape[-1]
    slots = jnp.arange(hand_size, dtype=jnp.int32)
    eligible = (hand_card_ids >= 0) & ~literally_clued
    return jnp.min(jnp.where(eligible, slots, hand_size), axis=-1)


def select_focus_slots(
    touched: jax.Array, gotten: jax.Array, chop: jax.Array
) -> jax.Array:
    """Choose which card a clue is about.

    Find touched cards that are not already gotten. Choose Chop when it is one
    of several new touches; otherwise choose the highest-numbered new slot. If
    every touched card was already gotten, choose the highest-numbered touched
    slot.

    Args:
        touched: Boolean touched-occupied-slot flags with a final hand-slot
            axis.
        gotten: Boolean literal or convention protection flags in the same
            shape.
        chop: Chop indices with the slot axis removed; hand size denotes no
            Chop.

    Returns:
        Focus indices with the slot axis removed, or -1 for no touch. With
        multiple new touches, newly touched Chop wins; otherwise choose the
        highest-numbered new slot. With no new touch, choose the
        highest-numbered touched slot.
    """

    # Find touched cards that are not already gotten.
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
