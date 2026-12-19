# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Represent original-card evidence with two portable uint32 words."""

import jax
import jax.numpy as jnp


def card_bits(card_ids):
    """Encode stable card IDs, excluding padding, without requiring uint64.

    Args:
        card_ids: Integer stable IDs of any shape; minus one denotes padding.

    Returns:
        Two uint32 membership words appended to the input shape.
    """
    # Unsigned labels put the negative padding sentinel beyond both
    # evidence words. Every shift stays inside a 32-bit word.
    labels = jnp.asarray(card_ids).astype(jnp.uint32)
    bit = jnp.uint32(1) << (labels & 31)
    word = labels >> 5
    return jnp.stack((jnp.where(word == 0, bit, 0), jnp.where(word == 1, bit, 0)), -1)


def union(words, axis):
    """Join evidence along one known array axis.

    Args:
        words: Uint32 evidence or identity words.
        axis: Static axis or tuple of axes being reduced.

    Returns:
        The union with the selected axis removed.
    """
    # Use the compiler's associative reduction directly. The pinned JAX ufunc
    # wrapper lowers OR through a scan and does not accept a tuple of axes.
    axes = axis if isinstance(axis, tuple) else (axis,)
    axes = tuple(value % words.ndim for value in axes)
    return jax.lax.reduce(words, jnp.asarray(0, words.dtype),
                          jax.lax.bitwise_or, axes)


def intersects(left, right):
    """Check whether two broadcastable evidence sets share an original card.

    Args:
        left: First evidence arrays ending in two words.
        right: Second evidence arrays ending in two words.

    Returns:
        Boolean overlap with the final word axis removed.
    """
    # Looking at both halves avoids any dependence on the process x64 setting.
    low = left[..., 0] & right[..., 0]
    high = left[..., 1] & right[..., 1]
    return (low | high) != 0
