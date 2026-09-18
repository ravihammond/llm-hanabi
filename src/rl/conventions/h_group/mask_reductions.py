# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Reduce packed sets directly without staging a sequential scan buffer."""

import jax
import jax.numpy as jnp


def union(masks: jax.Array, axis: int = 0) -> jax.Array:
    """Combine packed sets along one static dimension.

    Args:
        masks: Packed identity, card, or observer-membership bit sets.
        axis: Static dimension containing the sets to combine.

    Returns:
        Packed unions with the selected dimension removed. Empty inputs yield
        zero, preserving the neutral element of bitwise union.
    """
    # Associativity lets the compiler fuse producers into a direct reduction.
    return jax.lax.reduce(
        masks,
        jnp.zeros((), dtype=masks.dtype),
        jax.lax.bitwise_or,
        dimensions=(axis % masks.ndim,),
    )


def lookup(keys: jax.Array, masks: jax.Array, queries: jax.Array) -> jax.Array:
    """Union masks with matching keys using bounded temporary storage.

    Args:
        keys: Record keys with a final record dimension.
        masks: Packed masks with the same shape as keys.
        queries: Requested keys with a final query dimension and broadcastable
            leading dimensions.

    Returns:
        The union of all matching record masks for each query. Duplicate keys
        contribute together; missing keys contribute zero.
    """
    # Small record slices avoid expanding every mask against every query.
    width = 8
    padding = (-keys.shape[-1]) % width if keys.shape[-1] else width
    pad = ((0, 0),) * (keys.ndim - 1) + ((0, padding),)
    keys, masks = jnp.pad(keys, pad), jnp.pad(masks, pad)
    shape = jnp.broadcast_shapes(keys.shape[:-1], queries.shape[:-1])
    result = jnp.zeros(shape + queries.shape[-1:], dtype=masks.dtype)

    def collect(index: jax.Array, accumulated: jax.Array) -> jax.Array:
        """Add the current slice's matching masks to the accumulated result.

        Args:
            index: Slice number in the fixed record traversal.
            accumulated: Unions already collected for every query.

        Returns:
            Unions including this record slice.
        """
        # Zero-mask padding is neutral even when its key matches a real query.
        selected_keys = jax.lax.dynamic_slice_in_dim(keys, index * width, width, -1)
        selected_masks = jax.lax.dynamic_slice_in_dim(masks, index * width, width, -1)
        matches = queries[..., None] == selected_keys[..., None, :]
        return accumulated | union(
            jnp.where(matches, selected_masks[..., None, :], 0), axis=-1
        )

    return jax.lax.fori_loop(0, keys.shape[-1] // width, collect, result)


def first_set_bit(mask: jax.Array) -> jax.Array:
    """Return the index of the lowest set bit, or zero for an empty mask.

    Isolate the lowest set bit and use its leading-zero count to find its index.
    Clamp the empty-mask result to zero so callers get the same fallback as a
    first-match array search.

    Args:
        mask: Unsigned 32-bit masks with arbitrary leading batch dimensions.

    Returns:
        Signed indices matching a Boolean least-index argmax, including zero
        when no bit is set.
    """

    # Isolate the lowest set bit and use its leading-zero count to find its index.
    lowest = mask & (jnp.uint32(0) - mask)
    index = jnp.int32(31) - jax.lax.clz(lowest).astype(jnp.int32)
    return jnp.maximum(index, jnp.int32(0))


def lowest_positions(word: jax.Array, width: int) -> tuple[jax.Array, jax.Array]:
    """Read a fixed number of packed positions in ascending order.

    Args:
        word: Unsigned packed sets with arbitrary leading dimensions.
        width: Static number of output positions.

    Returns:
        Signed positions and validity flags with a final width dimension.
        Empty positions use zero and must be interpreted through validity.
    """

    # Remove one lowest bit per position, retaining padding validity separately.
    def take(remaining, unused):
        """Extract the next packed position and leave the remaining set.

        Args:
            remaining: Packed positions not yet returned.
            unused: Unused scan input.

        Returns:
            The remaining set and the next position with its validity flag.
        """

        # Extract the next packed position and leave the remaining set.
        del unused
        present = remaining != 0
        position = first_set_bit(remaining)
        remaining &= remaining - jnp.uint32(1)
        return remaining, (position, present)

    _, (positions, valid) = jax.lax.scan(take, word, None, length=width)
    return jnp.moveaxis(positions, 0, -1), jnp.moveaxis(valid, 0, -1)
