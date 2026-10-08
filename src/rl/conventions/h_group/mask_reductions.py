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


def prefix_union(masks: jax.Array) -> jax.Array:
    """Combine each packed set with all preceding sets on the final axis.

    Args:
        masks: Packed sets with arbitrary leading batch dimensions.

    Returns:
        Inclusive packed unions with the same shape and dtype as the input.
        Empty sequences remain empty.
    """
    # Empty and singleton sequences already contain their complete prefixes.
    width = masks.shape[-1]
    if width < 2:
        return masks
    positions = jnp.arange(width, dtype=jnp.int32)
    rounds = jnp.where(jnp.any(masks != 0), (width - 1).bit_length(), 0)

    def extend(index: jax.Array, prefixes: jax.Array) -> jax.Array:
        """Double the number of preceding sets represented by each prefix.

        Args:
            index: Current doubling round, beginning at zero.
            prefixes: Unions of the preceding blocks collected so far.

        Returns:
            Prefixes extended by the adjacent preceding block where present.
        """
        # Read from the previous round so every position advances together.
        distance = jnp.left_shift(jnp.int32(1), index)
        preceding = jnp.take(prefixes, jnp.maximum(positions - distance, 0), axis=-1)
        preceding = jnp.where(
            positions >= distance, preceding, jnp.zeros_like(preceding)
        )
        return prefixes | preceding

    # Keep one bounded loop body instead of expanding a recursive scan tree.
    return jax.lax.fori_loop(0, rounds, extend, masks)


def lookup(
    keys: jax.Array, masks: jax.Array, queries: jax.Array, *,
    present: jax.Array | None = None,
) -> jax.Array:
    """Union masks with matching keys using bounded temporary storage.

    Args:
        keys: Record keys with a final record dimension.
        masks: Packed masks with broadcastable leading dimensions and a final
            dimension matching the keys' record width or equal to one. A scalar
            supplies the same mask for every record.
        queries: Requested keys with a final query dimension and broadcastable
            leading dimensions.
        present: Optional Boolean presence with the same shape as keys. False
            records contribute nothing, independently of their key value.

    Returns:
        The union of all matching record masks for each query. Duplicate keys
        contribute together; missing keys contribute zero.
    """
    # Small record slices avoid expanding every mask against every query.
    width = 8
    padding = (-keys.shape[-1]) % width if keys.shape[-1] else width
    pad = ((0, 0),) * (keys.ndim - 1) + ((0, padding),)
    # Expand only a shared record axis; keep shared frame dimensions compact.
    masks = jnp.broadcast_to(masks, masks.shape[:-1] + keys.shape[-1:])
    masks = jnp.pad(masks, ((0, 0),) * (masks.ndim - 1) + ((0, padding),))
    keys = jnp.pad(keys, pad)
    if present is not None:
        present = jnp.pad(present, pad)
    shape = jnp.broadcast_shapes(
        keys.shape[:-1], masks.shape[:-1], queries.shape[:-1]
    )
    result = jnp.zeros(shape + queries.shape[-1:], dtype=masks.dtype)
    # Zero masks cannot contribute for any key; retain holes before the last one.
    active = jnp.any(masks != 0, axis=tuple(range(masks.ndim - 1)))
    if present is not None:
        active &= jnp.any(present, axis=tuple(range(present.ndim - 1)))
    last = jnp.max(jnp.where(active, jnp.arange(active.size) + 1, 0), initial=0)
    slices = (last + width - 1) // width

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
        if present is not None:
            # Apply presence inside this slice without expanding the full bank.
            selected_present = jax.lax.dynamic_slice_in_dim(present, index * width, width, -1)
            matches &= selected_present[..., None, :]
        return accumulated | union(
            jnp.where(matches, selected_masks[..., None, :], 0), axis=-1
        )

    return jax.lax.fori_loop(0, slices, collect, result)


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
