# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check packed prefix unions against an independent ordered oracle."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import mask_reductions


@pytest.mark.jax
@pytest.mark.parametrize("empty_sets", (False, True))
@pytest.mark.parametrize("width", (0, 1, 2, 7, 64, 70))
@pytest.mark.parametrize("leading_shape", ((), (3,), (2, 3)))
def test_prefix_union_matches_ordered_oracle(width, leading_shape, empty_sets):
    """Preserve every inclusive prefix across route and batch dimensions.

    Args:
        width: Number of packed sets in each ordered sequence.
        leading_shape: Independent batch dimensions preceding the sequence.
        empty_sets: Whether every input set is empty.
    """
    # Sparse masks expose missing earlier entries, including the highest bit.
    shape = leading_shape + (width,)
    positions = np.arange(np.prod(shape), dtype=np.uint32).reshape(shape)
    masks = np.left_shift(np.uint32(1), positions % np.uint32(32))
    masks = np.where(positions % np.uint32(5) == 0, np.uint32(0), masks)
    if empty_sets:
        masks = np.zeros_like(masks)
    expected = np.bitwise_or.accumulate(masks, axis=-1)

    # Compile the same helper used by the ledger, then compare every prefix.
    actual = jax.jit(mask_reductions.prefix_union)(jnp.asarray(masks))
    np.testing.assert_array_equal(np.asarray(actual), expected)
    assert actual.dtype == jnp.uint32


@pytest.mark.jax
@pytest.mark.parametrize("width", (0, 1, 9, 70))
@pytest.mark.parametrize("pattern", ("none", "early", "holes", "last"))
@pytest.mark.parametrize("broadcast", (False, True))
def test_lookup_matches_broadcast_union_oracle(width, pattern, broadcast):
    """Preserve keyed unions when empty trailing records cannot contribute.

    Args:
        width: Number of records before the production slice padding.
        pattern: Placement of nonzero masks across the record bank.
        broadcast: Whether record and query batches expand along different axes.
    """
    # Duplicate and negative keys remain ordinary keys, including zero masks.
    record_shape = (2, 1, width) if broadcast else (width,)
    positions = np.arange(np.prod(record_shape), dtype=np.uint32).reshape(record_shape)
    keys = (positions % np.uint32(5)).astype(np.int32) - 2
    slots = np.arange(width)
    active = {
        "none": np.zeros(width, dtype=bool),
        "early": slots < 3,
        "holes": (slots % 4 == 1) & (slots < 13),
        "last": slots == width - 1,
    }[pattern]
    masks = np.where(
        active, np.left_shift(np.uint32(1), positions % np.uint32(32)), np.uint32(0)
    )
    queries = np.asarray([-2, -1, 0, 1, 2, 9], dtype=np.int32)
    if broadcast:
        queries = np.broadcast_to(queries, (1, 3, queries.size))

    # The host oracle unions every record without skipping empty slices.
    matches = queries[..., :, None] == keys[..., None, :]
    expected = np.bitwise_or.reduce(
        np.where(matches, masks[..., None, :], np.uint32(0)), axis=-1
    )
    actual = jax.jit(mask_reductions.lookup)(
        jnp.asarray(keys), jnp.asarray(masks), jnp.asarray(queries)
    )
    np.testing.assert_array_equal(np.asarray(actual), expected)
