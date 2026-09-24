# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check stable matching-row compaction against independent NumPy indices."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import grounding_batches


@pytest.mark.jax
@pytest.mark.parametrize("width", (0, 1, 8, 32, 70, 320))
@pytest.mark.parametrize("pattern", ("none", "all", "holes", "last"))
def test_active_row_indices_match_padded_nonzero(width, pattern):
    """Keep every feasible row in original order with only sentinel padding.

    Args:
        width: Number of original matching frames.
        pattern: Controlled placement of feasible rows within those frames.
    """
    # Include boundaries, internal gaps, and capacities above a matching batch.
    positions = np.arange(width)
    feasible = {
        "none": np.zeros(width, dtype=bool),
        "all": np.ones(width, dtype=bool),
        "holes": positions % 7 == 3,
        "last": positions == width - 1,
    }[pattern]
    active = np.flatnonzero(feasible)
    expected = np.pad(active, (0, width - active.size), constant_values=width)

    # Compare the compiled production packing with an independent host oracle.
    actual = jax.jit(grounding_batches._active_row_indices)(jnp.asarray(feasible))
    np.testing.assert_array_equal(np.asarray(actual), expected)
    assert actual.dtype == jnp.int32
