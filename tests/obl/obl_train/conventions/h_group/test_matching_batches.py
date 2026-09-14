# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check sparse and full batches through the public matching repair interface."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group import copy_grounding


@pytest.mark.jax
@pytest.mark.parametrize("live_rows", [(14, 15), tuple(range(16)), ()])
def test_repair_preserves_sparse_frame_positions_and_duplicate_support(
    live_rows,
):
    """Keep repaired support at its original rows across sparse and full batches.

    Args:
        live_rows: Previously feasible frame indices, including a sparse tail.
    """
    # Each row needs two copies of one identity and has one absent card slot.
    identities = jnp.arange(16, dtype=jnp.int8) % 5
    bits = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))
    domains = jnp.broadcast_to(bits[:, None], (16, 3))
    valid = jnp.broadcast_to(jnp.asarray([True, True, False]), (16, 3))
    capacities = jnp.zeros((16, 25), dtype=jnp.int8)
    capacities = capacities.at[jnp.arange(16), identities].set(3)
    minimums = jnp.zeros_like(capacities)
    minimums = minimums.at[jnp.arange(16), identities].set(1)
    feasible = jnp.zeros(16, dtype=jnp.bool_)
    feasible = feasible.at[jnp.asarray(live_rows, dtype=jnp.int32)].set(True)
    old_matching = jnp.full((16, 3), -1, dtype=jnp.int8)

    # One promised copy makes the other copy redundant after exact repair.
    result = jax.jit(
        copy_grounding.repair_grounding,
        static_argnames=("max_repairs", "project_duplicate_trash"),
    )(
        domains.reshape(4, 4, 3),
        valid.reshape(4, 4, 3),
        capacities.reshape(4, 4, 25),
        feasible.reshape(4, 4),
        old_matching.reshape(4, 4, 3),
        max_repairs=2,
        promised=jnp.asarray([True, False, False]),
        promise_minimums=minimums.reshape(4, 4, 25),
        project_duplicate_trash=True,
    )
    retained = feasible[:, None] & valid
    expected_masks = jnp.where(retained, domains, jnp.uint32(0))
    expected_matching = jnp.where(retained, identities[:, None], jnp.int8(-1))
    expected_duplicates = expected_masks.at[:, 0].set(0)

    # Failed and padded rows keep their sentinels, even around live tail rows.
    assert jnp.array_equal(result.feasible, feasible.reshape(4, 4))
    assert jnp.array_equal(
        result.identity_masks, expected_masks.reshape(4, 4, 3)
    )
    assert jnp.array_equal(result.matching, expected_matching.reshape(4, 4, 3))
    assert jnp.array_equal(
        result.duplicate_identity_masks, expected_duplicates.reshape(4, 4, 3)
    )
