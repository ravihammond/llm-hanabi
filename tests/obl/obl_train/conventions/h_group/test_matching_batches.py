# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check sparse and full batches through the public matching repair interface."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group import copy_grounding

_REPAIR_CASES = (
    pytest.param((4, 4), (14, 15), id="sparse"),
    pytest.param((4, 4), tuple(range(16)), id="full"),
    pytest.param((4, 4), (), id="empty"),
    pytest.param((19,), tuple(range(19)), id="full-tail"),
    pytest.param((19,), (18,), id="last-row"),
    pytest.param((19,), (0, 15, 16, 18), id="scattered"),
    pytest.param((19,), (), id="empty-tail"),
    pytest.param((3, 7), tuple(range(17)), id="partial-tail"),
)


@pytest.mark.jax
@pytest.mark.parametrize(("shape", "live_rows"), _REPAIR_CASES)
def test_repair_preserves_sparse_frame_positions_and_duplicate_support(
    shape, live_rows,
):
    """Keep repaired support at its original rows across sparse and full batches.

    Args:
        shape: Original leading frame dimensions before flattening.
        live_rows: Previously feasible frame indices, including a sparse tail.
    """
    # Each row needs two copies of one identity and has one absent card slot.
    frames = math.prod(shape)
    identities = jnp.arange(frames, dtype=jnp.int8) % 5
    bits = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))
    domains = jnp.broadcast_to(bits[:, None], (frames, 3))
    valid = jnp.broadcast_to(jnp.asarray([True, True, False]), (frames, 3))
    capacities = jnp.zeros((frames, 25), dtype=jnp.int8)
    capacities = capacities.at[jnp.arange(frames), identities].set(3)
    minimums = jnp.zeros_like(capacities)
    minimums = minimums.at[jnp.arange(frames), identities].set(1)
    feasible = jnp.zeros(frames, dtype=jnp.bool_)
    feasible = feasible.at[jnp.asarray(live_rows, dtype=jnp.int32)].set(True)
    old_matching = jnp.full((frames, 3), -1, dtype=jnp.int8)

    # One promised copy makes the other copy redundant after exact repair.
    result = jax.jit(
        copy_grounding.repair_grounding,
        static_argnames=("max_repairs", "project_duplicate_trash"),
    )(
        domains.reshape(shape + (3,)),
        valid.reshape(shape + (3,)),
        capacities.reshape(shape + (25,)),
        feasible.reshape(shape),
        old_matching.reshape(shape + (3,)),
        max_repairs=2,
        promised=jnp.asarray([True, False, False]),
        promise_minimums=minimums.reshape(shape + (25,)),
        project_duplicate_trash=True,
    )
    retained = feasible[:, None] & valid
    expected_masks = jnp.where(retained, domains, jnp.uint32(0))
    expected_matching = jnp.where(retained, identities[:, None], jnp.int8(-1))
    expected_duplicates = expected_masks.at[:, 0].set(0)

    # Failed and padded rows keep their sentinels, even around live tail rows.
    assert jnp.array_equal(result.feasible, feasible.reshape(shape))
    assert jnp.array_equal(
        result.identity_masks, expected_masks.reshape(shape + (3,))
    )
    assert jnp.array_equal(result.matching, expected_matching.reshape(shape + (3,)))
    assert jnp.array_equal(
        result.duplicate_identity_masks, expected_duplicates.reshape(shape + (3,))
    )


@pytest.mark.jax
@pytest.mark.parametrize("repair_budget", [0, 1])
def test_minimum_seeding_does_not_spend_the_repair_budget(repair_budget):
    """Finish minimum assignments before applying the ordinary repair budget.

    Args:
        repair_budget: Number of additional assignments allowed after seeding.
    """
    # The first hand is complete after seeding; only the second needs a repair.
    domains = jnp.broadcast_to(jnp.asarray([1, 2, 4], jnp.uint32), (4, 3))
    valid = jnp.asarray([
        [True, True, False], [True, True, True],
        [True, True, False], [True, True, False],
    ])
    minimums = jnp.zeros((4, 25), jnp.int8).at[:, :2].set(1)
    minimums = minimums.at[3, 0].set(2)
    result = copy_grounding.repair_grounding(
        domains, valid, jnp.ones((4, 25), jnp.int8),
        jnp.asarray([True, True, False, True]),
        jnp.full((4, 3), -1, jnp.int8), max_repairs=repair_budget,
        promised=jnp.asarray([True, True, False]),
        promise_minimums=minimums,
    )

    # Prior failure and impossible minimums must survive the phase transition.
    assert result.feasible.tolist() == [True, repair_budget == 1, False, False]
    assert result.matching.tolist() == [
        [0, 1, -1], [0, 1, 2] if repair_budget else [-1, -1, -1],
        [-1, -1, -1], [-1, -1, -1],
    ]
    assert result.identity_masks.tolist() == [
        [1, 2, 0], [1, 2, 4] if repair_budget else [0, 0, 0],
        [0, 0, 0], [0, 0, 0],
    ]


@pytest.mark.jax
@pytest.mark.parametrize(
    ("capacity_dtype", "matching_dtype"),
    [(jnp.int32, jnp.int8), (jnp.int8, jnp.int32), (jnp.int32, jnp.int32)],
)
def test_minimum_repair_preserves_supplied_integer_types(
    capacity_dtype, matching_dtype,
):
    """Accept wider physical counts and saved witnesses during minimum repair.

    Args:
        capacity_dtype: Caller-supplied physical-copy count type.
        matching_dtype: Caller-supplied matching witness type.
    """
    # Reserved copies and the retained witness must share a valid phase carry.
    capacities = jnp.zeros((25,), capacity_dtype).at[:2].set(2)
    result = copy_grounding.repair_grounding(
        jnp.asarray([3, 3], jnp.uint32), jnp.asarray([True, True]),
        capacities, jnp.asarray(True),
        jnp.asarray([0, 1], matching_dtype), max_repairs=0,
        promised=jnp.asarray([True, True]),
        promise_minimums=jnp.zeros((25,), jnp.int8).at[0].set(1),
    )

    # The original public interface preserves a compatible saved witness type.
    assert bool(result.feasible)
    assert result.matching.dtype == matching_dtype
    assert result.matching.tolist() == [0, 1]
    assert result.identity_masks.tolist() == [3, 3]
