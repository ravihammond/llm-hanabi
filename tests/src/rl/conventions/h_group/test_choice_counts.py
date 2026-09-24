# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep complete-choice capacity exact before matching any explanation."""

import math
from types import SimpleNamespace

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import group_choices


def _independent_groups(sizes):
    """Build independent groups whose compatible Route counts are known.

    Args:
        sizes: Number of possible Routes in each independent group.

    Returns:
        A one-card record bank with fixed capacity and no prerequisite choices.
    """
    # An impossible group still has a member, but its focus cannot match the card.
    groups = []
    masks = []
    for group, size in enumerate(sizes):
        groups.extend([group] * max(size, 1))
        masks.extend([int(size > 0)] * max(size, 1))
    count = len(groups)
    capacity = 64
    groups.extend([-1] * (capacity - count))
    masks.extend([0] * (capacity - count))
    stages = (1, capacity, 4)

    # All compatible focuses name the same literal card; only group keys differ.
    return SimpleNamespace(
        hand_card_ids=jnp.asarray([[[0]]], jnp.int8),
        route_variant_bits=(jnp.arange(capacity)[None] < count).astype(jnp.uint32),
        route_group_id=jnp.asarray([groups], jnp.int16),
        route_focus_card_id=jnp.zeros((1, capacity), jnp.int8),
        route_identity_mask=jnp.asarray([masks], jnp.uint32),
        route_cursor=jnp.zeros((1, capacity), jnp.int8),
        route_prerequisite_count=jnp.zeros((1, capacity), jnp.int8),
        route_prerequisite_kinds=jnp.zeros(stages, jnp.int8),
        route_prerequisite_identity_masks=jnp.zeros(stages, jnp.uint32),
        route_candidate_card_ids=jnp.full(stages + (1,), -1, jnp.int8),
        route_candidate_indices=jnp.zeros(stages, jnp.int8),
        route_candidate_counts=jnp.zeros(stages, jnp.int8),
    )


@pytest.mark.jax
@pytest.mark.parametrize("sizes", [(), (2,) * 8, (2,) * 9, (2,) * 31, (2,) * 30 + (0,)])
def test_complete_choice_count_preserves_capacity_and_impossibility(sizes):
    """Count complete combinations without overflow or losing an impossible group.

    Args:
        sizes: Independent group sizes below, at, or beyond traversal capacity.
    """
    # Python integers provide an exact oracle even beyond signed 32-bit products.
    state = _independent_groups(sizes)
    plan = group_choices.prepare_choices(
        state, jnp.asarray([0], jnp.int8), jnp.asarray([1], jnp.uint32),
        jnp.asarray([[1]], jnp.uint32),
        forced_choices=state.route_variant_bits[0] != 0,
    )
    exact = math.prod(sizes)
    assert int(plan.count) == min(exact, group_choices.MAX_COMBINATIONS + 1)
    assert bool(plan.overflow) == (exact > group_choices.MAX_COMBINATIONS)
