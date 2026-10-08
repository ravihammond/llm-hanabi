# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep complete-choice capacity exact before matching any explanation."""

import math
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import group_choices
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import semantic_queries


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


def _weighted_interleaved_groups():
    """Build two interleaved groups with holes and unequal candidate counts.

    Returns:
        A route bank with six complete combinations and one impossible member.
    """
    # Group zero has two choices in row zero and one in row three. Group one
    # chooses row two or five; inactive holes and row six add no combinations.
    state = _independent_groups((1,) * 7)
    state.hand_card_ids = jnp.asarray([[[0, 1, 2]]], jnp.int8)
    state.route_group_id = state.route_group_id.at[0, :7].set(
        jnp.asarray([0, 0, 1, 0, 1, 1, 0], jnp.int16)
    )
    state.route_variant_bits = state.route_variant_bits.at[0, [1, 4]].set(0)
    state.route_identity_mask = state.route_identity_mask.at[0, 6].set(2)

    # Either hidden supplier can provide the first route's required identity.
    state.route_prerequisite_count = state.route_prerequisite_count.at[0, 0].set(1)
    state.route_prerequisite_kinds = state.route_prerequisite_kinds.at[0, 0, 0].set(
        int(hsm_types.RouteKind.PLAY)
    )
    state.route_prerequisite_identity_masks = (
        state.route_prerequisite_identity_masks.at[0, 0, 0].set(2)
    )
    state.route_candidate_card_ids = jnp.full((1, 64, 4, 2), -1, jnp.int8)
    state.route_candidate_card_ids = state.route_candidate_card_ids.at[0, 0, 0].set(
        jnp.asarray([1, 2], jnp.int8)
    )
    state.route_candidate_counts = state.route_candidate_counts.at[0, 0, 0].set(2)
    return state


def _candidate_padding_fixture(case):
    """Place candidate metadata in inactive holes or an impossible active Route.

    Args:
        case: Ordinary records, a high stable ID, or an unused multi-stage Prompt.

    Returns:
        An original bank with the same six feasible complete combinations.
    """
    # Physical positions stay fixed even when a card's stable ID is near capacity.
    state = _weighted_interleaved_groups()
    if case == "high_card":
        state.hand_card_ids = jnp.where(state.hand_card_ids == 2, 49, state.hand_card_ids)
        state.route_candidate_card_ids = jnp.where(
            state.route_candidate_card_ids == 2, 49, state.route_candidate_card_ids
        )
    if case in ("inactive_prefix", "impossible_prefix"):
        row = 1 if case == "inactive_prefix" else 6
        state.route_prerequisite_count = state.route_prerequisite_count.at[0, row].set(2)
        state.route_prerequisite_kinds = state.route_prerequisite_kinds.at[0, row, :2].set(
            int(hsm_types.RouteKind.PROMPT)
        )
        state.route_prerequisite_identity_masks = (
            state.route_prerequisite_identity_masks.at[0, row, :2].set(jnp.asarray([2, 4], jnp.uint32))
        )
        state.route_candidate_card_ids = state.route_candidate_card_ids.at[0, row, :2].set(
            jnp.asarray([[1, 2], [1, 2]], jnp.int8)
        )
        state.route_candidate_counts = state.route_candidate_counts.at[0, row, :2].set(2)
    return state


@pytest.mark.jax
@pytest.mark.parametrize("case", ("ordinary", "high_card", "inactive_prefix", "impossible_prefix"))
def test_complete_choices_preserve_interleaved_weighted_route_order(case):
    """Decode complete prescriptions in their original mixed-radix order.

    Args:
        case: Original padding, high card ID, or unused Prompt candidate metadata.
    """
    # Prepare original route choices without inspecting the decoder's intervals.
    state = _candidate_padding_fixture(case)
    plan = group_choices.prepare_choices(
        state, state.hand_card_ids[0, 0], jnp.asarray([1, 6, 6], jnp.uint32),
        jnp.asarray([[1, 2, 4]], jnp.uint32),
        forced_choices=state.route_variant_bits[0] != 0,
    )
    assert int(plan.count) == 6
    assert not bool(plan.overflow)
    # Active impossible alternatives still participate in the prefix-capacity check.
    assert bool(group_choices.has_prefix_alternatives(state, plan)) == (case == "impossible_prefix")
    full = int(hsm_types.FULL_IDENTITY_MASK)
    expected = (
        ([0, 2], [full, 2, full]), ([0, 2], [full, full, 2]),
        ([2, 3], [full, full, full]), ([0, 5], [full, 2, full]),
        ([0, 5], [full, full, 2]), ([3, 5], [full, full, full]),
    )
    decode = jax.jit(lambda cursor: group_choices.decode_choice(state, plan, cursor))
    cursor = group_choices.first_choice(plan)

    # Every original connector keeps its place, even across holes and other groups.
    for routes, restrictions in expected:
        selected, local, feasible, counts, _ = decode(cursor)
        assert jnp.flatnonzero(selected).tolist() == routes
        assert local.tolist() == restrictions
        assert bool(feasible)
        cursor = group_choices.next_choice(cursor, counts)
    assert int(cursor.combination) == len(expected)


@pytest.mark.jax
@pytest.mark.parametrize("representation", ("packed", "boolean", "multidimensional"))
def test_pending_groups_preserve_query_membership(representation):
    """Route only queries containing an original unfinished prerequisite.

    Args:
        representation: Packed observer bits or Boolean query membership axes.
    """
    # Completed siblings and another focus cannot introduce a missing dependency.
    state = _independent_groups((1,) * 6)
    state.route_group_id = state.route_group_id.at[0, :6].set(
        jnp.asarray([0, 0, 1, 0, -1, 2], jnp.int16)
    )
    state.route_focus_card_id = state.route_focus_card_id.at[0, 3].set(1)
    state.route_prerequisite_count = state.route_prerequisite_count.at[0, :6].set(
        jnp.asarray([1, 1, 2, 1, 1, 0], jnp.int8)
    )
    state.route_cursor = state.route_cursor.at[0, :6].set(
        jnp.asarray([0, 1, 0, 1, 0, 0], jnp.int8)
    )
    state.route_variant_bits = jnp.zeros_like(state.route_variant_bits).at[0, :6].set(
        jnp.asarray([1, 2, 0, 4, 1 << 31, 8], jnp.uint32)
    )

    # The pending inactive row contributes nothing; observer 31 remains intact.
    if representation == "packed":
        membership = state.route_variant_bits
        expected = jnp.asarray([(1 << 31) | 1], jnp.uint32)
    else:
        membership = jnp.zeros((1, 4, 64), jnp.bool_)
        membership = membership.at[0, jnp.arange(4), jnp.asarray([1, 0, 3, 4])].set(True)
        expected = jnp.asarray([[False, True, False, True]])
        if representation == "multidimensional":
            membership = jnp.stack((membership, jnp.zeros_like(membership)), axis=1)
            expected = jnp.stack((expected, jnp.zeros_like(expected)), axis=1)

    result = jax.jit(lambda rows: group_choices.pending_membership_union(state, rows))(
        membership
    )
    assert result.dtype == expected.dtype
    assert jnp.array_equal(result, expected)

    # Production query routing selects the same original bits, including bit 31.
    coordinates = jnp.asarray([[0, 31], [0, 1], [0, 0], [0, 2], [0, 3]])
    program = SimpleNamespace(state=state)
    actual = semantic_queries.conditional_query_mask(program, coordinates)
    assert actual.tolist() == [True, False, True, False, False]


def _mixed_group_fixture(case):
    """Build active siblings, an inactive sibling, and independent focus keys.

    Args:
        case: Pending, forced, completed, omitted, or incompatible membership case.

    Returns:
        Original bank, forced rows, and optional omitted supplier card.
    """
    # Only the first three rows share a group; another focus and legacy rows differ.
    state = _independent_groups((1,) * 6)
    state.hand_card_ids = jnp.asarray([[[0, 1]]], jnp.int8)
    state.route_group_id = state.route_group_id.at[0, :6].set(
        jnp.asarray([0, 0, 0, 0, -1, -1], jnp.int16)
    )
    state.route_focus_card_id = state.route_focus_card_id.at[0, 3].set(1)
    state.route_variant_bits = state.route_variant_bits.at[0, 2].set(0)
    forced = jnp.zeros((64,), jnp.bool_)
    if case in ("first", "later", "zero_weight", "inactive", "completed"):
        forced = forced.at[int(case == "later")].set(True)
    if case == "whole":
        forced = forced.at[:2].set(True)
    if case in ("pending", "inactive", "completed", "omitted"):
        row = 2 if case == "inactive" else 1
        state.route_prerequisite_count = state.route_prerequisite_count.at[0, row].set(1)
        state.route_prerequisite_identity_masks = (
            state.route_prerequisite_identity_masks.at[0, row, 0].set(2)
        )
        state.route_candidate_card_ids = state.route_candidate_card_ids.at[0, row, 0, 0].set(1)
        state.route_candidate_counts = state.route_candidate_counts.at[0, row, 0].set(1)
        if case == "completed":
            state.route_cursor = state.route_cursor.at[0, row].set(1)
    if case == "zero_weight":
        state.route_identity_mask = state.route_identity_mask.at[0, 0].set(4)
    return state, forced, 1 if case == "omitted" else None


@pytest.mark.jax
@pytest.mark.parametrize(
    "case", (
        "none", "first", "later", "whole", "pending", "inactive", "completed",
        "omitted", "zero_weight",
    )
)
def test_group_choices_preserve_pending_and_partial_forced_membership(case):
    """Keep complete group counts and original first-member behavior unchanged.

    Args:
        case: Original pending or forced membership that determines group choices.
    """
    # An explicit host oracle includes zero-weight members when choosing a leader.
    state, forced, omitted = _mixed_group_fixture(case)
    plan = group_choices.prepare_choices(
        state, jnp.asarray([0, 1], jnp.int8), jnp.asarray([3, 3], jnp.uint32),
        jnp.asarray([[1, 2]], jnp.uint32), omitted, forced,
    )
    conditional = [False] * 64
    conditional[:2] = [
        case in (
            "first", "whole", "pending", "inactive", "completed", "omitted",
            "zero_weight",
        ),
        case in ("later", "whole", "pending", "omitted"),
    ]
    leaders = [conditional[0]] + [False] * 63
    weights = [int(case != "zero_weight"), 1, 0, 1, 1, 1] + [0] * 58
    totals = [weights[0] + 1] * 3 + [1, 1, 1] + [0] * 58
    ends = [weights[0], weights[0] + 1, 0, 1, 1, 1] + [0] * 58
    assert plan.conditional.tolist() == conditional
    assert bool(plan.groups_complete) == (conditional[0] == conditional[1])
    assert plan.representatives.tolist() == leaders
    assert plan.weights.tolist() == weights
    assert plan.group_weights.tolist() == totals
    assert plan.route_ends.tolist() == ends
    assert int(plan.count) == (totals[0] if leaders[0] else 1)
    assert not bool(plan.overflow)
