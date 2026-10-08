# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Fold live prefixes past overlapping records that impose only identities."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import test_retained_prompt_prefix as prefix_cases


def _prefixes_with_identity_only_focuses():
    """Add neutral retained focus records to every original live prefix.

    Returns:
        Production repair arguments with four additional identity-only Routes.
    """
    # This is a controlled retained-record grammar boundary, not a replay claim.
    # Each extra meaning repeats an existing rank-two domain without promising
    # a useful copy; ordinary Play or Save records would add such a promise.
    state, *inputs = prefix_cases._four_live_pair_query()
    focuses = state.hand_card_ids[0, jnp.asarray([0, 0, 1, 1]), jnp.asarray([0, 2, 0, 2])]
    rank_twos = sum(1 << identity for identity in (1, 6, 11, 16, 21))
    retired = int(hsm_types.RouteKind.PLAY) | hsm_types.ROUTE_IDENTITY_ONLY_FLAG
    state = candidate_storage.update(
        state,
        route_variant_bits=state.route_variant_bits.at[0, 4:8].set(1),
        route_group_id=state.route_group_id.at[0, 4:8].set(jnp.arange(4, 8, dtype=state.route_group_id.dtype)),
        route_focus_card_id=state.route_focus_card_id.at[0, 4:8].set(focuses),
        route_identity_mask=state.route_identity_mask.at[0, 4:8].set(rank_twos),
        route_final_kind=state.route_final_kind.at[0, 4:8].set(retired),
        route_prerequisite_count=state.route_prerequisite_count.at[0, 4:8].set(0),
        route_cursor=state.route_cursor.at[0, 4:8].set(0),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[0, 4:8].set(0),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 4:8].set(0),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, 4:8].set(-1),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, 4:8].set(-1),
        route_candidate_counts=state.route_candidate_counts.at[0, 4:8].set(0),
        route_candidate_indices=state.route_candidate_indices.at[0, 4:8].set(0),
        route_candidate_eligibility=state.route_candidate_eligibility.at[0, 4:8].set(0),
        route_constraint_unavailable=state.route_constraint_unavailable.at[0, 4:8].set(0),
        route_constraint_starts=state.route_constraint_starts.at[0, 4:8].set(0),
    )
    return state, *inputs


@pytest.mark.jax
def test_identity_only_focus_overlap_preserves_live_prefix_support_without_overflow():
    """Keep complete support without revisiting 1,296 unused color outcomes."""
    inputs = _prefixes_with_identity_only_focuses()
    assert bool(inputs[2].feasible[0, 0, 0])
    result = grouped_grounding.repair_query_frame(*inputs)

    # Every prefix now overlaps another group's focus, but those meanings read
    # no prefix-domain cardinality and impose no new matching restriction.
    rank_twos = sum(1 << identity for identity in (1, 6, 11, 16, 21))
    red_prefix = rank_twos ^ (1 << 1)
    yellow_prefix = rank_twos ^ (1 << 6)
    expected = [red_prefix] * 4 + [1 << 1] + [yellow_prefix] * 4 + [1 << 6]
    assert not bool(result.overflow)
    assert bool(result.grounding.feasible)
    assert result.grounding.identity_masks.tolist() == expected
    matching = result.grounding.matching.astype(jnp.int32)
    assert bool(jnp.all(matching >= 0))
    assert bool(jnp.all((jnp.left_shift(jnp.uint32(1), matching) & jnp.asarray(expected, jnp.uint32)) != 0))
    assert bool(jnp.all(jnp.bincount(matching, length=25) <= inputs[1].capacities[0, 0, 0]))

    # Check every row and padded stage, including support for the newly added
    # identity-only focuses and zero supplier output for their completed Routes.
    focus = jnp.zeros_like(result.focus_masks).at[:8].set(jnp.asarray(
        [1 << 3, 1 << 3, 1 << 8, 1 << 8,
         red_prefix, red_prefix, yellow_prefix, yellow_prefix], jnp.uint32,
    ))
    candidates = jnp.zeros_like(result.candidate_bits).at[:4, :2].set(jnp.asarray([[4, 1]] * 4, jnp.uint8))
    assert result.focus_masks.tolist() == focus.tolist()
    assert result.candidate_bits.tolist() == candidates.tolist()
