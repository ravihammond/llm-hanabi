# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep outcome-dependent hidden duties in observer certificate intersections."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group.grouped_query_cache import QueryDemand
from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import test_retained_prompt_prefix as prefix_cases


def _hidden_duty_windows(state):
    """Describe a live prefix and two interacting conditional windows.

    Args:
        state: Three-player registry with five Stable Card IDs per hand.

    Returns:
        Original candidates, counts, required identities, kinds, and owners.
    """
    # Prefix x precedes fixed R2. Other windows mention h and z, never x,
    # so cross-group prefix isolation alone cannot protect their certificates.
    cards = jnp.full_like(state.route_candidate_card_ids[0, :3], -1)
    cards = cards.at[0, 0, :2].set(state.hand_card_ids[0, 0, jnp.asarray([0, 3])])
    cards = cards.at[0, 1, 0].set(state.hand_card_ids[0, 1, 3])
    cards = cards.at[1, 0, 0].set(state.hand_card_ids[0, 0, 1])
    cards = cards.at[1, 0, 1].set(state.hand_card_ids[0, 1, 2])
    cards = cards.at[2, 0, :2].set(state.hand_card_ids[0, 0, jnp.asarray([1, 2])])
    counts = jnp.zeros_like(state.route_candidate_counts[0, :3])
    counts = counts.at[:, 0].set(2).at[0, 1].set(1)
    required = jnp.zeros_like(state.route_prerequisite_identity_masks[0, :3])
    required = required.at[0, 0].set(1 << 1).at[0, 1].set(1 << 2)
    required = required.at[1:, 0].set(1 << 11)
    kinds = jnp.zeros_like(state.route_prerequisite_kinds[0, :3])
    kinds = kinds.at[0, 0].set(int(hsm_types.RouteKind.PROMPT))
    kinds = kinds.at[0, 1].set(int(hsm_types.RouteKind.FINESSE))
    kinds = kinds.at[1:, 0].set(int(hsm_types.RouteKind.CONDITIONAL_FINESSE))
    owners = jnp.full_like(state.route_prerequisite_owners[0, :3], -1)
    owners = owners.at[0, 0].set(0).at[0, 1].set(1)
    return cards, counts, required, kinds, owners


def _hidden_duty_records(state):
    """Install three separate groups with one varying hidden response duty.

    Args:
        state: Scalar observer bank supplying original hand identities.

    Returns:
        Controlled retained records with all inherited histories cleared.
    """
    # This tests the retained-record contract, not a reconstructed native history.
    # In particular, the hidden-only [h,z] window is a controlled source case.
    cards, counts, required, kinds, owners = _hidden_duty_windows(state)
    # Both groups share one G3 focus, charging its useful promise only once.
    focuses = jnp.stack((state.hand_card_ids[0, 1, 4],
                        state.hand_card_ids[0, 2, 0], state.hand_card_ids[0, 2, 0]))
    return candidate_storage.update(state,
        route_variant_bits=jnp.zeros_like(state.route_variant_bits).at[0, :3].set(1),
        route_group_id=state.route_group_id.at[0, :3].set(jnp.arange(3, dtype=state.route_group_id.dtype)),
        route_focus_card_id=state.route_focus_card_id.at[0, :3].set(focuses),
        route_identity_mask=state.route_identity_mask.at[0, :3].set(jnp.asarray([1 << 3, 1 << 12, 1 << 12], jnp.uint32)),
        route_final_kind=state.route_final_kind.at[0, :3].set(int(hsm_types.RouteKind.PLAY)),
        route_prerequisite_count=state.route_prerequisite_count.at[0, :3].set(jnp.asarray([2, 1, 1], state.route_prerequisite_count.dtype)),
        route_cursor=state.route_cursor.at[0, :3].set(0),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[0, :3].set(required),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, :3].set(kinds),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, :3].set(owners),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, :3].set(cards),
        route_candidate_counts=state.route_candidate_counts.at[0, :3].set(counts),
        route_candidate_indices=state.route_candidate_indices.at[0, :3].set(0),
        route_candidate_eligibility=state.route_candidate_eligibility.at[0, :3].set(jnp.asarray([2 | 32, 3, 3], state.route_candidate_eligibility.dtype)),
        route_constraint_unavailable=state.route_constraint_unavailable.at[0, :3].set(0),
        route_constraint_starts=state.route_constraint_starts.at[0, :3].set(0),
    )


def _hidden_duty_query():
    """Prepare two physical prefix outcomes with different unique hidden duties.

    Returns:
        Production self-query arguments with only the observer's hand hidden.
    """
    # One visible copy each of Y2, B2, and G2 leaves one hidden copy of each.
    # Choosing x=Y2 forces (h,z)=(G2,B2); x=B2 forces (h,z)=(Y2,G2).
    state, frame, _, _, unavailable, _ = prefix_cases._two_terminal_prefix_query()
    state = _hidden_duty_records(state)
    hands = ((6, 11, 21, 1, 4), (6, 21, 11, 2, 3), (12, 18, 7, 17, 22))
    physical = jnp.uint32(1) << jnp.asarray(hands, jnp.uint32)[None]
    capacities = hsm_types.IDENTITY_COPY_COUNTS.at[jnp.asarray([0, 5, 10, 15, 20])].add(-1)
    capacities = capacities.at[jnp.asarray(hands[1] + hands[2])].add(-1)
    masks = [(1 << 1) | (1 << 6) | (1 << 21), (1 << 6) | (1 << 11),
             (1 << 21) | (1 << 11), 1 << 1, 1 << 4]
    domains = jnp.asarray(masks + [0] * 5, jnp.uint32)[None, None, None]
    frame = frame._replace(
        domains=domains, valid=domains != 0, capacities=capacities[None, None, None],
        owner_cards=state.hand_card_ids[:, 0, None, None],
        distinct=jnp.zeros((1, 1, 1), jnp.bool_),
    )
    literal = copy_grounding.ground_domains(frame.domains, frame.valid, frame.capacities)
    return state, frame, literal, physical, unavailable, jnp.int32(0)


@pytest.mark.jax
def test_live_prefix_outcomes_preserve_hidden_duties_before_observer_intersection():
    """Do not invent a visible G2 certificate by merging two hidden duties."""
    inputs = _hidden_duty_query()
    assert bool(inputs[2].feasible[0, 0, 0])
    result = grouped_grounding.repair_query_frame(*inputs, demand=QueryDemand.REPORT)

    # When h=G2, the [h,z] window requires h, preventing its deferral to the
    # visible G2. When z=G2, h cannot respond and that visible supplier is certain.
    # Their intersection is empty. A premature union makes [h,z] ambiguous,
    # loses h's first-outcome duty, and incorrectly certifies the visible G2.
    expected = [(1 << 6) | (1 << 21), (1 << 6) | (1 << 11),
                (1 << 21) | (1 << 11), 1 << 1, 1 << 4] + [0] * 5
    assert not bool(result.overflow)
    assert bool(result.grounding.feasible)
    assert result.grounding.identity_masks.tolist() == expected
    assert result.observation_masks.tolist() == [[0] * 5 for _ in range(3)]
