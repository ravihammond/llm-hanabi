# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve observer certifications across independent live-prefix outcomes."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group.grouped_query_cache import QueryDemand
from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import test_retained_prompt_prefix as prefix_cases


def _self_prefix_windows(state):
    """Build four independent prefixes and a separate visible conditional window.

    Args:
        state: Three-player registry with five cards per hand.

    Returns:
        Candidate IDs, counts, required identities, kinds, and owner seats.
    """
    # A second alternative for group zero uses Play instead of Finesse later.
    # All four one-card prefixes share fixed R2, then visible R3, reaching R4.
    cards = jnp.full_like(state.route_candidate_card_ids[0, :6], -1)
    attempts = jnp.asarray([0, 1, 2, 3, 0])
    cards = cards.at[:5, 0, 0].set(state.hand_card_ids[0, 0, attempts])
    cards = cards.at[:5, 0, 1].set(state.hand_card_ids[0, 0, 4])
    cards = cards.at[:5, 1, 0].set(state.hand_card_ids[0, 1, 0])
    cards = cards.at[5, 0, :2].set(state.hand_card_ids[0, jnp.asarray([1, 2]), 0])
    counts = jnp.zeros_like(state.route_candidate_counts[0, :6])
    counts = counts.at[:, 0].set(2).at[:5, 1].set(1)
    required = jnp.zeros_like(state.route_prerequisite_identity_masks[0, :6])
    required = required.at[:5, 0].set(1 << 1).at[:5, 1].set(1 << 2).at[5, 0].set(1 << 2)
    kinds = jnp.zeros_like(state.route_prerequisite_kinds[0, :6])
    kinds = kinds.at[:5, 0].set(int(hsm_types.RouteKind.PROMPT))
    kinds = kinds.at[:4, 1].set(int(hsm_types.RouteKind.FINESSE))
    kinds = kinds.at[4, 1].set(int(hsm_types.RouteKind.PLAY))
    kinds = kinds.at[5, 0].set(int(hsm_types.RouteKind.CONDITIONAL_FINESSE))
    owners = jnp.full_like(state.route_prerequisite_owners[0, :6], -1)
    owners = owners.at[:5, 0].set(0).at[:5, 1].set(1)
    return cards, counts, required, kinds, owners


def _self_prefix_records(state):
    """Replace the inherited historical records with six live alternatives.

    Args:
        state: Scalar observer bank with original hand IDs.

    Returns:
        Controlled retained grammar with four prefixes and one conditional group.
    """
    # Clear historical progress so only the new current windows constrain this
    # boundary. No native clue-history reconstruction is claimed for these rows.
    cards, counts, required, kinds, owners = _self_prefix_windows(state)
    memberships = jnp.zeros_like(state.route_variant_bits).at[0, :6].set(1)
    return candidate_storage.update(state,
        route_variant_bits=memberships,
        route_group_id=state.route_group_id.at[0, :6].set(jnp.asarray([0, 1, 2, 3, 0, 4], state.route_group_id.dtype)),
        route_focus_card_id=state.route_focus_card_id.at[0, :6].set(state.hand_card_ids[0, 2, 0]),
        route_identity_mask=state.route_identity_mask.at[0, :6].set(1 << 3),
        route_final_kind=state.route_final_kind.at[0, :6].set(int(hsm_types.RouteKind.PLAY)),
        route_prerequisite_count=state.route_prerequisite_count.at[0, :6].set(jnp.asarray([2, 2, 2, 2, 2, 1], state.route_prerequisite_count.dtype)),
        route_cursor=state.route_cursor.at[0, :6].set(0),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[0, :6].set(required),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, :6].set(kinds),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, :6].set(owners),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, :6].set(cards),
        route_candidate_counts=state.route_candidate_counts.at[0, :6].set(counts),
        route_candidate_indices=state.route_candidate_indices.at[0, :6].set(0),
        route_candidate_eligibility=state.route_candidate_eligibility.at[0, :5].set(2 | 32).at[0, 5].set(3),
        route_constraint_unavailable=state.route_constraint_unavailable.at[0, :6].set(0),
        route_constraint_starts=state.route_constraint_starts.at[0, :6].set(0),
    )


def _self_visible_prefix_query(future=False):
    """Prepare one hidden hand and physically fixed visible conditional suppliers.

    Args:
        future: Put the visible conditional window behind a fixed Play stage.

    Returns:
        Complete production repair arguments for the observer's own hand.
    """
    # Only Alice's five cards vary. Both other hands and all public ones are
    # charged to capacity, unlike the joint two-hidden-hand fixture used before.
    state, frame, _, _, unavailable, _ = prefix_cases._two_terminal_prefix_query()
    state = _self_prefix_records(state)
    if future:
        state = _future_visible_window(state)
    hands = ((6, 11, 16, 21, 1), (2, 7, 12, 17, 22), (3, 8, 13, 18, 23))
    physical = jnp.uint32(1) << jnp.asarray(hands, jnp.uint32)[None]
    capacities = hsm_types.IDENTITY_COPY_COUNTS.at[jnp.asarray([0, 5, 10, 15, 20])].add(-1)
    capacities = capacities.at[jnp.asarray(hands[1] + hands[2])].add(-1)
    rank_twos = sum(1 << identity for identity in (1, 6, 11, 16, 21))
    domains = jnp.asarray([rank_twos] * 4 + [1 << 1] + [0] * 5, jnp.uint32)[None, None, None]
    frame = frame._replace(
        domains=domains, valid=domains != 0, capacities=capacities[None, None, None],
        owner_cards=state.hand_card_ids[:, 0, None, None],
        distinct=jnp.zeros((1, 1, 1), jnp.bool_),
    )
    literal = copy_grounding.ground_domains(frame.domains, frame.valid, frame.capacities)
    return state, frame, literal, physical, unavailable, jnp.int32(0)


def _future_visible_window(state):
    """Move the conditional window behind an already fixed R2 connector.

    Args:
        state: Observer bank with the conditional window in row five.

    Returns:
        Equivalent retained grammar whose conditional response is still future.
    """
    # Copy the complete original window before replacing its current stage.
    cards = state.route_candidate_card_ids.at[0, 5, 1].set(state.route_candidate_card_ids[0, 5, 0])
    cards = cards.at[0, 5, 0].set(-1).at[0, 5, 0, 0].set(state.hand_card_ids[0, 0, 4])
    counts = state.route_candidate_counts.at[0, 5, :2].set(jnp.asarray([1, 2], state.route_candidate_counts.dtype))
    kinds = state.route_prerequisite_kinds.at[0, 5, 0].set(int(hsm_types.RouteKind.PLAY))
    kinds = kinds.at[0, 5, 1].set(int(hsm_types.RouteKind.CONDITIONAL_FINESSE))
    required = state.route_prerequisite_identity_masks.at[0, 5, 0].set(1 << 1).at[0, 5, 1].set(1 << 2)
    owners = state.route_prerequisite_owners.at[0, 5, 0].set(0).at[0, 5, 1].set(-1)
    return candidate_storage.update(state,
        route_candidate_card_ids=cards, route_candidate_counts=counts,
        route_prerequisite_kinds=kinds, route_prerequisite_identity_masks=required,
        route_prerequisite_owners=owners,
        route_prerequisite_count=state.route_prerequisite_count.at[0, 5].set(2),
        route_candidate_eligibility=state.route_candidate_eligibility.at[0, 5].set(1 | (3 << 5)),
    )


@pytest.mark.jax
@pytest.mark.parametrize("future", [False, True])
def test_self_observer_keeps_visible_certificate_without_live_prefix_overflow(future):
    """Retain exact own-hand support and visible R3 across 512 old outcomes.

    Args:
        future: Whether a fixed Play precedes the retained conditional window.
    """
    inputs = _self_visible_prefix_query(future)
    assert bool(inputs[2].feasible[0, 0, 0])
    assert inputs[1].valid.reshape(-1).tolist() == [True] * 5 + [False] * 5
    result = grouped_grounding.repair_query_frame(*inputs, demand=QueryDemand.REPORT)

    # Each earlier singleton may be any nonred rank two. Two retained group-zero
    # alternatives multiply the four independent colour outcomes to 512 choices.
    # The separate conditional window always has the same visible R3 supplier.
    nonred_twos = sum(1 << identity for identity in (6, 11, 16, 21))
    assert not bool(result.overflow)
    assert bool(result.grounding.feasible)
    assert result.grounding.identity_masks.tolist() == [nonred_twos] * 4 + [1 << 1] + [0] * 5
    expected = jnp.zeros((3, 5), jnp.uint32).at[1, 0].set(1 << 2)
    assert result.observation_masks.tolist() == expected.tolist()
