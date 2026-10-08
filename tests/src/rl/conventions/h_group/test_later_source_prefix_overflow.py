# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve dependent Prompt support after a fixed earlier supplier.

The complete deck and retained records describe a controlled query boundary,
not a claimed native clue history or an approved replay.
"""

import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import promise_frames
from rl.conventions.h_group import route_store
from tests.src.rl.conventions.h_group import finesse_connection_test_support
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.conventions.h_group import test_dependent_prefix_overflow as pair_cases


def _insert_later_pair(state, group):
    """Insert an observer pair after the existing other-hand W1 supplier.

    Args:
        state: Initialized state with previously inserted groups.
        group: Observer pair group, zero or one.

    Returns:
        State containing the three-stage retained Route.
    """
    # Both new prerequisite claims name the same already-promised W1 card.
    record = pair_cases._record(state, group, 2, 22)
    cards = record["route_candidate_card_ids"]
    cards = cards.at[0, 0, 0].set(state.hand_card_ids[0, 1, 4])
    cards = cards.at[0, 1, :3].set(
        state.hand_card_ids[0, 0, jnp.asarray([2 * group, 2 * group + 1, 4])]
    )
    cards = cards.at[0, 2, :2].set(state.hand_card_ids[0, 2, jnp.asarray([0, 1])])
    kinds = [int(hsm_types.RouteKind.PLAY), int(hsm_types.RouteKind.PROMPT),
             int(hsm_types.RouteKind.PROMPT)]
    record.update(
        route_prerequisite_count=jnp.asarray([3], jnp.int8),
        route_prerequisite_identity_masks=record["route_prerequisite_identity_masks"].at[0, :3].set(
            jnp.asarray([1 << 15, 1 << 20, 1 << 21], jnp.uint32)
        ),
        route_prerequisite_kinds=record["route_prerequisite_kinds"].at[0, :3].set(
            jnp.asarray(kinds, jnp.int8)
        ),
        route_prerequisite_owners=record["route_prerequisite_owners"].at[0, :3].set(
            jnp.asarray([1, 0, 2], jnp.int8)
        ),
        route_candidate_card_ids=cards,
        route_candidate_counts=record["route_candidate_counts"].at[0, :3].set(
            jnp.asarray([1, 3, 2], jnp.int8)
        ),
        route_candidate_eligibility=jnp.asarray([1 | (4 << 5) | (2 << 10)], jnp.uint32),
    )
    return route_store.insert_route(state, valid=jnp.asarray([True]), record=record)


def _later_pairs_query():
    """Build the physical two-hand query with observer sources at stage one.

    Returns:
        Arguments for exhaustive production query repair.
    """
    # The actual weak pairs already satisfy the later mandatory-red condition.
    hands = {0: (5, 5, 10, 10, 20), 1: (0, 20, 0, 20, 15), 2: (1, 21, 22, 16, 17)}
    authority = semantic_test_fixtures.authority_boundary(3, hands, fireworks=(0, 0, 0, 0, 0))
    authority = finesse_connection_test_support.complete_deck(authority, hands)
    physical_counts = jnp.sum(authority.player_hands[0], axis=(0, 1))
    physical_counts += jnp.sum(authority.deck[0, 15:], axis=0)
    assert physical_counts.reshape(-1).tolist() == hsm_types.IDENTITY_COPY_COUNTS.tolist()
    state = h_group.HSM(game_topology.Topology.standard(3)).initialize(authority)
    for group in range(2):
        state = _insert_later_pair(state, group)
    for group in (2, 3):
        state = pair_cases._insert_pair(state, group)
    state = pair_cases._insert_role_alternatives(state)
    state = grouped_grounding.select_query_bank(state, jnp.int32(0), jnp.int32(0))
    # The preceding W1 advances white to W2; B1 remains in incoming domains so
    # the original supplier-eligible prefix positions are still attempted.
    observer = sum(1 << identity for identity in (0, 5, 10, 16, 20))
    actor = sum(1 << identity for identity in (0, 5, 10, 15, 20))
    domains = jnp.asarray([observer] * 4 + [1 << 20] + [actor] * 4 + [1 << 15], jnp.uint32)
    domains = domains[None, None, None]
    physical = jnp.uint32(1) << jnp.asarray(tuple(hands.values()), jnp.uint32)[None]
    capacities = hsm_types.IDENTITY_COPY_COUNTS.at[jnp.asarray(hands[2])].add(-1)
    frame = promise_frames.AssignmentFrames(
        domains, jnp.ones_like(domains, jnp.bool_), capacities[None, None, None],
        state.hand_card_ids[:, 0, None, None], state.hand_card_ids[:, 1, None, None],
        jnp.ones((1, 1, 1), jnp.bool_),
    )
    literal = copy_grounding.ground_domains(frame.domains, frame.valid, frame.capacities)
    return state, frame, literal, physical, jnp.zeros((1,), jnp.uint32), jnp.int32(1)


def _assert_matching(matching, capacities):
    """Check the accepted pair relation and every physical identity capacity.

    Args:
        matching: One returned ten-card witness in observer then actor order.
        capacities: Physical capacities after subtracting the visible hand.
    """
    # Red padding is allowed even when both weak originals use another color.
    values = matching.tolist()
    assert values[4] == 20
    assert values[9] == 15
    for start, allowed in ((0, {0, 5, 10, 16}), (2, {0, 5, 10, 16}),
                           (5, {0, 5, 10, 20}), (7, {0, 5, 10, 20})):
        pair = set(values[start:start + 2])
        assert pair <= allowed
        colors = {identity // 5 for identity in pair}
        assert len(colors | {0}) <= 2
    assert all(values.count(identity) <= int(capacities[identity]) for identity in range(25))


@pytest.mark.jax
def test_later_prompt_sources_preserve_support_without_outcome_overflow():
    """Retain full support when a fixed supplier precedes each observer source."""
    # The 402-to-42 traversal prediction is unmeasured; only semantic outputs
    # and the production overflow contract are asserted at this query seam.
    inputs = _later_pairs_query()
    state, frame, literal, *_ = inputs
    assert not bool(state.capacity_overflow[0])
    assert bool(literal.feasible[0, 0, 0])
    assert int(jnp.sum(state.route_variant_bits[0] != 0)) == 6
    assert state.route_prerequisite_count[0, :6].tolist() == [3, 3, 2, 2, 1, 1]
    kinds = [int(hsm_types.RouteKind.PLAY), int(hsm_types.RouteKind.PROMPT),
             int(hsm_types.RouteKind.PROMPT)]
    assert state.route_prerequisite_kinds[0, :2, :3].tolist() == [kinds, kinds]
    assert state.route_prerequisite_kinds[0, 4:6, 0].tolist() == [
        int(hsm_types.RouteKind.PLAY), int(hsm_types.RouteKind.FINESSE)
    ]
    result = grouped_grounding.repair_query_frame(*inputs)
    assert not bool(result.overflow)
    assert bool(result.grounding.feasible)
    observer = sum(1 << identity for identity in (0, 5, 10, 16))
    actor = sum(1 << identity for identity in (0, 5, 10, 20))
    expected = [observer] * 4 + [1 << 20] + [actor] * 4 + [1 << 15]
    assert result.grounding.identity_masks.tolist() == expected
    _assert_matching(result.grounding.matching, frame.capacities[0, 0, 0])
    focus = jnp.zeros_like(result.focus_masks).at[:6].set(
        jnp.asarray([1 << 22, 1 << 22, 1 << 17, 1 << 17, 1 << 22, 1 << 22], jnp.uint32)
    )
    candidates = jnp.zeros_like(result.candidate_bits).at[:2, :3].set(jnp.asarray([1, 4, 2], jnp.uint8))
    candidates = candidates.at[2:4, :2].set(jnp.asarray([4, 2], jnp.uint8))
    candidates = candidates.at[4:6, 0].set(1)
    assert result.focus_masks.tolist() == focus.tolist()
    assert result.candidate_bits.tolist() == candidates.tolist()


def _insert_white_reader(state, source_index=1):
    """Retain a visible W2 attempt after W1 and an observer B1 prefix.

    Args:
        state: Empty initialized three-player convention state.
        source_index: One for W1 first, or two for W1 followed by R1.

    Returns:
        State containing one Route with fixed earlier suppliers and a B3 focus.
    """
    # The W2 prefix is weak; only the selected W1/B1/B2 and focus are prescribed.
    record = pair_cases._record(state, 0, 2, 22)
    cards = record["route_candidate_card_ids"]
    cards = cards.at[0, 0, 0].set(state.hand_card_ids[0, 1, 0])
    if source_index == 2:
        cards = cards.at[0, 1, 0].set(state.hand_card_ids[0, 2, 3])
    cards = cards.at[0, source_index, :3].set(state.hand_card_ids[0, 0, :3])
    cards = cards.at[0, source_index + 1, :2].set(state.hand_card_ids[0, 2, :2])
    identities = [15] + ([0] if source_index == 2 else []) + [20, 21]
    owners = [1] + ([2] if source_index == 2 else []) + [0, 2]
    kinds = [int(hsm_types.RouteKind.PLAY)] * source_index + [int(hsm_types.RouteKind.PROMPT)] * 2
    count = source_index + 2
    choices = [1] * source_index + [4, 2]
    record.update(
        route_prerequisite_count=jnp.asarray([count], jnp.int8),
        route_prerequisite_identity_masks=record["route_prerequisite_identity_masks"].at[0, :count].set(
            jnp.asarray([1 << identity for identity in identities], jnp.uint32)
        ),
        route_prerequisite_kinds=record["route_prerequisite_kinds"].at[0, :count].set(
            jnp.asarray(kinds, jnp.int8)
        ),
        route_prerequisite_owners=record["route_prerequisite_owners"].at[0, :count].set(
            jnp.asarray(owners, jnp.int8)
        ),
        route_candidate_card_ids=cards,
        route_candidate_counts=record["route_candidate_counts"].at[0, :count].set(
            jnp.asarray([1] * source_index + [3, 2], jnp.int8)
        ),
        route_candidate_eligibility=jnp.asarray(
            [sum(bits << (5 * stage) for stage, bits in enumerate(choices))], jnp.uint32
        ),
    )
    return route_store.insert_route(state, valid=jnp.asarray([True]), record=record)


def _forbidden_white_query(source_index=1):
    """Prepare a physical boundary where source white makes a later W2 unsafe.

    Args:
        source_index: One for W1 first, or two for additional visible R1.

    Returns:
        Arguments for ordinary exhaustive production query repair.
    """
    # This arranged retained grammar makes no claim about an executed clue history.
    visible_red = 0 if source_index == 2 else 1
    hands = {0: (5, 5, 20, 3, 8), 1: (15, 12, 18, 7, 13), 2: (16, 21, 22, visible_red, 2)}
    authority = semantic_test_fixtures.authority_boundary(3, hands, fireworks=(0, 0, 0, 0, 0))
    authority = finesse_connection_test_support.complete_deck(authority, hands)
    physical_counts = jnp.sum(authority.player_hands[0], axis=(0, 1))
    physical_counts += jnp.sum(authority.deck[0, 15:], axis=0)
    assert physical_counts.reshape(-1).tolist() == hsm_types.IDENTITY_COPY_COUNTS.tolist()
    state = h_group.HSM(game_topology.Topology.standard(3)).initialize(authority)
    state = _insert_white_reader(state, source_index)
    state = grouped_grounding.select_query_bank(state, jnp.int32(0), jnp.int32(0))
    # Literal grounding permits another W2; the later response supplies its ban.
    source = sum(1 << identity for identity in (source_index - 1, 5, 10, 16, 20))
    domains = jnp.asarray([source] * 2 + [1 << i for i in hands[0][2:] + hands[1]], jnp.uint32)
    domains = domains[None, None, None]
    physical = jnp.uint32(1) << jnp.asarray(tuple(hands.values()), jnp.uint32)[None]
    capacities = hsm_types.IDENTITY_COPY_COUNTS.at[jnp.asarray(hands[2])].add(-1)
    frame = promise_frames.AssignmentFrames(
        domains, jnp.ones_like(domains, jnp.bool_), capacities[None, None, None],
        state.hand_card_ids[:, 0, None, None], state.hand_card_ids[:, 1, None, None],
        jnp.ones((1, 1, 1), jnp.bool_),
    )
    literal = copy_grounding.ground_domains(frame.domains, frame.valid, frame.capacities)
    return state, frame, literal, physical, jnp.zeros((1,), jnp.uint32), jnp.int32(1)


@pytest.mark.jax
@pytest.mark.parametrize("source_index", [1, 2])
def test_later_source_board_preserves_forbidden_white(source_index):
    """Preserve the forbidden white color and both earlier board effects.

    Args:
        source_index: Position of the source after one or two fixed suppliers.
    """
    # Source white would advance to W3 before the visible W2 attempt. Using the
    # initial board for the certificate would miss this assignment-dependent ban.
    inputs = _forbidden_white_query(source_index)
    state, frame, literal, *_ = inputs
    assert not bool(state.capacity_overflow[0])
    assert int(jnp.sum(state.route_variant_bits[0] != 0)) == 1
    assert int(state.route_prerequisite_count[0, 0]) == source_index + 2
    assert bool(literal.feasible[0, 0, 0])
    assert bool(jnp.all((literal.identity_masks[0, 0, 0, :2] & (1 << 16)) != 0))
    result = grouped_grounding.repair_query_frame(*inputs)
    assert not bool(result.overflow)
    assert bool(result.grounding.feasible)
    red = source_index - 1
    supported = (1 << red) | (1 << 5) | (1 << 10)
    fixed = [20, 3, 8, 15, 12, 18, 7, 13]
    assert result.grounding.identity_masks.tolist() == [supported] * 2 + [1 << i for i in fixed]
    matching = result.grounding.matching.tolist()
    assert all(identity in (red, 5, 10) for identity in matching[:2])
    assert matching[2:] == fixed
    capacities = frame.capacities[0, 0, 0].tolist()
    assert all(matching.count(identity) <= capacities[identity] for identity in range(25))
    focus = jnp.zeros_like(result.focus_masks).at[0].set(1 << 22)
    candidates = jnp.zeros_like(result.candidate_bits).at[0, :source_index + 2].set(
        jnp.asarray([1] * source_index + [4, 2], jnp.uint8)
    )
    assert result.focus_masks.tolist() == focus.tolist()
    assert result.candidate_bits.tolist() == candidates.tolist()
