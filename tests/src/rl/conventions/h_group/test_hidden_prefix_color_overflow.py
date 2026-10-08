# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Require exact color support for a hidden terminal Prompt reader.

This controlled retained-grammar boundary has physical hands and a complete
deck. It does not claim an executed native clue history or approved replay.
"""

import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_relationships
from rl.conventions.h_group import promise_frames
from rl.conventions.h_group import route_store
from tests.src.rl.conventions.h_group import finesse_connection_test_support
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.conventions.h_group import test_dependent_prefix_overflow as dependent_cases


def _insert_two_stage(state, group):
    """Insert the hidden-reader Route or one actor-hand fixed-reader Route.

    Args:
        state: Initialized state containing any earlier fixture Routes.
        group: Zero for the hidden reader, one or two for the actor pairs.

    Returns:
        State with one complete two-stage Prompt Route inserted normally.
    """
    # Blue's pair and later reader share owner zero. White's pairs instead
    # require red padding through the visible R2 preceding their W2 supplier.
    if group == 0:
        owner, source_slots, reader_owner, reader_slots = 0, [0, 1, 2], 0, [3, 4]
        connector, focus_slot = 20, 3
    else:
        start = 2 * (group - 1)
        owner, source_slots, reader_owner, reader_slots = 1, [start, start + 1, 4], 2, [0, 1]
        connector, focus_slot = 15, 2
    record = dependent_cases._record(state, group, focus_slot, connector + 2)
    cards = record["route_candidate_card_ids"]
    cards = cards.at[0, 0, :3].set(state.hand_card_ids[0, owner, jnp.asarray(source_slots)])
    cards = cards.at[0, 1, :2].set(state.hand_card_ids[0, reader_owner, jnp.asarray(reader_slots)])
    record.update(
        route_prerequisite_count=jnp.asarray([2], jnp.int8),
        route_prerequisite_identity_masks=record["route_prerequisite_identity_masks"].at[0, :2].set(
            jnp.asarray([1 << connector, 1 << (connector + 1)], jnp.uint32)
        ),
        route_prerequisite_kinds=record["route_prerequisite_kinds"].at[0, :2].set(
            int(hsm_types.RouteKind.PROMPT)
        ),
        route_prerequisite_owners=record["route_prerequisite_owners"].at[0, :2].set(
            jnp.asarray([owner, reader_owner], jnp.int8)
        ),
        route_candidate_card_ids=cards,
        route_candidate_counts=record["route_candidate_counts"].at[0, :2].set(jnp.asarray([3, 2], jnp.int8)),
        route_candidate_eligibility=jnp.asarray([4 | (2 << 5)], jnp.uint32),
    )
    return route_store.insert_route(state, valid=jnp.asarray([True]), record=record)


def _insert_role_alternatives(state):
    """Retain three distinct original roles on the same B2 supplier and B3 focus.

    Args:
        state: State already promising observer B2 and visible B3.

    Returns:
        State with three normally inserted alternatives in one additional group.
    """
    # The singleton Prompt window has no preceding attempt. Its role remains
    # distinct from Play and Finesse without adding another physical supplier.
    kinds = (hsm_types.RouteKind.PLAY, hsm_types.RouteKind.FINESSE, hsm_types.RouteKind.PROMPT)
    for kind in kinds:
        record = dependent_cases._record(state, 3, 3, 22)
        record.update(
            route_prerequisite_count=jnp.asarray([1], jnp.int8),
            route_prerequisite_identity_masks=record["route_prerequisite_identity_masks"].at[0, 0].set(1 << 21),
            route_prerequisite_kinds=record["route_prerequisite_kinds"].at[0, 0].set(int(kind)),
            route_prerequisite_owners=record["route_prerequisite_owners"].at[0, 0].set(0),
            route_candidate_card_ids=record["route_candidate_card_ids"].at[0, 0, 0].set(state.hand_card_ids[0, 0, 4]),
            route_candidate_counts=record["route_candidate_counts"].at[0, 0].set(1),
            route_candidate_eligibility=jnp.asarray([1], jnp.uint32),
        )
        state = route_store.insert_route(state, valid=jnp.asarray([True]), record=record)
    return state


def _hidden_reader_query():
    """Prepare a physical two-hand query with a hidden successor-rank reader.

    Returns:
        Arguments for ordinary exhaustive production query repair.
    """
    # Both R2 copies are present: the hidden Blue reader and White's visible
    # attempt. Every strong connector and focus still names one physical card.
    hands = {0: (0, 0, 20, 1, 21), 1: (10, 10, 5, 5, 15), 2: (1, 16, 17, 22, 3)}
    authority = semantic_test_fixtures.authority_boundary(3, hands, fireworks=(0, 0, 0, 0, 0))
    authority = finesse_connection_test_support.complete_deck(authority, hands)
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    for group in range(3):
        state = _insert_two_stage(state, group)
    state = _insert_role_alternatives(state)
    state = grouped_grounding.select_query_bank(state, jnp.int32(0), jnp.int32(0))
    # Keep each required Blue/White identity in its incoming rank domain so
    # original prefix attempts survive supplier eligibility preparation.
    ones = sum(1 << identity for identity in (0, 5, 10, 15, 20))
    twos = ones << 1
    domains = jnp.asarray([ones, ones, 1 << 20, twos, 1 << 21] + [ones] * 4 + [1 << 15], jnp.uint32)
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
    """Check the accepted mixed-rank color relation and physical capacities.

    Args:
        matching: Complete ten-card witness returned by query repair.
        capacities: Physical capacities after removing the visible hand.
    """
    # Rank-one source cards and the rank-two reader count one shared color.
    values = matching.tolist()
    assert values[2] == 20 and values[4] == 21 and values[9] == 15
    assert all(values[position] in {0, 5, 10, 15} for position in (0, 1))
    assert values[3] in {1, 6, 11, 16}
    assert len({values[position] // 5 for position in (0, 1, 3)}) <= 2
    for start in (5, 7):
        pair = set(values[start:start + 2])
        assert pair <= {0, 5, 10, 20}
        assert len(pair | {0}) <= 2
    assert all(values.count(identity) <= int(capacities[identity]) for identity in range(25))


@pytest.mark.jax
def test_hidden_terminal_prompt_reader_preserves_support_without_outcome_overflow():
    """Keep all hidden-reader supports without traversing source color outcomes."""
    inputs = _hidden_reader_query()
    state, frame, literal, *_ = inputs
    assert not bool(state.capacity_overflow[0])
    assert bool(literal.feasible[0, 0, 0])
    assert int(jnp.sum(state.route_variant_bits[0] != 0)) == 6
    assert state.route_prerequisite_kinds[0, 3:6, 0].tolist() == [
        int(hsm_types.RouteKind.PLAY), int(hsm_types.RouteKind.FINESSE), int(hsm_types.RouteKind.PROMPT)
    ]
    result = grouped_grounding.repair_query_frame(*inputs)
    # All six Blue sets support a hidden reader. Each White pair has three
    # failing and three continuing sets: 6*(3+3*6)*3 predicts 378 old leaves.
    assert not bool(result.overflow)
    assert bool(result.grounding.feasible)
    ones = sum(1 << identity for identity in (0, 5, 10, 15, 20))
    blue_prefix = ones ^ (1 << 20)
    expected = [blue_prefix, blue_prefix, 1 << 20, blue_prefix << 1, 1 << 21]
    expected += [ones ^ (1 << 15)] * 4 + [1 << 15]
    assert result.grounding.identity_masks.tolist() == expected
    _assert_matching(result.grounding.matching, frame.capacities[0, 0, 0])
    focus = jnp.zeros_like(result.focus_masks).at[:6].set(
        jnp.asarray([1 << 22, 1 << 17, 1 << 17, 1 << 22, 1 << 22, 1 << 22], jnp.uint32)
    )
    candidates = jnp.zeros_like(result.candidate_bits).at[:3, :2].set(jnp.asarray([4, 2], jnp.uint8))
    candidates = candidates.at[3:6, 0].set(1)
    assert result.focus_masks.tolist() == focus.tolist()
    assert result.candidate_bits.tolist() == candidates.tolist()


def _retain_reader_assignment(state, assignment):
    """Pin source and reader identities without narrowing decoder domains.

    Args:
        state: Selected observer bank containing the original Prompt windows.
        assignment: Identities for source slots zero and one and reader slot three.

    Returns:
        State with three grounding-only singleton coverage clauses.
    """
    # The source still chooses from its broad available colors. These clauses
    # test the resulting joint relation rather than changing its preparation.
    for event, (slot, identity) in enumerate(zip((0, 1, 3), assignment)):
        sources = jnp.zeros_like(state.hand_card_ids, jnp.bool_).at[0, 0, slot].set(True)
        state = identity_relationships.insert_coverage(
            state, jnp.asarray([47 + event]), jnp.asarray([2]),
            jnp.asarray([1 << identity], jnp.uint32), sources,
            jnp.asarray([[True, False, False]]),
        )
    return state


@pytest.mark.jax
@pytest.mark.parametrize("assignment,feasible", [
    ((0, 5, 11), False), ((0, 0, 11), True), ((0, 5, 1), True),
])
def test_hidden_reader_counts_colors_across_ranks(assignment, feasible):
    """Preserve the ternary color relation even when all pair projections fit.

    Args:
        assignment: Two rank-one source identities and one rank-two reader.
        feasible: Whether one two-color source outcome supports all three cards.
    """
    state, *inputs = _hidden_reader_query()
    state = _retain_reader_assignment(state, assignment)
    assert not bool(state.capacity_overflow[0])
    assert bool(inputs[1].feasible[0, 0, 0])
    result = grouped_grounding.repair_query_frame(state, *inputs)
    # R1/Y1/G2 needs three colors. R1/R1/G2 and R1/Y1/R2 each need only two.
    assert not bool(result.overflow)
    assert bool(result.grounding.feasible) == feasible
    if feasible:
        for slot, identity in zip((0, 1, 3), assignment):
            assert int(result.grounding.identity_masks[slot]) == 1 << identity
        _assert_matching(result.grounding.matching, inputs[0].capacities[0, 0, 0])
        assert result.focus_masks[:6].tolist() == [1 << i for i in (22, 17, 17, 22, 22, 22)]
        assert result.candidate_bits[:3, :2].tolist() == [[4, 2]] * 3
    else:
        assert result.grounding.identity_masks.tolist() == [0] * 10
        assert result.grounding.matching.tolist() == [-1] * 10
        assert not bool(jnp.any(result.focus_masks))
        assert not bool(jnp.any(result.candidate_bits))
