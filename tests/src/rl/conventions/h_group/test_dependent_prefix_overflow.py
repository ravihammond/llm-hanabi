# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Require compact dependent-prefix support at a controlled query boundary.

The hands and deck are physical, and all Routes use retained record grammar.
This boundary does not claim a native clue history or an approved replay.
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


def _record(state, group, focus_slot, identity):
    """Prepare one positive focus with otherwise empty Route metadata.

    Args:
        state: Initialized three-player convention state.
        group: Original clue-group identifier.
        focus_slot: Visible owner-two focus position.
        identity: Fixed final focus identity index.

    Returns:
        Mutable complete record accepted by the production Route store.
    """
    # Repeated positive claims name the same physical focus, not extra copies.
    record = {name: value[:, 0] for name, value in route_store.empty_routes(1, 1, 5).items()}
    record.update(
        route_variant_bits=jnp.asarray([1], jnp.uint32),
        route_group_id=jnp.asarray([group], jnp.int8),
        route_focus_card_id=state.hand_card_ids[:, 2, focus_slot],
        route_identity_mask=jnp.asarray([1 << identity], jnp.uint32),
        route_final_kind=jnp.asarray([int(hsm_types.RouteKind.PLAY)], jnp.int8),
    )
    return record


def _insert_pair(state, group):
    """Retain a weak pair whose later visible R2 requires padding color red.

    Args:
        state: Current convention state with earlier inserted groups.
        group: Pair group, zero through three in hidden-hand order.

    Returns:
        State containing this two-stage Prompt Route.
    """
    # Each hidden hand shares its own fixed connector; Blue and White differ.
    owner, pair = divmod(group, 2)
    connector, visible_slot, focus_slot = (20, 1, 2) if owner == 0 else (15, 3, 4)
    record = _record(state, group, focus_slot, connector + 2)
    cards = record["route_candidate_card_ids"]
    cards = cards.at[0, 0, :3].set(state.hand_card_ids[0, owner, jnp.asarray([2 * pair, 2 * pair + 1, 4])])
    cards = cards.at[0, 1, :2].set(state.hand_card_ids[0, 2, jnp.asarray([0, visible_slot])])
    record.update(
        route_prerequisite_count=jnp.asarray([2], jnp.int8),
        route_prerequisite_identity_masks=record["route_prerequisite_identity_masks"].at[0, :2].set(
            jnp.asarray([1 << connector, 1 << (connector + 1)], jnp.uint32)
        ),
        route_prerequisite_kinds=record["route_prerequisite_kinds"].at[0, :2].set(
            int(hsm_types.RouteKind.PROMPT)
        ),
        route_prerequisite_owners=record["route_prerequisite_owners"].at[0, :2].set(
            jnp.asarray([owner, 2], jnp.int8)
        ),
        route_candidate_card_ids=cards,
        route_candidate_counts=record["route_candidate_counts"].at[0, :2].set(jnp.asarray([3, 2], jnp.int8)),
        route_candidate_eligibility=jnp.asarray([4 | (2 << 5)], jnp.uint32),
    )
    return route_store.insert_route(state, valid=jnp.asarray([True]), record=record)


def _insert_role_alternatives(state):
    """Retain distinct Play and Finesse explanations on the same visible cards.

    Args:
        state: State already promising the visible B2 supplier and B3 focus.

    Returns:
        State with two distinct retained rows in one additional clue group.
    """
    # The actual prerequisite role differs, so normal insertion cannot merge it.
    for kind in (hsm_types.RouteKind.PLAY, hsm_types.RouteKind.FINESSE):
        record = _record(state, 4, 2, 22)
        record.update(
            route_prerequisite_count=jnp.asarray([1], jnp.int8),
            route_prerequisite_identity_masks=record["route_prerequisite_identity_masks"].at[0, 0].set(1 << 21),
            route_prerequisite_kinds=record["route_prerequisite_kinds"].at[0, 0].set(int(kind)),
            route_prerequisite_owners=record["route_prerequisite_owners"].at[0, 0].set(2),
            route_candidate_card_ids=record["route_candidate_card_ids"].at[0, 0, 0].set(state.hand_card_ids[0, 2, 1]),
            route_candidate_counts=record["route_candidate_counts"].at[0, 0].set(1),
            route_candidate_eligibility=jnp.asarray([1], jnp.uint32),
        )
        state = route_store.insert_route(state, valid=jnp.asarray([True]), record=record)
    return state


def _dependent_pairs_query():
    """Build two hidden hands and the shared visible R2/B2/B3/W2/W3 boundary.

    Returns:
        Arguments for ordinary exhaustive production query repair.
    """
    # Weak extra B1 copies are physical; only the fixed owner-zero B1 is strong.
    hands = {0: (5, 5, 10, 10, 20), 1: (0, 20, 0, 20, 15), 2: (1, 21, 22, 16, 17)}
    authority = semantic_test_fixtures.authority_boundary(3, hands, fireworks=(0, 0, 0, 0, 0))
    authority = finesse_connection_test_support.complete_deck(authority, hands)
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    for group in range(4):
        state = _insert_pair(state, group)
    state = _insert_role_alternatives(state)
    state = grouped_grounding.select_query_bank(state, jnp.int32(0), jnp.int32(0))
    # Incoming rank-one domains include the connector identity, preserving the
    # original attempted positions. Visible R2 has no independent singleton note.
    ones = sum(1 << identity for identity in (0, 5, 10, 15, 20))
    domains = jnp.asarray([ones] * 4 + [1 << 20] + [ones] * 4 + [1 << 15], jnp.uint32)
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
    """Check the exact accepted relation without imposing a witness tie-break.

    Args:
        matching: One complete ten-card assignment returned by repair.
        capacities: Physical identity capacities after removing visible cards.
    """
    # Each pair uses red and at most one other color; unused red padding is legal.
    values = matching.tolist()
    assert values[4] == 20
    assert values[9] == 15
    for start, allowed in ((0, {0, 5, 10, 15}), (2, {0, 5, 10, 15}),
                           (5, {0, 5, 10, 20}), (7, {0, 5, 10, 20})):
        pair = set(values[start:start + 2])
        assert pair <= allowed
        assert len(pair | {0}) <= 2
    assert all(values.count(identity) <= int(capacities[identity]) for identity in range(25))


@pytest.mark.jax
def test_dependent_live_prefixes_share_support_without_outcome_overflow():
    """Keep exact support across four dependent pairs and two distinct roles."""
    inputs = _dependent_pairs_query()
    state, frame, literal, *_ = inputs
    assert not bool(state.capacity_overflow[0])
    assert bool(literal.feasible[0, 0, 0])
    assert int(jnp.sum(state.route_variant_bits[0] != 0)) == 6
    assert state.route_prerequisite_kinds[0, 4:6, 0].tolist() == [
        int(hsm_types.RouteKind.PLAY), int(hsm_types.RouteKind.FINESSE)
    ]
    result = grouped_grounding.repair_query_frame(*inputs)
    # Three of six pair outcomes fail the visible R2 test. Early failure gives
    # T1=6, Tn=3+3*T(n-1), hence 201 leaves per role and 402 total, not 1,296.
    assert not bool(result.overflow)
    assert bool(result.grounding.feasible)
    ones = sum(1 << identity for identity in (0, 5, 10, 15, 20))
    expected = [ones ^ (1 << 20)] * 4 + [1 << 20]
    expected += [ones ^ (1 << 15)] * 4 + [1 << 15]
    assert result.grounding.identity_masks.tolist() == expected
    _assert_matching(result.grounding.matching, frame.capacities[0, 0, 0])
    focus = jnp.zeros_like(result.focus_masks).at[:6].set(
        jnp.asarray([1 << 22, 1 << 22, 1 << 17, 1 << 17, 1 << 22, 1 << 22], jnp.uint32)
    )
    candidates = jnp.zeros_like(result.candidate_bits).at[:4, :2].set(jnp.asarray([4, 2], jnp.uint8))
    candidates = candidates.at[4:6, 0].set(1)
    assert result.focus_masks.tolist() == focus.tolist()
    assert result.candidate_bits.tolist() == candidates.tolist()
