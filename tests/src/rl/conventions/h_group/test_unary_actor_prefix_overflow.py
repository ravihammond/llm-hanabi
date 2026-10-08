# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve actor-hand Prompt support when later readers only forbid colors.

These physical hands, complete deck, and normally retained Routes describe a
controlled boundary. They do not claim native clue history or an approved replay.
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
from tests.src.rl.conventions.h_group import test_dependent_prefix_overflow as dependent_cases


def _insert_actor_prefix(state, group):
    """Insert one actor original whose later visible R1 forbids source red.

    Args:
        state: Convention state containing any previously inserted groups.
        group: Actor source slot and distinct clue-group identifier, zero to three.

    Returns:
        State containing this two-stage Prompt Route.
    """
    # Four disjoint originals share the same B1/B2 suppliers and B3 focus.
    record = dependent_cases._record(state, group, 2, 22)
    cards = record["route_candidate_card_ids"]
    cards = cards.at[0, 0, :2].set(state.hand_card_ids[0, 1, jnp.asarray([group, 4])])
    cards = cards.at[0, 1, :2].set(state.hand_card_ids[0, 2, :2])
    record.update(
        route_prerequisite_count=jnp.asarray([2], jnp.int8),
        route_prerequisite_identity_masks=record["route_prerequisite_identity_masks"].at[0, :2].set(
            jnp.asarray([1 << 20, 1 << 21], jnp.uint32)
        ),
        route_prerequisite_kinds=record["route_prerequisite_kinds"].at[0, :2].set(
            int(hsm_types.RouteKind.PROMPT)
        ),
        route_prerequisite_owners=record["route_prerequisite_owners"].at[0, :2].set(
            jnp.asarray([1, 2], jnp.int8)
        ),
        route_candidate_card_ids=cards,
        route_candidate_counts=record["route_candidate_counts"].at[0, :2].set(
            jnp.asarray([2, 2], jnp.int8)
        ),
        route_candidate_eligibility=jnp.asarray([2 | (2 << 5)], jnp.uint32),
    )
    return route_store.insert_route(state, valid=jnp.asarray([True]), record=record)


def _insert_role_alternatives(state):
    """Insert three distinct B2 roles sharing the already-promised B3 focus.

    Args:
        state: State containing four actor-prefix groups.

    Returns:
        State with Play, Finesse, and Prompt alternatives in group four.
    """
    # A singleton Prompt has no incidental prefix but remains a distinct role.
    kinds = (hsm_types.RouteKind.PLAY, hsm_types.RouteKind.FINESSE, hsm_types.RouteKind.PROMPT)
    for kind in kinds:
        record = dependent_cases._record(state, 4, 2, 22)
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


def _unary_actor_query():
    """Build the physical actor-prefix boundary using the ordinary query frame.

    Returns:
        Arguments for exhaustive production query repair.
    """
    # Y1/Y1/G1/G1 is an accepted actual assignment with no excess physical copy.
    hands = {0: (3, 8, 13, 18, 4), 1: (5, 5, 10, 10, 20), 2: (0, 21, 22, 17, 12)}
    authority = semantic_test_fixtures.authority_boundary(3, hands, fireworks=(0, 0, 0, 0, 0))
    authority = finesse_connection_test_support.complete_deck(authority, hands)
    counts = jnp.sum(authority.player_hands[0], axis=(0, 1)) + jnp.sum(authority.deck[0, 15:], axis=0)
    assert counts.reshape(-1).tolist() == hsm_types.IDENTITY_COPY_COUNTS.tolist()
    state = h_group.HSM(game_topology.Topology.standard(3)).initialize(authority)
    for group in range(4):
        state = _insert_actor_prefix(state, group)
    state = _insert_role_alternatives(state)
    state = grouped_grounding.select_query_bank(state, jnp.int32(0), jnp.int32(0))
    # Include B1 in incoming domains so every original actor source is attempted.
    ones = sum(1 << identity for identity in (0, 5, 10, 15, 20))
    domains = jnp.asarray([1 << i for i in hands[0]] + [ones] * 4 + [1 << 20], jnp.uint32)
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
def test_unary_actor_prefixes_preserve_support_without_outcome_overflow():
    """Keep every actor support when later fixed attempts only forbid red."""
    # The unmeasured count prediction is 3*T4=363, T1=4, Tn=1+3*T(n-1),
    # versus three complete role choices when these unary predicates are folded.
    inputs = _unary_actor_query()
    state, frame, literal, *_ = inputs
    assert not bool(state.capacity_overflow[0])
    assert bool(literal.feasible[0, 0, 0])
    ones = sum(1 << identity for identity in (0, 5, 10, 15, 20))
    assert literal.identity_masks[0, 0, 0, 5:9].tolist() == [ones] * 4
    assert int(jnp.sum(state.route_variant_bits[0] != 0)) == 7
    assert state.route_group_id[0, :7].tolist() == [0, 1, 2, 3, 4, 4, 4]
    assert state.route_prerequisite_kinds[0, 4:7, 0].tolist() == [
        int(hsm_types.RouteKind.PLAY), int(hsm_types.RouteKind.FINESSE), int(hsm_types.RouteKind.PROMPT)
    ]
    result = grouped_grounding.repair_query_frame(*inputs)
    assert not bool(result.overflow)
    assert bool(result.grounding.feasible)
    allowed = (1 << 5) | (1 << 10) | (1 << 15)
    observer = [3, 8, 13, 18, 4]
    expected = [1 << i for i in observer] + [allowed] * 4 + [1 << 20]
    assert result.grounding.identity_masks.tolist() == expected
    matching = result.grounding.matching.tolist()
    assert matching[:5] == observer and matching[9] == 20
    assert all(identity in (5, 10, 15) for identity in matching[5:9])
    capacities = frame.capacities[0, 0, 0].tolist()
    assert all(matching.count(identity) <= capacities[identity] for identity in range(25))
    focus = jnp.zeros_like(result.focus_masks).at[:7].set(1 << 22)
    candidates = jnp.zeros_like(result.candidate_bits).at[:4, :2].set(jnp.asarray([2, 2], jnp.uint8))
    candidates = candidates.at[4:7, 0].set(1)
    assert result.focus_masks.tolist() == focus.tolist()
    assert result.candidate_bits.tolist() == candidates.tolist()
