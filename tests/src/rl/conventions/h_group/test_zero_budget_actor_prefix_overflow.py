# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve actor Prompt support when mandatory colors consume its whole budget.

The physical deck and retained clue groups form a controlled production-query
boundary, not a claimed native clue history or an approved replay.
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
from tests.src.rl.conventions.h_group import test_unary_actor_prefix_overflow as actor_cases


def _insert_role_groups(state):
    """Insert three clue groups with distinct roles on the same visible supplier.

    Args:
        state: State already containing three actor-prefix groups.

    Returns:
        State with three Play/Finesse/Prompt groups and no extra physical supplier.
    """
    # Separate group IDs retain separate clue claims; within each group the
    # prescribed role differs. Repeated strong claims name the same B2/B3 cards.
    kinds = (hsm_types.RouteKind.PLAY, hsm_types.RouteKind.FINESSE, hsm_types.RouteKind.PROMPT)
    for group in (3, 4, 5):
        for kind in kinds:
            record = dependent_cases._record(state, group, 2, 22)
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


def _zero_budget_actor_query():
    """Build three one-card actor prefixes whose visible R2 reader requires red.

    Returns:
        Arguments for exhaustive production query repair.
    """
    # All three R1 copies can occupy the weak originals: the visible card is R2.
    hands = {0: (3, 8, 13, 18, 4), 1: (0, 0, 0, 5, 20), 2: (1, 21, 22, 17, 12)}
    authority = semantic_test_fixtures.authority_boundary(3, hands, fireworks=(0, 0, 0, 0, 0))
    authority = finesse_connection_test_support.complete_deck(authority, hands)
    counts = jnp.sum(authority.player_hands[0], axis=(0, 1)) + jnp.sum(authority.deck[0, 15:], axis=0)
    assert counts.reshape(-1).tolist() == hsm_types.IDENTITY_COPY_COUNTS.tolist()
    state = h_group.HSM(game_topology.Topology.standard(3)).initialize(authority)
    # The same original B1/B2 windows now see R2 instead of R1, making red
    # mandatory rather than forbidden without changing supplier eligibility.
    for group in range(3):
        state = actor_cases._insert_actor_prefix(state, group)
    state = _insert_role_groups(state)
    state = grouped_grounding.select_query_bank(state, jnp.int32(0), jnp.int32(0))
    ones = sum(1 << identity for identity in (0, 5, 10, 15, 20))
    domains = jnp.asarray([1 << i for i in hands[0]] + [ones] * 3 + [1 << 5, 1 << 20], jnp.uint32)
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
def test_zero_budget_actor_prefixes_preserve_support_without_outcome_overflow():
    """Force each actor prefix to R1 when red occupies its only outcome color."""
    # The unmeasured prediction is 27*T3=270 old visits, with T1=4 and
    # Tn=3+T(n-1), versus 27 complete role choices after exact unary narrowing.
    inputs = _zero_budget_actor_query()
    state, frame, literal, *_ = inputs
    assert not bool(state.capacity_overflow[0])
    assert bool(literal.feasible[0, 0, 0])
    ones = sum(1 << identity for identity in (0, 5, 10, 15, 20))
    assert literal.identity_masks[0, 0, 0, 5:8].tolist() == [ones] * 3
    assert int(jnp.sum(state.route_variant_bits[0] != 0)) == 12
    assert state.route_group_id[0, :12].tolist() == [0, 1, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5]
    kinds = [int(hsm_types.RouteKind.PLAY), int(hsm_types.RouteKind.FINESSE),
             int(hsm_types.RouteKind.PROMPT)]
    assert state.route_prerequisite_kinds[0, 3:12, 0].tolist() == kinds * 3
    result = grouped_grounding.repair_query_frame(*inputs)
    assert not bool(result.overflow)
    assert bool(result.grounding.feasible)
    matching = [3, 8, 13, 18, 4, 0, 0, 0, 5, 20]
    assert result.grounding.identity_masks.tolist() == [1 << identity for identity in matching]
    assert result.grounding.matching.tolist() == matching
    capacities = frame.capacities[0, 0, 0].tolist()
    assert all(matching.count(identity) <= capacities[identity] for identity in range(25))
    focus = jnp.zeros_like(result.focus_masks).at[:12].set(1 << 22)
    candidates = jnp.zeros_like(result.candidate_bits).at[:3, :2].set(jnp.asarray([2, 2], jnp.uint8))
    candidates = candidates.at[3:12, 0].set(1)
    assert result.focus_masks.tolist() == focus.tolist()
    assert result.candidate_bits.tolist() == candidates.tolist()
