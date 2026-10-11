# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Characterize weak padding colors in controlled retained Route grammar.

These production-query boundaries do not claim a native clue or replay history.
"""

import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_relationships
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import promise_frames
from rl.conventions.h_group import route_store
from tests.src.rl.conventions.h_group import finesse_connection_test_support
from tests.src.rl.conventions.h_group import semantic_test_fixtures


def _insert_dependent_prompt(state, prefix_count=3):
    """Insert two original Prompt windows with fixed Blue connectors.

    Args:
        state: Empty initialized three-player convention state.
        prefix_count: Number of original weak attempts before the B1 connector.

    Returns:
        State containing the controlled two-stage Route.
    """
    # Weak originals precede B1; a visible red attempt later precedes B2.
    record = {name: value[:, 0] for name, value in route_store.empty_routes(1, 1, 5).items()}
    cards = record["route_candidate_card_ids"]
    cards = cards.at[0, 0, :prefix_count + 1].set(state.hand_card_ids[0, 0, :prefix_count + 1])
    cards = cards.at[0, 1, :2].set(state.hand_card_ids[0, 2, :2])
    record.update(
        route_variant_bits=jnp.asarray([1], jnp.uint32),
        route_group_id=jnp.asarray([0], jnp.int8),
        route_focus_card_id=state.hand_card_ids[:, 2, 2],
        route_identity_mask=jnp.asarray([1 << 22], jnp.uint32),
        route_final_kind=jnp.asarray([int(hsm_types.RouteKind.PLAY)], jnp.int8),
        route_prerequisite_count=jnp.asarray([2], jnp.int8),
        route_prerequisite_identity_masks=record["route_prerequisite_identity_masks"].at[0, :2].set(
            jnp.asarray([1 << 20, 1 << 21], jnp.uint32)
        ),
        route_prerequisite_kinds=record["route_prerequisite_kinds"].at[0, :2].set(
            int(hsm_types.RouteKind.PROMPT)
        ),
        route_prerequisite_owners=record["route_prerequisite_owners"].at[0, :2].set(
            jnp.asarray([0, 2], jnp.int8)
        ),
        route_candidate_card_ids=cards,
        route_candidate_counts=record["route_candidate_counts"].at[0, :2].set(
            jnp.asarray([prefix_count + 1, 2], jnp.int8)
        ),
        route_candidate_eligibility=jnp.asarray([(1 << prefix_count) | (2 << 5)], jnp.uint32),
    )
    return route_store.insert_route(state, valid=jnp.asarray([True]), record=record)


def _dependent_color_query(prefix_count=3, later_identity=1):
    """Prepare an empty-board physical frame with unchanged broad prefix masks.

    Args:
        prefix_count: Original weak prefix length, one or three.
        later_identity: Visible later attempt, R1 or R2.

    Returns:
        Production repair arguments for two hidden hands and visible red/B2/B3.
    """
    # The three-card case uses three physical Y1 copies for its repeated witness.
    prefix = (0,) if prefix_count == 1 else (5, 5, 5)
    hidden = prefix + (20,) + (3, 8, 13)[:4 - prefix_count]
    hands = {0: hidden, 1: (7, 12, 17, 8, 13), 2: (later_identity, 21, 22, 18, 2)}
    authority = semantic_test_fixtures.authority_boundary(3, hands, fireworks=(0, 0, 0, 0, 0))
    authority = finesse_connection_test_support.complete_deck(authority, hands)
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = _insert_dependent_prompt(machine.initialize(authority), prefix_count)
    state = grouped_grounding.select_query_bank(state, jnp.int32(0), jnp.int32(0))
    # The visible red card has no independent singleton note: its modeled owner
    # can consider B2, while response safety still sees its physical identity.
    ones = sum(1 << identity for identity in (0, 5, 10, 15, 20))
    # B1 stays in incoming domains so x/y/z count as original attempts; the
    # stage's safety restriction, rather than these inputs, removes B1 later.
    domains = jnp.asarray(
        [ones] * prefix_count + [1 << i for i in hands[0][prefix_count:] + hands[1]], jnp.uint32
    )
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


def _retain_assignment(state, assignment):
    """Force prefix identities through grounding-only singleton coverage records.

    Args:
        state: Selected observer bank containing the original Route.
        assignment: Three identity indices for its original weak prefix cards.

    Returns:
        Bank with the same incoming domains and three independent clauses.
    """
    # These controlled event coordinates do not claim an executed removal history.
    # Coverage is read by grounding, not as an independent owner-domain clue.
    for position, identity in enumerate(assignment):
        sources = jnp.zeros_like(state.hand_card_ids, jnp.bool_).at[0, 0, position].set(True)
        state = identity_relationships.insert_coverage(
            state, jnp.asarray([47 + position]), jnp.asarray([2]),
            jnp.asarray([1 << identity], jnp.uint32), sources,
            jnp.asarray([[True, False, False]]),
        )
    return state


@pytest.mark.jax
@pytest.mark.parametrize("assignment,feasible", [((5, 5, 5), True), ((0, 5, 10), True), ((5, 10, 15), False)])
def test_dependent_prefix_preserves_mandatory_padding_color(assignment, feasible):
    """Keep an unused R1 outcome color when the later visible R2 needs it.

    Args:
        assignment: Prefix identities forced only by retained coverage clauses.
        feasible: Whether a three-color outcome can contain these colors and R1.
    """
    state, *inputs = _dependent_color_query()
    state = _retain_assignment(state, assignment)
    assert not bool(state.capacity_overflow[0])
    assert bool(inputs[1].feasible[0, 0, 0])
    ones = sum(1 << identity for identity in (0, 5, 10, 15, 20))
    assert inputs[1].identity_masks[0, 0, 0, :3].tolist() == [ones] * 3
    result = grouped_grounding.repair_query_frame(state, *inputs)
    assert not bool(result.overflow)
    assert bool(result.grounding.feasible) == feasible
    if feasible:
        expected = inputs[0].domains[0, 0, 0].at[:3].set(jnp.asarray([1 << i for i in assignment], jnp.uint32))
        assert result.grounding.identity_masks.tolist() == expected.tolist()
        assert result.grounding.matching.tolist() == list(assignment) + [20, 3, 7, 12, 17, 8, 13]
        focus = jnp.zeros_like(result.focus_masks).at[0].set(1 << 22)
        candidates = jnp.zeros_like(result.candidate_bits).at[0, :2].set(jnp.asarray([8, 2], jnp.uint8))
        assert result.focus_masks.tolist() == focus.tolist()
        assert result.candidate_bits.tolist() == candidates.tolist()


@pytest.mark.jax
@pytest.mark.parametrize("prefix_count,later_identity,allowed", [
    (1, 1, (0,)), (3, 0, (5, 10, 15)),
])
def test_dependent_prefix_preserves_mandatory_and_forbidden_colors(prefix_count, later_identity, allowed):
    """Retain whole-budget mandatory red and forbidden-red prefix restrictions.

    Args:
        prefix_count: Number of original weak attempts before B1.
        later_identity: Visible R2 requiring red, or visible R1 forbidding it.
        allowed: Exact identities supported at every original prefix position.
    """
    state, *inputs = _dependent_color_query(prefix_count, later_identity)
    assert not bool(state.capacity_overflow[0])
    assert bool(inputs[1].feasible[0, 0, 0])
    result = grouped_grounding.repair_query_frame(state, *inputs)
    assert not bool(result.overflow)
    assert bool(result.grounding.feasible)
    # One source card leaves no spare color after mandatory red. Conversely,
    # visible R1 forbids red in every size-three source set, leaving Y/G/W.
    supported = sum(1 << identity for identity in allowed)
    expected = inputs[0].domains[0, 0, 0].at[:prefix_count].set(supported)
    assert result.grounding.identity_masks.tolist() == expected.tolist()
    matching = result.grounding.matching.tolist()
    assert all(identity in allowed for identity in matching[:prefix_count])
    assert matching[prefix_count:] == [20] + [3, 8, 13][:4 - prefix_count] + [7, 12, 17, 8, 13]
    capacities = inputs[0].capacities[0, 0, 0].tolist()
    assert all(matching.count(identity) <= capacities[identity] for identity in range(25))
    focus = jnp.zeros_like(result.focus_masks).at[0].set(1 << 22)
    candidates = jnp.zeros_like(result.candidate_bits).at[0, :2].set(
        jnp.asarray([1 << prefix_count, 2], jnp.uint8)
    )
    assert result.focus_masks.tolist() == focus.tolist()
    assert result.candidate_bits.tolist() == candidates.tolist()


def _weak_absence_sources(state):
    """Keep broad decoder colors while restricting actual weak-source assignments.

    Args:
        state: Selected bank containing the three-card dependent Prompt prefix.

    Returns:
        Bank requiring x=Y1, y in Y1/G1, and z in Y1/W1, with weak y/z sources.
    """
    # Weak notes retain every rank-one decoder color, including unused R1 padding.
    # Grounding-only clauses narrow actual assignments after source A is computed.
    ones = sum(1 << identity for identity in (0, 5, 10, 15, 20))
    for position in (1, 2):
        state = observer_state.insert_good_touch_facts(
            state, valid=jnp.asarray([True]), card_id=state.hand_card_ids[:, 0, position],
            identity_mask=jnp.asarray([ones], jnp.uint32),
            variant_bits=jnp.asarray([1], jnp.uint32), requires_useful_copy=False,
        )
    state = _retain_assignment(state, (5,))
    sources = jnp.zeros_like(state.hand_card_ids, jnp.bool_).at[0, 0, 1:3].set(True)
    excluded = jnp.zeros(state.hand_card_ids.shape + (4,), jnp.bool_)
    excluded = excluded.at[0, 0, 1:3, 0].set(True)
    excluded = excluded.at[0, 0, 2, 1].set(True).at[0, 0, 1, 2].set(True)
    # The original y/z cohort forbids R on both, G on z, and W on y. Its generous
    # count limits impose no extra constraint; B is removed by response safety.
    return identity_relationships.insert_count_limits(
        state, jnp.asarray([48]), jnp.asarray([2]),
        jnp.asarray([[1, 1 << 10, 1 << 15, 0]], jnp.uint32), sources,
        jnp.broadcast_to(jnp.asarray([2, 2, 2, 0], jnp.int8), (1, 3, 4)),
        jnp.asarray([[True, False, False]]), excluded_sources=excluded,
    )


@pytest.mark.jax
def test_dependent_prefix_counter_survives_weak_positive_absence_query():
    """Reject target-Y1 absence when its weak suppliers cannot both avoid Y1."""
    state, *inputs = _dependent_color_query()
    state = _weak_absence_sources(state)
    assert not bool(state.capacity_overflow[0])
    assert bool(inputs[1].feasible[0, 0, 0])
    result = grouped_grounding.repair_query_frame(
        state, *inputs, target_positions=jnp.arange(2 * state.hand_card_ids.shape[-1]),
    )
    yellow, green, white = 1 << 5, 1 << 10, 1 << 15
    expected = [yellow, yellow | green, yellow | white]
    expected += [1 << identity for identity in (20, 3, 7, 12, 17, 8, 13)]
    assert not bool(result.overflow)
    assert bool(result.grounding.feasible)
    assert result.grounding.identity_masks.tolist() == expected
    # R1 is mandatory padding in a three-color source outcome. The actual
    # nonred assignments are YYY, YYW, or YGY; YGW needs a fourth outcome color.
    # Thus y or z always positively supplies Y, even though neither is strong.
    matching = result.grounding.matching.tolist()
    assert tuple(matching[:3]) in ((5, 5, 5), (5, 5, 15), (5, 10, 5))
    assert matching[3:] == [20, 3, 7, 12, 17, 8, 13]
    capacities = inputs[0].capacities[0, 0, 0].tolist()
    assert all(matching.count(identity) <= capacities[identity] for identity in range(25))
    assert result.useful_masks.tolist() == [0] + expected[1:]
    assert (result.grounding.identity_masks & ~result.useful_masks).tolist() == [yellow] + [0] * 9
    focus = jnp.zeros_like(result.focus_masks).at[0].set(1 << 22)
    candidates = jnp.zeros_like(result.candidate_bits).at[0, :2].set(jnp.asarray([8, 2], jnp.uint8))
    assert result.focus_masks.tolist() == focus.tolist()
    assert result.candidate_bits.tolist() == candidates.tolist()
