# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check existential queries against complete conditional support unions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import batching
from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import group_choices
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group.grouped_query_cache import QueryDemand
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_relationships
from rl.conventions.h_group import promise_frames
from rl.conventions.h_group import prospective_groups
from rl.conventions.h_group import query_frames
from rl.conventions.h_group import semantic_queries
from tests.src.rl.conventions.h_group import test_grouped_omission_reuse as cases
from tests.src.rl.conventions.h_group import test_redundancy_projection as projection_cases
from tests.src.rl.conventions.h_group import test_query_demands as query_cases


def _mixed_semantic_inputs():
    """Keep different own-card facts beside foreign, own and disabled questions.

    Returns:
        Two original banks, public facts, reordered queries and literal baselines.
    """
    # A trusted earlier removal left one known supplier: R2 in the first game,
    # R1 in the second. Both literal hands permit those independently known facts.
    state, grid, literal, physical, unreachable = query_cases._owner_phase_inputs()
    sources = jnp.zeros_like(state.hand_card_ids, jnp.bool_).at[:, 0, 0].set(True)
    state = identity_relationships.insert_coverage(
        state, jnp.full((2,), 49, jnp.int32), jnp.ones((2,), jnp.int32),
        jnp.asarray([2, 1], jnp.uint32), sources,
        jnp.broadcast_to(jnp.asarray([True, False]), (2, 2)),
    )
    owners = jnp.asarray([1, 0, 1], jnp.int32)
    active = jnp.broadcast_to(jnp.asarray([True, True, False]), (2, 3))
    domains, valid, capacities = (
        value[:, 0, owners] for value in (grid.domains, grid.valid, grid.capacities)
    )
    matching = literal.matching[:, 0, owners]
    queries = query_frames.MatchingQuery(
        jnp.zeros((2, 3, 2), jnp.int32), jnp.broadcast_to(owners, (2, 3)),
        domains, valid, capacities, active, matching,
    )
    baseline = copy_grounding.GroundedDomains(
        jnp.where(active[..., None], domains, jnp.uint32(0)), active,
        jnp.where(active[..., None], matching, jnp.int8(-1)),
    )
    return state, physical, unreachable, queries, baseline


def _assert_mixed_semantic_answers(result, existence_only, enabled):
    """Check known identities and assignments independently of the query solver.

    Args:
        result: Public semantic answers and their overflow flags.
        existence_only: Whether this request returns feasibility alone.
        enabled: Questions whose original literal baseline is feasible.
    """
    # Every enabled question has a known complete explanation. Each disabled
    # question instead keeps its deliberately empty literal baseline.
    support, overflow = result
    feasible = support if existence_only else support.feasible
    np.testing.assert_array_equal(feasible, enabled)
    np.testing.assert_array_equal(overflow, False)
    if existence_only:
        return
    # The second game's R1 remains possible beside its other R1. Foreign cards
    # stay occupied, while SELF padding contributes no card or identity.
    expected = np.asarray([
        [[2, 1, 4, 8, 16, 32, 64, 128, 256, 512], [2, 1, 4, 8, 16, 0, 0, 0, 0, 0], [0] * 10],
        [[1, 1, 4, 8, 16, 32, 64, 128, 256, 512], [1, 1, 4, 8, 16, 0, 0, 0, 0, 0], [0] * 10],
    ], np.uint32)
    matching = np.asarray([
        [[1, 0, 2, 3, 4, 5, 6, 7, 8, 9], [1, 0, 2, 3, 4, -1, -1, -1, -1, -1], [-1] * 10],
        [[0, 0, 2, 3, 4, 5, 6, 7, 8, 9], [0, 0, 2, 3, 4, -1, -1, -1, -1, -1], [-1] * 10],
    ], np.int8)
    np.testing.assert_array_equal(
        support.identity_masks, np.where(enabled[..., None], expected, np.uint32(0)),
    )
    np.testing.assert_array_equal(
        support.matching, np.where(enabled[..., None], matching, np.int8(-1)),
    )


@pytest.mark.jax
@pytest.mark.parametrize("existence_only", (False, True))
def test_mixed_semantic_queries_keep_each_games_hidden_hands(existence_only):
    """Keep complete own and foreign answers independent across mapped games.

    Args:
        existence_only: Whether this caller needs complete feasibility alone.
    """
    inputs = jax.jit(_mixed_semantic_inputs)()

    def query(state, physical, unreachable, requests, baseline):
        """Ask the public query boundary about each game's original constraints.

        Args:
            state: This game's retained interpretations and card history.
            physical: Visible identities in the original player coordinates.
            unreachable: Identities that can no longer be played.
            requests: Own-hand, foreign-hand and disabled questions in original order.
            baseline: Literal answers retained when a question is disabled.

        Returns:
            This game's requested answers and overflow flags, with its game axis.
        """
        # The outer map supplies one game's facts; only its local question axis
        # is removed before entering the public semantic-query interface.
        program = hsm_types.GroundingProgram(state, physical, unreachable)
        result = semantic_queries.repair_queries(
            program, jax.tree.map(lambda value: value[0], requests),
            jax.tree.map(lambda value: value[0], baseline),
            feasibility_only=existence_only,
        )
        return jax.tree.map(lambda value: value[None], result)

    operation = jax.jit(lambda *values: batching.map_games(query, *values))
    result = jax.block_until_ready(operation(*inputs))
    _assert_mixed_semantic_answers(result, existence_only, np.asarray([
        [True, True, False], [True, True, False],
    ]))
    reordered = jax.block_until_ready(operation(*jax.tree.map(lambda value: value[::-1], inputs)))
    for actual, original in zip(jax.tree.leaves(reordered), jax.tree.leaves(result), strict=True):
        np.testing.assert_array_equal(actual, original[::-1])
    # Now each game requests a different hand family. A neighbour starting a
    # shared phase must not replace this game's disabled baseline.
    enabled = jnp.asarray([[True, False, False], [False, True, False]])
    requests = inputs[3]._replace(feasible=enabled)
    baseline = copy_grounding.GroundedDomains(
        jnp.where(enabled[..., None], inputs[4].identity_masks, jnp.uint32(0)),
        enabled, jnp.where(enabled[..., None], inputs[4].matching, jnp.int8(-1)),
    )
    separated = jax.block_until_ready(operation(*inputs[:3], requests, baseline))
    _assert_mixed_semantic_answers(separated, existence_only, np.asarray(enabled))


def _restricted_queries(scenario):
    """Build successful, later-successful, impossible, and disabled queries.

    Args:
        scenario: Conditional alternatives, ordinary frames, no bank, or overflow.

    Returns:
        Shared program, four restricted queries, and ordinary matching support.
    """
    # The retained alternatives require identity zero or one in the first two cards.
    state, grid, literal, physical, unreachable, _, _ = cases._alternative_inputs(
        "alternatives"
    )
    domains = jnp.broadcast_to(grid.domains[0, 0, 0], (4, grid.domains.shape[-1]))
    domains = domains.at[:, :2].set(jnp.asarray((7, 6, 4, 7), jnp.uint32)[:, None])
    valid = jnp.broadcast_to(grid.valid[0, 0, 0], domains.shape)
    capacities = jnp.broadcast_to(grid.capacities[0, 0, 0], (4, 25))
    active = jnp.asarray((True, True, True, False))
    matching = jnp.broadcast_to(literal.matching[0, 0, 0], domains.shape)
    baseline = copy_grounding.repair_grounding(
        domains, valid, capacities, active, matching
    )
    query = query_frames.MatchingQuery(
        jnp.zeros((4, 2), jnp.int32), jnp.zeros((4,), jnp.int32),
        domains, valid, capacities, active, matching,
    )
    # Ordinary frames retain their existing result without visiting any group.
    if scenario == "ordinary":
        state = state.replace(
            route_variant_bits=jnp.zeros_like(state.route_variant_bits)
        )
    program = hsm_types.GroundingProgram(state, physical, unreachable)
    return None if scenario == "standalone" else program, query, baseline


@pytest.mark.jax
@pytest.mark.parametrize(
    "scenario", ("alternatives", "ordinary", "standalone", "overflow")
)
def test_existential_queries_match_complete_support(scenario, monkeypatch):
    """Preserve feasibility and full traversal overflow without requiring a union.

    Args:
        scenario: Which original conditional or ordinary query contract to check.
        monkeypatch: Fixture limiting complete alternatives for the overflow case.
    """
    # Even a readily feasible first alternative cannot hide an oversized plan.
    if scenario == "overflow":
        monkeypatch.setattr(group_choices, "MAX_COMBINATIONS", 1)
    jax.clear_caches()
    try:
        program, query, baseline = _restricted_queries(scenario)
        complete, expected_overflow = semantic_queries.repair_queries(
            program, query, baseline
        )
        feasible, overflow = semantic_queries.repair_queries(
            program, query, baseline, feasibility_only=True
        )
        np.testing.assert_array_equal(feasible, complete.feasible)
        np.testing.assert_array_equal(overflow, expected_overflow)
        assert not bool(feasible[-1])
        assert not bool(overflow[-1])
        if scenario == "overflow":
            assert bool(overflow[0])
            assert not bool(feasible[0])
        else:
            expected = (True, True, scenario != "alternatives", False)
            np.testing.assert_array_equal(feasible, expected)
            assert not bool(jnp.any(overflow))
    finally:
        # Each limit specialization must disappear before another test runs.
        jax.clear_caches()


@jax.jit
def _repair_with_optional_witness_stop(program, queries, stop_after_first):
    """Run the same compiled support kernel with either traversal requirement.

    Args:
        program: Shared complete conditional group constraints.
        queries: Early, later, impossible, and disabled matching queries.
        stop_after_first: Dynamic request for existence rather than support unions.

    Returns:
        Grouped support for each query, exhaustive unless early stopping is requested.
    """
    # Keep the flag dynamic so both modes exercise one compiled traversal body.
    def repair(query):
        """Repair one restricted frame without altering its original group choices.

        Args:
            query: Scalar owner-frame restriction and original matching witness.

        Returns:
            Supported complete choices, or just the first witness when requested.
        """
        # Reuse the production query geometry and preserve disabled feasibility.
        game, variant = query.coordinates
        bank = grouped_grounding.select_query_bank(program.state, game, variant)
        frame, literal = query_frames.prepare_query(bank, query)
        return grouped_grounding.repair_query_frame(
            bank, frame, literal, program.physical[game][None],
            program.unreachable[game][None], query.owner,
            stop_after_first=stop_after_first,
        )

    return jax.lax.map(repair, queries)


@pytest.mark.jax
@pytest.mark.parametrize("scenario", ("alternatives", "overflow"))
def test_dynamic_witness_stop_preserves_feasibility_and_exhaustive_support(
    scenario, monkeypatch,
):
    """Stop existential checks without weakening capacity or full-support callers.

    Args:
        scenario: Ordinary complete alternatives or an oversized traversal plan.
        monkeypatch: Fixture restricting capacity for the overflow case.
    """
    # Capacity belongs to the complete plan, even when its first choice succeeds.
    if scenario == "overflow":
        monkeypatch.setattr(group_choices, "MAX_COMBINATIONS", 1)
    jax.clear_caches()
    try:
        program, query, baseline = _restricted_queries(scenario)
        expected, overflow = semantic_queries.repair_queries(program, query, baseline)
        first = _repair_with_optional_witness_stop(program, query, jnp.bool_(True))
        complete = _repair_with_optional_witness_stop(program, query, jnp.bool_(False))
        np.testing.assert_array_equal(first.grounding.feasible, expected.feasible)
        np.testing.assert_array_equal(first.overflow, overflow)
        np.testing.assert_array_equal(complete.grounding.identity_masks, expected.identity_masks)
        np.testing.assert_array_equal(complete.grounding.feasible, expected.feasible)
        np.testing.assert_array_equal(complete.overflow, overflow)
        if scenario == "alternatives":
            np.testing.assert_array_equal(first.grounding.feasible, (True, True, False, False))
            assert int(jnp.count_nonzero(first.focus_masks[0])) == 1
            assert int(jnp.count_nonzero(complete.focus_masks[0])) == 2
            np.testing.assert_array_equal(first.focus_masks[1:], complete.focus_masks[1:])
        else:
            assert bool(first.overflow[0])
            assert not bool(first.overflow[-1])
            assert not bool(jnp.any(first.grounding.feasible))
    finally:
        # Restore the normal capacity specialization before another test starts.
        jax.clear_caches()


def _prefix_outcome_queries():
    """Build two connector choices with three complete prefix outcomes.

    Returns:
        The shared program, one owner query, and its literal baseline.
    """
    # Both rank-two cards can be R2; the preceding card can safely be B2 or G2.
    full = int(hsm_types.FULL_IDENTITY_MASK)
    case = projection_cases._Case(
        "prefix-outcomes", groups=(((0, 1), 0),), guards=(full, full, full),
    )
    state, grid, _, physical, _ = projection_cases._projection_inputs(case)
    rank_two = (1 << 1) | (1 << 11) | (1 << 21)
    grid = jax.tree.map(lambda value: value[:, :, :1], grid)
    grid = grid._replace(
        domains=grid.domains.at[0, 0, 0, :3].set(
            jnp.asarray((rank_two, rank_two, 1 << 2), jnp.uint32)
        ),
        capacities=jnp.full_like(grid.capacities, 2),
    )

    # R4 needs R2 followed by R3, with two original candidates only for R2.
    state = candidate_storage.update(state,
        route_identity_mask=state.route_identity_mask.at[0, 0].set(1 << 3),
        route_prerequisite_count=state.route_prerequisite_count.at[0, 0].set(2),
        route_prerequisite_identity_masks=(
            state.route_prerequisite_identity_masks.at[0, 0, :2].set(
                jnp.asarray((1 << 1, 1 << 2), jnp.uint32)
            )
        ),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[
            0, 0, :2
        ].set(int(hsm_types.RouteKind.PROMPT)),
        route_prerequisite_owners=state.route_prerequisite_owners.at[
            0, 0, :2
        ].set(0),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, 0, 1, 0].set(2),
        route_candidate_counts=state.route_candidate_counts.at[0, 0, 1].set(1),
    )
    physical = physical.at[0, 0, :3].set(
        jnp.asarray((1 << 21, 1 << 1, 1 << 2), jnp.uint32)
    ).at[0, 1, 0].set(jnp.uint32(1 << 3))
    unreachable = jnp.asarray([(1 << 0) | (1 << 10) | (1 << 20)], jnp.uint32)

    # Query the real hidden-frame matcher without replacing its solver.
    domains, valid, capacities = (
        grid.domains[0, 0], grid.valid[0, 0], grid.capacities[0, 0]
    )
    baseline = copy_grounding.ground_domains(domains, valid, capacities)
    query = query_frames.MatchingQuery(
        jnp.zeros((1, 2), jnp.int32), jnp.zeros((1,), jnp.int32),
        domains, valid, capacities, baseline.feasible, baseline.matching,
    )
    return hsm_types.GroundingProgram(state, physical, unreachable), query, baseline


@pytest.mark.jax
@pytest.mark.parametrize("capacity", (2, 3))
def test_prefix_outcome_capacity_applies_before_any_witness(capacity, monkeypatch):
    """Require complete prefix capacity even when the first witness succeeds.

    Args:
        capacity: Two rejects the three clauses; three retains their support.
        monkeypatch: Fixture temporarily limiting the production traversal.
    """
    # Change only the production capacity, keeping every semantic query intact.
    monkeypatch.setattr(group_choices, "MAX_COMBINATIONS", capacity)
    jax.clear_caches()
    try:
        program, query, baseline = _prefix_outcome_queries()
        complete, overflow = semantic_queries.repair_queries(program, query, baseline)
        feasible, existence_overflow = semantic_queries.repair_queries(
            program, query, baseline, feasibility_only=True
        )
        first = _repair_with_optional_witness_stop(program, query, jnp.bool_(True))
        exhaustive = _repair_with_optional_witness_stop(
            program, query, jnp.bool_(False)
        )

        # Every mode accounts for all three clauses before accepting a witness.
        expected_overflow = capacity == 2
        assert bool(overflow[0]) is expected_overflow
        assert bool(complete.feasible[0]) is not expected_overflow
        np.testing.assert_array_equal(feasible, complete.feasible)
        np.testing.assert_array_equal(existence_overflow, overflow)
        for support in (first, exhaustive):
            np.testing.assert_array_equal(support.overflow, overflow)
            np.testing.assert_array_equal(support.grounding.feasible, feasible)
        np.testing.assert_array_equal(
            exhaustive.grounding.identity_masks, complete.identity_masks
        )

        # An oversized plan publishes no partial identities or route meanings.
        if expected_overflow:
            assert not bool(jnp.any(complete.identity_masks))
            for support in (first, exhaustive):
                assert not bool(jnp.any(support.grounding.identity_masks))
                assert not bool(jnp.any(support.focus_masks))
                assert not bool(jnp.any(support.candidate_bits))
    finally:
        # Remove the capacity specialization before the next test starts.
        jax.clear_caches()


@jax.jit
def _repair_empty_incoming_queries(program, queries):
    """Compare empty incoming meanings with independent exact touch feasibility.

    Args:
        program: Original alternative routes with unused trailing storage.
        queries: Early, later, impossible and disabled recipient restrictions.

    Returns:
        Incoming-query results and independent feasibility oracles for every row.
    """
    # Reserve inactive incoming lanes while retaining every original route.
    def repair(query):
        """Check one empty incoming group against all retained alternatives.

        Args:
            query: Restricted recipient frame and original matching witness.

        Returns:
            Incoming support alongside exact independent touch feasibility.
        """
        # Reserve empty incoming rows without overwriting the retained records.
        game, variant = query.coordinates
        bank = grouped_grounding.prepare_query_bank(program.state, game, variant)
        frame, literal = query_frames.prepare_query(bank, query)
        retained = program.state.route_identity_mask.shape[1]
        forced = jnp.arange(bank.route_identity_mask.shape[1]) >= retained
        physical, unreachable = program.physical[game][None], program.unreachable[game][None]
        cards = bank.hand_card_ids[0, query.owner]
        incoming = prospective_groups._repair_incoming_queries(
            bank, frame, literal, physical, unreachable, query.owner,
            retained, forced, query.feasible, jnp.bool_(True),
            cards, jnp.zeros((2, cards.size), jnp.uint32),
            jnp.zeros((1,), jnp.uint32), cards[0],
            jnp.ones((2, cards.size), jnp.bool_),
            self_hand_size=cards.size,
        )
        expected = grouped_grounding.repair_query_frame(
            bank, frame, literal, physical, unreachable, query.owner,
            demand=QueryDemand.EXISTS,
        )
        return incoming, expected

    return jax.lax.map(repair, queries)


@pytest.mark.jax
@pytest.mark.parametrize("scenario", ("alternatives", "overflow"))
def test_empty_incoming_meanings_preserve_touch_feasibility(scenario, monkeypatch):
    """Keep touch proof and complete-plan overflow when no meaning can be added.

    Args:
        scenario: Supported alternatives or a deliberately oversized group plan.
        monkeypatch: Fixture selecting the complete traversal capacity.
    """
    # No incoming meaning may conceal a failed or incomplete retained-group proof.
    if scenario == "overflow":
        monkeypatch.setattr(group_choices, "MAX_COMBINATIONS", 1)
    jax.clear_caches()
    try:
        program, queries, _ = _restricted_queries(scenario)
        assert int(program.state.route_variant_bits[0, -1]) == 0
        actual, expected = _repair_empty_incoming_queries(program, queries)
        np.testing.assert_array_equal(actual[0], 0)
        assert actual[1].shape == (4, hsm_types.MAX_CONNECTION_LANES)
        np.testing.assert_array_equal(actual[1], 0)
        np.testing.assert_array_equal(actual[2], expected[0])
        np.testing.assert_array_equal(actual[3], expected[1])
        assert not bool(actual[2][-1])
        assert not bool(actual[3][-1])
        if scenario == "alternatives":
            np.testing.assert_array_equal(actual[2], (True, True, False, False))
        else:
            assert bool(actual[3][0])
            assert not bool(actual[2][0])
    finally:
        # Do not leave the reduced capacity in compiled functions used later.
        jax.clear_caches()


@pytest.mark.jax
@pytest.mark.parametrize("scenario", ("alternatives", "prefix"))
def test_query_support_preserves_original_cards_after_stable_id_renaming(scenario):
    """Keep complete hidden-card support independent of Stable Card ID order.

    Args:
        scenario: Alternative connectors or dependent incidental prefix plays.
    """
    # Equal observer and owner seats leave the second hidden hand absent. Both
    # that padding and unused candidate positions must remain absent after renaming.
    inputs = _prefix_outcome_queries() if scenario == "prefix" else _restricted_queries(scenario)
    program, queries, baseline = inputs
    expected = semantic_queries.repair_queries(program, queries, baseline)
    fields = {}
    for name in (
        "hand_card_ids", "good_touch_card_id", "route_focus_card_id",
        "route_candidate_card_ids",
    ):
        cards = getattr(program.state, name)
        fields[name] = jnp.where(cards >= 0, 49 - cards, -1).astype(cards.dtype)
    renamed = program.replace(state=candidate_storage.update(program.state, **fields))

    # Reversing the registry sends the first supplier to ID 49 without changing
    # any card's hand position, literal knowledge, route role, or original order.
    actual = semantic_queries.repair_queries(renamed, queries, baseline)
    for observed, reference in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        assert observed.dtype == reference.dtype
        np.testing.assert_array_equal(observed, reference)
    np.testing.assert_array_equal(actual[1], False)
    if scenario == "prefix":
        rank_two = (1 << 1) | (1 << 11) | (1 << 21)
        np.testing.assert_array_equal(actual[0].feasible, (True,))
        np.testing.assert_array_equal(actual[0].identity_masks[0, :3], (rank_two, rank_two, 1 << 2))
    else:
        np.testing.assert_array_equal(actual[0].feasible, (True, True, False, False))


def _h4_occurrence_query(bundle=False):
    """Prepare an observer cohort with unsorted IDs spanning both source words.

    Args:
        bundle: Whether to retain a structured conjunction instead of one table.

    Returns:
        Complete arguments for an owner-distinct production repair query.
    """
    # Load real-engine fixtures only for questions that construct an engine state.
    from tests.src.rl.conventions.h_group import semantic_test_fixtures as semantic_cases

    # This controlled registry tests retained grammar, not a reconstructed game.
    # Visible rank twos/threes leave all three R1/Y1 copies in the joint frame.
    hands = {0: (0, 5, 5, 10), 1: (0, 0, 15, 20),
             2: (1, 6, 11, 16), 3: (2, 7, 12, 17)}
    authority = semantic_cases.authority_boundary(4, hands, fireworks=(0, 0, 0, 0, 0))
    machine = h_group.HSM(game_topology.Topology.standard(4))
    state = machine.initialize(authority).replace(hand_card_ids=jnp.asarray([
        [(40, 2, 33, 7), (8, 9, 10, 11), (12, 13, 14, 15), (16, 17, 18, 19)]
    ], jnp.int8))
    sources = jnp.zeros((1, 4, 4), jnp.bool_).at[0, 0].set(True)
    excluded = jnp.zeros_like(sources).at[0, 0, 2].set(True)
    # At most one original observer card can be R1, and ID33 cannot supply it.
    # Source order is [2,7,33,40], independently of the current hand-slot order.
    # A separate observer's contradictory record shares this removal block;
    # selecting observer zero must retain its own clause without mixing either.
    if bundle:
        limits = jnp.broadcast_to(jnp.asarray([1, 3, 0, 0]), (1, 4, 4)).at[0, 2, 0].set(-1)
        exclusions = jnp.zeros((1, 4, 4, 4), jnp.bool_).at[..., 0].set(excluded)
        state = identity_relationships.insert_count_limits(
            state, jnp.asarray([20], jnp.int32), jnp.asarray([1], jnp.int32),
            jnp.asarray([[1, 1 << 5, 0, 0]], jnp.uint32), sources, limits,
            jnp.asarray([[True, False, True, False]]), excluded_sources=exclusions,
        )
    else:
        state = identity_relationships.insert_count_limit(
            state, jnp.asarray([20], jnp.int32), jnp.asarray([1], jnp.int32),
            jnp.asarray([1], jnp.uint32), sources,
            jnp.asarray([[1, 4, -1, 4]], jnp.int32),
            jnp.asarray([[True, False, True, False]]), excluded_sources=excluded,
        )
    assert not bool(state.capacity_overflow[0])
    state = grouped_grounding.select_query_bank(state, jnp.int32(0), jnp.int32(0))
    a, b, c, d, e = (1 << identity for identity in (0, 5, 10, 15, 20))
    domains = jnp.asarray(
        [a | b, a | b, a | b, a | c, a | b, a | b, d, e], jnp.uint32,
    )[None, None, None]
    physical = jnp.uint32(1) << jnp.asarray(tuple(hands.values()), jnp.uint32)[None]
    capacities = hsm_types.IDENTITY_COPY_COUNTS
    for visible in (hands[2], hands[3]):
        capacities = capacities.at[jnp.asarray(visible)].add(-1)
    frame = promise_frames.AssignmentFrames(
        domains, jnp.ones_like(domains, jnp.bool_), capacities[None, None, None],
        state.hand_card_ids[:, 0, None, None], state.hand_card_ids[:, 1, None, None],
        jnp.ones((1, 1, 1), jnp.bool_),
    )
    literal = copy_grounding.ground_domains(frame.domains, frame.valid, frame.capacities)
    return state, frame, literal, physical, jnp.zeros((1,), jnp.uint32), jnp.int32(1)


@pytest.mark.jax
@pytest.mark.parametrize("bundle", [False, True], ids=["table", "bundle"])
@pytest.mark.parametrize("identities,expected", [
    pytest.param((0, 5, 5, 10, 0, 0, 15, 20), True, id="later-word-upper-half"),
    pytest.param((0, 5, 5, 10, 0, 5, 15, 20), True, id="first-word-upper-half"),
    pytest.param((0, 5, 5, 10, 5, 0, 15, 20), True, id="later-word-lower-half"),
    pytest.param((5, 5, 5, 0, 0, 0, 15, 20), True, id="fourth-outer-coordinate"),
    pytest.param((0, 5, 5, 0, 0, 5, 15, 20), False, id="two-original-suppliers"),
    pytest.param((5, 5, 0, 10, 0, 5, 15, 20), False, id="excluded-middle-stable-id"),
])
def test_h4_occurrence_relations_preserve_owner_distinct_assignments(bundle, identities, expected):
    """Check exact cohort constraints through the retained-record compiler.

    Args:
        bundle: Whether the original constraints use a structured conjunction.
        identities: A physically feasible complete eight-card assignment.
        expected: Whether the original observer quota and exclusion both hold.
    """
    # Pin hypotheses only. Owner R1s lie beyond the observer's four source bits
    # and must remain unrestricted even across occurrence-word boundaries.
    state, frame, _, physical, unreachable, owner = _h4_occurrence_query(bundle)
    domains = (jnp.uint32(1) << jnp.asarray(identities, jnp.uint32))[None, None, None]
    frame = frame._replace(domains=domains)
    literal = copy_grounding.ground_domains(domains, frame.valid, frame.capacities)
    assert bool(literal.feasible[0, 0, 0])
    result = grouped_grounding.repair_query_frame(
        state, frame, literal, physical, unreachable, owner,
    )
    assert not bool(result.overflow)
    assert bool(result.grounding.feasible) == expected
    if expected:
        assert result.grounding.identity_masks.tolist() == domains[0, 0, 0].tolist()


@pytest.mark.jax
@pytest.mark.parametrize("bundle", [False, True], ids=["table", "bundle"])
def test_h4_occurrence_relations_preserve_complete_supported_marginals(bundle):
    """Keep the quota relational while excluding its designated original card.

    Args:
        bundle: Whether the original constraints use a structured conjunction.
    """
    # Every unexcluded observer card can individually be R1, including ID7 in
    # the fourth slot. Neither owner slot belongs to the observer's cohort.
    result = grouped_grounding.repair_query_frame(*_h4_occurrence_query(bundle))
    assert not bool(result.overflow)
    assert bool(result.grounding.feasible)
    a, b, c, d, e = (1 << identity for identity in (0, 5, 10, 15, 20))
    assert result.grounding.identity_masks.tolist() == [
        a | b, a | b, b, a | c, a | b, a | b, d, e,
    ]
