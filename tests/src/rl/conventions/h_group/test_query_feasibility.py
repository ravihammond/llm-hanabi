# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check existential queries against complete conditional support unions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import group_choices
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import prospective_groups
from rl.conventions.h_group import semantic_queries
from tests.src.rl.conventions.h_group import test_grouped_omission_reuse as cases
from tests.src.rl.conventions.h_group import test_redundancy_projection as projection_cases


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
        domains, valid, capacities, active, matching, max_repairs=domains.shape[-1]
    )
    query = semantic_queries.MatchingQuery(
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
        frame = semantic_queries._query_frame(
            bank, query.owner, query.domains, query.valid, query.capacities
        )
        literal = copy_grounding.GroundedDomains(
            frame.domains, query.feasible[None, None, None],
            query.matching[None, None, None],
        )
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
    state = state.replace(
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
    query = semantic_queries.MatchingQuery(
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
        frame = semantic_queries._query_frame(
            bank, query.owner, query.domains, query.valid, query.capacities
        )
        literal = copy_grounding.GroundedDomains(
            frame.domains, query.feasible[None, None, None],
            query.matching[None, None, None],
        )
        retained = program.state.route_identity_mask.shape[1]
        forced = jnp.arange(bank.route_identity_mask.shape[1]) >= retained
        physical, unreachable = program.physical[game][None], program.unreachable[game][None]
        cards = bank.hand_card_ids[0, query.owner]
        incoming = prospective_groups._repair_incoming_queries(
            bank, frame, literal, physical, unreachable, query.owner,
            retained, forced, query.feasible, jnp.bool_(True),
            cards, jnp.zeros((2, cards.size), jnp.uint32),
            jnp.zeros((1,), jnp.uint32), cards[0],
        )
        expected = grouped_grounding.repair_query_frame(
            bank, frame, literal, physical, unreachable, query.owner,
            feasibility_only=True,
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
    renamed = program.replace(state=program.state.replace(**fields))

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
