# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check existential queries against complete conditional support unions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import group_choices
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import semantic_queries
from tests.src.rl.conventions.h_group import test_grouped_omission_reuse as cases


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
