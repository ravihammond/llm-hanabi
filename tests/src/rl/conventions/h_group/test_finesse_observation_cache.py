# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep optional observer evidence exact across owner-query cache reuse."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import action_projection
from rl.conventions.h_group import authority as authority_lib
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import grouped_query_cache
from tests.src.rl.conventions.h_group.finesse_connection_test_support import (
    three_responder_boundary,
)
from tests.src.rl.conventions.h_group.test_grouped_query_cache import (
    _changed_inputs,
    _two_observer_inputs,
)


@pytest.mark.jax
@pytest.mark.parametrize(
    ("cached_observations", "requested_observations", "scenario"),
    [
        (False, True, "remapping"),
        (True, False, "remapping"),
        (True, True, "remapping"),
        (True, True, "route_membership"),
    ],
    ids=("enable", "disable", "remap", "changed_membership"),
)
def test_observation_cache_matches_fresh_owner_queries(
    cached_observations, requested_observations, scenario,
):
    """Reuse only evidence compatible with the requested mode and current state.

    Args:
        cached_observations: Whether the preceding query retained observations.
        requested_observations: Whether the current query needs observations.
        scenario: Observer remapping or a changed route membership.
    """
    # A cache comes from a completed query at the same literal boundary.
    original = _two_observer_inputs()
    support, comparisons = grouped_grounding.repair_owner_queries(
        *original, project_observer_finesses=cached_observations,
    )
    cache = grouped_query_cache.capture(original[0], support, comparisons)
    current = _changed_inputs(original, scenario)

    # Switching optional evidence must not reuse an incompatible result shape.
    expected = grouped_grounding.repair_owner_queries(
        *current, project_observer_finesses=requested_observations,
    )
    actual = grouped_grounding.repair_owner_queries(
        *current, cache=cache, project_observer_finesses=requested_observations,
    )
    assert (actual[0].observation_masks is not None) is requested_observations
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for observed, fresh in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(observed), np.asarray(fresh))


@pytest.mark.jax
@pytest.mark.parametrize("cached_observations", (False, True), ids=("enable", "disable"))
def test_response_boundary_normalizes_cache_before_building_loop(cached_observations):
    """Trace both mode switches through the real boundary projection loop.

    Args:
        cached_observations: Optional evidence shape supplied by the previous query.
    """
    # Only shapes are needed to expose an incompatible loop carry. No selected
    # transition or compiled response projection is executed for this regression.
    machine, authority, state = three_responder_boundary()
    prepared = jax.eval_shape(
        lambda current, engine: authority_lib.prepare_action_boundary(
            current, engine, jnp.asarray([[0]], dtype=jnp.int32), machine.topology,
        ),
        state, authority,
    )
    previous = jax.eval_shape(
        lambda current, boundary: action_projection.project_response_boundary(
            current, boundary, project_observer_finesses=cached_observations,
        ),
        state, prepared,
    )[0]

    # The requested result and initial carry must agree before the loop is traced.
    requested = not cached_observations
    cache, (original, planned, _) = jax.eval_shape(
        lambda current, boundary, prior: action_projection.project_response_boundary(
            current, boundary, query_cache=prior, project_observer_finesses=requested,
        ),
        state, prepared, previous,
    )
    assert (cache.support.observation_masks is not None) is requested
    assert (original.observation_masks is not None) is requested
    assert (planned.observation_masks is not None) is requested
