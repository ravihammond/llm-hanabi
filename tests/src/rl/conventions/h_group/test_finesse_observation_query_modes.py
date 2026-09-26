# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep existential and response-filtered queries from publishing certainty."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import observation_test_support as cases
from tests.src.rl.conventions.h_group import test_redundancy_projection as routes


def _ambiguous_inputs():
    """Provide two complete interpretations, only one of which uses a finesse.

    Returns:
        Production query inputs with competing connections for the same focus.
    """
    # The first complete choice uses R1; the second explains R2 without a supplier.
    inputs = cases.observation_inputs()
    state = routes._install_focus(inputs[0], 1, 5, 2, hsm_types.RouteKind.PLAY)
    state = state.replace(route_group_id=state.route_group_id.at[0, :2].set(0))
    return state, *inputs[1:]


@pytest.mark.jax
def test_first_witness_support_cannot_publish_an_observer_observation():
    """Suppress observational certainty when traversal stops after one witness."""
    # The first witness is valid, but another complete interpretation remains.
    inputs = _ambiguous_inputs()
    result = grouped_grounding.repair_query_frame(
        *inputs, jnp.int32(0), project_observer_finesses=True,
        stop_after_first=jnp.asarray(True),
    )
    assert bool(result.grounding.feasible)
    assert not bool(result.overflow)
    assert int(result.focus_masks[0]) == 2
    assert int(result.focus_masks[1]) == 0

    # Keep the ordinary result shape without treating existence as agreement.
    assert result.observation_masks.shape == inputs[0].hand_card_ids.shape[1:]
    assert not bool(jnp.any(result.observation_masks))


@pytest.mark.jax
def test_response_filtered_queries_do_not_request_observer_observations():
    """Keep response witnesses separate from exhaustive boundary observations."""
    # A successful response restricts the query to the first route, unlike an
    # ordinary report that must consider both current clue interpretations.
    inputs = _ambiguous_inputs()
    supporting = jnp.zeros_like(inputs[0].route_variant_bits[0], dtype=jnp.bool_)
    supporting = supporting.at[0].set(True)
    result, witnesses = grouped_grounding.repair_query_frame(
        *inputs, jnp.int32(0), project_observer_finesses=True,
        supporting_routes=supporting,
    )
    assert bool(result.grounding.feasible)
    assert not bool(result.overflow)
    assert bool(witnesses[0])
    assert result.observation_masks is None
