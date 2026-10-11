# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep existential and response-filtered queries from publishing certainty."""

import gc

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import group_choices
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group.grouped_query_cache import QueryDemand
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
        *inputs, jnp.int32(0), demand=QueryDemand.REPORT,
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
        *inputs, jnp.int32(0), demand=QueryDemand.RESPONSE,
        supporting_routes=supporting,
    )
    assert bool(result.feasible)
    assert not bool(result.overflow)
    assert bool(witnesses[0])
    assert not hasattr(result, "observation_masks")


@pytest.mark.jax
def test_meaning_queries_keep_complete_routes_without_unused_owner_notes():
    """Keep separate clue meanings and distinguish a first witness from all support."""
    demand = QueryDemand.MEANINGS
    inputs = jax.jit(_ambiguous_inputs)()
    # Both original R2 explanations are possible; only one uses a finesse.
    # A meaning request needs those Routes, but no owner cards or observations.
    lowered = jax.jit(lambda values, first: grouped_grounding.repair_query_frame(
        *values, jnp.int32(0), demand=demand, stop_after_first=first,
    )).lower(inputs, jnp.asarray(False))
    jax.clear_caches()
    gc.collect()
    operation = lowered.compile()
    for first in (False, True):
        result = jax.block_until_ready(operation(inputs, jnp.asarray(first)))
        assert bool(result.feasible)
        assert not bool(result.overflow)
        assert bool(result.complete) is not first
        assert result.focus_masks[:2].tolist() == [2, 0 if first else 2]
        assert not hasattr(result, "grounding")
        assert not hasattr(result, "candidate_bits")
        assert not hasattr(result, "observation_masks")


@pytest.mark.jax
def test_meaning_first_witness_cannot_hide_complete_plan_overflow(monkeypatch):
    """Reject an oversized clue plan even when its first explanation would work.

    Args:
        monkeypatch: Fixture setting the established complete-plan capacity to one.
    """
    # The same two possible R2 explanations need two admitted choices. Finding
    # one witness cannot make the complete two-choice plan fit a one-choice bank.
    monkeypatch.setattr(group_choices, "MAX_COMBINATIONS", 1)
    jax.clear_caches()
    try:
        inputs = jax.jit(_ambiguous_inputs)()
        result = jax.block_until_ready(jax.jit(lambda values: grouped_grounding.repair_query_frame(
            *values, jnp.int32(0), demand=QueryDemand.MEANINGS,
            stop_after_first=jnp.asarray(True),
        ))(inputs))
        assert bool(result.overflow)
        assert not bool(result.feasible)
        assert not bool(result.complete)
        assert not bool(jnp.any(result.focus_masks))
    finally:
        # This smaller test capacity must never enter a later ordinary query.
        jax.clear_caches()


@pytest.mark.jax
@pytest.mark.parametrize("require_response", (False, True))
def test_response_and_supplier_queries_keep_distinct_complete_choices(require_response):
    """Filter responding choices without restricting supplier agreement.

    Args:
        require_response: Whether this request explains a demonstrated response.
    """
    # Both modes share one query shape, but only a response excludes its sibling.
    inputs = _ambiguous_inputs()
    supporting = jnp.zeros_like(inputs[0].route_variant_bits[0], dtype=jnp.bool_)
    supporting = supporting.at[0].set(True)
    result, witnesses = grouped_grounding.repair_query_frame(
        *inputs, jnp.int32(0), demand=QueryDemand.RESPONSE, supporting_routes=supporting,
        require_response=jnp.asarray(require_response),
        deferred_play=(jnp.int32(0), jnp.int32(-1)),
    )
    assert bool(result.feasible)
    assert not bool(result.overflow)
    assert int(result.focus_masks[0]) == 2
    assert int(result.focus_masks[1]) == (0 if require_response else 2)
    assert bool(witnesses[0]) == require_response
    assert not bool(jnp.any(result.deferred_candidates))


def _route_support_inputs(layout):
    """Keep candidate support on original rows despite inactive and completed holes.

    Args:
        layout: Ordinary rows, holes, or holes with hidden Stable Card ID 49.

    Returns:
        Public query inputs preserving the same original candidate identities.
    """
    # The same R2 can be directly known and supported by its original R1 route.
    state, grid, literal, physical, unreachable = cases.observation_inputs()
    if layout != "ordinary":
        records = {
            name: value.at[0, 1:4].set(value[0, 0])
            for name, value in vars(state).items() if name.startswith("route_")
        }
        state = candidate_storage.update(state, **records)
        state = state.replace(
            route_group_id=state.route_group_id.at[0, :4].set(
                jnp.arange(4, dtype=state.route_group_id.dtype)
            ),
            route_variant_bits=state.route_variant_bits.at[0, 1].set(0),
            route_prerequisite_count=state.route_prerequisite_count.at[0, 2].set(0),
            route_cursor=state.route_cursor.at[0, 3].set(1),
        )
    if layout == "high_card":
        # Stable IDs name cards, so moving their numeric label changes no inference.
        state = state.replace(
            hand_card_ids=jnp.where(state.hand_card_ids == 2, 49, state.hand_card_ids),
            route_candidate_card_ids=jnp.where(
                state.route_candidate_card_ids == 2, 49, state.route_candidate_card_ids
            ),
        )
        grid = grid._replace(outer_cards=jnp.where(grid.outer_cards == 2, 49, grid.outer_cards))
    return state, grid, literal, physical, unreachable


@pytest.mark.jax
@pytest.mark.parametrize("layout", ("ordinary", "holes", "high_card"))
def test_complete_query_support_preserves_original_active_route_positions(layout):
    """Publish candidates only for supported, unfinished original routes.

    Args:
        layout: Original candidate support with optional inactive or completed holes.
    """
    # Both original R1 positions are possible; direct and completed rows add none.
    result = grouped_grounding.repair_query_frame(*_route_support_inputs(layout), jnp.int32(0))
    assert bool(result.grounding.feasible)
    assert not bool(result.overflow)
    expected = [2, 0, 0, 0] if layout == "ordinary" else [2, 0, 2, 2]
    assert result.focus_masks[:4].tolist() == expected
    assert int(result.candidate_bits[0, 0]) == 3
    assert not bool(jnp.any(result.candidate_bits[1:]))
    assert not bool(jnp.any(result.candidate_bits[0, 1:]))
