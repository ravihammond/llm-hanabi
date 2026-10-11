# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep complete owner-query results exact across changed observer boundaries."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import convention_trash
from rl.conventions.h_group import group_choices
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import owner_grounding
from rl.conventions.h_group import grouped_query_cache
from tests.src.rl.conventions.h_group.test_grouped_omission_reuse import (
    _alternative_inputs,
)


def _two_observer_inputs():
    """Keep two distinct guarded interpretations of the same physical observer.

    Returns:
        Owner-query inputs containing alternatives, a useful fact and two rows.
    """
    # Both rows retain the same meanings, but only one restricts the first card.
    state, grid, literal, physical, unreachable, _, _ = _alternative_inputs("fact")
    state = state.replace(
        variant_outer=jnp.zeros((1, 2), dtype=state.variant_outer.dtype),
        variant_guard_masks=jnp.repeat(state.variant_guard_masks[:, :1], 2, axis=1)
        .at[0, 1, 0].set(1),
        route_variant_bits=jnp.where(state.route_variant_bits != 0, jnp.uint32(3), 0),
        good_touch_variant_bits=jnp.where(
            state.good_touch_variant_bits != 0, jnp.uint32(3), 0
        ),
    )
    grid = jax.tree.map(lambda value: jnp.repeat(value, 2, axis=1), grid)
    literal = jax.tree.map(lambda value: jnp.repeat(value, 2, axis=1), literal)
    return _inputs(state, grid, literal, physical, unreachable)


def _inputs(state, grid, literal, physical, unreachable):
    """Rebuild the ordinary comparison inputs independently of any cached result.

    Args:
        state: Current hand registry, records and observer guards.
        grid: Original joint-frame card coordinates and physical capacities.
        literal: Exact literal support and saved assignments.
        physical: Current visible identity masks.
        unreachable: Publicly unusable identity mask.

    Returns:
        Complete arguments accepted by the public owner-query evaluator.
    """
    # The reference and optimized evaluations start from the same literal facts.
    compared = convention_trash.prepare_redundancy_baseline(
        state, grid, literal, physical, unreachable
    )
    return state, grid, literal, physical, unreachable, literal, compared


def _changed_inputs(original, scenario):
    """Change one meaningful input after swapping the observer row positions.

    Args:
        original: Prior owner-query inputs whose completed results may be reused.
        scenario: Remapping, guards, fact, Route, hand, invalid cache or overflow.

    Returns:
        Current inputs with ordinary baselines freshly computed.
    """
    # Reordering is safe only when each result follows its own exact restrictions.
    state, grid, literal, physical, unreachable, _, _ = original
    state = state.replace(variant_guard_masks=state.variant_guard_masks[:, ::-1])
    if scenario == "guards":
        state = state.replace(
            variant_guard_masks=state.variant_guard_masks.at[0, 0, 2].set(1)
        )
    elif scenario == "fact":
        state = state.replace(
            good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(1)
        )
    elif scenario == "route":
        state = state.replace(route_prerequisite_identity_masks=(
            state.route_prerequisite_identity_masks.at[0, 1, 0].set(4)
        ))
    elif scenario == "route_membership":
        state = state.replace(
            route_variant_bits=state.route_variant_bits.at[0, 1].set(2)
        )
    elif scenario == "fact_membership":
        state = state.replace(
            good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(2)
        )
    elif scenario == "inactive":
        state = state.replace(variant_outer=state.variant_outer.at[0, 0].set(-1))
    elif scenario == "hand":
        swapped = state.hand_card_ids.at[0, 0, 0].set(1).at[0, 0, 1].set(0)
        state = state.replace(hand_card_ids=swapped)
        rename = lambda cards: jnp.where(cards == 0, 1, jnp.where(cards == 1, 0, cards))
        grid = grid._replace(
            outer_cards=rename(grid.outer_cards), owner_cards=rename(grid.owner_cards)
        )
    elif scenario == "capacity_flag":
        state = state.replace(capacity_overflow=jnp.ones_like(state.capacity_overflow))
    return _inputs(state, grid, literal, physical, unreachable)


def _evaluate_with_previous(original, current, invalid):
    """Supply a complete previous boundary to the prospective reuse seam.

    Args:
        original: Complete previous-query inputs.
        current: Current-query inputs after independent changes.
        invalid: Whether no previous projection may be reused.

    Returns:
        Current complete owner support and target comparisons.
    """
    # Only completed earlier results can avoid a new current-boundary traversal.
    support, comparisons = owner_grounding.repair_owner_queries(*original)
    cache = grouped_query_cache.empty_cache(original[0]) if invalid else (
        grouped_query_cache.capture(original[0], support, comparisons)
    )
    return owner_grounding.repair_owner_queries(*current, cache=cache)


@pytest.mark.jax
@pytest.mark.parametrize("scenario", (
    "remapping", "guards", "fact", "route", "hand", "invalid",
    "capacity_flag", "overflow",
    "route_membership", "fact_membership", "inactive",
))
def test_cached_owner_queries_match_complete_projection(scenario, monkeypatch):
    """Preserve all support, witnesses, owner notes, omissions and overflow.

    Args:
        scenario: Exact row reuse or one independently changed dependency.
        monkeypatch: Fixture imposing a tiny complete-choice limit for overflow.
    """
    # Overflow is a reusable result, while a changed dependency requires new proof.
    if scenario == "overflow":
        monkeypatch.setattr(group_choices, "MAX_COMBINATIONS", 1)
        grouped_grounding._repair_frame.clear_cache()
    try:
        original = _two_observer_inputs()
        current = _changed_inputs(original, scenario)
        evaluate = jax.jit(lambda *args: owner_grounding.repair_owner_queries(*args))
        expected = evaluate(*current)
        actual = jax.jit(lambda before, after: _evaluate_with_previous(
            before, after, scenario == "invalid"
        ))(original, current)
        for observed, reference in zip(
            jax.tree.leaves(actual), jax.tree.leaves(expected)
        ):
            np.testing.assert_array_equal(np.asarray(observed), np.asarray(reference))
        assert bool(jnp.any(actual[0].overflow)) is (scenario == "overflow")
        if scenario in ("route_membership", "fact_membership", "inactive"):
            unchanged = evaluate(*_changed_inputs(original, "remapping"))
            assert any(not np.array_equal(left, right) for left, right in zip(
                jax.tree.leaves(expected), jax.tree.leaves(unchanged)
            ))
    finally:
        if scenario == "overflow":
            grouped_grounding._repair_frame.clear_cache()
