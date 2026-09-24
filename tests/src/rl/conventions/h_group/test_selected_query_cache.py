# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep selected query reuse inside one unchanged physical action boundary."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import grouped_grounding
from tests.src.rl.conventions.h_group import semantic_test_fixtures as cases
from tests.src.rl.conventions.h_group.test_selected_boundary_context import (
    _uncertain_one_boundary,
)


@pytest.mark.jax
def test_selected_query_cache_does_not_cross_play_and_draw(monkeypatch):
    """Match uncached selected updates after a real play, replacement draw and clue.

    Args:
        monkeypatch: Fixture restoring complete owner-query evaluation afterward.
    """
    # A successful R1 play changes public copies and both the physical and ID hands.
    _, before, initial = _uncertain_one_boundary(True)
    authority, state = before, initial
    actual = []
    for action in (5, 20):
        authority, update = cases.selected_turn(state, authority, action, num_players=3)
        actual.append(jax.tree.map(np.asarray, (authority, update)))
        state = update.next_state
    assert int(actual[0][0].num_cards_dealt[0]) == int(before.num_cards_dealt[0]) + 1
    assert not np.array_equal(actual[0][0].fireworks, before.fireworks)
    assert not np.array_equal(actual[0][1].next_state.hand_card_ids, initial.hand_card_ids)

    # The reference repairs every owner query, including within each same action.
    complete = grouped_grounding.repair_owner_queries

    def without_cache(*args, **kwargs):
        """Evaluate the unchanged public owner query without previous results.

        Args:
            *args: Original owner-query arguments.
            **kwargs: Optional transient query cache supplied by projection.

        Returns:
            Complete matching support and omitted-target comparisons.
        """
        # Only the optional optimization is removed from the independent replay.
        kwargs.pop("cache", None)
        return complete(*args, **kwargs)

    monkeypatch.setattr(grouped_grounding, "repair_owner_queries", without_cache)
    jax.clear_caches()
    cases._selected_turn_evaluator.cache_clear()
    try:
        authority, state = before, initial
        for action, expected in zip((5, 20), actual):
            authority, update = cases.selected_turn(
                state, authority, action, num_players=3
            )
            for observed, wanted in zip(
                jax.tree.leaves((authority, update)), jax.tree.leaves(expected)
            ):
                np.testing.assert_array_equal(observed, wanted)
            state = update.next_state
    finally:
        cases._selected_turn_evaluator.cache_clear()
        jax.clear_caches()
