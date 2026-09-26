# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Require observer finesse observations to survive every complete clue choice."""

import pytest

from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import observation_test_support as cases
from tests.src.rl.conventions.h_group import test_redundancy_projection as routes


@pytest.mark.jax
def test_a_feasible_alternative_without_finesse_vetoes_observation():
    """Establish the visible supplier only after its competing meaning fails."""
    # The same visible R2 focus can have a direct meaning or need the visible R1.
    # Keeping both routes in one clue group makes them competing explanations.
    inputs = cases.observation_inputs()
    state = routes._install_focus(inputs[0], 1, 5, 2, hsm_types.RouteKind.PLAY)
    state = state.replace(route_group_id=state.route_group_id.at[0, :2].set(0))
    ambiguous = cases.observed_query((state, *inputs[1:]))

    # Both complete choices have witnesses, but only one attributes the finesse.
    assert bool(ambiguous.grounding.feasible)
    assert not bool(ambiguous.overflow)
    assert ambiguous.focus_masks[:2].tolist() == [2, 2]
    assert int(ambiguous.observation_masks[1, 1]) == 0

    # Requiring R3 in the competing route contradicts the visible R2. The original
    # connection now appears in every feasible explanation and establishes R1.
    state = state.replace(
        route_identity_mask=state.route_identity_mask.at[0, 1].set(1 << 2)
    )
    resolved = cases.observed_query((state, *inputs[1:]))
    assert bool(resolved.grounding.feasible)
    assert not bool(resolved.overflow)
    assert resolved.focus_masks[:2].tolist() == [2, 0]
    assert int(resolved.observation_masks[1, 1]) == 1
