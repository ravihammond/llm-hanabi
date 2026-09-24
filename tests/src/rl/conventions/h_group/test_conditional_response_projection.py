# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep empty conditional-response frames identical beside active games."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import conditional_finesse
from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import test_redundancy_projection as cases


def _response_inputs(scenario):
    """Keep two possible responders while varying only their Route activity.

    Args:
        scenario: Absent, finished, unselected, or active conditional stage.

    Returns:
        Original and active-control states sharing literal frame inputs.
    """
    # Two original candidates produce a real conditional note in the control.
    full = int(hsm_types.FULL_IDENTITY_MASK)
    state, grid, literal, physical, _ = cases._projection_inputs(
        cases._Case("conditional-response", guards=(full, full, full))
    )
    active = cases._install_group(
        state, 0, (0, 1), 0, hsm_types.RouteKind.CONDITIONAL_FINESSE
    )
    current = active
    if scenario == "absent":
        current = active.replace(
            route_prerequisite_kinds=active.route_prerequisite_kinds.at[0, 0, 0].set(
                int(hsm_types.RouteKind.PLAY)
            )
        )
    elif scenario == "finished":
        current = active.replace(route_cursor=active.route_cursor.at[0, 0].set(1))
    elif scenario == "unselected":
        current = active.replace(
            route_variant_bits=active.route_variant_bits.at[0, 0].set(2)
        )
    return current, active, grid, literal.identity_masks, physical


@pytest.mark.jax
@pytest.mark.parametrize("scenario", ("absent", "finished", "unselected", "active"))
def test_conditional_responses_preserve_empty_frames_in_mixed_batches(scenario):
    """Preserve every response leaf when another game requires real inference.

    Args:
        scenario: Whether this game's original response stage can contribute.
    """
    # The second game forces full response inference without changing the first.
    state, active, grid, domains, physical = _response_inputs(scenario)
    project = jax.jit(conditional_finesse.project_pending)
    alone = project(state, grid, domains, physical)
    paired_state = jax.tree.map(
        lambda first, second: jnp.concatenate((first, second), axis=0), state, active
    )
    paired_grid = jax.tree.map(lambda value: jnp.concatenate((value, value)), grid)
    paired = project(
        paired_state, paired_grid, jnp.concatenate((domains, domains)),
        jnp.concatenate((physical, physical)),
    )
    for observed, reference in zip(jax.tree.leaves(alone), jax.tree.leaves(paired)):
        np.testing.assert_array_equal(np.asarray(observed), np.asarray(reference[:1]))
        assert observed.dtype == reference.dtype
    assert bool(jnp.any(paired.conditional.identity_masks[1] != 0))
    if scenario == "active":
        assert bool(jnp.any(alone.conditional.identity_masks != 0))
    else:
        for identities in (
            alone.conditional.identity_masks, alone.required_identity_masks
        ):
            np.testing.assert_array_equal(identities, jnp.zeros_like(identities))
        for cards in (
            alone.conditional.card_ids, alone.conditional.blocker_card_ids,
            alone.required_card_ids,
        ):
            np.testing.assert_array_equal(cards, jnp.full_like(cards, -1))
