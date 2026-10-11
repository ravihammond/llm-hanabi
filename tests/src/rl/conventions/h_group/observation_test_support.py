# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Build small complete connection queries with an observer-hidden candidate."""

import jax
import jax.numpy as jnp

from rl.conventions.h_group import belief_projection
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group.grouped_query_cache import QueryDemand
from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import test_redundancy_projection as cases


def observation_inputs():
    """Arrange a visible R1 behind an observer's possible hidden R1.

    Returns:
        The original state, scalar hidden frame, literal support and public facts.
    """
    # The complete route connects a visible R1 to a visible R2 focus. Only the
    # first player's hand is hidden; neither its actual cards nor a witness decide it.
    full = int(hsm_types.FULL_IDENTITY_MASK)
    case = cases._Case("observed-R1", guards=(full,) * 3, capacities=(3, 2, 2))
    state, _, _, _, unreachable = cases._projection_inputs(case)
    owner, physical, capacities = cases._literal_arrays(case)
    physical = physical.at[0, 0, :3].set(jnp.asarray([1, 2, 4], jnp.uint32))
    physical = physical.at[0, 1, 0].set(2).at[0, 1, 1].set(1)
    owner = owner.at[0, 1].set(physical[0, 1])
    state = cases._install_group(
        state, 0, (2, 6), 0, hsm_types.RouteKind.CONDITIONAL_FINESSE
    )
    state = state.replace(route_identity_mask=state.route_identity_mask.at[0, 0].set(2))
    frames = belief_projection._literal_frame_grid(state, owner, physical, capacities)
    grid = belief_projection._variant_frames(frames, state.variant_outer[:, :1])
    grid = jax.tree.map(lambda value: value[:, :, :1], grid)
    literal = copy_grounding.ground_domains(grid.domains, grid.valid, grid.capacities)
    return state, grid, literal, physical, unreachable


def observed_query(inputs):
    """Read certified observations through the production complete-query seam.

    Args:
        inputs: Original state and exact literal assignment geometry.

    Returns:
        Complete support including independent observer observation masks.
    """
    # The same matcher supplies ordinary meanings and the separate observation.
    return grouped_grounding.repair_query_frame(
        *inputs, jnp.int32(0), demand=QueryDemand.REPORT,
    )


def add_earlier_obligation(state):
    """Require the earlier candidate through another complete connection.

    Args:
        state: Original two-candidate connection before adding the independent duty.

    Returns:
        State where a second conditional window has only the hidden supplier left.
    """
    # This separate clue has no remaining alternative to the original hidden R1.
    state = cases._install_group(
        state, 1, (2,), 0, hsm_types.RouteKind.CONDITIONAL_FINESSE
    )
    return state.replace(
        route_focus_card_id=state.route_focus_card_id.at[0, 1].set(7),
        route_identity_mask=state.route_identity_mask.at[0, 1].set(1 << 7),
    )
