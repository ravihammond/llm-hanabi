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


@pytest.mark.jax
def test_conditional_responses_preserve_multibit_requirements():
    """Preserve an existing arbitrary mask without narrowing it to one identity."""
    # The projection contract accepts mask-valued prerequisites. Retaining both
    # bits protects it from storage changes that assume singleton identities.
    state, _, grid, domains, physical = _response_inputs("active")
    state = state.replace(
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks
        .at[0, 0, 0].set(jnp.uint32(3)),
    )
    responses = jax.jit(conditional_finesse.project_pending)(
        state, grid, domains, physical
    )
    conditional = np.asarray(responses.conditional.identity_masks)
    assert np.any(conditional == 3)

    # Every emitted record still describes exactly the two original identities;
    # absent records retain zero, including any frame without a sole supplier.
    for masks in (conditional, np.asarray(responses.required_identity_masks)):
        assert masks.dtype == np.uint32
        assert np.all((masks == 0) | (masks == 3))


@pytest.mark.jax
def test_conditional_and_required_responses_preserve_independent_presence():
    """Keep an earlier sole supplier beside a later same-owner condition."""
    # Both original candidates belong to the same owner, but only the first
    # still fits either required identity. Preserve both existing annotations.
    full = int(hsm_types.FULL_IDENTITY_MASK)
    state, grid, literal, physical, _ = cases._projection_inputs(
        cases._Case("overlapping-responses", domains=(3, 4, 7),
                    guards=(full, full, full))
    )
    state = cases._install_group(
        state, 0, (0, 1), 0, hsm_types.RouteKind.CONDITIONAL_FINESSE
    )
    state = state.replace(
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks
        .at[0, 0, 0].set(jnp.uint32(3)),
    )
    responses = jax.jit(conditional_finesse.project_pending)(
        state, grid, literal.identity_masks, physical
    )
    frame = (0, 0, 0, 0)
    assert int(responses.conditional.card_ids[frame]) == 1
    assert int(responses.conditional.blocker_card_ids[frame]) == 0
    assert int(responses.conditional.identity_masks[frame]) == 3
    assert int(responses.required_card_ids[frame]) == 0
    assert int(responses.required_identity_masks[frame]) == 3
    assert bool(responses.required_present[frame])

    # The supplier is a blind responder, not the focus. Role filtering must
    # leave the recipient role empty, including an empty slot's negative ID.
    lookup_state = state.replace(
        hand_card_ids=state.hand_card_ids.at[0, 0, -1].set(-1)
    )
    recipient = conditional_finesse.response_hand_masks(lookup_state, responses, finesse=False)
    blind = conditional_finesse.response_hand_masks(lookup_state, responses, finesse=True)
    np.testing.assert_array_equal(recipient, jnp.zeros_like(recipient))
    expected = jnp.zeros_like(blind).at[0, 0, 0, 0].set(jnp.uint32(3))
    np.testing.assert_array_equal(blind, expected)
    # Selecting either role cannot erase the original requirement or its note.
    np.testing.assert_array_equal(
        responses.required_identity_masks[frame], jnp.uint32(3)
    )
