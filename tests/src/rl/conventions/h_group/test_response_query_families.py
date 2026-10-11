# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep response evidence independent across games and hidden-hand families."""

import gc
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import batching
from rl.conventions.h_group import belief_projection
from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import response_queries
from tests.src.rl.conventions.h_group import test_query_demands as query_cases


class _ResponseCohort(NamedTuple):
    """Provide the original cohort and matching data consumed by response queries.

    Attributes:
        variant_active: Live original interpretations on game and observer axes.
        capacity_overflow: Incomplete original interpretations on those axes.
        outer_observer: Owner of the hidden hand in each interpretation.
        subject_player: Acting player whose response is being explained.
        grounding: Complete saved matching context with original public facts.
    """

    variant_active: jax.Array
    capacity_overflow: jax.Array
    outer_observer: jax.Array
    subject_player: jax.Array
    grounding: hsm_types.GroundingContext


def _response_inputs():
    """Prepare distinct direct responses using both real numerical hand widths.

    Returns:
        Original/live banks, matching cohort, response requests and absent
        deferred requests, ready for the canonical outer game map.
    """
    # The first game answers its own R2 Play; the second answers the other
    # player's Y1 Play. Their original response groups occupy different rows.
    state, grid, literal, physical, unreachable = query_cases._owner_phase_inputs()
    state = state.replace(
        route_variant_bits=state.route_variant_bits.at[1, 1].set(1),
        route_focus_card_id=state.route_focus_card_id.at[1, 1].set(state.hand_card_ids[1, 1, 0]),
        route_identity_mask=state.route_identity_mask.at[1, 1].set(jnp.uint32(32)),
        route_final_kind=state.route_final_kind.at[1, 1].set(int(hsm_types.RouteKind.PLAY)),
    )
    actors = jnp.asarray([0, 1], jnp.int32)
    # Both frames begin with independently known literal witnesses. Complete
    # response repair must apply each retained Play to those original premises.
    context = belief_projection._grounding_context(
        state, grid, literal, jnp.zeros_like(grid.valid),
        jnp.ones_like(grid.capacities), jnp.zeros_like(grid.capacities),
        jnp.zeros(grid.domains.shape[:3] + (hsm_types.MAX_CARDS,), jnp.bool_),
        actors, actors, hsm_types.GroundingProgram(state, physical, unreachable),
    ).replace(query_coordinates=jnp.zeros((2, 1, 2), jnp.int32))
    enabled = jnp.ones((2, 1), jnp.bool_)
    views = _ResponseCohort(
        enabled, jnp.zeros_like(enabled), state.variant_outer[:, :1], actors[:, None], context,
    )
    supporting = jnp.zeros((2, 1, 8), jnp.bool_).at[0, 0, 0].set(True).at[1, 0, 1].set(True)
    eligible = jnp.zeros_like(state.route_variant_bits, jnp.bool_)
    played = (actors, jnp.full((2,), -1, jnp.int32))
    return state, state, views, supporting, enabled, eligible, played


def _deferred_inputs():
    """Keep the original Y1-to-Y2 connection after live response filtering.

    Returns:
        The same public argument geometry with an own-hand response in one game
        and a deferred supplier proof from the original bank in its neighbour.
    """
    original, _, views, supporting, enabled, eligible, played = _response_inputs()
    # The second player's visible Y1 and Y2 supply the two original steps
    # leading to Y3. Playing Y1 establishes that same owner's waiting Y2.
    original = candidate_storage.update(
        original,
        route_focus_card_id=original.route_focus_card_id.at[1, 1].set(7),
        route_identity_mask=original.route_identity_mask.at[1, 1].set(jnp.uint32(128)),
        route_prerequisite_count=original.route_prerequisite_count.at[1, 1].set(2),
        route_prerequisite_identity_masks=original.route_prerequisite_identity_masks.at[1, 1, :2].set(
            jnp.asarray([32, 64], jnp.uint32)),
        route_prerequisite_owners=original.route_prerequisite_owners.at[1, 1, :2].set(1),
        route_prerequisite_kinds=original.route_prerequisite_kinds.at[1, 1, :2].set(jnp.asarray([
            hsm_types.RouteKind.PLAY, hsm_types.RouteKind.CONDITIONAL_FINESSE,
        ], jnp.int8)),
        route_candidate_card_ids=original.route_candidate_card_ids.at[1, 1, 0, 0].set(5).at[1, 1, 1, 0].set(6),
        route_candidate_counts=original.route_candidate_counts.at[1, 1, :2].set(1),
        route_candidate_eligibility=original.route_candidate_eligibility.at[1, 1].set(1 | 32),
    )
    # This later bank cannot supply the deferred proof: its connection was
    # removed by response filtering, while the original evidence must survive.
    live = original.replace(route_variant_bits=original.route_variant_bits.at[1, 1].set(0))
    views = views._replace(grounding=views.grounding.replace(
        program=views.grounding.program.replace(state=original),
    ))
    return (original, live, views, supporting, enabled.at[1, 0].set(False),
            eligible.at[1, 1].set(True), (played[0], played[1].at[1].set(5)))


def _check_responses(result, *, first_enabled):
    """Require the two independently specified groups and neutral disabled data.

    Args:
        result: Public response and deferred-evidence results.
        first_enabled: Whether the first game requests its own-hand proof.
    """
    # A disabled response keeps an all-supported baseline and contributes no
    # explaining group. An enabled response must identify its own actual group.
    response, deferred = result
    first = [True, False, False, False, False, False, False, False]
    second = [False, True, False, False, False, False, False, False]
    np.testing.assert_array_equal(response[0], [[first if first_enabled else [True] * 8], [second]])
    np.testing.assert_array_equal(response[1], [[first if first_enabled else [False] * 8], [second]])
    np.testing.assert_array_equal(response[2], False)
    np.testing.assert_array_equal(deferred[0], 0)
    np.testing.assert_array_equal(deferred[1], False)


def _check_deferred(result):
    """Require the original Y2 supplier while response and supplier facts differ.

    Args:
        result: Public combined response and deferred-evidence output.
    """
    # Only the first game requests response evidence. The second game's original
    # candidate at position zero in route one is its independently known Y2.
    response, deferred = result
    first = [True, False, False, False, False, False, False, False]
    np.testing.assert_array_equal(response[0], [[first], [[True] * 8]])
    np.testing.assert_array_equal(response[1], [[first], [[False] * 8]])
    np.testing.assert_array_equal(response[2], False)
    np.testing.assert_array_equal(deferred[0], [[[0] * 8], [[0, 1, 0, 0, 0, 0, 0, 0]]])
    np.testing.assert_array_equal(deferred[1], False)


@pytest.mark.jax
def test_response_queries_preserve_different_games_and_disabled_hands():
    """Keep each game's actual response groups through both hand-family phases."""
    inputs = jax.jit(_response_inputs)()
    deferred_inputs = jax.jit(_deferred_inputs)()
    # Prepare both scenarios before the large public executable exists. Their
    # immutable facts outlive these disposable setup executables.
    jax.clear_caches()
    gc.collect()
    lowered = jax.jit(
        lambda *values: batching.map_games(response_queries.prove_responses, *values)
    ).lower(*inputs)
    # Fixture executables and completed tracing caches are no longer needed.
    # Compile the unchanged public operation after releasing that setup memory.
    jax.clear_caches()
    gc.collect()
    operation = lowered.compile()
    result = jax.block_until_ready(operation(*inputs))
    _check_responses(result, first_enabled=True)

    # Game order changes neither evidence nor overflow ownership.
    reordered = operation(*jax.tree.map(lambda value: value[::-1], inputs))
    for observed, original in zip(jax.tree.leaves(reordered), jax.tree.leaves(result), strict=True):
        np.testing.assert_array_equal(observed, original[::-1])

    # The foreign question in the neighbour must not replace the disabled
    # own-hand response's neutral result.
    disabled = inputs[:4] + (jnp.asarray([[False], [True]]),) + inputs[5:]
    _check_responses(jax.block_until_ready(operation(*disabled)), first_enabled=False)

    # A response and a deferred proof now share one SELF phase while reading
    # different evidence banks. Reuse the same compiled public operation.
    deferred = jax.block_until_ready(operation(*deferred_inputs))
    _check_deferred(deferred)
    reordered = operation(*jax.tree.map(lambda value: value[::-1], deferred_inputs))
    for observed, original in zip(jax.tree.leaves(reordered), jax.tree.leaves(deferred), strict=True):
        np.testing.assert_array_equal(observed, original[::-1])
