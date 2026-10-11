# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep optional observer evidence exact across owner-query cache reuse."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import action_projection
from rl.conventions.h_group import authority as authority_lib
from rl.conventions.h_group import batching
from rl.conventions.h_group import owner_grounding
from rl.conventions.h_group import grouped_query_cache
from rl.conventions.h_group import play_semantics
from rl.conventions.h_group import response_resolution
from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler.runtime import BoundaryRuntime
from tests.src.rl.conventions.h_group import test_finesse_resolution
from tests.src.rl.conventions.h_group.finesse_connection_test_support import (
    three_responder_boundary,
)
from tests.src.rl.conventions.h_group.test_grouped_query_cache import (
    _changed_inputs,
    _two_observer_inputs,
)
from tests.src.rl.hsm_profiler import profiler_test_support


def _response_boundary(state, prepared, query_cache=None, **options):
    """Exercise the same per-game response projection used by HSM operations.

    Args:
        state: Independent convention banks.
        prepared: Matching immutable literal boundaries.
        query_cache: Optional complete proofs for each corresponding game.
        **options: Static projection options shared by the batch.

    Returns:
        Mapped response proofs with game-local internal query coordinates.
    """
    def project(current, boundary, prior):
        """Project one game using the production response calculation.

        Args:
            current: One game's convention records.
            boundary: Its unchanged literal and physical facts.
            prior: Optional complete owner proofs for the same game.

        Returns:
            Current response proofs and their updated query cache.
        """
        # Use the same local calculation as selected action and catalogue work.
        return action_projection._project_response_boundary_one_game(
            current, boundary, query_cache=prior, **options,
        )

    # Keep each game's cache aligned with its own records through the outer map.
    return batching.map_games(project, state, prepared, query_cache)


def _mixed_response_boundary():
    """Pair a real passed response with another game's pending conditional notes.

    Returns:
        Matching batched convention state, engine authority, and shared topology.
    """
    # Alice's seed-one response changes the prospective Route bank. In seed two,
    # Bob's W1 opportunity leaves concrete conditional notes on Cathy and Donald.
    changing = test_finesse_resolution._response_boundary()
    waiting = BoundaryRuntime(dataclasses.replace(
        profiler_test_support.boundary_config(), seed=2,
    ), measure=False)
    for action in (9, 4, 13, 14, 7, 26):
        waiting.advance(action)
    state, authority = jax.tree.map(
        lambda first, second: jnp.concatenate((first, second)),
        (changing.state, boundary_inspection.batch(changing.authority)),
        (waiting.state, boundary_inspection.batch(waiting.authority)),
    )
    return state, authority, changing.topology


def _passed_response_state(state, views):
    """Resolve a prospective clue from its original response priority.

    Args:
        state: Original batched convention memory.
        views: Complete original observer projections.

    Returns:
        Convention state retaining the explanations that survive the passed turn.
    """
    # Establish existing duties before interpreting the actor's missed response.
    priority = play_semantics.response_priority(views, views.subject_player[:, 0])
    return response_resolution.passed_clue_state(state, views, priority)


@pytest.mark.jax
def test_response_boundary_preserves_changed_prospective_conditions():
    """Preserve nonzero condition masks and IDs through the changed-state branch."""
    # Both games use real clue histories. One changes the shared projection
    # branch while the other must keep its independent pending W1 records intact.
    state, authority, topology = _mixed_response_boundary()
    mapped_prepared = jax.jit(functools.partial(
        batching.map_games,
        functools.partial(authority_lib._prepare_action_boundary_one_game, topology=topology),
    ))(state, authority, jnp.asarray([[35], [8]], jnp.int32))
    prepared = jax.jit(
        authority_lib.prepare_action_boundary, static_argnames=("topology",),
    )(state, authority, jnp.asarray([[35], [8]], jnp.int32), topology)
    # Preparation must already agree before testing the convention projection.
    for (path, actual), expected in zip(
        jax.tree_util.tree_flatten_with_path(prepared)[0],
        jax.tree.leaves(mapped_prepared), strict=True,
    ):
        np.testing.assert_array_equal(actual, expected, err_msg=jax.tree_util.keystr(path))
    project = jax.jit(
        authority_lib.project_prepared_actions_with_cache,
        static_argnames=("all_outer",),
    )
    cache, (original, actions) = project(state, prepared, all_outer=True)
    retained = jax.jit(_passed_response_state)(state, original)
    changed = jnp.any(retained.route_variant_bits != state.route_variant_bits, axis=1)
    changed |= jnp.any(retained.variant_outer != state.variant_outer, axis=1)
    assert changed.tolist() == [True, False]

    # Direct public projections never split or restore the conditional payload.
    # They provide the complete reference for both exposed boundary views.
    _, (planned, _) = project(retained, prepared, all_outer=True, query_cache=cache)
    # Internal response projections retain local coordinates: their consumers
    # also run inside the same game map, unlike public authority projections.
    expected = tuple(view.replace(grounding=view.grounding.replace(
        query_coordinates=view.grounding.query_coordinates.at[..., 0].set(0),
    )) for view in (original, planned)) + (actions,)
    for views in (original, planned):
        conditions = views.conditional_finesses
        for card in (11, 15):
            assert bool(jnp.any(
                (conditions.card_ids[1] == card)
                & (conditions.blocker_card_ids[1] == 20)
                & (conditions.identity_masks[1] == (1 << 15))
            ))
    _, actual = jax.jit(_response_boundary)(state, prepared)

    # Check every public array, including absent sentinels, ordinary notes,
    # readiness, cache-backed support, and both sets of conditional records.
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for (path, observed), reference in zip(
        jax.tree_util.tree_flatten_with_path(actual)[0], jax.tree.leaves(expected),
        strict=True,
    ):
        assert observed.dtype == reference.dtype, jax.tree_util.keystr(path)
        np.testing.assert_array_equal(
            np.asarray(observed), np.asarray(reference),
            err_msg=jax.tree_util.keystr(path),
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
    support, comparisons = owner_grounding.repair_owner_queries(
        *original, project_observer_finesses=cached_observations,
    )
    cache = grouped_query_cache.capture(original[0], support, comparisons)
    current = _changed_inputs(original, scenario)

    # Switching optional evidence must not reuse an incompatible result shape.
    expected = owner_grounding.repair_owner_queries(
        *current, project_observer_finesses=requested_observations,
    )
    actual = owner_grounding.repair_owner_queries(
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
        lambda current, boundary: _response_boundary(
            current, boundary, project_observer_finesses=cached_observations,
        ),
        state, prepared,
    )[0]

    # The requested result and initial carry must agree before the loop is traced.
    requested = not cached_observations
    cache, (original, planned, _) = jax.eval_shape(
        lambda current, boundary, prior: _response_boundary(
            current, boundary, query_cache=prior, project_observer_finesses=requested,
        ),
        state, prepared, previous,
    )
    assert (cache.support.observation_masks is not None) is requested
    assert (original.observation_masks is not None) is requested
    assert (planned.observation_masks is not None) is requested
