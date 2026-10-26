"""Keep a foreign repair local and recovered games isolated within a batch."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import knowledge
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.conventions.h_group.test_literal_source_frames import (
    _hidden_literal_source_boundary,
    _incompatible_literal_source_boundary,
)
from tests.src.rl.conventions.h_group.test_tracker_recipient_hall_failure import (
    _independent_outside_boundary,
)


_CONTEXT = jax.jit(partial(knowledge.prepare_context, topology=Topology.standard(2)))
_MATCH = jax.jit(knowledge._match_jobs)
_VALIDATE = jax.jit(knowledge.validate_context)


def _foreign_matching_conflict(game):
    """Supply one foreign semantic frame and run the actual final matching.

    Args:
        game: Physically valid boundary with Alice's independent playable One.

    Returns:
        Original context and its single foreign frame after genuine matching.
    """
    # This declares a native final-matching component premise, not a public
    # clue history. Three individually possible R2s cannot fit two copies.
    context = _CONTEXT(game.state, game.authority)
    words = context.support[:, :1, 1].at[..., 5:8].set(jnp.uint32(2))
    assert bool(context.physical.feasible.all())
    assert bool((context.inputs.ground[0, 0, 1, 5:8] & 2).all())
    assert int(context.inputs.capacity[0, 0, 1, 1]) == 2
    assert bool((words != 0).all())
    indices, valid = knowledge._semantic_geometry(
        context.support.shape, context.inputs.hidden, context.observer_ids)
    words, proof, feasible = _MATCH(
        words, context.dependencies[:, :1, 1], indices[:, :1, 1],
        valid[:, :1, 1], context.inputs.capacity[:, :1, 1])
    assert feasible.tolist() == [[False]]
    changed = context._replace(
        support=context.support.at[:, :1, 1].set(words),
        dependencies=context.dependencies.at[:, :1, 1].set(proof),
        feasible=context.feasible.at[:, :1, 1].set(feasible))
    return context, changed


@pytest.mark.jax
def test_foreign_matching_failure_preserves_self_and_other_observer_meanings():
    """Simplify only Alice's model of Bob after an impossible foreign matching."""
    game = _independent_outside_boundary()
    original, failed = _foreign_matching_conflict(game)
    context = _VALIDATE(failed)
    projected = knowledge.project_ready(context, game.state.clues, Topology.standard(2))
    assert projected.unresolved.tolist() == [False]
    assert context.simplified.tolist() == [[[False, True], [False, False]]]
    assert projected.ready.simplified.tolist() == [[[False, True], [False, False]]]
    np.testing.assert_array_equal(context.support[0, 0, 1],
                                  original.inputs.ground[0, 0, 1])
    assert not bool(context.dependencies[0, 0, 1].any())
    assert not bool(context.sources.masks[0, 0, 1].any())

    # Independent SELF and the other observer keep their actual existing
    # support, useful promises and response permissions, rather than a repair.
    previous = game.state.ready
    assert int(previous.role_masks[0, 0, 0, 0, 0]) != 0
    for name in ("support_masks", "good_touch_masks", "duplicated_masks",
                 "role_masks", "ready_masks", "condition_flags",
                 "useful_copy_guaranteed", "required_masks"):
        actual, expected = getattr(projected.ready, name), getattr(previous, name)
        np.testing.assert_array_equal(actual[0, 0, 0], expected[0, 0, 0], err_msg=name)
        np.testing.assert_array_equal(actual[0, 1], expected[0, 1], err_msg=name)
    game.state = game.state.replace(ready=projected.ready, unresolved=projected.unresolved)
    action = game.evaluate((5,))
    assert action.follows.tolist() == [[True]]
    assert action.violations.tolist() == action.unresolved.tolist() == [[False]]
    report = game.inspect_cards()
    assert bool(report.complete.card_notes.all())
    assert not bool(report.ready_masks[0, 1].any())


@pytest.mark.jax
def test_recovered_and_healthy_games_keep_public_queries_under_batch_permutation():
    """Keep a repaired game from changing its healthy neighbor's action masks."""
    recovered, _ = _incompatible_literal_source_boundary()
    healthy, _ = _hidden_literal_source_boundary()
    games = (recovered, healthy)
    requests = (5, 15)
    single = tuple(game.evaluate(requests) for game in games)
    expected = jax.tree.map(lambda *values: jnp.concatenate(values), *single)
    assert expected.unresolved.tolist() == [[False, False], [False, False]]
    assert expected.follows[:, 0].tolist() == [False, True]
    assert expected.violations[:, 0].tolist() == [True, False]

    # Actual independent clue records produce both states. Each request uses
    # the environment's legality; no synthetic failure mask is supplied.
    state = jax.tree.map(lambda *values: jnp.concatenate(values),
                         *(game.state for game in games))
    authority = jax.tree.map(lambda *values: jnp.concatenate(values),
                             *(game.authority for game in games))
    assert state.ready.simplified[:, 0].tolist() == [[True, True], [False, False]]
    actions = jnp.asarray((requests, requests), jnp.int32)
    legal = jnp.stack(tuple(scenario_support._actor_inputs(
        game.authority, game.environment)[2][actions[index]]
        for index, game in enumerate(games))).astype(jnp.bool_)
    actual = recovered.operations.evaluate(state, authority, actions, legal)
    for result, wanted in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(result, wanted)

    reversed_state, reversed_authority = jax.tree.map(
        lambda value: value[::-1], (state, authority))
    reversed_result = recovered.operations.evaluate(
        reversed_state, reversed_authority, actions[::-1], legal[::-1])
    for result, wanted in zip(jax.tree.leaves(reversed_result),
                              jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(result, wanted[::-1])
