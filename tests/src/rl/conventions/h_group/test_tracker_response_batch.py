"""Keep ordinary and declared deferred response records in separate games."""

import copy

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.src.rl.conventions.h_group import (
    assertion_support, retained_blue_test_support)


@pytest.fixture(scope="module")
def different_original_response_boundaries():
    """Combine real response boundaries with explicitly retained Blue records.

    Returns:
        Cathy's independently known B2 turn and Bob's required deferred B3 turn.
    """
    # Cathy's known B2 belongs to a different owner from Bob's possible B3.
    # Bob's genuine unrelated Y1 play reaches her turn without establishing his
    # B3. This is the existing cross-owner deferred-attribution negative.
    ordinary = retained_blue_test_support.before_blue_two_response(
        unrelated_identity=5, prerequisite_owner=2)
    setup = ordinary.advance(5)
    assert setup.capacity_overflow.tolist() == setup.unresolved.tolist() == [False]
    assert int(ordinary.state.revealed_identities[0, 5]) == 5
    assert int(ordinary.authority.cur_player_idx[0].argmax()) == 2
    assert assertion_support.card_location(ordinary.state, 8) == (2, 0)
    assert int(ordinary.state.literal_masks[0, 8]) == 1 << 21
    assert int(ordinary.state.ready.ready_masks[0, 2, 2, 0, 2]) == 0

    # Bob's earlier actual B2 response establishes his same-owner original21.
    # Reuse the proven intervening history before he can answer that B3 duty.
    deferred = retained_blue_test_support.established_blue_three(extra_draws=(6, 10, 22))
    for action in (37, 0, 28, 0):
        setup = deferred.advance(action)
        assert setup.capacity_overflow.tolist() == setup.unresolved.tolist() == [False]
    assert int(deferred.authority.cur_player_idx[0].argmax()) == 1
    assert assertion_support.card_location(deferred.state, 21) == (1, 2)
    assert int(deferred.state.ready.ready_masks[0, 1, 1, 2, 2]) == 1 << 22
    assert int(deferred.state.literal_masks[0, 21]) == (1 << 25) - 1
    assert not bool(deferred.state.literal_positive[0, 21])
    return ordinary, deferred


def _join(values):
    """Join matching singleton records while retaining every original axis.

    Args:
        values: Complete current public records from independent games.

    Returns:
        Public records with the same original game order and unchanged dtypes.
    """
    # The normal and deferred evidence banks remain separate leading lanes.
    return jax.tree.map(lambda *fields: jnp.concatenate(fields), *values)


def _assert_equal(actual, expected):
    """Compare whole updates, including original retained and learned records.

    Args:
        actual: Actual mixed or reordered selected update.
        expected: Independently executed selected updates in matching order.
    """
    # Matching verdicts cannot hide a crossed learned identity or source ID.
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for found, wanted in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert found.dtype == wanted.dtype
        np.testing.assert_array_equal(found, wanted)


def _original_selected_response(game, action, enabled):
    """Execute a requested real response or preserve a genuinely inactive lane.

    Args:
        game: Independent copy of its genuine original response boundary.
        action: Physically legal canonical play4 or play6 in that game.
        enabled: Whether this original lane performs its selected public event.

    Returns:
        Actual singleton selected update with no fabricated response facts.
    """
    # Enabled events pass through Scenario's actual authority step. A disabled
    # hand receives no event and keeps the same physical before/after boundary.
    if enabled:
        return game.advance(action)
    return game.operations.selected(game.state, game.authority, game.authority,
        jnp.asarray((action,), jnp.int32), jnp.asarray((False,)), jnp.asarray((False,)))


@pytest.mark.jax
@pytest.mark.parametrize("first_enabled", (True, False), ids=("both-responses", "disabled-hand"))
def test_different_ordinary_and_deferred_original_responses_agree_alone_mixed_and_reversed(
        different_original_response_boundaries, first_enabled):
    """Keep the original-group, deferred and disabled-hand controls.

    Args:
        different_original_response_boundaries: Real Cathy B2 and Bob B3 duties.
        first_enabled: Whether Cathy performs her independently known response.
    """
    # Cathy's ordinary known response and Bob's retained blind response have
    # different actors and stable IDs. Neither can import the other's learning.
    games = tuple(copy.copy(game) for game in different_original_response_boundaries)
    state = _join(tuple(game.state for game in games))
    before = _join(tuple(game.authority for game in games))
    actions, enabled = (4, 6), (first_enabled, True)
    selected = tuple(_original_selected_response(game, action, active)
        for game, action, active in zip(games, actions, enabled, strict=True))
    expected = _join(selected)
    after = _join(tuple(game.authority for game in games))
    arguments = (state, before, after, jnp.asarray(actions, jnp.int32),
                 jnp.asarray(enabled, jnp.bool_), jnp.zeros(2, jnp.bool_))
    operation = games[0].operations.selected
    mixed = operation(*arguments)
    _assert_equal(mixed, expected)
    moved = operation(*jax.tree.map(lambda field: field[::-1], arguments))
    _assert_equal(moved, jax.tree.map(lambda field: field[::-1], expected))
    assert mixed.follows.tolist() == [first_enabled, True]
    assert mixed.violations.tolist() == [False, False]
    assert mixed.capacity_overflow.tolist() == mixed.unresolved.tolist() == [False, False]
    assert int(mixed.next_state.revealed_identities[1, 21]) == 22
    assert not bool((mixed.next_state.hand_card_ids[1] == 21).any())
    if first_enabled:
        assert int(mixed.next_state.revealed_identities[0, 8]) == 21
        assert not bool((mixed.next_state.hand_card_ids[0] == 8).any())
    else:
        original = different_original_response_boundaries[0].state
        _assert_equal(jax.tree.map(lambda field: field[:1], mixed.next_state), original)
