"""Keep learned games independent through selected updates and resets."""

import copy
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.src.rl.conventions.h_group import scenario_support


@lru_cache
def _learned_games():
    """Produce a known Play and a future Save through actual clue histories.

    Returns:
        Two independent Alice boundaries with distinct original clue evidence.
    """
    # The first game identifies Alice's R1. The second saves her future twos;
    # neither its future role nor its identity alone permits an immediate play.
    first = scenario_support.Scenario(
        2, {0: (0, 5, 10, 15, 20), 1: (1, 6, 11, 16, 21)}, draws=(2,))
    second = scenario_support.Scenario(
        2, {0: (1, 6, 11, 16, 21), 1: (0, 5, 10, 15, 20)}, draws=(4,))
    for game, history in ((first, (16, 15, 10, 10)), (second, (10, 16))):
        for action in history:
            update = game.advance(action)
            assert update.capacity_overflow.tolist() == [False]
            assert update.unresolved.tolist() == [False]
        assert int(jnp.argmax(game.authority.cur_player_idx[0])) == 0
        assert bool(game.state.clues.accepted.any())
    assert int(first.state.ready.support_masks[0, 0, 0, 0]) == 1
    assert int(second.state.ready.role_masks[0, 0, 0, 0, 4]) != 0
    return first, second


def _join(values):
    """Combine independently prepared singleton games without changing leaves.

    Args:
        values: Matching public array records with one leading game each.

    Returns:
        The same records with their original game order preserved.
    """
    # Concatenation changes only the game axis, never retained card membership.
    return jax.tree.map(lambda *rows: jnp.concatenate(rows, axis=0), *values)


def _assert_equal(actual, expected):
    """Compare complete returned records including every cached observer fact.

    Args:
        actual: Result from the operation under examination.
        expected: Independently executed result in the original game order.
    """
    # Verdict agreement alone could hide a crossed clue bank or stale cache.
    for found, wanted in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(found, wanted)


def _selected_events(actions):
    """Prepare identical real events for batched and independent comparisons.

    Args:
        actions: One legal selected action for each independently learned game.

    Returns:
        Canonical operation, unchanged physical event arguments and singleton results.
    """
    # A copied holder carries immutable original arrays until its real move.
    games = [copy.copy(game) for game in _learned_games()]
    state, before = _join([game.state for game in games]), _join([game.authority for game in games])
    results = [game.advance(action) for game, action in zip(games, actions, strict=True)]
    after = _join([game.authority for game in games])
    arguments = (state, before, after, jnp.asarray(actions, jnp.int32),
                 jnp.ones(2, bool), jnp.zeros(2, bool))
    return games[0].operations.selected, arguments, _join(results)


@pytest.mark.jax
def test_distinct_learned_updates_agree_alone_together_and_reordered():
    """Keep an accepted Play and a rejected protected discard independent."""
    # The approved this fixture keeps independent selected learning; its obsolete
    # general discard-count relation is not rebuilt. Both events here are real.
    operation, arguments, expected = _selected_events((5, 1))
    assert expected.follows.tolist() == [True, False]
    assert expected.violations.tolist() == [False, True]
    actual = operation(*arguments)
    _assert_equal(actual, expected)

    # Reuse exactly the same physical events, including their reserved draws.
    reversed_result = operation(*jax.tree.map(lambda field: field[::-1], arguments))
    _assert_equal(reversed_result, jax.tree.map(lambda field: field[::-1], expected))
    assert actual.next_state.hand_card_ids[:, 0].tolist() == [[1, 2, 3, 4, 10], [0, 2, 3, 4, 10]]
    assert not bool(actual.capacity_overflow.any())
    assert not bool(actual.unresolved.any())


@pytest.mark.jax
def test_two_real_selected_plays_move_one_original_card_per_game():
    """Advance both genuine first-card plays through one canonical batched call."""
    # This fixture requires actual environment events and the exact shifted IDs.
    # A public success and a failed future play must each remove only ID0.
    operation, arguments, expected = _selected_events((5, 5))
    result = operation(*arguments)
    _assert_equal(result, expected)
    assert result.next_state.hand_card_ids.shape == (2, 2, 5)
    assert result.next_state.hand_card_ids[:, 0].tolist() == [[1, 2, 3, 4, 10]] * 2
    assert result.next_state.revealed_identities[:, 0].tolist() == [0, 1]
    for field in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(result, field).shape == (2,)
        assert getattr(result, field).dtype == jnp.bool_


@pytest.mark.jax
def test_selected_verdict_uses_only_the_original_boundary():
    """Keep the verdict fixed when the caller supplies different after-board facts."""
    # This fixture intentionally perturbs the resulting authority, not the original
    # rule premises. This is an event-order contract rather than a legal history.
    operation, arguments, expected = _selected_events((0, 0))
    state, before, after, actions, legal, resets = arguments
    changed = after.replace(fireworks=jnp.ones_like(after.fireworks),
                            info_tokens=jnp.zeros_like(after.info_tokens),
                            discard_pile=jnp.zeros_like(after.discard_pile))
    result = operation(state, before, changed, actions, legal, resets)
    for field in ("follows", "violations", "capacity_overflow", "unresolved"):
        np.testing.assert_array_equal(getattr(result, field), getattr(expected, field))


@pytest.mark.jax
def test_inactive_neighbor_keeps_all_retained_and_cached_state():
    """Advance one actual game while an unrelated after-state stays inactive."""
    # This fixture originally supplied an after-state without an active event.
    # Learned records make every unchanged observer and original ID observable.
    games = [copy.copy(game) for game in _learned_games()]
    state, before = _join([game.state for game in games]), _join([game.authority for game in games])
    active = games[0].advance(5)
    after = _join([game.authority for game in games])
    result = games[0].operations.selected(
        state, before, after, jnp.asarray((5, 16), jnp.int32),
        jnp.asarray((True, False)), jnp.zeros(2, bool))
    _assert_equal(jax.tree.map(lambda leaf: leaf[:1], result), active)
    _assert_equal(jax.tree.map(lambda leaf: leaf[1:], result.next_state), games[1].state)
    for field in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert not bool(getattr(result, field)[1])

    # This fixture also keeps the disabled original when it moves before the
    # active game. Reverse every physical event and compare the whole result.
    arguments = (state, before, after, jnp.asarray((5, 16), jnp.int32),
                 jnp.asarray((True, False)), jnp.zeros(2, bool))
    moved = games[0].operations.selected(
        *jax.tree.map(lambda leaf: leaf[::-1], arguments))
    _assert_equal(moved, jax.tree.map(lambda leaf: leaf[::-1], result))
    _assert_equal(jax.tree.map(lambda leaf: leaf[:1], moved.next_state), games[1].state)


@pytest.mark.jax
def test_reset_replaces_only_its_lane_and_preserves_the_original_verdict():
    """Clear old accepted evidence only in the lane receiving a fresh game."""
    # This fixture keeps full reset-state equality. A genuinely learned bank and
    # declared operational failure make stale semantic and status leakage visible.
    originals = _learned_games()
    games = [copy.copy(game) for game in originals]
    state = _join([game.state for game in games])
    state = state.replace(capacity_overflow=jnp.asarray((False, True)))
    before = _join([game.authority for game in games])
    expected_active = games[0].advance(5)
    fresh = scenario_support.Scenario(2, {0: (4, 9, 14, 19, 24)})
    after = _join((games[0].authority, fresh.authority))
    result = games[0].operations.selected(
        state, before, after, jnp.asarray((5, 5), jnp.int32),
        jnp.ones(2, bool), jnp.asarray((False, True)))

    # Reset clears the next state while the selected result still describes
    # the old failed calculation. The active neighbor keeps its ordinary event.
    _assert_equal(jax.tree.map(lambda leaf: leaf[:1], result), expected_active)
    _assert_equal(jax.tree.map(lambda leaf: leaf[1:], result.next_state), fresh.state)
    assert result.capacity_overflow.tolist() == [False, True]
    assert result.follows.tolist() == [True, False]
    assert result.violations.tolist() == result.unresolved.tolist() == [False, False]
