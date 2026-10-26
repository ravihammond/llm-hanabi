"""Keep the same useful clue independent of three original side-Trash causes."""

import copy

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import authority
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support


def _original_trash_history(kind):
    """Specify copy-consistent real histories for the three original causes.

    Args:
        kind: Played R2, blocked Y2, or independently promised B2 side.

    Returns:
        Initial hands, reserved draws and the complete public setup actions.
    """
    # Two true setup clues spend tokens before any discard. Their touched
    # originals later leave, so the future side and G2 are still unmarked.
    alice = (0, 5, 15, 20, 10)
    bob = (1, 5 if kind == "blocked" else 6, 16,
           3 if kind == "promised" else 21, 2)
    if kind == "played":
        draws = (0, 1, 5, 11, 10, 7, 15, 17, 20)
        history = (13, 14) + (5,) * 9 + (15,)
    elif kind == "blocked":
        draws = (5, 6, 8, 11, 10, 7, 15, 17, 20, 0)
        history = (13, 14, 5, 5, 0, 0, 5, 5, 5, 5, 5, 18, 0, 15)
    else:
        draws = (21, 21, 5, 11, 10, 7, 15, 17, 0)
        history = (13, 14) + (5,) * 7 + (0, 5, 16, 13, 14)
    return {0: alice, 1: bob}, draws, history


def _original_trash_boundary(kind):
    """Reach the same original G2 and side positions through public moves.

    Args:
        kind: Independently played, blocked or promised side-Trash explanation.

    Returns:
        Genuine Alice turn before her original Rank2 clue to Bob.
    """
    # Alternating public removals leave Bob's original11 side beside original13
    # G2 in every game. The blocked history really discards all three Y1s;
    # the promised history really clues Alice's distinct original10 B2 twice.
    hands, draws, history = _original_trash_history(kind)
    game = scenario_support.Scenario(2, hands, draws=draws)
    for action in history:
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.authority.cur_player_idx[0].argmax()) == 0
    expected_board = {"played": (2, 2, 1, 2, 2),
                      "blocked": (2, 0, 1, 2, 2), "promised": (2, 2, 1, 2, 1)}
    assert game.authority.fireworks.sum(-1).tolist() == [list(expected_board[kind])]
    assert game.state.hand_card_ids[0, 1].tolist() == [9, 11, 13, 15, 17]
    side = {"played": 1, "blocked": 6, "promised": 21}[kind]
    physical = game.authority.player_hands[0, 1].reshape((5, 25))
    assert physical.argmax(-1).tolist() == [2, side, 11, 7, 17]
    assert game.state.literal_positive[0, jnp.asarray((11, 13))].tolist() == [False, False]
    if kind == "blocked":
        assert int(game.authority.discard_pile[0, :, 1, 0].sum()) == 3
    if kind == "promised":
        assert int(game.state.literal_masks[0, 10]) == 1 << 21
        assert int(game.state.ready.good_touch_masks[0, 0, 0, 0]) == 1 << 21

    # Decode the real cyclic request before using its native selected producer.
    # Both touched originals belong to Bob; his newer original13 stays focus.
    clue = authority.decode_clue(game.state, game.authority,
        jnp.asarray((16,), jnp.int32), jnp.asarray((True,)), Topology.standard(2))
    assert clue.giver.tolist() == [0] and clue.target.tolist() == [1]
    assert clue.touched_card_ids.tolist() == [[-1, 11, 13, -1, -1]]
    assert clue.kind.tolist() == [1] and clue.value.tolist() == [1]
    return game


def _join(records):
    """Combine original singleton records along their game axis only.

    Args:
        records: Matching public array trees from independent genuine games.

    Returns:
        The unchanged public leaves with all original lanes in input order.
    """
    # No card, group or observer axis is flattened into the batch dimension.
    return jax.tree.map(lambda *fields: jnp.concatenate(fields), *records)


def _assert_equal(actual, expected):
    """Keep every current public selected leaf beside its original answer.

    Args:
        actual: Mixed or reordered selected update.
        expected: Independently selected original updates in matching order.
    """
    # Compare retained records and all cached facts as well as the verdicts.
    for found, wanted in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert found.dtype == wanted.dtype
        np.testing.assert_array_equal(found, wanted)


@pytest.mark.jax
def test_played_blocked_and_promised_sides_keep_the_same_batched_clue_and_responses():
    """Retain the three causes and exact original response triple."""
    # Each source of Trash has its own actual public history. Only the useful
    # focus is reserved by the new clue, rather than granting its side a play.
    originals = tuple(_original_trash_boundary(kind)
                      for kind in ("played", "blocked", "promised"))
    games = tuple(copy.copy(game) for game in originals)
    state = _join(tuple(game.state for game in games))
    before = _join(tuple(game.authority for game in games))
    selected = tuple(game.advance(16) for game in games)
    after = _join(tuple(game.authority for game in games))
    expected = _join(selected)
    assert expected.follows.tolist() == [True] * 3
    assert expected.violations.tolist() == [False] * 3
    assert expected.capacity_overflow.tolist() == expected.unresolved.tolist() == [False] * 3
    arguments = (state, before, after, jnp.full(3, 16, jnp.int32),
                 jnp.ones(3, jnp.bool_), jnp.zeros(3, jnp.bool_))
    operation = games[0].operations.selected
    mixed = operation(*arguments)
    _assert_equal(mixed, expected)
    moved = operation(*jax.tree.map(lambda field: field[::-1], arguments))
    _assert_equal(moved, jax.tree.map(lambda field: field[::-1], expected))
    response = games[0].operations.evaluate(mixed.next_state, after,
        jnp.asarray(((7, 6, 1),) * 3, jnp.int32), jnp.ones((3, 3), jnp.bool_))
    assert response.follows.tolist() == [[True, False, True]] * 3
    assert response.violations.tolist() == [[False, True, False]] * 3
    assert response.capacity_overflow.tolist() == response.unresolved.tolist() == [[False] * 3] * 3
    for lane, game in enumerate(games):
        own = game.evaluate((7, 6, 1))
        _assert_equal(jax.tree.map(lambda field: field[lane:lane + 1], response), own)
        group = int(game.state.clues.count[0]) - 1
        assert game.state.clues.focus_card_ids[0, :, group].tolist() == [13, 13]
