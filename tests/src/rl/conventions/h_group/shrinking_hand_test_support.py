"""Reach fixed exhausted-deck boundaries through genuine public events."""

import jax.numpy as jnp

from tests.src.rl.conventions.h_group import scenario_support


def advance_complete(game, actions):
    """Carry actual returned states through an explicit public history.

    Args:
        game: Genuine authority and convention tracker.
        actions: Fixed canonical moves, independent of inferred meanings.
    """
    # A legal setup move may violate conventions. It still changes public truth,
    # while operationally incomplete facts cannot certify the next boundary.
    for action in actions:
        result = game.advance(action)
        assert result.capacity_overflow.tolist() == [False]
        assert result.unresolved.tolist() == [False]


def exhausted_two_player_game():
    """Exhaust the exact unused copies while preserving Alice's five originals.

    Returns:
        Actual two-player boundary with Alice next and no replacement available.
    """
    # This is the existing this fixture producer, shared without its separately
    # supplied focus meanings. The forty reserved draws use every unused copy.
    draws = (2, 3, 5, 6, 6, 7, 7, 8, 8, 9,
             10, 10, 10, 11, 11, 12, 12, 13, 13, 14,
             15, 15, 15, 16, 16, 17, 17, 18, 18, 19,
             22, 22, 23, 23, 24, 20, 20, 20, 21, 21)
    game = scenario_support.Scenario(
        2, {0: (1, 1, 4, 2, 3), 1: (0, 0, 0, 5, 5)}, draws=draws)

    # Two initial Red clues spend tokens before Bob's forty fixed removals.
    # Alice's next discard therefore remains physically legal after the draw.
    advance_complete(game, (10, 10))
    color_runs = ((0, 3), (1, 2), (0, 2), (1, 8),
                  (2, 10), (3, 10), (4, 5))
    for color, repetitions in color_runs:
        for _ in range(repetitions):
            advance_complete(game, (10 + color, 0))
    assert int(game.authority.num_cards_dealt[0]) == 50
    assert not bool(game.authority.terminal[0])
    assert int(jnp.argmax(game.authority.cur_player_idx[0])) == 0
    assert int(game.authority.info_tokens[0].sum()) == 6
    assert game.state.hand_card_ids[0, 0].tolist() == [0, 1, 2, 3, 4]
    return game


def exhausted_four_player_game():
    """Exhaust thirty-four draws without moving Alice's or Cathy's Red cards.

    Returns:
        Actual four-player boundary with Bob next and no replacement available.
    """
    # Alice and Cathy hold the two physical copies of each Red2, Red3 and Red4.
    # Their genuine Red clues remain legal while Bob and Donald remove cards.
    game = scenario_support.Scenario(4, {
        0: (0, 1, 2, 3), 1: (5, 6, 7, 8),
        2: (0, 1, 2, 3), 3: (10, 11, 12, 13),
    })
    for _ in range(17):
        advance_complete(game, (13, 0, 13, 0))
    assert int(game.authority.num_cards_dealt[0]) == 50
    assert not bool(game.authority.terminal[0])
    assert int(jnp.argmax(game.authority.cur_player_idx[0])) == 0
    assert int(game.authority.info_tokens[0].sum()) == 8
    assert game.state.hand_card_ids[0, 0].tolist() == [0, 1, 2, 3]
    assert game.state.hand_card_ids[0, 2].tolist() == [8, 9, 10, 11]

    # Alice spends one token on the same real Red clue. Bob can now discard
    # his next original without a draw, before the genuine final round ends.
    advance_complete(game, (13,))
    assert int(jnp.argmax(game.authority.cur_player_idx[0])) == 1
    return game
