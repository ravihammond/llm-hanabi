from types import SimpleNamespace

import numpy as np

from willflame_interface.bridge import (
    ACTION_COLOUR,
    ACTION_DISCARD,
    ACTION_PLAY,
    ACTION_RANK,
    HAND_SIZE,
    HandOrderTracker,
    bot_action_to_jax,
    extract_deck_order,
    fireworks_score,
    jax_action_to_bot,
    pairs_to_bot_deck,
)


def _one_hot(color: int, rank: int) -> np.ndarray:
    """Encode a zero-based card identity in the bridge test layout.

    Args:
        color: Zero-based suit index.
        rank: Zero-based rank index.

    Returns:
        Integer one-hot card matrix.
    """

    # Use the same suit-by-rank shape as the environment state.
    card = np.zeros((5, 5), dtype=np.int32)
    card[color, rank] = 1
    return card


def test_extract_deck_order_reconstructs_dealt_cards_before_draw_pile() -> None:
    """Verify reconstruction places dealt cards before remaining draw cards."""

    # Arrange distinct dealt and upcoming cards to expose any ordering changes.
    hands = np.array(
        [
            [_one_hot(0, 0), _one_hot(1, 1), _one_hot(2, 2), _one_hot(3, 3), _one_hot(4, 4)],
            [_one_hot(4, 0), _one_hot(3, 1), _one_hot(2, 2), _one_hot(1, 3), _one_hot(0, 4)],
        ]
    )
    draw_pile = np.array([_one_hot(i % 5, (i // 5) % 5) for i in range(50)])
    draw_pile[10] = _one_hot(2, 0)
    draw_pile[11] = _one_hot(1, 4)
    state = SimpleNamespace(player_hands=hands, deck=draw_pile)

    deck = extract_deck_order(state)

    assert deck[:12] == [
        (0, 0),
        (1, 1),
        (2, 2),
        (3, 3),
        (4, 4),
        (4, 0),
        (3, 1),
        (2, 2),
        (1, 3),
        (0, 4),
        (2, 0),
        (1, 4),
    ]


def test_action_translation_tracks_card_orders_across_draws() -> None:
    """Verify action conversion preserves physical card identities after draws."""

    # Play and discard from the same hand while checking its updated order IDs.
    tracker = HandOrderTracker(deck_size=14)

    assert jax_action_to_bot(5 + 2, actor=0, tracker=tracker) == {
        "type": ACTION_PLAY,
        "target": 2,
        "value": 0,
    }
    tracker.apply_jax_action(actor=0, action_id=5 + 2)
    assert tracker.hands[0] == [0, 1, 3, 4, 10]

    bot_discard = {"type": ACTION_DISCARD, "target": 10, "value": 0}
    assert bot_action_to_jax(bot_discard, actor=0, tracker=tracker) == 4
    tracker.apply_bot_action(actor=0, action=bot_discard)
    assert tracker.hands[0] == [0, 1, 3, 4, 11]


def test_clue_actions_convert_without_hand_tracker() -> None:
    """Verify clue conversion uses the correct actor, suit, and rank offsets."""

    # Check both conversion directions independently of card-order state.
    assert jax_action_to_bot(10 + 3, actor=0) == {
        "type": ACTION_COLOUR,
        "target": 1,
        "value": 3,
    }
    assert jax_action_to_bot(15 + 4, actor=1) == {
        "type": ACTION_RANK,
        "target": 0,
        "value": 5,
    }
    assert bot_action_to_jax({"type": ACTION_COLOUR, "target": 1, "value": 2}, actor=0) == 12
    assert bot_action_to_jax({"type": ACTION_RANK, "target": 0, "value": 5}, actor=1) == 19


def test_fireworks_score_counts_stacked_cards_ignoring_bomb_out() -> None:
    # JAXMARL zeroes state.score when all lives are lost; the fireworks tensor
    # still records the cards actually stacked. fireworks_score reads that total
    # (three colours at rank 1 = 3, plus one colour stacked to rank 3 = 3, total
    # 6), which is the quantity native WillFlame self-play reports.
    """Verify stacked fireworks remain the score even after a bomb-out."""
    fireworks = np.zeros((5, 5), dtype=np.int32)
    fireworks[0, 0] = 1
    fireworks[1, 0] = 1
    fireworks[2, 0] = 1
    fireworks[3, :3] = 1

    assert fireworks_score(fireworks) == 6


def test_pairs_to_bot_deck_uses_one_indexed_ranks() -> None:
    """Verify native deck records convert zero-based ranks to one-based ranks."""

    # Check the minimum and maximum card identities and fixed hand size.
    pairs = [(0, 0), (4, 4)]

    assert pairs_to_bot_deck(pairs) == [
        {"suitIndex": 0, "rank": 1},
        {"suitIndex": 4, "rank": 5},
    ]
    assert HAND_SIZE == 5
