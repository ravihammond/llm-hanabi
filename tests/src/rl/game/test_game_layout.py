"""Check the shared reconstruction of JAXMARL's complete reset Deck Order."""

from types import SimpleNamespace

import numpy as np


def test_complete_deck_restores_the_dealt_prefix_without_mutating_authority() -> None:
    """Keep the dealt hands before the remaining draw pile in original order."""

    # Keep the dealt hands before the remaining draw pile in original order.
    from rl.game.game_layout import extract_deck_order
    from willflame_interface.bridge import extract_deck_order as bot_deck_order

    # JAXMARL has cleared the dealt prefix, but the original cards remain in
    # seat-major hands. The next two draws must stay behind those ten cards.
    identities = np.eye(25, dtype=np.int8).reshape(25, 5, 5)
    hands = identities[np.array([[0, 6, 12, 18, 24], [20, 16, 12, 8, 4]])]
    deck = np.repeat(identities[0][None], 50, axis=0)
    deck[:10] = 0
    deck[10:12] = identities[[10, 9]]
    authority = SimpleNamespace(player_hands=hands, deck=deck)
    original_deck = deck.copy()

    actual = extract_deck_order(authority, num_players=2, hand_size=5)

    # These independently specified cards expose missing or reordered deal cards.
    assert actual[:12] == [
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
    assert len(actual) == 50
    assert bot_deck_order(authority) == actual
    np.testing.assert_array_equal(authority.deck, original_deck)
