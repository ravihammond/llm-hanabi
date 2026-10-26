"""Read the complete initial Deck Order from a freshly reset Hanabi authority."""

from typing import Any

import numpy as np


def extract_deck_order(
    state: Any,
    *,
    num_players: int,
    hand_size: int,
) -> list[tuple[int, int]]:
    """Restore dealt cards before reading the complete original draw order.

    Args:
        state: Unbatched reset authority with hands and a partially cleared deck.
        num_players: Number of physical seats in the initial deal.
        hand_size: Number of cards initially dealt to each player.

    Returns:
        Zero-based color/rank pairs in original deal and draw order.

    Raises:
        ValueError: Card shapes, deck length, or empty card identities are invalid.
    """
    # Work on a copy because JAXMARL has cleared cards already dealt to hands.
    hands = np.asarray(state.player_hands)
    deck = np.array(state.deck, copy=True)
    expected_hand_shape = (num_players, hand_size, 5, 5)
    if hands.shape != expected_hand_shape:
        raise ValueError(
            f"Expected player_hands shape {expected_hand_shape}, got {hands.shape}."
        )
    if deck.ndim != 3 or deck.shape[1:] != (5, 5):
        raise ValueError(f"Expected deck card shape (5, 5), got {deck.shape}.")
    dealt_count = num_players * hand_size
    if deck.shape[0] < dealt_count:
        raise ValueError(
            "Deck tensor is too short to contain the initially dealt cards."
        )

    # The original deal runs through each physical hand before the next seat.
    deck[:dealt_count] = hands.reshape(dealt_count, 5, 5)
    if not np.all(np.any(deck, axis=(1, 2))):
        raise ValueError("Cannot convert an empty card tensor to a card identity.")
    identity_indices = np.argmax(deck.reshape(deck.shape[0], 25), axis=1)
    return [divmod(int(identity), 5) for identity in identity_indices]
