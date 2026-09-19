from __future__ import annotations


import pytest

from hanabi_live.layout import (
    CARD_COUNTS_BY_RANK,
    NUM_COLORS,
    SeededInitialLayout,
    hanabi_live_suit_from_jaxmarl_color,
    jaxmarl_color_from_hanabi_live_suit,
    validate_seeded_initial_layout,
)


def _valid_deck() -> list[tuple[int, int]]:
    """Build one complete standard deck for layout-validation cases.

    Returns:
        Ordered color/rank pairs with the standard copy counts."""

    # Expand each color and rank using the production deck multiplicities.
    deck = []
    for color in range(NUM_COLORS):
        for rank, count in enumerate(CARD_COUNTS_BY_RANK):
            deck.extend((color, rank) for _ in range(count))
    return deck



def test_layout_validation_checks_deck_counts_and_seat_permutation() -> None:
    """Validate the original complete-deck and seat-permutation cases."""

    # Check the valid layout before exercising each independent validation failure.
    layout = SeededInitialLayout(
        deck_order=_valid_deck(),
        seat_order=[1, 0],
        roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
    )

    assert validate_seeded_initial_layout(layout, num_players=2) == layout

    invalid_deck = SeededInitialLayout(
        deck_order=_valid_deck()[:-1],
        seat_order=[1, 0],
        roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
    )
    with pytest.raises(ValueError, match="Deck Order must contain 50 cards"):
        validate_seeded_initial_layout(invalid_deck, num_players=2)

    invalid_seat_order = SeededInitialLayout(
        deck_order=_valid_deck(),
        seat_order=[1, 1],
        roster_player_to_seat_id={1: "seat_1"},
    )
    with pytest.raises(ValueError, match="Seat Order must be a permutation"):
        validate_seeded_initial_layout(invalid_seat_order, num_players=2)



def test_jaxmarl_white_blue_map_to_hanabi_live_purple_blue() -> None:
    """Preserve the established JAXMARL-to-Live color mapping."""

    # Check every forward color mapping and the two exchanged reverse entries.
    assert hanabi_live_suit_from_jaxmarl_color(0) == 0
    assert hanabi_live_suit_from_jaxmarl_color(1) == 1
    assert hanabi_live_suit_from_jaxmarl_color(2) == 2
    assert hanabi_live_suit_from_jaxmarl_color(3) == 4
    assert hanabi_live_suit_from_jaxmarl_color(4) == 3

    assert jaxmarl_color_from_hanabi_live_suit(3) == 4
    assert jaxmarl_color_from_hanabi_live_suit(4) == 3
