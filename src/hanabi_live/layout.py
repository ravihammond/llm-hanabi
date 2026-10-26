from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

CARD_COUNTS_BY_RANK = (3, 2, 2, 2, 1)
NUM_COLORS = 5
NUM_RANKS = 5
JAXMARL_COLOR_TO_HANABI_LIVE_SUIT = (0, 1, 2, 4, 3)
HANABI_LIVE_SUIT_TO_JAXMARL_COLOR = (0, 1, 2, 4, 3)

CardIdentity = tuple[int, int]


def hanabi_live_suit_from_jaxmarl_color(color: int) -> int:
    """Translate a zero-based JAXMARL color index to a Hanabi.live suit index."""

    color = int(color)
    if not 0 <= color < NUM_COLORS:
        raise ValueError(f"JAXMARL color {color} is outside card ranges.")
    return JAXMARL_COLOR_TO_HANABI_LIVE_SUIT[color]


def jaxmarl_color_from_hanabi_live_suit(suit_index: int) -> int:
    """Translate a Hanabi.live suit index to a zero-based JAXMARL color index."""

    suit_index = int(suit_index)
    if not 0 <= suit_index < NUM_COLORS:
        raise ValueError(f"Hanabi.live suit index {suit_index} is outside card ranges.")
    return HANABI_LIVE_SUIT_TO_JAXMARL_COLOR[suit_index]


@dataclass(frozen=True)
class SeededInitialLayout:
    """Resolved Deck Order, Seat Order, and derived assignment map."""

    deck_order: list[CardIdentity]
    seat_order: list[int]
    roster_player_to_seat_id: dict[int, str]

    def to_dict(self) -> dict:
        """Return a JSON-serializable layout payload."""

        return {
            "deck_order": [
                {"color": int(color), "rank": int(rank)}
                for color, rank in self.deck_order
            ],
            "seat_order": [int(roster_index) for roster_index in self.seat_order],
            "roster_player_to_seat_id": {
                str(roster_index): seat_id
                for roster_index, seat_id in self.roster_player_to_seat_id.items()
            },
        }


def assignment_map_from_seat_order(seat_order: Sequence[int]) -> dict[int, str]:
    """Derive Roster Player-to-Seat ID assignments from seat-indexed Seat Order."""

    return {
        int(roster_index): f"seat_{seat_index}"
        for seat_index, roster_index in enumerate(seat_order)
    }


def validate_deck_order(deck_order: Iterable[Sequence[int]]) -> list[CardIdentity]:
    """Validate and normalize JAXMARL zero-based Deck Order card identities."""

    normalized = [(int(card[0]), int(card[1])) for card in deck_order]
    expected_size = NUM_COLORS * sum(CARD_COUNTS_BY_RANK)
    if len(normalized) != expected_size:
        raise ValueError(
            f"Deck Order must contain {expected_size} cards, got {len(normalized)}."
        )

    for color, rank in normalized:
        if not 0 <= color < NUM_COLORS or not 0 <= rank < NUM_RANKS:
            raise ValueError(
                f"Deck Order card {(color, rank)} is outside JAXMARL card ranges."
            )

    counts = Counter(normalized)
    for color in range(NUM_COLORS):
        for rank, expected_count in enumerate(CARD_COUNTS_BY_RANK):
            actual_count = counts[(color, rank)]
            if actual_count != expected_count:
                raise ValueError(
                    f"Deck Order has {actual_count} copies of {(color, rank)}, "
                    f"expected {expected_count}."
                )
    return normalized


def validate_seat_order(seat_order: Iterable[int], *, num_players: int) -> list[int]:
    """Validate and normalize a seat-indexed Seat Order permutation."""

    normalized = [int(roster_index) for roster_index in seat_order]
    expected = list(range(num_players))
    if sorted(normalized) != expected:
        raise ValueError(
            f"Seat Order must be a permutation of roster indexes {expected}, got {normalized}."
        )
    return normalized


def validate_seeded_initial_layout(
    layout: SeededInitialLayout, *, num_players: int
) -> SeededInitialLayout:
    """Validate a Seeded Initial Layout payload."""

    deck_order = validate_deck_order(layout.deck_order)
    seat_order = validate_seat_order(layout.seat_order, num_players=num_players)
    assignment_map = assignment_map_from_seat_order(seat_order)
    if layout.roster_player_to_seat_id != assignment_map:
        raise ValueError(
            "Roster Player-to-Seat ID assignment must be derived from Seat Order."
        )
    return SeededInitialLayout(
        deck_order=deck_order,
        seat_order=seat_order,
        roster_player_to_seat_id=assignment_map,
    )


def seeded_initial_layout_from_mapping(raw_layout: Any) -> SeededInitialLayout:
    """Parse a Seeded Initial Layout from a JSON-like mapping."""

    if not isinstance(raw_layout, dict):
        raise ValueError("Payload must include seeded_initial_layout.")

    raw_deck = raw_layout.get("deck_order")
    if not isinstance(raw_deck, list):
        raise ValueError("seeded_initial_layout.deck_order must be a list.")
    deck_order = [_card_identity(card) for card in raw_deck]

    raw_assignment = raw_layout.get("roster_player_to_seat_id")
    if not isinstance(raw_assignment, dict):
        raise ValueError(
            "seeded_initial_layout.roster_player_to_seat_id must be a mapping."
        )
    assignment = {
        int(roster_index): str(seat_id)
        for roster_index, seat_id in raw_assignment.items()
    }
    return SeededInitialLayout(
        deck_order=deck_order,
        seat_order=[
            int(roster_index) for roster_index in raw_layout.get("seat_order", [])
        ],
        roster_player_to_seat_id=assignment,
    )


def _card_identity(card: Any) -> CardIdentity:
    try:
        if isinstance(card, dict):
            color = card["color"]
            rank = card["rank"]
        else:
            color = card[0]
            rank = card[1]
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("Deck Order card must include color and rank.") from exc
    return int(color), int(rank)
