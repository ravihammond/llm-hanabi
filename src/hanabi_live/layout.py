from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

CARD_COUNTS_BY_RANK = (3, 2, 2, 2, 1)
NUM_COLORS = 5
NUM_RANKS = 5

CardIdentity = tuple[int, int]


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
