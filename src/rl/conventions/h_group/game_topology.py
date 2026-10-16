# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep standard Hanabi hand and action geometry in one immutable record."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class Topology:
    """Describe the static dimensions shared by the authority and tracker.

    Attributes:
        num_players: Number of seats, from two through five.
        hand_size: Five slots for two or three players, otherwise four.
        action_count: Discards, plays, other-player clues, and one NOOP.
        noop_action_id: Final action ID reserved for an inactive player.
    """

    num_players: int
    hand_size: int
    action_count: int
    noop_action_id: int

    @classmethod
    def standard(cls, num_players: int) -> Topology:
        """Build the fixed geometry for a standard player count.

        Args:
            num_players: Number of seats in the game.

        Returns:
            The matching hand size and canonical action geometry.

        Raises:
            ValueError: The player count is outside two through five.
        """
        # Choose the standard hand first, then reserve one final inactive action.
        if num_players not in (2, 3, 4, 5):
            raise ValueError("Standard Hanabi requires two to five players")
        hand_size = 5 if num_players <= 3 else 4
        action_count = 2 * hand_size + 10 * (num_players - 1) + 1

        return cls(num_players, hand_size, action_count, action_count - 1)
