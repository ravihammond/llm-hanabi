# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Choose hand sizes and action counts for standard Hanabi games.

Use Topology.standard to choose the dimensions for a game with two through five
players. The environment and convention model use these values to agree on hand
slots, action IDs, and the NOOP action.
"""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class Topology:
    """Store the fixed hand and action sizes for one player count.

    Store the number of players, the number of hand slots, the action count, and
    the NOOP action ID together. Build this record with standard so the
    environment and convention model use matching dimensions.

    Attributes:
        num_players: Number of seats in this standard game, from two through
            five.
        hand_size: Number of fixed hand slots for this player count.
        action_count: Canonical action width, including NOOP.
        noop_action_id: Final action ID reserved for inactive players.
    """

    num_players: int
    hand_size: int
    action_count: int
    noop_action_id: int

    @classmethod
    def standard(cls, num_players: int) -> Topology:
        """Choose hand and action sizes for a standard Hanabi game.

        Reject player counts outside two through five. Choose five hand slots
        for two or three players and four slots otherwise. Count the discard,
        play, and clue actions, then reserve the final action ID for NOOP.

        Args:
            num_players: Number of seats in a standard Hanabi game.

        Returns:
            A Topology instance containing the fixed hand size, action width,
            and final NOOP action ID for that player count.

        Raises:
            ValueError: The player count is outside two through five.
        """

        # Reject player counts outside two through five.
        if num_players not in (2, 3, 4, 5):
            raise ValueError("Standard Hanabi requires two to five players")
        hand_size = 5 if num_players <= 3 else 4
        action_count = 2 * hand_size + 10 * (num_players - 1) + 1
        return cls(num_players, hand_size, action_count, action_count - 1)
