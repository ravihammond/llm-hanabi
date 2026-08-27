"""Static standard-Hanabi topology shapes for compiled reward updates."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TopologySpec:
    """One standard topology compiled independently from other player counts."""

    num_players: int
    hand_size: int
    action_count: int
    noop_action_id: int

    @classmethod
    def standard(cls, num_players: int) -> TopologySpec:
        """Return canonical hand and action geometry for two to five players."""

        if num_players not in (2, 3, 4, 5):
            raise ValueError("Standard Hanabi requires two to five players")
        hand_size = 5 if num_players <= 3 else 4
        action_count = 2 * hand_size + 10 * (num_players - 1) + 1
        return cls(
            num_players=num_players,
            hand_size=hand_size,
            action_count=action_count,
            noop_action_id=action_count - 1,
        )


DEFAULT_TOPOLOGY = TopologySpec.standard(5)
