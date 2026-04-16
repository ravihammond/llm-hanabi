"""Milestone 1 configuration helpers for the H-Group package."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple


DEFAULT_COLOR_MAP: Tuple[str, ...] = ("R", "Y", "G", "W", "B")


@dataclass(frozen=True)
class HanabiGameLayout:
    """Static layout information needed by the Milestone 1 primitives."""

    num_players: int
    hand_size: int
    num_colors: int
    num_ranks: int
    color_map: Tuple[str, ...] = DEFAULT_COLOR_MAP

    @property
    def num_moves(self) -> int:
        return (2 * self.hand_size) + ((self.num_players - 1) * (self.num_colors + self.num_ranks)) + 1

    @classmethod
    def from_env(cls, env) -> "HanabiGameLayout":
        return cls(
            num_players=int(env.num_agents),
            hand_size=int(env.hand_size),
            num_colors=int(env.num_colors),
            num_ranks=int(env.num_ranks),
            color_map=tuple(getattr(env, "color_map", DEFAULT_COLOR_MAP)),
        )

    @classmethod
    def from_state(
        cls,
        state,
        *,
        color_map: Sequence[str] = DEFAULT_COLOR_MAP,
    ) -> "HanabiGameLayout":
        player_hands = state.player_hands.shape
        num_players, hand_size, num_colors, num_ranks = [int(dim) for dim in player_hands]
        return cls(
            num_players=num_players,
            hand_size=hand_size,
            num_colors=num_colors,
            num_ranks=num_ranks,
            color_map=tuple(color_map),
        )
