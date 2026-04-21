"""Milestone 1 configuration helpers for the H-Group package."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple


DEFAULT_COLOR_MAP: Tuple[str, ...] = ("R", "Y", "G", "W", "B")


@dataclass(frozen=True)
class HanabiGameLayout:
    """Static Hanabi topology and label metadata for the Milestone 1 primitives.

    Milestone 1 tracks the real environment's supported 2-5 player topology,
    with hand size 5 for 2-3 players and 4 for 4-5 players.
    """

    num_players: int
    hand_size: int
    num_colors: int
    num_ranks: int
    color_map: Tuple[str, ...] = DEFAULT_COLOR_MAP

    def __post_init__(self) -> None:
        """Validate the supported Milestone 1 layout contract."""

        if not 2 <= self.num_players <= 5:
            raise ValueError(f"Expected 2-5 players, got {self.num_players}.")

        expected_hand_size = 5 if self.num_players < 4 else 4
        if self.hand_size != expected_hand_size:
            raise ValueError(
                f"Expected hand size {expected_hand_size} for {self.num_players} players, got {self.hand_size}."
            )

        if self.num_colors <= 0:
            raise ValueError(f"Expected a positive number of colors, got {self.num_colors}.")
        if self.num_ranks <= 0:
            raise ValueError(f"Expected a positive number of ranks, got {self.num_ranks}.")
        if len(self.color_map) != self.num_colors:
            raise ValueError(
                f"Expected color_map to contain {self.num_colors} labels, got {len(self.color_map)}."
            )

    @property
    def num_moves(self) -> int:
        """The full flat action-space size for this topology."""

        return (2 * self.hand_size) + ((self.num_players - 1) * (self.num_colors + self.num_ranks)) + 1

    @classmethod
    def from_env(cls, env) -> "HanabiGameLayout":
        """Build a layout from a live ``HanabiEnv`` instance."""

        num_colors = int(env.num_colors)
        raw_map = tuple(getattr(env, "color_map", DEFAULT_COLOR_MAP))
        # Slice to num_colors in case the env holds a longer default color list.
        color_map = raw_map[:num_colors] if len(raw_map) > num_colors else raw_map
        return cls(
            num_players=int(env.num_agents),
            hand_size=int(env.hand_size),
            num_colors=num_colors,
            num_ranks=int(env.num_ranks),
            color_map=color_map,
        )

    @classmethod
    def from_state(
        cls,
        state,
        *,
        color_map: Optional[Sequence[str]] = None,
    ) -> "HanabiGameLayout":
        """Build the layout from a raw env state plus optional color labels.

        ``color_map=None`` uses the default map; an explicit non-``None``
        value (including an empty sequence) is passed through as-is and must
        satisfy the layout's length contract.
        """

        player_hands = state.player_hands.shape
        num_players, hand_size, num_colors, num_ranks = [int(dim) for dim in player_hands]
        resolved_color_map = tuple(DEFAULT_COLOR_MAP) if color_map is None else tuple(color_map)
        return cls(
            num_players=num_players,
            hand_size=hand_size,
            num_colors=num_colors,
            num_ranks=num_ranks,
            color_map=resolved_color_map,
        )
