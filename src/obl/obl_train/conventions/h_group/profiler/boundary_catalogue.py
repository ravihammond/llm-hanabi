"""Own Boundary Catalogue Inspection semantic configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from llm_hanabi.game_seed import game_seed_from_run_coordinates

from ..solver.capacities import standard_topology_shape

BOUNDARY_CATALOGUE_INSPECTION = "boundary_catalogue_inspection"


def _is_integer(value: object) -> bool:
    """Return whether a value is an integer but not a Boolean."""

    return type(value) is int


@dataclass(frozen=True)
class BoundaryCatalogueInspectionConfig:
    """Validated semantic coordinates for one read-only boundary inspection."""

    workload: Literal["boundary_catalogue_inspection"] = (
        BOUNDARY_CATALOGUE_INSPECTION
    )
    run_seed: int = 0
    game_index: int = 0
    replay_boundary: int = 0
    preset_action_ids: tuple[int, ...] = ()
    num_players: int = 2
    include_search_choices: bool = False

    def __post_init__(self) -> None:
        """Reject coordinates outside the installed boundary contract."""

        if self.workload != BOUNDARY_CATALOGUE_INSPECTION:
            raise ValueError("invalid Boundary Catalogue Inspection workload")
        coordinates = (self.run_seed, self.game_index, self.replay_boundary)
        if not all(_is_integer(value) for value in coordinates):
            raise ValueError("boundary coordinates must be integers")
        if min(coordinates) < 0:
            raise ValueError(
                "run number, game number, and turn must be zero or greater"
            )
        if not _is_integer(self.num_players):
            raise ValueError("player count must be an integer")
        topology = standard_topology_shape(self.num_players)
        game_seed_from_run_coordinates(self.run_seed, self.game_index)
        if type(self.preset_action_ids) is not tuple or not all(
            _is_integer(action_id) for action_id in self.preset_action_ids
        ):
            raise ValueError("preset actions must be an integer tuple")
        if len(self.preset_action_ids) != self.replay_boundary:
            raise ValueError(
                "preset actions must contain exactly one action ID for each "
                "earlier turn"
            )
        if any(
            action_id < 0 or action_id >= topology.action_count - 1
            for action_id in self.preset_action_ids
        ):
            raise ValueError(
                "each preset action ID must fit the action range for a "
                f"{self.num_players}-player game "
                f"(0 through {topology.action_count - 2})"
            )
        if self.replay_boundary > topology.max_transitions:
            raise ValueError(
                f"a {self.num_players}-player game can contain at most "
                f"{topology.max_transitions} actions"
            )
        if type(self.include_search_choices) is not bool:
            raise ValueError("search-choice selection must be Boolean")

    @property
    def game_seed(self) -> int:
        """Return the reproducible Game Seed selected by this inspection."""

        return game_seed_from_run_coordinates(self.run_seed, self.game_index)

    @property
    def hsm_detail(self) -> str | None:
        """Return the boundary report's established private detail value."""

        return "decisions" if self.include_search_choices else None
