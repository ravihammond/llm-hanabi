"""Own Selected Rollout Timing semantic configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .trusted_preset_games import PRESET_GAME_CORPUS_ID

SELECTED_ROLLOUT_TIMING = "selected_rollout_timing"


@dataclass(frozen=True)
class SelectedRolloutTimingConfig:
    """Validated fixed-corpus coordinates for one finite timing workload."""

    workload: Literal["selected_rollout_timing"] = SELECTED_ROLLOUT_TIMING
    num_games: int = 1
    hsm_enabled: bool = True
    run_seed: Literal[0] = 0
    first_game_index: Literal[0] = 0
    num_players: Literal[5] = 5
    corpus_id: Literal["willflame_hgroup_level1_5p_v1"] = PRESET_GAME_CORPUS_ID

    def __post_init__(self) -> None:
        """Reject values outside the immutable timing corpus contract."""

        if self.workload != SELECTED_ROLLOUT_TIMING:
            raise ValueError("invalid Selected Rollout Timing workload")
        if type(self.num_games) is not int or not 1 <= self.num_games <= 10:
            raise ValueError("--num-games must be between 1 and 10")
        if type(self.hsm_enabled) is not bool:
            raise ValueError("Selected Rollout Timing HSM state must be Boolean")
        if (
            self.run_seed != 0
            or type(self.run_seed) is not int
            or self.first_game_index != 0
            or type(self.first_game_index) is not int
            or self.num_players != 5
            or type(self.num_players) is not int
            or self.corpus_id != PRESET_GAME_CORPUS_ID
        ):
            raise ValueError("Selected Rollout Timing fixed coordinates are invalid")
