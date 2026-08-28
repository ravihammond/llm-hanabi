"""Load requested Selected Rollout games from trusted packaged data."""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files

PRESET_GAME_CORPUS_ID = "willflame_hgroup_level1_5p_v1"
PRESET_GAME_CORPUS_VERSION = 1
PRESET_GAME_CORPUS_RESOURCE = "preset_game_corpus_v1.json"
PRESET_GAME_RUN_SEED = 0
PRESET_GAME_NUM_PLAYERS = 5
@dataclass(frozen=True)
class TrustedPresetGame:
    """One packaged action sequence with deterministic runtime coordinates."""

    case_id: str
    game_index: int
    game_seed: int
    canonical_action_ids: tuple[int, ...]


def load_trusted_preset_games(num_games: int) -> tuple[TrustedPresetGame, ...]:
    """Decode only the requested ordered Preset Games for runtime execution."""

    if type(num_games) is not int or num_games < 1:
        raise ValueError("Selected Rollout game count must be an integer from 1 to 10.")
    resource = files(__package__).joinpath("data", PRESET_GAME_CORPUS_RESOURCE)
    action_sequences = json.loads(resource.read_bytes())
    if num_games > len(action_sequences):
        raise ValueError("Selected Rollout game count must be an integer from 1 to 10.")
    return tuple(
        TrustedPresetGame(
            case_id=f"{PRESET_GAME_CORPUS_ID}_game_{game_index}",
            game_index=game_index,
            game_seed=PRESET_GAME_RUN_SEED + game_index,
            canonical_action_ids=tuple(action_ids),
        )
        for game_index, action_ids in enumerate(action_sequences[:num_games])
    )
