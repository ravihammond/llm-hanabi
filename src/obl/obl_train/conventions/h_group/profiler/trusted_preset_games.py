"""Load requested Selected Rollout games from trusted packaged data."""

from __future__ import annotations

import json
from importlib.resources import files

from .corpus_types import TrustedPresetGame

PRESET_GAME_CORPUS_ID = "willflame_hgroup_level1_5p_v1"
PRESET_GAME_CORPUS_VERSION = 1
PRESET_GAME_CORPUS_RESOURCE = "preset_game_corpus_v1.json"
PRESET_GAME_RUN_SEED = 0
PRESET_GAME_NUM_PLAYERS = 5
PRESET_GAME_COUNT = 10


def load_trusted_preset_games(num_games: int) -> tuple[TrustedPresetGame, ...]:
    """Decode only the requested ordered Preset Games for runtime execution."""

    if type(num_games) is not int or not 1 <= num_games <= PRESET_GAME_COUNT:
        raise ValueError("Selected Rollout game count must be an integer from 1 to 10.")
    resource = files(__package__).joinpath("data", PRESET_GAME_CORPUS_RESOURCE)
    document = json.loads(resource.read_bytes())
    return tuple(
        TrustedPresetGame(
            case_id=f"{PRESET_GAME_CORPUS_ID}_game_{game_index}",
            game_index=game_index,
            game_seed=PRESET_GAME_RUN_SEED + game_index,
            canonical_action_ids=tuple(raw_game["history"]["canonical_action_ids"]),
        )
        for game_index, raw_game in enumerate(document["games"][:num_games])
    )
