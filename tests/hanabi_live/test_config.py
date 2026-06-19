from __future__ import annotations

import pytest

from hanabi_live.config import ConfigError, resolve_play_config


def _roster() -> list[dict[str, str]]:
    return [
        {"type": "human", "location": "local"},
        {"type": "bot", "model_path": "/models/bot"},
    ]


def test_single_game_generates_seed_and_defaults_game_settings() -> None:
    resolved = resolve_play_config(
        {"mode": "single_game", "game": {}, "roster": _roster()},
        generated_seed=1234,
    )

    assert resolved["game"] == {
        "seed": 1234,
        "game_index": 0,
        "game_seed": 1234,
        "identity_display": "anonymous",
        "chat_enabled": False,
    }


def test_config_preserves_optional_display_names_for_debug_identity_display() -> None:
    resolved = resolve_play_config(
        {
            "mode": "single_game",
            "game": {"seed": 123, "identity_display": "show_display_names"},
            "roster": [
                {"type": "human", "location": "local", "display_name": "Ada"},
                {"type": "bot", "model_path": "/models/bot"},
            ],
        }
    )

    assert resolved["roster_players"][0] == {
        "roster_index": 0,
        "roster_player_id": "roster_player_0",
        "type": "human",
        "location": "local",
        "display_name": "Ada",
    }
    assert resolved["roster_players"][1] == {
        "roster_index": 1,
        "roster_player_id": "roster_player_1",
        "type": "bot",
        "model_path": "/models/bot",
    }


def test_pregame_table_generates_first_seed_and_rejects_game_index() -> None:
    resolved = resolve_play_config(
        {"mode": "pregame_table", "game": {}, "roster": _roster()},
        generated_seed=500,
    )

    assert resolved["game"]["seed"] == 500
    assert resolved["game"]["game_index"] == 0
    assert resolved["game"]["game_seed"] == 500

    with pytest.raises(ConfigError, match="pregame_table configs must not include"):
        resolve_play_config(
            {
                "mode": "pregame_table",
                "game": {"seed": 500, "game_index": 2},
                "roster": _roster(),
            }
        )


def test_config_rejects_unsupported_modes_and_player_shapes() -> None:
    with pytest.raises(ConfigError, match="mode must be one of"):
        resolve_play_config({"mode": "practice", "game": {}, "roster": _roster()})

    with pytest.raises(ConfigError, match="location must be local or remote"):
        resolve_play_config(
            {
                "mode": "single_game",
                "game": {"seed": 1},
                "roster": [{"type": "human", "location": "couch"}, _roster()[1]],
            }
        )

    with pytest.raises(ConfigError, match="model_path is required"):
        resolve_play_config(
            {
                "mode": "single_game",
                "game": {"seed": 1},
                "roster": [_roster()[0], {"type": "bot"}],
            }
        )


def test_config_rejects_float_seed_and_game_index() -> None:
    with pytest.raises(ConfigError, match="game.seed must be a non-negative integer"):
        resolve_play_config(
            {
                "mode": "single_game",
                "game": {"seed": 1.9},
                "roster": _roster(),
            }
        )

    with pytest.raises(
        ConfigError, match="game.game_index must be a non-negative integer"
    ):
        resolve_play_config(
            {
                "mode": "single_game",
                "game": {"seed": 1, "game_index": 2.2},
                "roster": _roster(),
            }
        )
