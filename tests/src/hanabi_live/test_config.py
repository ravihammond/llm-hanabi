from __future__ import annotations

from pathlib import Path

import pytest

from hanabi_live.config import (
    ConfigError,
    attach_layout,
    load_config,
    parse_player_override,
    resolve_play_config,
)
from hanabi_live.layout import CARD_COUNTS_BY_RANK, NUM_COLORS, SeededInitialLayout


def _players() -> list[object]:
    """Exercise players at the test boundary.

    Returns:
        The value expected by this scenario's caller.
    """
    # Supply the deterministic response expected at this test boundary.
    return ["human", {"model": "/models/bot"}]


def _valid_deck() -> list[dict[str, int]]:
    """Exercise valid deck at the test boundary.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the valid deck behavior used by this scenario.
    deck = []
    for color in range(NUM_COLORS):
        for rank, count in enumerate(CARD_COUNTS_BY_RANK):
            deck.extend({"color": color, "rank": rank} for _ in range(count))
    return deck


def test_players_forms_resolve_to_runtime_metadata_and_control_player_shape() -> None:
    """Verify players forms resolve to runtime metadata and control player shape using the scenario doubles.
    """
    # Exercise the players forms resolve to runtime metadata and control player shape
    # scenario and check its observable outcome.
    resolved = resolve_play_config(
        {
            "mode": "single_game",
            "game": {"seed": 123, "identity_display": "show_display_names"},
            "players": [
                "human",
                {"human": "remote"},
                "random",
                {"model": "/models/scalar"},
                {"model": {"path": "/models/mapping"}},
                {"willflame": {"convention": "h-group", "level": 13}},
            ],
        }
    )

    assert [player["type"] for player in resolved["roster_players"]] == [
        "human",
        "human",
        "bot",
        "bot",
        "bot",
        "bot",
    ]
    assert [player["runtime"] for player in resolved["roster_players"]] == [
        {"kind": "human", "location": "local"},
        {"kind": "human", "location": "remote"},
        {"kind": "random"},
        {"kind": "model", "path": "/models/scalar"},
        {"kind": "model", "path": "/models/mapping"},
        {"kind": "willflame", "convention": "h-group", "level": 13},
    ]


def test_willflame_shorthands_and_validation_rules() -> None:
    """Verify willflame shorthands and validation rules using the scenario doubles.
    """
    # Exercise the willflame shorthands and validation rules scenario and check its
    # observable outcome.
    resolved = resolve_play_config(
        {
            "mode": "single_game",
            "game": {"seed": 123},
            "players": [
                "human",
                "willflame",
                {"willflame": "h-group"},
                {"willflame": "ref-sieve"},
                {"willflame": "playful-sieve"},
            ],
        }
    )

    assert [player["runtime"] for player in resolved["roster_players"][1:]] == [
        {"kind": "willflame", "convention": "h-group", "level": 1},
        {"kind": "willflame", "convention": "h-group", "level": 1},
        {"kind": "willflame", "convention": "ref-sieve"},
        {"kind": "willflame", "convention": "playful-sieve"},
    ]

    with pytest.raises(ConfigError, match="1 through 11 or 13"):
        resolve_play_config(
            {
                "mode": "single_game",
                "game": {"seed": 123},
                "players": ["human", {"willflame": {"level": 12}}],
            }
        )
    with pytest.raises(ConfigError, match="only supported for convention h-group"):
        resolve_play_config(
            {
                "mode": "single_game",
                "game": {"seed": 123},
                "players": [
                    "human",
                    {"willflame": {"convention": "ref-sieve", "level": 1}},
                ],
            }
        )


def test_single_game_generates_seed_and_defaults_game_settings() -> None:
    """Verify single game generates seed and defaults game settings using the scenario doubles.
    """
    # Exercise the single game generates seed and defaults game settings scenario and check
    # its observable outcome.
    resolved = resolve_play_config(
        {"mode": "single_game", "game": {}, "players": _players()},
        generated_seed=1234,
    )

    assert resolved["game"] == {
        "seed": 1234,
        "game_index": 0,
        "game_seed": 1234,
        "identity_display": "show_display_names",
        "anonymous": False,
        "chat_enabled": False,
    }
    assert [player["display_name"] for player in resolved["roster_players"]] == [
        "Local Human",
        "bot",
    ]


def test_config_resolves_physical_seat_names_and_a_human_required_seat() -> None:
    """Verify config resolves physical seat names and a human required seat using the scenario doubles.
    """
    # Exercise the config resolves physical seat names and a human required seat scenario
    # and check its observable outcome.
    resolved = resolve_play_config(
        {
            "mode": "single_game",
            "game": {
                "seed": 123,
                "identity_display": "seat_names",
                "seat_display_names": [
                    "Alice",
                    "Bob",
                    "Cathy",
                    "Donald",
                    "Emily",
                    "Felix",
                ],
            },
            "players": [
                {"human": {"location": "local", "required_seat": 0}},
                "random",
                "random",
                "random",
                "random",
                "random",
            ],
        }
    )

    assert resolved["game"]["identity_display"] == "seat_names"
    assert resolved["game"]["seat_display_names"] == [
        "Alice",
        "Bob",
        "Cathy",
        "Donald",
        "Emily",
        "Felix",
    ]
    assert resolved["roster_players"][0]["required_seat"] == 0
    assert "display_name" not in resolved["roster_players"][0]


def test_five_player_live_config_uses_canonical_physical_seat_names() -> None:
    """Verify five player live config uses canonical physical seat names using the scenario doubles.
    """
    # Exercise the five player live config uses canonical physical seat names scenario and
    # check its observable outcome.
    config_path = (
        Path(__file__).resolve().parents[3] / "configs/hanabi_live/5_player.yaml"
    )

    resolved = resolve_play_config(load_config(config_path))

    assert resolved["game"]["game_seed"] == 0
    assert resolved["game"]["identity_display"] == "seat_names"
    assert resolved["game"]["seat_display_names"] == [
        "Alice",
        "Bob",
        "Cathy",
        "Donald",
        "Emily",
    ]
    assert resolved["roster_players"][0]["required_seat"] == 0


def test_config_rejects_incomplete_or_inactive_physical_seat_names() -> None:
    """Verify config rejects incomplete or inactive physical seat names using the scenario doubles.
    """
    # Exercise the config rejects incomplete or inactive physical seat names scenario and
    # check its observable outcome.
    with pytest.raises(ConfigError, match="exactly one name per physical seat"):
        resolve_play_config(
            {
                "mode": "single_game",
                "game": {
                    "seed": 123,
                    "identity_display": "seat_names",
                    "seat_display_names": ["Alice"],
                },
                "players": _players(),
            }
        )

    with pytest.raises(ConfigError, match="requires identity_display: seat_names"):
        resolve_play_config(
            {
                "mode": "single_game",
                "game": {
                    "seed": 123,
                    "identity_display": "show_display_names",
                    "seat_display_names": ["Alice", "Bob"],
                },
                "players": _players(),
            }
        )


def test_config_rejects_unavailable_or_duplicate_required_human_seats() -> None:
    """Verify config rejects unavailable or duplicate required human seats using the scenario doubles.
    """
    # Exercise the config rejects unavailable or duplicate required human seats scenario and
    # check its observable outcome.
    with pytest.raises(ConfigError, match="must identify a configured physical seat"):
        resolve_play_config(
            {
                "mode": "single_game",
                "game": {"seed": 123},
                "players": [
                    {"human": {"required_seat": 2}},
                    "random",
                ],
            }
        )

    with pytest.raises(ConfigError, match="required_seat values must be unique"):
        resolve_play_config(
            {
                "mode": "single_game",
                "game": {"seed": 123},
                "players": [
                    {"human": {"required_seat": 1}},
                    {"human": {"required_seat": 1}},
                ],
            }
        )


def test_attach_layout_binds_controllers_without_changing_the_seeded_layout() -> None:
    """Verify attach layout binds controllers without changing the seeded layout using the scenario doubles.
    """
    # Exercise the attach layout binds controllers without changing the seeded layout
    # scenario and check its observable outcome.
    resolved = resolve_play_config(
        {
            "mode": "single_game",
            "game": {"seed": 123},
            "players": [
                {"human": {"required_seat": 0}},
                "random",
                "random",
            ],
        }
    )
    layout = SeededInitialLayout(
        deck_order=[(0, 0), (1, 1)],
        seat_order=[1, 0, 2],
        roster_player_to_seat_id={0: "seat_1", 1: "seat_0", 2: "seat_2"},
    )

    payload = attach_layout(resolved, layout)

    assert payload["seeded_initial_layout"] == layout.to_dict()
    assert payload["controller_seat_assignments"] == {
        "roster_player_0": "seat_0",
        "roster_player_1": "seat_1",
        "roster_player_2": "seat_2",
    }


def test_single_game_omitted_game_block_generates_seed_and_defaults_index() -> None:
    """Verify single game omitted game block generates seed and defaults index using the scenario doubles.
    """
    # Exercise the single game omitted game block generates seed and defaults index scenario
    # and check its observable outcome.
    resolved = resolve_play_config(
        {"mode": "single_game", "players": _players()},
        generated_seed=4321,
    )

    assert resolved["game"]["seed"] == 4321
    assert resolved["game"]["game_index"] == 0
    assert resolved["game"]["game_seed"] == 4321


def test_config_can_supply_validated_seeded_initial_layout() -> None:
    """Verify config can supply validated seeded initial layout using the scenario doubles.
    """
    # Exercise the config can supply validated seeded initial layout scenario and check its
    # observable outcome.
    resolved = resolve_play_config(
        {
            "mode": "single_game",
            "game": {"seed": 123},
            "players": [
                {"human": {"required_seat": 0}},
                {"model": "/models/bot"},
            ],
            "seeded_initial_layout": {
                "deck_order": _valid_deck(),
                "seat_order": [1, 0],
                "roster_player_to_seat_id": {"0": "seat_1", "1": "seat_0"},
            },
        }
    )

    assert resolved["seeded_initial_layout"]["seat_order"] == [1, 0]
    assert resolved["seeded_initial_layout"]["roster_player_to_seat_id"] == {
        "0": "seat_1",
        "1": "seat_0",
    }
    assert resolved["controller_seat_assignments"] == {
        "roster_player_0": "seat_0",
        "roster_player_1": "seat_1",
    }


def test_config_rejects_invalid_seeded_initial_layout() -> None:
    """Verify config rejects invalid seeded initial layout using the scenario doubles.
    """
    # Exercise the config rejects invalid seeded initial layout scenario and check its
    # observable outcome.
    with pytest.raises(ConfigError, match="seeded_initial_layout is invalid"):
        resolve_play_config(
            {
                "mode": "single_game",
                "game": {"seed": 123},
                "players": _players(),
                "seeded_initial_layout": {
                    "deck_order": _valid_deck()[:-1],
                    "seat_order": [1, 0],
                    "roster_player_to_seat_id": {"0": "seat_1", "1": "seat_0"},
                },
            }
        )


def test_config_rejects_seeded_initial_layout_for_pregame_table() -> None:
    """Verify config rejects seeded initial layout for pregame table using the scenario doubles.
    """
    # Exercise the config rejects seeded initial layout for pregame table scenario and check
    # its observable outcome.
    with pytest.raises(
        ConfigError,
        match="seeded_initial_layout is only supported for single_game configs",
    ):
        resolve_play_config(
            {
                "mode": "pregame_table",
                "game": {"seed": 123},
                "players": _players(),
                "seeded_initial_layout": {
                    "deck_order": _valid_deck(),
                    "seat_order": [1, 0],
                    "roster_player_to_seat_id": {"0": "seat_1", "1": "seat_0"},
                },
            }
        )


def test_config_preserves_optional_display_names_for_debug_identity_display() -> None:
    """Verify config preserves optional display names for debug identity display using the scenario doubles.
    """
    # Exercise the config preserves optional display names for debug identity display
    # scenario and check its observable outcome.
    resolved = resolve_play_config(
        {
            "mode": "single_game",
            "game": {"seed": 123, "identity_display": "show_display_names"},
            "players": [
                {"human": "local", "display_name": "Ada"},
                {"model": "/models/bot"},
            ],
        }
    )

    assert resolved["roster_players"][0] == {
        "roster_index": 0,
        "roster_player_id": "roster_player_0",
        "type": "human",
        "location": "local",
        "runtime": {"kind": "human", "location": "local"},
        "display_name": "Ada",
    }
    assert resolved["roster_players"][1] == {
        "roster_index": 1,
        "roster_player_id": "roster_player_1",
        "type": "bot",
        "runtime": {"kind": "model", "path": "/models/bot"},
        "display_name": "bot",
    }


def test_player_name_alias_resolves_nested_yaml_shape() -> None:
    """Verify player name alias resolves nested yaml shape using the scenario doubles.
    """
    # Exercise the player name alias resolves nested yaml shape scenario and check its
    # observable outcome.
    resolved = resolve_play_config(
        {
            "mode": "single_game",
            "game": {"seed": 123, "identity_display": "show_display_names"},
            "players": [
                {"human": {"name": "Ravi"}},
                "random",
            ],
        }
    )

    assert resolved["roster_players"][0] == {
        "roster_index": 0,
        "roster_player_id": "roster_player_0",
        "type": "human",
        "location": "local",
        "runtime": {"kind": "human", "location": "local"},
        "display_name": "Ravi",
    }


def test_nested_player_name_aliases_resolve_for_all_player_kinds() -> None:
    """Verify nested player name aliases resolve for all player kinds using the scenario doubles.
    """
    # Exercise the nested player name aliases resolve for all player kinds scenario and
    # check its observable outcome.
    resolved = resolve_play_config(
        {
            "mode": "single_game",
            "game": {"seed": 123, "identity_display": "show_display_names"},
            "players": [
                {"human": {"location": "local", "name": "Local Human Name"}},
                {"human": {"location": "remote", "name": "Remote Human Name"}},
                {"model": {"path": "/models/bot", "name": "Model Name"}},
                {"random": {"name": "Random Name"}},
                {
                    "willflame": {
                        "convention": "h-group",
                        "level": 1,
                        "name": "Willflame Name",
                    }
                },
            ],
        }
    )

    assert [player["runtime"] for player in resolved["roster_players"]] == [
        {"kind": "human", "location": "local"},
        {"kind": "human", "location": "remote"},
        {"kind": "model", "path": "/models/bot"},
        {"kind": "random"},
        {"kind": "willflame", "convention": "h-group", "level": 1},
    ]
    assert [player["display_name"] for player in resolved["roster_players"]] == [
        "Local Human Name",
        "Remote Human Name",
        "Model Name",
        "Random Name",
        "Willflame Name",
    ]


def test_anonymous_mode_hides_explicit_player_names() -> None:
    """Verify anonymous mode hides explicit player names using the scenario doubles.
    """
    # Exercise the anonymous mode hides explicit player names scenario and check its
    # observable outcome.
    resolved = resolve_play_config(
        {
            "mode": "single_game",
            "anonymous": True,
            "game": {"seed": 123},
            "players": [
                {"human": {"name": "Ravi"}},
                {"random": {"name": "Random Name"}},
            ],
        }
    )

    assert resolved["game"]["identity_display"] == "anonymous"
    assert "display_name" not in resolved["roster_players"][0]
    assert "display_name" not in resolved["roster_players"][1]


def test_top_level_anonymous_false_uses_runtime_display_names() -> None:
    """Verify top level anonymous false uses runtime display names using the scenario doubles.
    """
    # Exercise the top level anonymous false uses runtime display names scenario and check
    # its observable outcome.
    resolved = resolve_play_config(
        {
            "mode": "single_game",
            "anonymous": False,
            "game": {"seed": 123},
            "players": [
                "human",
                {"human": "remote"},
                "random",
                {"willflame": {"convention": "h-group", "level": 1}},
            ],
        }
    )

    assert resolved["game"]["identity_display"] == "show_display_names"
    assert resolved["game"]["anonymous"] is False
    assert [player["display_name"] for player in resolved["roster_players"]] == [
        "Local Human",
        "Remote Human",
        "Random",
        "Willflame H-Group Level-1",
    ]


def test_generated_display_names_append_ordinals_only_for_duplicate_bases() -> None:
    """Verify generated display names append ordinals only for duplicate bases using the scenario doubles.
    """
    # Exercise the generated display names append ordinals only for duplicate bases scenario
    # and check its observable outcome.
    resolved = resolve_play_config(
        {
            "mode": "single_game",
            "anonymous": False,
            "game": {"seed": 123},
            "players": [
                "random",
                "random",
                {"willflame": {"convention": "h-group", "level": 1}},
                {"willflame": {"convention": "h-group", "level": 1}},
                {"willflame": {"convention": "h-group", "level": 2}},
            ],
        }
    )

    assert [player["display_name"] for player in resolved["roster_players"]] == [
        "Random 1",
        "Random 2",
        "Willflame H-Group Level-1 1",
        "Willflame H-Group Level-1 2",
        "Willflame H-Group Level-2",
    ]


def test_top_level_anonymous_true_hides_display_names() -> None:
    """Verify top level anonymous true hides display names using the scenario doubles.
    """
    # Exercise the top level anonymous true hides display names scenario and check its
    # observable outcome.
    resolved = resolve_play_config(
        {
            "mode": "single_game",
            "anonymous": True,
            "game": {"seed": 123},
            "players": ["human", "random"],
        }
    )

    assert resolved["game"]["identity_display"] == "anonymous"
    assert resolved["game"]["anonymous"] is True
    assert "display_name" not in resolved["roster_players"][0]
    assert "display_name" not in resolved["roster_players"][1]


def test_anonymous_false_derives_trained_bot_display_name_from_checkpoint(
    tmp_path: Path,
) -> None:
    """Verify anonymous false derives trained bot display name from checkpoint using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the anonymous false derives trained bot display name from checkpoint scenario
    # and check its observable outcome.
    model_path = tmp_path / "model"
    model_path.mkdir()
    (model_path / "IPPO_2P_seed_0.safetensors").write_text("", encoding="utf-8")
    (model_path / "IPPO_2P_seed_1.safetensors").write_text("", encoding="utf-8")
    (model_path / "config.yaml").write_text("SUFFIX: _debug\n", encoding="utf-8")

    resolved = resolve_play_config(
        {
            "mode": "single_game",
            "anonymous": False,
            "game": {"seed": 123},
            "players": ["human", {"model": str(model_path)}],
        }
    )

    assert resolved["roster_players"][1]["display_name"] == "IPPO_2P_debug"


def test_explicit_model_display_metadata_takes_precedence(tmp_path: Path) -> None:
    """Verify explicit model display metadata takes precedence using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the explicit model display metadata takes precedence scenario and check its
    # observable outcome.
    model_path = tmp_path / "model"
    model_path.mkdir()
    (model_path / "IPPO_2P_seed_0.safetensors").write_text("", encoding="utf-8")
    (model_path / "config.yaml").write_text(
        "wandb_run_name: WANDB Saved Name\n", encoding="utf-8"
    )

    resolved = resolve_play_config(
        {
            "mode": "single_game",
            "anonymous": False,
            "game": {"seed": 123},
            "players": ["human", {"model": str(model_path)}],
        }
    )

    assert resolved["roster_players"][1]["display_name"] == "WANDB Saved Name"


def test_config_rejects_conflicting_anonymous_identity_display() -> None:
    """Verify config rejects conflicting anonymous identity display using the scenario doubles.
    """
    # Exercise the config rejects conflicting anonymous identity display scenario and check
    # its observable outcome.
    with pytest.raises(ConfigError, match="anonymous conflicts"):
        resolve_play_config(
            {
                "mode": "single_game",
                "anonymous": True,
                "game": {
                    "seed": 123,
                    "identity_display": "show_display_names",
                },
                "players": _players(),
            }
        )


def test_config_rejects_conflicting_top_level_and_game_anonymous() -> None:
    """Verify config rejects conflicting top level and game anonymous using the scenario doubles.
    """
    # Exercise the config rejects conflicting top level and game anonymous scenario and
    # check its observable outcome.
    with pytest.raises(ConfigError, match="anonymous conflicts with game.anonymous"):
        resolve_play_config(
            {
                "mode": "single_game",
                "anonymous": True,
                "game": {"seed": 123, "anonymous": False},
                "players": _players(),
            }
        )


def test_pregame_table_generates_first_seed_and_rejects_game_index() -> None:
    """Verify pregame table generates first seed and rejects game index using the scenario doubles.
    """
    # Exercise the pregame table generates first seed and rejects game index scenario and
    # check its observable outcome.
    resolved = resolve_play_config(
        {"mode": "pregame_table", "game": {}, "players": _players()},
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
                "players": _players(),
            }
        )


def test_config_rejects_unsupported_modes_and_player_shapes() -> None:
    """Verify config rejects unsupported modes and player shapes using the scenario doubles.
    """
    # Exercise the config rejects unsupported modes and player shapes scenario and check its
    # observable outcome.
    with pytest.raises(ConfigError, match="mode must be one of"):
        resolve_play_config({"mode": "practice", "game": {}, "players": _players()})

    with pytest.raises(ConfigError, match="human must be local or remote"):
        resolve_play_config(
            {
                "mode": "single_game",
                "game": {"seed": 1},
                "players": [{"human": "couch"}, {"model": "/models/bot"}],
            }
        )

    with pytest.raises(ConfigError, match="model.path is required"):
        resolve_play_config(
            {
                "mode": "single_game",
                "game": {"seed": 1},
                "players": ["human", {"model": {}}],
            }
        )


def test_config_rejects_legacy_forms_with_yaml_help() -> None:
    """Verify config rejects legacy forms with yaml help using the scenario doubles.
    """
    # Exercise the config rejects legacy forms with yaml help scenario and check its
    # observable outcome.
    legacy_configs = [
        {"mode": "single_game", "game": {"seed": 1}, "roster": _players()},
        {
            "mode": "single_game",
            "game": {"seed": 1},
            "players": [{"type": "bot", "model_path": "/models/bot"}, "human"],
        },
        {
            "mode": "single_game",
            "game": {"seed": 1},
            "players": [{"model_path": "/models/bot"}, "human"],
        },
        {
            "mode": "single_game",
            "game": {"seed": 1},
            "players": ["human", "builtin://random"],
        },
        {
            "mode": "single_game",
            "game": {"seed": 1},
            "players": ["human", {"model": "builtin://random"}],
        },
        {
            "mode": "single_game",
            "game": {"seed": 1},
            "players": ["human", {"model": {"path": "builtin://random"}}],
        },
    ]

    for config in legacy_configs:
        with pytest.raises(ConfigError) as exc_info:
            resolve_play_config(config)
        message = str(exc_info.value)
        assert "Allowed player config forms:" in message
        assert "players:" in message
        assert "model:" in message


def test_config_rejects_unsupported_player_settings_with_yaml_help() -> None:
    """Verify config rejects unsupported player settings with yaml help using the scenario doubles.
    """
    # Exercise the config rejects unsupported player settings with yaml help scenario and
    # check its observable outcome.
    invalid_configs = [
        {
            "mode": "single_game",
            "game": {"seed": 1},
            "players": [
                {"human": {"location": "local", "seat": "left"}},
                "random",
            ],
        },
        {
            "mode": "single_game",
            "game": {"seed": 1},
            "players": [
                "human",
                {"model": {"path": "/models/bot", "checkpoint": "seed_1"}},
            ],
        },
    ]

    for config in invalid_configs:
        with pytest.raises(ConfigError) as exc_info:
            resolve_play_config(config)
        message = str(exc_info.value)
        assert "unsupported settings" in message
        assert "Allowed player config forms:" in message


def test_config_rejects_invalid_or_conflicting_player_name_fields() -> None:
    """Verify config rejects invalid or conflicting player name fields using the scenario doubles.
    """
    # Exercise the config rejects invalid or conflicting player name fields scenario and
    # check its observable outcome.
    invalid_players = [
        ({"human": {"name": ""}}, "players.0.human.name"),
        ({"human": {"name": 123}}, "players.0.human.name"),
        (
            {"human": "local", "name": "Ravi"},
            "must contain exactly one player kind key",
        ),
        (
            {"human": {"name": "Ravi"}, "display_name": "Ada"},
            "only one player name field",
        ),
        (
            {"human": {"location": "remote", "name": "Alicia"}, "name": "Ravi"},
            "must contain exactly one player kind key",
        ),
        (
            {"random": {"name": "Random", "display_name": "Legacy"}},
            "only one player name field",
        ),
    ]

    for player, expected in invalid_players:
        with pytest.raises(ConfigError) as exc_info:
            resolve_play_config(
                {
                    "mode": "single_game",
                    "game": {"seed": 1},
                    "players": [player, "random"],
                }
            )
        message = str(exc_info.value)
        assert expected in message
        assert "Allowed player config forms:" in message


def test_player_overrides_replace_entries_and_extend_contiguously() -> None:
    """Verify player overrides replace entries and extend contiguously using the scenario doubles.
    """
    # Exercise the player overrides replace entries and extend contiguously scenario and
    # check its observable outcome.
    resolved = resolve_play_config(
        {
            "mode": "single_game",
            "game": {"seed": 1},
            "players": ["human", {"model": "/models/original"}],
        },
        player_overrides={
            1: parse_player_override("random"),
            2: parse_player_override("model.path=/models/extra"),
        },
    )

    assert [player["runtime"] for player in resolved["roster_players"]] == [
        {"kind": "human", "location": "local"},
        {"kind": "random"},
        {"kind": "model", "path": "/models/extra"},
    ]

    alias = resolve_play_config(
        {
            "mode": "single_game",
            "game": {"seed": 1},
            "players": ["human", "random"],
        },
        player_overrides={1: parse_player_override("model=/models/alias")},
    )
    assert alias["roster_players"][1]["runtime"] == {
        "kind": "model",
        "path": "/models/alias",
    }

    with pytest.raises(ConfigError, match="cannot skip missing slots"):
        resolve_play_config(
            {
                "mode": "single_game",
                "game": {"seed": 1},
                "players": ["human", "random"],
            },
            player_overrides={4: parse_player_override("random")},
        )


def test_config_rejects_float_seed_and_game_index() -> None:
    """Verify config rejects float seed and game index using the scenario doubles.
    """
    # Exercise the config rejects float seed and game index scenario and check its
    # observable outcome.
    with pytest.raises(ConfigError, match="game.seed must be a non-negative integer"):
        resolve_play_config(
            {
                "mode": "single_game",
                "game": {"seed": 1.9},
                "players": _players(),
            }
        )
    with pytest.raises(
        ConfigError, match="game.game_index must be a non-negative integer"
    ):
        resolve_play_config(
            {
                "mode": "single_game",
                "game": {"seed": 1, "game_index": 2.2},
                "players": _players(),
            }
        )


def test_config_rejects_game_seed_coordinates_outside_uint32() -> None:
    """Verify config rejects game seed coordinates outside uint32 using the scenario doubles.
    """
    # Exercise the config rejects game seed coordinates outside uint32 scenario and check
    # its observable outcome.
    with pytest.raises(ConfigError, match="unsigned 32-bit"):
        resolve_play_config(
            {
                "mode": "single_game",
                "game": {"seed": 4_294_967_295, "game_index": 1},
                "players": _players(),
            }
        )


@pytest.mark.parametrize(
    "removed_key",
    (
        "hsm",
        "hsm_debug_spectator",
        "hsm_debug_spectator_physical_truth",
        "hsm_diagnostics",
    ),
)
def test_config_rejects_removed_live_debug_keys(removed_key: str) -> None:
    """Removed live-debug settings cannot silently become normal sessions.

    Args:
        removed_key: Scenario value for removed key.
    """
    # Exercise the config rejects removed live debug keys scenario and check its observable
    # outcome.

    config = {
        "mode": "single_game",
        "game": {"seed": 1},
        "players": ["human", "random"],
        removed_key: {},
    }

    with pytest.raises(ConfigError, match="unsupported play config keys"):
        resolve_play_config(config)
