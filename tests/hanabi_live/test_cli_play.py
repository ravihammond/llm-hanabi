from __future__ import annotations

import json

from hanabi_live import cli
from hanabi_live.layout import SeededInitialLayout


def test_play_resolves_overrides_and_writes_artifact(
    tmp_path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "play.yaml"
    artifact_path = tmp_path / "resolved.json"
    config_path.write_text("""
mode: single_game
game:
  seed: 100
  game_index: 1
roster:
  - type: human
    location: local
  - type: bot
    model_path: /models/original
""".strip())

    def fake_layout(seed: int, *, num_players: int):
        assert seed == 205
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=[(0, 0)] * 3 + [(0, 1)] * 2,
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)

    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--seed",
            "200",
            "--game-index",
            "5",
            "--identity-display",
            "show_display_names",
            "--set",
            "game.chat_enabled=true",
            "--set",
            "roster.1.model_path=/models/override",
            "--write-artifact",
            str(artifact_path),
        ]
    )

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "resolved Game Seed: 205" in output

    payload = json.loads(artifact_path.read_text())
    assert payload["mode"] == "single_game"
    assert payload["game"]["seed"] == 200
    assert payload["game"]["game_index"] == 5
    assert payload["game"]["game_seed"] == 205
    assert payload["game"]["chat_enabled"] is True
    assert payload["game"]["identity_display"] == "show_display_names"
    assert payload["roster_players"] == [
        {
            "roster_index": 0,
            "roster_player_id": "roster_player_0",
            "type": "human",
            "location": "local",
        },
        {
            "roster_index": 1,
            "roster_player_id": "roster_player_1",
            "type": "bot",
            "model_path": "/models/override",
        },
    ]
    assert payload["seeded_initial_layout"]["seat_order"] == [1, 0]
    assert payload["seeded_initial_layout"]["roster_player_to_seat_id"] == {
        "0": "seat_1",
        "1": "seat_0",
    }


def test_play_does_not_report_cli_seed_override_as_generated(
    tmp_path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "play.yaml"
    config_path.write_text("""
mode: single_game
game: {}
roster:
  - type: human
    location: local
  - type: bot
    model_path: /models/original
""".strip())

    def fake_layout(seed: int, *, num_players: int):
        assert seed == 200
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=[],
            seat_order=[],
            roster_player_to_seat_id={},
        )

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)

    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--seed",
            "200",
        ]
    )

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "generated seed" not in output
    assert "resolved Game Seed: 200" in output
