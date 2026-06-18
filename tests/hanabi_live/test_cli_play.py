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


def test_play_starts_stack_and_creates_single_game(
    tmp_path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "play.yaml"
    compose_path = tmp_path / "compose.yml"
    config_path.write_text("""
mode: single_game
game:
  seed: 300
roster:
  - type: human
    location: local
  - type: bot
    model_path: /models/random
""".strip())
    compose_path.write_text("services: {}\n")

    def fake_layout(seed: int, *, num_players: int):
        assert seed == 300
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=[(0, 0)] * 3 + [(0, 1)] * 2,
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    started: list[object] = []
    created_payloads: list[dict] = []
    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)

    class FakeStack:
        control_base_url = "http://127.0.0.1:8765"

        def __init__(self, *, compose_file, control_port):
            assert compose_file == compose_path
            assert control_port == 8765

        def start(self) -> None:
            started.append(self)

    class FakeClient:
        def __init__(self, *, base_url: str, admin_token: str):
            assert base_url == "http://127.0.0.1:8765"
            assert admin_token

        def create_single_game(self, payload: dict) -> object:
            created_payloads.append(payload)
            return cli.CreatedSingleGame(
                game_id="single_game_300",
                mode="single_game",
                game_seed=300,
                layout_source="payload",
                seat_order=[1, 0],
                join_links={
                    "roster_player_0": "http://127.0.0.1:8765/join/roster_player_0"
                },
            )

    monkeypatch.setattr(cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")

    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--compose-file",
            str(compose_path),
        ]
    )

    assert exit_code == 0
    assert len(started) == 1
    assert created_payloads[0]["game"]["game_seed"] == 300
    assert created_payloads[0]["seeded_initial_layout"]["seat_order"] == [1, 0]
    output = capsys.readouterr().out
    assert "created single_game: single_game_300" in output
    assert "join roster_player_0: http://127.0.0.1:8765/join/roster_player_0" in output
