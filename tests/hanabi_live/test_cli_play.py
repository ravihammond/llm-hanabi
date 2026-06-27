from __future__ import annotations

import builtins
import json
import threading
from pathlib import Path

import pytest

from hanabi_live import cli
from hanabi_live.layout import CARD_COUNTS_BY_RANK, NUM_COLORS
from hanabi_live.layout import SeededInitialLayout

REPO_ROOT = Path(__file__).resolve().parents[2]


def _valid_deck() -> list[tuple[int, int]]:
    deck = []
    for color in range(NUM_COLORS):
        for rank, count in enumerate(CARD_COUNTS_BY_RANK):
            deck.extend((color, rank) for _ in range(count))
    return deck


def test_local_model_bot_configs_run_through_native_runner(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config_paths = [
        REPO_ROOT
        / "configs"
        / "hanabi_live"
        / "single_game_local_human_local_model_bot.yaml",
        REPO_ROOT
        / "configs"
        / "hanabi_live"
        / "single_game_local_human_local_model_bot_seeded.yaml",
    ]
    layout_seeds: list[int] = []
    created_payloads: list[dict] = []
    started_ports: list[int] = []
    live_slice_timeouts: list[float | None] = []

    def fake_layout(seed: int, *, num_players: int):
        layout_seeds.append(seed)
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    class FakeNativeStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, control_port):
            self.control_port = control_port

        def is_control_api_running(self) -> bool:
            return False

        def start(self) -> None:
            started_ports.append(self.control_port)

    class FakeClient:
        def __init__(self, *, base_url: str, admin_token: str):
            assert base_url == "http://127.0.0.1:8081"
            assert admin_token

        def create_single_game(self, payload: dict) -> object:
            created_payloads.append(payload)
            return cli.CreatedSingleGame(
                game_id=f"single_game_{len(created_payloads)}",
                mode="single_game",
                game_seed=payload["game"]["game_seed"],
                layout_source="payload",
                seat_order=[1, 0],
                join_links={
                    "roster_player_0": "http://127.0.0.1:8081/join/local-human"
                },
            )

    def fake_live_slice(
        *,
        created_game,
        payload,
        replay_dir,
        control_client,
        timeout_seconds,
        bot_action_delay_seconds,
    ) -> Path:
        live_slice_timeouts.append(timeout_seconds)
        return tmp_path / f"{created_game.game_id}.json"

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr(cli, "NativeHanabiLiveStack", FakeNativeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")
    monkeypatch.setattr(cli, "run_single_game_live_slice", fake_live_slice)

    for config_path in config_paths:
        exit_code = cli.main(
            [
                "play",
                "--config",
                str(config_path),
                "--replay-dir",
                str(tmp_path),
                "--no-browser",
                "--bot-action-delay",
                "0",
            ]
        )
        assert exit_code == 0

    output = capsys.readouterr().out
    assert "generated seed:" in output
    assert started_ports == [8081, 8081]
    assert live_slice_timeouts == [None, None]
    assert len(layout_seeds) == 2
    assert created_payloads[0]["game"]["seed"] == layout_seeds[0]
    assert created_payloads[0]["game"]["game_index"] == 0
    assert created_payloads[1]["game"]["seed"] == layout_seeds[1]
    assert created_payloads[1]["game"]["game_index"] == 0
    assert created_payloads[1]["game"]["game_seed"] == layout_seeds[1]
    assert [
        payload["roster_players"][1]["runtime"]["path"]
        for payload in created_payloads
    ] == [
        "src/obl/obl_train/outputs/2026-06-16/06-16-12",
        "src/obl/obl_train/outputs/2026-06-16/06-16-12",
    ]


def test_play_replaces_existing_stack_when_no_admin_token(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "play.yaml"
    config_path.write_text("""
mode: single_game
game:
  seed: 1300
players:
  - human
  - random
""".strip())
    lifecycle: list[str] = []

    def fake_layout(seed: int, *, num_players: int):
        assert seed == 1300
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    class ExistingStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, control_port):
            assert control_port == 8081
            self.running = True

        def is_control_api_running(self) -> bool:
            return self.running

        def stop(self) -> None:
            lifecycle.append("stopped")
            self.running = False

        def start(self) -> None:
            lifecycle.append("started")
            self.running = True

    class FakeClient:
        def __init__(self, *, base_url: str, admin_token: str):
            assert base_url == "http://127.0.0.1:8081"
            assert admin_token == "fresh-token"

        def create_single_game(self, payload: dict) -> object:
            return cli.CreatedSingleGame(
                game_id="single_game_1300",
                mode="single_game",
                game_seed=payload["game"]["game_seed"],
                layout_source="payload",
                seat_order=[1, 0],
                join_links={
                    "roster_player_0": "http://127.0.0.1:8081/join/local-human"
                },
            )

    def fake_live_slice(**_kwargs) -> Path:
        return tmp_path / "replay.json"

    monkeypatch.delenv("HANABI_LIVE_ADMIN_TOKEN", raising=False)
    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr(cli, "NativeHanabiLiveStack", ExistingStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "fresh-token")
    monkeypatch.setattr(cli, "run_single_game_live_slice", fake_live_slice)

    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--no-browser",
            "--bot-action-delay",
            "0",
        ]
    )

    assert exit_code == 0
    assert lifecycle == ["stopped", "started"]
    output = capsys.readouterr()
    assert "stopping existing local Hanabi.live stack" in output.err
    assert "created single_game: single_game_1300" in output.out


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
players:
  - human
  - model: /models/original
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
            "--no-anonymous",
            "--set",
            "game.chat_enabled=true",
            "--player2",
            "model.path=/models/override",
            "--write-artifact",
            str(artifact_path),
            "--no-start-stack",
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
    assert payload["game"]["anonymous"] is False
    assert payload["roster_players"] == [
        {
            "roster_index": 0,
            "roster_player_id": "roster_player_0",
            "type": "human",
            "location": "local",
            "runtime": {"kind": "human", "location": "local"},
            "display_name": "Local Human",
        },
        {
            "roster_index": 1,
            "roster_player_id": "roster_player_1",
            "type": "bot",
            "runtime": {"kind": "model", "path": "/models/override"},
            "display_name": "override",
        },
    ]
    assert payload["seeded_initial_layout"]["seat_order"] == [1, 0]
    assert payload["seeded_initial_layout"]["roster_player_to_seat_id"] == {
        "0": "seat_1",
        "1": "seat_0",
    }


def test_play_player_flags_extend_contiguously_and_reject_gaps(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "play.yaml"
    artifact_path = tmp_path / "resolved.json"
    config_path.write_text("""
mode: single_game
game:
  seed: 100
players:
  - human
  - random
""".strip())

    def fake_layout(seed: int, *, num_players: int):
        assert seed == 100
        assert num_players == 3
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
            "--player3",
            "model=/models/extra",
            "--write-artifact",
            str(artifact_path),
            "--no-start-stack",
        ]
    )

    assert exit_code == 0
    payload = json.loads(artifact_path.read_text())
    assert [player["runtime"] for player in payload["roster_players"]] == [
        {"kind": "human", "location": "local"},
        {"kind": "random"},
        {"kind": "model", "path": "/models/extra"},
    ]

    gap_exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--player5",
            "random",
            "--no-start-stack",
        ]
    )

    assert gap_exit_code == 2
    assert "cannot skip missing slots" in capsys.readouterr().err


def test_play_anonymous_flag_overrides_yaml_identity_setting(
    tmp_path: Path, monkeypatch
) -> None:
    config_path = tmp_path / "play.yaml"
    artifact_path = tmp_path / "resolved.json"
    config_path.write_text("""
mode: single_game
anonymous: false
game:
  seed: 100
players:
  - human
  - random
""".strip())

    def fake_layout(seed: int, *, num_players: int):
        assert seed == 100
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
            "--anonymous",
            "--write-artifact",
            str(artifact_path),
            "--no-start-stack",
        ]
    )

    assert exit_code == 0
    payload = json.loads(artifact_path.read_text())
    assert payload["game"]["identity_display"] == "anonymous"
    assert payload["game"]["anonymous"] is True
    assert "display_name" not in payload["roster_players"][0]
    assert "display_name" not in payload["roster_players"][1]


def test_play_does_not_report_cli_seed_override_as_generated(
    tmp_path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "play.yaml"
    config_path.write_text("""
mode: single_game
game: {}
players:
  - human
  - model: /models/original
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
            "--no-start-stack",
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
players:
  - human
  - model: /models/random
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
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, compose_file, control_port):
            assert compose_file == compose_path
            assert control_port == 8081

        def start(self) -> None:
            started.append(self)

    class FakeClient:
        def __init__(self, *, base_url: str, admin_token: str):
            assert base_url == "http://127.0.0.1:8081"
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
                    "roster_player_0": "http://127.0.0.1:8081/join/roster_player_0"
                },
            )

    live_slice_delays: list[float] = []

    def fake_live_slice(
        *,
        created_game,
        payload,
        replay_dir,
        control_client,
        timeout_seconds,
        bot_action_delay_seconds,
    ) -> Path:
        live_slice_delays.append(bot_action_delay_seconds)
        return tmp_path / "replay.json"

    monkeypatch.setattr(cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")
    monkeypatch.setattr(cli, "run_single_game_live_slice", fake_live_slice)

    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--compose-file",
            str(compose_path),
            "--runner",
            "compose",
            "--no-browser",
        ]
    )

    assert exit_code == 0
    assert len(started) == 1
    assert live_slice_delays == [cli.DEFAULT_BOT_ACTION_DELAY_SECONDS]
    assert created_payloads[0]["game"]["game_seed"] == 300
    assert created_payloads[0]["seeded_initial_layout"]["seat_order"] == [1, 0]
    output = capsys.readouterr().out
    assert "created single_game: single_game_300" in output
    assert "join roster_player_0: http://127.0.0.1:8081/join/roster_player_0" in output
    assert f"replay written: {tmp_path / 'replay.json'}" in output


def test_play_native_mints_willflame_join_sessions_after_game_creation(
    tmp_path: Path, monkeypatch
) -> None:
    config_path = tmp_path / "play.yaml"
    config_path.write_text("""
mode: single_game
game:
  seed: 310
players:
  - human
  - willflame
""".strip())

    def fake_layout(seed: int, *, num_players: int):
        assert seed == 310
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    sequence: list[str] = []

    class FakeNativeStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, control_port):
            assert control_port == 8081

        def is_control_api_running(self) -> bool:
            return False

        def start(self) -> None:
            sequence.append("stack_start")

    class FakeClient:
        def __init__(self, *, base_url: str, admin_token: str):
            assert base_url == "http://127.0.0.1:8081"
            assert admin_token

        def create_single_game(self, payload: dict) -> object:
            sequence.append("create_game")
            return cli.CreatedSingleGame(
                game_id="single_game_310",
                mode="single_game",
                game_seed=310,
                layout_source="payload",
                seat_order=[1, 0],
                join_links={
                    "roster_player_0": "http://127.0.0.1:8081/join/local-human"
                },
            )

        def create_bot_join_session(
            self, game_id: str, *, roster_player_id: str
        ) -> object:
            assert game_id == "single_game_310"
            sequence.append(f"mint_{roster_player_id}")
            return cli.CreatedBotJoinSession(
                game_id=game_id,
                roster_player_id=roster_player_id,
                join_credential="bot-token",
                server_url="http://127.0.0.1:1212",
                our_player_index=0,
            )

    class FakeWillflameRuntime:
        def __init__(self):
            sequence.append("runtime_built")

    def fake_live_slice(
        *,
        created_game,
        payload,
        replay_dir,
        control_client,
        timeout_seconds,
        bot_action_delay_seconds,
        willflame_runtime,
        willflame_specs,
    ) -> Path:
        sequence.append("live_slice")
        assert created_game.game_id == "single_game_310"
        assert isinstance(willflame_runtime, FakeWillflameRuntime)
        assert len(willflame_specs) == 1
        spec = willflame_specs[0]
        assert spec.roster_player_id == "roster_player_1"
        assert spec.runtime == {
            "kind": "willflame",
            "convention": "h-group",
            "level": 1,
        }
        assert spec.join_session.join_credential == "bot-token"
        assert spec.join_session.server_url == "http://127.0.0.1:1212"
        return tmp_path / "replay.json"

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr(cli, "NativeHanabiLiveStack", FakeNativeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli, "NativeWillflameRuntime", FakeWillflameRuntime)
    monkeypatch.setattr(cli, "run_single_game_live_slice", fake_live_slice)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")

    exit_code = cli.main(
        ["play", "--config", str(config_path), "--no-browser"]
    )

    assert exit_code == 0
    assert sequence == [
        "stack_start",
        "create_game",
        "mint_roster_player_1",
        "runtime_built",
        "live_slice",
    ]


def test_play_compose_starts_willflame_after_join_sessions_are_minted(
    tmp_path: Path, monkeypatch
) -> None:
    config_path = tmp_path / "play.yaml"
    compose_path = tmp_path / "compose.yml"
    config_path.write_text("""
mode: single_game
game:
  seed: 311
players:
  - human
  - willflame: ref-sieve
""".strip())
    compose_path.write_text("services: {}\n", encoding="utf-8")

    def fake_layout(seed: int, *, num_players: int):
        assert seed == 311
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    sequence: list[str] = []

    class FakeComposeStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, compose_file, control_port):
            assert compose_file == compose_path
            assert control_port == 8081

        def is_control_api_running(self) -> bool:
            return False

        def start(self) -> None:
            sequence.append("base_stack_start")

    class FakeClient:
        def __init__(self, *, base_url: str, admin_token: str):
            assert base_url == "http://127.0.0.1:8081"
            assert admin_token

        def create_single_game(self, payload: dict) -> object:
            sequence.append("create_game")
            return cli.CreatedSingleGame(
                game_id="single_game_311",
                mode="single_game",
                game_seed=311,
                layout_source="payload",
                seat_order=[1, 0],
                join_links={
                    "roster_player_0": "http://127.0.0.1:8081/join/local-human"
                },
            )

        def create_bot_join_session(
            self, game_id: str, *, roster_player_id: str
        ) -> object:
            assert game_id == "single_game_311"
            sequence.append(f"mint_{roster_player_id}")
            return cli.CreatedBotJoinSession(
                game_id=game_id,
                roster_player_id=roster_player_id,
                join_credential="bot-token",
                server_url="http://127.0.0.1:1212",
                our_player_index=0,
            )

    class FakeComposeWillflameRuntime:
        def __init__(self, *, compose_file: Path, override_dir: Path):
            assert compose_file == compose_path
            assert override_dir == tmp_path
            sequence.append("runtime_built")

        def start(self, specs: list[object]) -> None:
            assert len(specs) == 1
            sequence.append("willflame_services_start")

    def fake_live_slice(
        *,
        created_game,
        payload,
        replay_dir,
        control_client,
        timeout_seconds,
        bot_action_delay_seconds,
        willflame_runtime,
        willflame_specs,
    ) -> Path:
        sequence.append("live_slice")
        assert willflame_specs[0].runtime == {
            "kind": "willflame",
            "convention": "ref-sieve",
        }
        willflame_runtime.start(willflame_specs)
        return tmp_path / "replay.json"

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr(cli, "DockerComposeStack", FakeComposeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(
        cli, "DockerComposeWillflameRuntime", FakeComposeWillflameRuntime
    )
    monkeypatch.setattr(cli, "run_single_game_live_slice", fake_live_slice)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")

    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--compose-file",
            str(compose_path),
            "--runner",
            "compose",
            "--replay-dir",
            str(tmp_path),
            "--no-browser",
        ]
    )

    assert exit_code == 0
    assert sequence == [
        "base_stack_start",
        "create_game",
        "mint_roster_player_1",
        "runtime_built",
        "live_slice",
        "willflame_services_start",
    ]


def test_play_opens_local_human_magic_join_link(monkeypatch) -> None:
    opened_urls: list[str] = []
    created_game = cli.CreatedSingleGame(
        game_id="single_game_300",
        mode="single_game",
        game_seed=300,
        layout_source="payload",
        seat_order=[1, 0, 2],
        join_links={
            "roster_player_0": "http://127.0.0.1:1212/join/local-human",
            "roster_player_1": "http://127.0.0.1:1212/join/remote-human",
        },
    )
    payload = {
        "roster_players": [
            {
                "roster_player_id": "roster_player_0",
                "type": "human",
                "location": "local",
            },
            {
                "roster_player_id": "roster_player_1",
                "type": "human",
                "location": "remote",
            },
            {"roster_player_id": "roster_player_2", "type": "bot"},
        ]
    }
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: opened_urls.append(url))

    cli._open_local_human_links(created_game, payload)

    assert opened_urls == ["http://127.0.0.1:1212/join/local-human"]


def test_play_opens_every_local_human_magic_join_link(monkeypatch) -> None:
    opened_urls: list[str] = []
    created_game = cli.CreatedSingleGame(
        game_id="single_game_300",
        mode="single_game",
        game_seed=300,
        layout_source="payload",
        seat_order=[1, 0],
        join_links={
            "roster_player_0": "http://127.0.0.1:1212/join/local-human-0",
            "roster_player_1": "http://127.0.0.1:1212/join/local-human-1",
        },
    )
    payload = {
        "roster_players": [
            {
                "roster_player_id": "roster_player_0",
                "type": "human",
                "location": "local",
            },
            {
                "roster_player_id": "roster_player_1",
                "type": "human",
                "location": "local",
            },
        ]
    }
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: opened_urls.append(url))

    cli._open_local_human_links(created_game, payload)

    assert opened_urls == [
        "http://127.0.0.1:1212/join/local-human-0",
        "http://127.0.0.1:1212/join/local-human-1",
    ]


def test_play_local_human_only_single_game_opens_two_links_and_waits(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "single_game_local_humans.yaml"
    config_path.write_text("""
mode: single_game
game:
  seed: 500
  game_index: 0
players:
  - human
  - human
""".strip())

    def fake_layout(seed: int, *, num_players: int):
        assert seed == 500
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    opened_urls: list[str] = []
    stack_instances: list[FakeStack] = []

    class FakeStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, compose_file, control_port):
            assert control_port == 8081
            self.started = False
            self.stopped = False
            stack_instances.append(self)

        def is_control_api_running(self) -> bool:
            return False

        def start(self) -> None:
            self.started = True

        def stop(self) -> None:
            self.stopped = True

    class FakeClient:
        def __init__(self, *, base_url: str, admin_token: str):
            assert base_url == "http://127.0.0.1:8081"
            assert admin_token

        def create_single_game(self, payload: dict) -> object:
            assert [player["type"] for player in payload["roster_players"]] == [
                "human",
                "human",
            ]
            return cli.CreatedSingleGame(
                game_id="single_game_500",
                mode="single_game",
                game_seed=500,
                layout_source="payload",
                seat_order=[1, 0],
                join_links={
                    "roster_player_0": "http://127.0.0.1:8081/join/local-human-0",
                    "roster_player_1": "http://127.0.0.1:8081/join/local-human-1",
                },
            )

    def fail_if_bot_runner_called(**_kwargs) -> Path:
        raise AssertionError("human-only games should not use the bot replay runner")

    def interrupt_after_manual_wait() -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr(cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli, "run_single_game_live_slice", fail_if_bot_runner_called)
    monkeypatch.setattr(cli, "_wait_for_manual_single_game", interrupt_after_manual_wait)
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: opened_urls.append(url))
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")

    exit_code = cli.main(
        ["play", "--config", str(config_path), "--runner", "compose"]
    )

    assert exit_code == 130
    assert opened_urls == [
        "http://127.0.0.1:8081/join/local-human-0",
        "http://127.0.0.1:8081/join/local-human-1",
    ]
    assert len(stack_instances) == 1
    assert stack_instances[0].started
    assert stack_instances[0].stopped
    output = capsys.readouterr()
    assert "created single_game: single_game_500" in output.out
    assert "join roster_player_0: http://127.0.0.1:8081/join/local-human-0" in output.out
    assert "join roster_player_1: http://127.0.0.1:8081/join/local-human-1" in output.out
    assert "replay written:" not in output.out


def test_play_rewrites_only_remote_human_links_through_verified_localhost_run(
    tmp_path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "play.yaml"
    compose_path = tmp_path / "compose.yml"
    config_path.write_text("""
mode: single_game
game:
  seed: 301
players:
  - human
  - human: remote
  - model: /models/random
""".strip())
    compose_path.write_text("services: {}\n")

    def fake_layout(seed: int, *, num_players: int):
        assert seed == 301
        assert num_players == 3
        return SeededInitialLayout(
            deck_order=[(0, 0)] * 3 + [(0, 1)] * 2,
            seat_order=[2, 1, 0],
            roster_player_to_seat_id={0: "seat_2", 1: "seat_1", 2: "seat_0"},
        )

    lifecycle: list[str] = []
    created_payloads: list[dict] = []
    opened_urls: list[str] = []

    class FakeStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, compose_file, control_port):
            assert compose_file == compose_path
            assert control_port == 8081

        def start(self) -> None:
            lifecycle.append("stack_started")

    class FakeClient:
        def __init__(self, *, base_url: str, admin_token: str):
            assert base_url == "http://127.0.0.1:8081"
            assert admin_token

        def create_single_game(self, payload: dict) -> object:
            created_payloads.append(payload)
            return cli.CreatedSingleGame(
                game_id="single_game_301",
                mode="single_game",
                game_seed=301,
                layout_source="payload",
                seat_order=[2, 1, 0],
                join_links={
                    "roster_player_0": "http://127.0.0.1:8081/join/local-human",
                    "roster_player_1": "http://127.0.0.1:8081/join/remote-human",
                },
            )

    class FakeTunnel:
        def __init__(self, *, local_ui_port: int, state_dir: Path | None = None):
            assert local_ui_port == 1212
            self.public_base_url = "https://quiet-river-123.localhost.run"

        def start(self) -> None:
            lifecycle.append("tunnel_started")

        def verify(self) -> None:
            lifecycle.append("tunnel_verified")

        def shutdown(self) -> None:
            lifecycle.append("tunnel_shutdown")

    def fake_live_slice(
        *,
        created_game,
        payload,
        replay_dir,
        control_client,
        timeout_seconds,
        bot_action_delay_seconds,
    ) -> Path:
        return tmp_path / "replay.json"

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr(cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli, "LocalhostRunTunnel", FakeTunnel)
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: opened_urls.append(url))
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")
    monkeypatch.setattr(cli, "run_single_game_live_slice", fake_live_slice)

    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--compose-file",
            str(compose_path),
            "--runner",
            "compose",
        ]
    )

    assert exit_code == 0
    assert opened_urls == ["http://127.0.0.1:8081/join/local-human"]
    assert created_payloads[0]["roster_players"][1]["location"] == "remote"
    assert "stack_started" in lifecycle
    assert lifecycle.index("tunnel_started") < lifecycle.index("tunnel_verified")
    assert lifecycle.index("tunnel_verified") < lifecycle.index("tunnel_shutdown")
    output = capsys.readouterr().out
    assert "join roster_player_0: http://127.0.0.1:8081/join/local-human" in output
    assert (
        "join roster_player_1: "
        "https://quiet-river-123.localhost.run/join/remote-human"
    ) in output
    assert (
        "Remote Human URL: "
        "https://quiet-river-123.localhost.run/join/remote-human"
    ) in output
    assert "/models/random" not in output
    assert "token" not in output


def test_play_prints_summary_and_opens_local_human_after_remote_verification(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "play.yaml"
    compose_path = tmp_path / "compose.yml"
    config_path.write_text("""
mode: single_game
game:
  seed: 303
players:
  - human
  - human: remote
""".strip())
    compose_path.write_text("services: {}\n")
    events: list[str] = []
    opened_urls: list[str] = []
    original_print = builtins.print

    def recording_print(*args: object, **kwargs: object) -> None:
        text = " ".join(str(arg) for arg in args)
        if text.startswith("join roster_player_0:"):
            events.append("print_local")
        elif text.startswith("join roster_player_1:"):
            events.append("print_remote")
        original_print(*args, **kwargs)

    def fake_layout(seed: int, *, num_players: int):
        assert seed == 303
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    class FakeStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, compose_file, control_port):
            assert compose_file == compose_path
            assert control_port == 8081

        def start(self) -> None:
            events.append("stack_started")

        def stop(self) -> None:
            events.append("stack_stopped")

    class FakeClient:
        def __init__(self, *, base_url: str, admin_token: str):
            assert base_url == "http://127.0.0.1:8081"
            assert admin_token

        def create_single_game(self, payload: dict) -> object:
            events.append("game_created")
            return cli.CreatedSingleGame(
                game_id="single_game_303",
                mode="single_game",
                game_seed=303,
                layout_source="payload",
                seat_order=[1, 0],
                join_links={
                    "roster_player_0": "http://127.0.0.1:8081/join/local-human",
                    "roster_player_1": "http://127.0.0.1:8081/join/remote-human",
                },
            )

    class FakeTunnel:
        def __init__(self, *, local_ui_port: int, state_dir: Path | None = None):
            assert local_ui_port == 1212
            self.public_base_url = "https://quiet-river-123.localhost.run"

        def start(self) -> None:
            events.append("tunnel_started")

        def verify(self) -> None:
            events.append("tunnel_verified")

        def shutdown(self) -> None:
            events.append("tunnel_shutdown")

    def open_browser(url: str) -> None:
        opened_urls.append(url)
        events.append("open_local")

    def interrupt_after_manual_wait() -> None:
        events.append("manual_wait")
        raise KeyboardInterrupt

    monkeypatch.setattr(builtins, "print", recording_print)
    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr(cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli, "LocalhostRunTunnel", FakeTunnel)
    monkeypatch.setattr(cli, "_wait_for_manual_single_game", interrupt_after_manual_wait)
    monkeypatch.setattr(cli.webbrowser, "open", open_browser)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")

    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--compose-file",
            str(compose_path),
            "--runner",
            "compose",
        ]
    )

    assert exit_code == 130
    assert opened_urls == ["http://127.0.0.1:8081/join/local-human"]
    assert events.index("print_local") > events.index("tunnel_verified")
    assert events.index("open_local") > events.index("tunnel_verified")
    assert events.index("print_remote") > events.index("tunnel_verified")
    output = capsys.readouterr().out
    assert "join roster_player_0: http://127.0.0.1:8081/join/local-human" in output
    assert (
        "join roster_player_1: "
        "https://quiet-river-123.localhost.run/join/remote-human"
    ) in output


def test_play_fails_before_remote_human_url_when_tunnel_verification_fails(
    tmp_path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "play.yaml"
    config_path.write_text("""
mode: single_game
game:
  seed: 302
players:
  - human: remote
  - model: /models/random
""".strip())

    def fake_layout(seed: int, *, num_players: int):
        return SeededInitialLayout(
            deck_order=[(0, 0)] * 3 + [(0, 1)] * 2,
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    lifecycle: list[str] = []

    class FakeStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, compose_file, control_port):
            return None

        def start(self) -> None:
            lifecycle.append("stack_started")

    class FakeClient:
        def __init__(self, *, base_url: str, admin_token: str):
            return None

        def create_single_game(self, payload: dict) -> object:
            return cli.CreatedSingleGame(
                game_id="single_game_302",
                mode="single_game",
                game_seed=302,
                layout_source="payload",
                seat_order=[1, 0],
                join_links={
                    "roster_player_0": "http://127.0.0.1:8081/join/remote-human"
                },
            )

    class FailingTunnel:
        public_base_url = "https://broken-tunnel.localhost.run"

        def __init__(self, *, local_ui_port: int, state_dir: Path | None = None):
            assert local_ui_port == 1212
            return None

        def start(self) -> None:
            lifecycle.append("tunnel_started")

        def verify(self) -> None:
            lifecycle.append("tunnel_verify_failed")
            raise RuntimeError("HTTP reachability check failed")

        def shutdown(self) -> None:
            lifecycle.append("tunnel_shutdown")

    def fail_if_called(**_kwargs):
        raise AssertionError("single game should not run when tunnel verification fails")

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr(cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli, "LocalhostRunTunnel", FailingTunnel)
    monkeypatch.setattr(cli, "run_single_game_live_slice", fail_if_called)

    exit_code = cli.main(
        ["play", "--config", str(config_path), "--runner", "compose", "--no-browser"]
    )

    assert exit_code == 1
    assert "stack_started" in lifecycle
    assert lifecycle.index("tunnel_started") < lifecycle.index("tunnel_verify_failed")
    assert lifecycle.index("tunnel_verify_failed") < lifecycle.index("tunnel_shutdown")
    output = capsys.readouterr()
    assert (
        "localhost.run Remote Human Public Tunnel URL discovered: "
        "https://broken-tunnel.localhost.run"
    ) in output.out
    assert (
        "verifying localhost.run Remote Human Public Tunnel reachability..."
        in output.out
    )
    assert "Remote Human URL:" not in output.out
    assert "HTTP reachability check failed" in output.err


def test_remote_setup_cleans_stale_tunnels_runs_concurrently_and_prints_summary(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "play.yaml"
    replay_dir = tmp_path / "replays"
    config_path.write_text("""
mode: single_game
game:
  seed: 304
players:
  - human
  - human: remote
  - random
""".strip())
    events: list[str] = []
    opened_urls: list[str] = []
    tunnel_started = threading.Event()
    original_print = builtins.print

    def recording_print(*args: object, **kwargs: object) -> None:
        text = " ".join(str(arg) for arg in args)
        if text.startswith("Remote Human URL:"):
            events.append("summary_remote_link")
        original_print(*args, **kwargs)

    def fake_layout(seed: int, *, num_players: int):
        assert seed == 304
        assert num_players == 3
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[2, 1, 0],
            roster_player_to_seat_id={0: "seat_2", 1: "seat_1", 2: "seat_0"},
        )

    class FakeStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, control_port):
            assert control_port == 8081

        def is_control_api_running(self) -> bool:
            return False

        def start(self) -> None:
            events.append("stack_start_begin")
            if not tunnel_started.wait(timeout=1):
                events.append("stack_waited_without_tunnel")
            events.append("stack_start_end")

    class FakeClient:
        def __init__(self, *, base_url: str, admin_token: str):
            assert base_url == "http://127.0.0.1:8081"
            assert admin_token

        def create_single_game(self, payload: dict) -> object:
            events.append("create_game")
            return cli.CreatedSingleGame(
                game_id="single_game_304",
                mode="single_game",
                game_seed=304,
                layout_source="payload",
                seat_order=[2, 1, 0],
                join_links={
                    "roster_player_0": "http://127.0.0.1:8081/join/local-human",
                    "roster_player_1": "http://127.0.0.1:8081/join/remote-human",
                },
            )

    class FakeTunnel:
        public_base_url = "https://quiet-river-123.localhost.run"

        @staticmethod
        def cleanup_stale_owned_tunnels(*, state_dir: Path) -> int:
            assert state_dir == tmp_path / "tunnels"
            events.append("cleanup")
            return 1

        def __init__(self, *, local_ui_port: int, state_dir: Path):
            assert local_ui_port == 1212
            assert state_dir == tmp_path / "tunnels"

        def start(self) -> None:
            events.append("tunnel_start")
            tunnel_started.set()

        def verify(self) -> None:
            events.append("tunnel_verify")

        def shutdown(self) -> None:
            events.append("tunnel_shutdown")

    def fake_live_slice(**_kwargs) -> Path:
        events.append("live_slice")
        return replay_dir / "replay.json"

    monkeypatch.setattr(builtins, "print", recording_print)
    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr(cli, "NativeHanabiLiveStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli, "LocalhostRunTunnel", FakeTunnel)
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: opened_urls.append(url))
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")
    monkeypatch.setattr(cli, "run_single_game_live_slice", fake_live_slice)

    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--replay-dir",
            str(replay_dir),
        ]
    )

    assert exit_code == 0
    assert "stack_waited_without_tunnel" not in events
    assert events.index("cleanup") < events.index("stack_start_begin")
    assert events.index("cleanup") < events.index("tunnel_start")
    assert events.index("tunnel_start") < events.index("stack_start_end")
    assert events.index("summary_remote_link") > events.index("create_game")
    assert events.index("summary_remote_link") > events.index("tunnel_verify")
    assert opened_urls == ["http://127.0.0.1:8081/join/local-human"]
    output = capsys.readouterr().out
    assert "Setup complete: remote human session ready" in output
    assert "Local human links:" in output
    assert "join roster_player_0: http://127.0.0.1:8081/join/local-human" in output
    assert "Remote human links:" in output
    assert (
        "Remote Human URL: "
        "https://quiet-river-123.localhost.run/join/remote-human"
    ) in output
    assert "/models" not in output
    assert "token" not in output


def test_remote_setup_shuts_down_tunnel_that_finishes_after_session_failure(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "play.yaml"
    replay_dir = tmp_path / "replays"
    config_path.write_text("""
mode: single_game
game:
  seed: 305
players:
  - human: remote
  - random
""".strip())
    events: list[str] = []
    tunnel_started = threading.Event()
    finish_tunnel_start = threading.Event()
    tunnel_instances: list[object] = []

    def fake_layout(seed: int, *, num_players: int):
        assert seed == 305
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    class FailingStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, control_port):
            assert control_port == 8081

        def is_control_api_running(self) -> bool:
            return False

        def start(self) -> None:
            assert tunnel_started.wait(timeout=1)
            events.append("stack_failed")
            raise RuntimeError("stack startup failed")

    class LateStartingTunnel:
        public_base_url = "https://quiet-river-123.localhost.run"

        @staticmethod
        def cleanup_stale_owned_tunnels(*, state_dir: Path) -> int:
            return 0

        def __init__(self, *, local_ui_port: int, state_dir: Path):
            assert local_ui_port == 1212
            self.running = False
            self.shutdown_calls = 0
            tunnel_instances.append(self)

        def start(self) -> None:
            events.append("tunnel_start_begin")
            tunnel_started.set()
            assert finish_tunnel_start.wait(timeout=1)
            self.running = True
            events.append("tunnel_start_end")

        def verify(self) -> None:
            events.append("tunnel_verify")

        def shutdown(self) -> None:
            self.shutdown_calls += 1
            events.append("tunnel_shutdown")
            finish_tunnel_start.set()
            if self.running:
                self.running = False

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr(cli, "NativeHanabiLiveStack", FailingStack)
    monkeypatch.setattr(cli, "LocalhostRunTunnel", LateStartingTunnel)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")

    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--replay-dir",
            str(replay_dir),
            "--no-browser",
        ]
    )

    assert exit_code == 1
    assert events == [
        "tunnel_start_begin",
        "stack_failed",
        "tunnel_shutdown",
        "tunnel_start_end",
        "tunnel_verify",
        "tunnel_shutdown",
    ]
    assert len(tunnel_instances) == 1
    assert not tunnel_instances[0].running
    assert tunnel_instances[0].shutdown_calls == 2
    output = capsys.readouterr()
    assert "Remote Human URL:" not in output.out
    assert "stack startup failed" in output.err


def test_remote_join_access_shuts_down_on_keyboard_interrupt(
    tmp_path: Path, monkeypatch
) -> None:
    events: list[str] = []

    class InterruptingTunnel:
        public_base_url = "https://quiet-river-123.localhost.run"

        def __init__(self, *, local_ui_port: int):
            assert local_ui_port == 1212

        def start(self) -> None:
            events.append("tunnel_started")

        def verify(self) -> None:
            events.append("tunnel_verify_interrupted")
            raise KeyboardInterrupt

        def shutdown(self) -> None:
            events.append("tunnel_shutdown")

    monkeypatch.setattr(cli, "LocalhostRunTunnel", InterruptingTunnel)

    with pytest.raises(KeyboardInterrupt):
        cli._start_remote_join_access()

    assert events == [
        "tunnel_started",
        "tunnel_verify_interrupted",
        "tunnel_shutdown",
    ]


def test_play_does_not_start_tunnel_for_bot_only_single_game(
    tmp_path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "play.yaml"
    config_path.write_text("""
mode: single_game
game:
  seed: 303
players:
  - model: /models/a
  - model: /models/b
""".strip())

    def fake_layout(seed: int, *, num_players: int):
        return SeededInitialLayout(
            deck_order=[(0, 0)] * 3 + [(0, 1)] * 2,
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    class FakeStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, compose_file, control_port):
            return None

        def start(self) -> None:
            return None

    class FakeClient:
        def __init__(self, *, base_url: str, admin_token: str):
            return None

        def create_single_game(self, payload: dict) -> object:
            return cli.CreatedSingleGame(
                game_id="single_game_303",
                mode="single_game",
                game_seed=303,
                layout_source="payload",
                seat_order=[1, 0],
                join_links={},
            )

    class UnexpectedTunnel:
        def __init__(self, *, local_ui_port: int):
            raise AssertionError("tunnel should not start without remote humans")

    def fake_live_slice(
        *,
        created_game,
        payload,
        replay_dir,
        control_client,
        timeout_seconds,
        bot_action_delay_seconds,
    ) -> Path:
        return tmp_path / "replay.json"

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr(cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli, "LocalhostRunTunnel", UnexpectedTunnel)
    monkeypatch.setattr(cli, "run_single_game_live_slice", fake_live_slice)

    exit_code = cli.main(
        ["play", "--config", str(config_path), "--runner", "compose", "--no-browser"]
    )

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "created single_game: single_game_303" in output
    assert "join roster_player" not in output


def test_play_runs_random_bot_live_slice_and_writes_replay(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "single_game_local_random_bot.yaml"
    replay_dir = tmp_path / "replays"
    config_path.write_text("""
mode: single_game
game:
  seed: 400
  game_index: 7
players:
  - human
  - random
""".strip())

    def fake_layout(seed: int, *, num_players: int):
        assert seed == 407
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    class FakeStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, compose_file, control_port):
            assert compose_file == Path("docker-compose.hanabi-live.yml")
            assert control_port == 8081

        def start(self) -> None:
            return None

    class FakeClient:
        submitted_actions: list[dict] = []
        status_calls = 0

        def __init__(self, *, base_url: str, admin_token: str):
            assert base_url == "http://127.0.0.1:8081"
            assert admin_token

        def create_single_game(self, payload: dict) -> object:
            return cli.CreatedSingleGame(
                game_id="single_game_407",
                mode="single_game",
                game_seed=407,
                layout_source="payload",
                seat_order=[1, 0],
                join_links={
                    "roster_player_0": "http://127.0.0.1:8081/join/local-human"
                },
            )

        def get_session_status(self, game_id: str) -> dict:
            assert game_id == "single_game_407"
            self.status_calls += 1
            if not self.submitted_actions:
                return {
                    "game_id": game_id,
                    "active_game_started": True,
                    "game_finished": False,
                    "current_turn_roster_player_id": "roster_player_1",
                    "legal_actions": ['{"type":0,"target":0,"value":0}'],
                    "canonical_public_events": [],
                    "actions": [],
                }
            return {
                "game_id": game_id,
                "active_game_started": True,
                "game_finished": True,
                "current_turn_roster_player_id": None,
                "legal_actions": [],
                "canonical_public_events": [
                    {
                        "type": "action_applied",
                        "turn_index": 0,
                        "action": {"type": 0, "target": 0, "value": 0},
                    },
                    {
                        "type": "game_finished",
                        "terminal_reason": "normal",
                        "final_score": 1,
                    },
                ],
                "actions": [{"turn_index": 0, "type": 0, "target": 0, "value": 0}],
                "final_score": 1,
                "terminal_reason": "normal",
            }

        def submit_bot_action(
            self, game_id: str, *, roster_player_id: str, action: str
        ) -> dict:
            assert game_id == "single_game_407"
            assert roster_player_id == "roster_player_1"
            assert action == '{"type":0,"target":0,"value":0}'
            self.submitted_actions.append(
                {"roster_player_id": roster_player_id, "action": action}
            )
            return {"ok": True}

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr(cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")

    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--replay-dir",
            str(replay_dir),
            "--runner",
            "compose",
            "--no-browser",
            "--bot-action-delay",
            "0",
        ]
    )

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "join roster_player_0: http://127.0.0.1:8081/join/local-human" in output
    assert "replay written:" in output

    replay_paths = list(replay_dir.glob("*.json"))
    assert len(replay_paths) == 1
    replay = json.loads(replay_paths[0].read_text())
    assert replay["game_id"] == "single_game_407"
    assert replay["seed"] == 400
    assert replay["game_index"] == 7
    assert replay["game_seed"] == 407
    assert replay["seeded_initial_layout"]["seat_order"] == [1, 0]
    assert replay["seeded_initial_layout"]["roster_player_to_seat_id"] == {
        "0": "seat_1",
        "1": "seat_0",
    }
    assert replay["players_by_seat"] == [
        {
            "seat_id": "seat_0",
            "roster_player_id": "roster_player_1",
            "type": "bot",
            "runtime": {"kind": "random"},
        },
        {
            "seat_id": "seat_1",
            "roster_player_id": "roster_player_0",
            "type": "human",
            "runtime": {"kind": "human", "location": "local"},
        },
    ]
    assert replay["actions"] == [{"turn_index": 0, "type": 0, "target": 0, "value": 0}]
    assert replay["final_score"] == 1
    assert replay["terminal_reason"] == "normal"


def test_play_interrupt_stops_stack_started_by_this_invocation(
    tmp_path: Path, monkeypatch
) -> None:
    config_path = tmp_path / "single_game_local_random_bot.yaml"
    config_path.write_text("""
mode: single_game
game:
  seed: 400
  game_index: 7
players:
  - human
  - random
""".strip())

    def fake_layout(seed: int, *, num_players: int):
        assert seed == 407
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    stack_instances: list[FakeStack] = []

    class FakeStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, compose_file, control_port):
            assert control_port == 8081
            self.started = False
            self.stopped = False
            stack_instances.append(self)

        def is_control_api_running(self) -> bool:
            return False

        def start(self) -> None:
            self.started = True

        def stop(self) -> None:
            self.stopped = True

    class FakeClient:
        def __init__(self, *, base_url: str, admin_token: str):
            assert base_url == "http://127.0.0.1:8081"
            assert admin_token

        def create_single_game(self, payload: dict) -> object:
            return cli.CreatedSingleGame(
                game_id="single_game_407",
                mode="single_game",
                game_seed=407,
                layout_source="payload",
                seat_order=[1, 0],
                join_links={
                    "roster_player_0": "http://127.0.0.1:8081/join/local-human"
                },
            )

    def interrupting_live_slice(**_kwargs) -> Path:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr(cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli, "run_single_game_live_slice", interrupting_live_slice)
    monkeypatch.setattr(cli.webbrowser, "open", lambda _url: None)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")

    exit_code = cli.main(
        ["play", "--config", str(config_path), "--runner", "compose"]
    )

    assert exit_code == 130
    assert len(stack_instances) == 1
    assert stack_instances[0].started
    assert stack_instances[0].stopped


def test_play_creates_pregame_table_and_runs_repeated_slice(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "pregame_table.yaml"
    replay_dir = tmp_path / "replays"
    config_path.write_text("""
mode: pregame_table
game:
  seed: 800
players:
  - human
  - random
""".strip())

    def fake_layout(seed: int, *, num_players: int):
        assert seed == 800
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    created_payloads: list[dict] = []
    repeated_runs: list[dict[str, object]] = []
    published_layouts: list[tuple[str, dict]] = []

    class FakeStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, compose_file, control_port):
            assert control_port == 8081

        def start(self) -> None:
            return None

    class FakeClient:
        def __init__(self, *, base_url: str, admin_token: str):
            assert base_url == "http://127.0.0.1:8081"
            assert admin_token

        def create_pregame_table(self, payload: dict) -> object:
            created_payloads.append(payload)
            return cli.CreatedPregameTable(
                table_id="pregame_table_800",
                mode="pregame_table",
                seed=800,
                current_game_index=0,
                join_links={
                    "roster_player_0": "http://127.0.0.1:8081/join/local-human"
                },
                ready_status={"roster_player_0": False, "roster_player_1": True},
                uses_public_lobby=False,
            )

        def update_pregame_table_layout(self, table_id: str, payload: dict) -> dict:
            published_layouts.append((table_id, payload))
            return {"current_game_index": payload["game_index"]}

    def fake_repeated_slice(**kwargs):
        repeated_runs.append(kwargs)
        kwargs["layout_publisher"](
            {
                "game_index": 0,
                "game_seed": 800,
                "seeded_initial_layout": {
                    "deck_order": [],
                    "seat_order": [1, 0],
                    "roster_player_to_seat_id": {"0": "seat_1", "1": "seat_0"},
                },
            }
        )
        return tmp_path / "pregame_table_800_manifest.json"

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr(cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli, "run_pregame_table_acceptance_slice", fake_repeated_slice)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")

    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--replay-dir",
            str(replay_dir),
            "--pregame-games",
            "2",
            "--runner",
            "compose",
        ]
    )

    assert exit_code == 0
    assert created_payloads[0]["mode"] == "pregame_table"
    assert created_payloads[0]["game"]["game_index"] == 0
    assert repeated_runs[0]["created_table"].table_id == "pregame_table_800"
    assert repeated_runs[0]["games_to_complete"] == 2
    assert repeated_runs[0]["replay_dir"] == replay_dir
    assert published_layouts == [
        (
            "pregame_table_800",
            {
                "game_index": 0,
                "game_seed": 800,
                "seeded_initial_layout": {
                    "deck_order": [],
                    "seat_order": [1, 0],
                    "roster_player_to_seat_id": {"0": "seat_1", "1": "seat_0"},
                },
            },
        )
    ]
    output = capsys.readouterr().out
    assert "created pregame_table: pregame_table_800" in output
    assert "current game index: 0" in output
    assert "join roster_player_0: http://127.0.0.1:8081/join/local-human" in output
    assert f"manifest written: {tmp_path / 'pregame_table_800_manifest.json'}" in output


def test_play_keeps_verified_tunnel_alive_for_remote_pregame_table(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "remote_pregame_table.yaml"
    replay_dir = tmp_path / "replays"
    config_path.write_text("""
mode: pregame_table
game:
  seed: 900
players:
  - human: remote
  - random
""".strip())

    def fake_layout(seed: int, *, num_players: int):
        assert seed == 900
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    lifecycle: list[str] = []
    published_layouts: list[dict] = []

    class FakeStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, compose_file, control_port):
            assert control_port == 8081

        def start(self) -> None:
            lifecycle.append("stack_started")

    class FakeClient:
        def __init__(self, *, base_url: str, admin_token: str):
            assert base_url == "http://127.0.0.1:8081"
            assert admin_token

        def create_pregame_table(self, payload: dict) -> object:
            return cli.CreatedPregameTable(
                table_id="pregame_table_900",
                mode="pregame_table",
                seed=900,
                current_game_index=0,
                join_links={
                    "roster_player_0": "http://127.0.0.1:8081/join/remote-human"
                },
                ready_status={"roster_player_0": False, "roster_player_1": True},
                uses_public_lobby=False,
            )

        def update_pregame_table_layout(self, table_id: str, payload: dict) -> dict:
            assert table_id == "pregame_table_900"
            published_layouts.append(payload)
            return {"current_game_index": payload["game_index"]}

    class FakeTunnel:
        def __init__(self, *, local_ui_port: int, state_dir: Path | None = None):
            assert local_ui_port == 1212
            return None

        public_base_url = "https://quiet-river-123.localhost.run"

        def start(self) -> None:
            lifecycle.append("tunnel_started")

        def verify(self) -> None:
            lifecycle.append("tunnel_verified")

        def shutdown(self) -> None:
            lifecycle.append("tunnel_shutdown")

    def fake_repeated_slice(**kwargs):
        lifecycle.append("pregame_slice_started")
        assert "tunnel_shutdown" not in lifecycle
        for game_index in range(kwargs["games_to_complete"]):
            kwargs["layout_publisher"](
                {
                    "game_index": game_index,
                    "game_seed": 900 + game_index,
                    "seeded_initial_layout": {
                        "deck_order": [],
                        "seat_order": [1, 0],
                        "roster_player_to_seat_id": {
                            "0": "seat_1",
                            "1": "seat_0",
                        },
                    },
                }
            )
        return tmp_path / "pregame_table_900_manifest.json"

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr(cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli, "LocalhostRunTunnel", FakeTunnel)
    monkeypatch.setattr(cli, "run_pregame_table_acceptance_slice", fake_repeated_slice)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")

    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--replay-dir",
            str(replay_dir),
            "--pregame-games",
            "2",
            "--runner",
            "compose",
        ]
    )

    assert exit_code == 0
    assert "stack_started" in lifecycle
    assert lifecycle.index("tunnel_started") < lifecycle.index("tunnel_verified")
    assert lifecycle.index("tunnel_verified") < lifecycle.index("pregame_slice_started")
    assert lifecycle.index("pregame_slice_started") < lifecycle.index("tunnel_shutdown")
    assert [payload["game_seed"] for payload in published_layouts] == [900, 901]
    output = capsys.readouterr().out
    assert (
        "Remote Human URL: "
        "https://quiet-river-123.localhost.run/join/remote-human"
    ) in output
    assert "token" not in output
