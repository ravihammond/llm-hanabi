from __future__ import annotations

from pathlib import Path
from functools import partial

import pytest

from hanabi_live.control_api import CreatedSingleGame, UnifiedProtocolError

from hanabi_live import cli, cli_links
from hanabi_live.layout import SeededInitialLayout

from tests.hanabi_live.cli_test_support import _valid_deck


_LOCAL_HUMANS_CONFIG = """
mode: single_game
game:
  seed: 500
  game_index: 0
players:
  - human
  - human
"""


def test_play_opens_local_human_magic_join_link(monkeypatch) -> None:
    """Play opens local human magic join link."""
    opened_urls: list[str] = []
    created_game = CreatedSingleGame(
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

    cli_links._open_local_human_links(created_game, payload)

    assert opened_urls == ["http://127.0.0.1:1212/join/local-human"]


def test_play_opens_every_local_human_magic_join_link(monkeypatch) -> None:
    """Play opens every local human magic join link."""
    opened_urls: list[str] = []
    created_game = CreatedSingleGame(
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

    cli_links._open_local_human_links(created_game, payload)

    assert opened_urls == [
        "http://127.0.0.1:1212/join/local-human-0",
        "http://127.0.0.1:1212/join/local-human-1",
    ]


def test_unified_browser_open_helper_never_falls_back_to_player_links(
    monkeypatch,
) -> None:
    """Unified browser open helper never falls back to player links."""
    opened_urls: list[str] = []
    created_game = CreatedSingleGame(
        game_id="single_game_legacy",
        mode="single_game",
        game_seed=300,
        layout_source="payload",
        seat_order=[0, 1],
        join_links={
            "roster_player_0": "http://127.0.0.1:1212/join/alice",
            "roster_player_1": "http://127.0.0.1:1212/join/bob",
        },
    )
    payload = {
        "unified": True,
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
        ],
    }
    monkeypatch.setattr(cli.webbrowser, "open", opened_urls.append)

    with pytest.raises(UnifiedProtocolError, match="protocol is stale"):
        cli_links._open_local_human_links(created_game, payload)

    assert opened_urls == []


def test_play_local_human_only_single_game_opens_two_links_and_waits(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Play local human only single game opens two links and waits."""
    config_path = tmp_path / "single_game_local_humans.yaml"
    config_path.write_text(_LOCAL_HUMANS_CONFIG.strip())

    opened_urls: list[str] = []
    stack_instances: list[LocalHumanStack] = []

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", local_human_layout)
    monkeypatch.setattr(
        cli, "DockerComposeStack", partial(LocalHumanStack, stack_instances)
    )
    monkeypatch.setattr(cli, "ResearchControlClient", LocalHumanAuthority)
    monkeypatch.setattr(cli, "run_persistent_single_game", interrupt_persistent_runner)
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: opened_urls.append(url))
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")

    exit_code = cli.main(["play", "--config", str(config_path)])

    assert exit_code == 130
    assert opened_urls == [
        "http://127.0.0.1:8081/join/local-human-0",
        "http://127.0.0.1:8081/join/local-human-1",
    ]
    assert len(stack_instances) == 1
    assert stack_instances[0].started
    assert stack_instances[0].stopped
    output = capsys.readouterr()
    assert "Create single game" in output.out
    assert "single_game_500" in output.out
    assert (
        "  join Local Human 1: http://127.0.0.1:8081/join/local-human-0" in output.out
    )
    assert (
        "  join Local Human 2: http://127.0.0.1:8081/join/local-human-1" in output.out
    )
    assert "Keep this terminal open while the session is active." in output.out
    assert "Press Ctrl-C when finished to shut down the game." in output.out
    assert "Next steps" not in output.out
    assert "replay written:" not in output.out


def local_human_layout(seed: int, *, num_players: int):
    """Fake layout."""
    assert seed == 500
    assert num_players == 2
    return SeededInitialLayout(
        deck_order=_valid_deck(),
        seat_order=[1, 0],
        roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
    )


class LocalHumanStack:
    control_base_url = "http://127.0.0.1:8081"

    def __init__(self, instances, *, compose_file, control_port):
        """Accept the external boundary constructor arguments."""
        assert control_port == 8081
        self.started = False
        self.stopped = False
        instances.append(self)

    def is_control_api_running(self) -> bool:
        """Is control api running."""
        return False

    def start(self) -> None:
        """Record external service startup."""
        self.started = True

    def stop(self, **_kwargs: object) -> None:
        """Record external service shutdown."""
        self.stopped = True


class LocalHumanAuthority:
    def __init__(self, *, base_url: str, admin_token: str):
        """Accept the external boundary constructor arguments."""
        assert base_url == "http://127.0.0.1:8081"
        assert admin_token

    def create_single_game(self, payload: dict) -> object:
        """Create single game."""
        assert [player["type"] for player in payload["roster_players"]] == [
            "human",
            "human",
        ]
        return CreatedSingleGame(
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


def interrupt_persistent_runner(**_kwargs) -> None:
    """Interrupt persistent runner."""
    raise KeyboardInterrupt
