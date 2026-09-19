from __future__ import annotations

import json
from pathlib import Path


from hanabi_live.control_api import CreatedSingleGame

from hanabi_live import cli
from hanabi_live.layout import SeededInitialLayout

from functools import partial
from tests.src.hanabi_live.cli_random_test_support import (
    RecordingStack,
    isolated_live_cli as isolated_live_cli,
    install_random_game,
)


_MODEL_ONLY_CONFIG = """
mode: single_game
game:
  seed: 303
players:
  - model: /models/a
  - model: /models/b
"""

_HUMAN_RANDOM_CONFIG = """
mode: single_game
game:
  seed: 400
  game_index: 7
players:
  - human
  - random
"""


def test_play_does_not_start_tunnel_for_bot_only_single_game(
    tmp_path, monkeypatch, capsys
) -> None:
    """Play does not start tunnel for bot only single game.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the play does not start tunnel for bot only single game scenario and check
    # its observable outcome.
    stack_stops: list[str] = []
    config_path = tmp_path / "play.yaml"
    config_path.write_text(_MODEL_ONLY_CONFIG.strip())

    def fake_layout(seed: int, *, num_players: int):
        """Fake layout.

        Args:
            seed: Scenario value for seed.
            num_players: Scenario value for num players.

        Returns:
            The value expected by this scenario's caller.
        """
        # Supply the deterministic response expected at this test boundary.
        return SeededInitialLayout(
            deck_order=[(0, 0)] * 3 + [(0, 1)] * 2,
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    class FakeClient:
        def __init__(self, *, base_url: str, admin_token: str):
            """Accept the external boundary constructor arguments.

            Args:
                base_url: Scenario value for base url.
                admin_token: Scenario value for admin token.
            """
            # Supply the deterministic response expected at this test boundary.
            return None

        def create_single_game(self, payload: dict) -> object:
            """Create single game.

            Args:
                payload: Scenario payload supplied to the boundary.

            Returns:
                The value expected by this scenario's caller.
            """
            # Supply the deterministic response expected at this test boundary.
            return CreatedSingleGame(
                game_id="single_game_303",
                mode="single_game",
                game_seed=303,
                layout_source="payload",
                seat_order=[1, 0],
                join_links={},
            )

    class UnexpectedTunnel:
        def __init__(self, **_kwargs):
            """Accept the external boundary constructor arguments.

            Args:
                _kwargs: Scenario value for kwargs.
            """
            # Reproduce the boundary failure that the caller must handle.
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
        """Fake live slice.

        Args:
            created_game: Scenario value for created game.
            payload: Scenario payload supplied to the boundary.
            replay_dir: Scenario value for replay dir.
            control_client: Scenario value for control client.
            timeout_seconds: Scenario value for timeout seconds.
            bot_action_delay_seconds: Scenario value for bot action delay seconds.

        Returns:
            The value expected by this scenario's caller.
        """
        # Supply the deterministic response expected at this test boundary.
        return tmp_path / "replay.json"

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr(cli, "DockerComposeStack", partial(RecordingStack, stack_stops))
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli, "CloudflareQuickTunnel", UnexpectedTunnel)
    monkeypatch.setattr(cli, "run_persistent_single_game", fake_live_slice)

    exit_code = cli.main(["play", "--config", str(config_path), "--no-browser"])

    assert exit_code == 0
    assert stack_stops == ["stop"]
    output = capsys.readouterr().out
    assert "Create single game" in output
    assert "single_game_303" in output
    assert "join roster_player" not in output


def test_play_runs_random_bot_and_writes_replay_without_hsm_modules(
    tmp_path: Path, monkeypatch, capsys, isolated_live_cli
) -> None:
    """Play runs random bot and writes replay without hsm modules.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
        isolated_live_cli: Scenario value for isolated live cli.
    """
    # Exercise the play runs random bot and writes replay without hsm modules scenario and
    # check its observable outcome.
    live_cli = isolated_live_cli

    stack_stops: list[str] = []
    config_path = tmp_path / "single_game_local_random_bot.yaml"
    replay_dir = tmp_path / "replays"
    config_path.write_text(_HUMAN_RANDOM_CONFIG.strip())

    install_random_game(monkeypatch, live_cli, stack_stops)

    exit_code = live_cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--replay-dir",
            str(replay_dir),
            "--no-browser",
            "--bot-action-delay",
            "0",
        ]
    )

    assert exit_code == 130
    assert stack_stops == ["stop"]
    output = capsys.readouterr().out
    assert "  join Local Human: http://127.0.0.1:8081/join/local-human" in output
    assert "replay written:" in output

    replay_paths = list(replay_dir.glob("*.json"))
    assert len(replay_paths) == 1
    replay = json.loads(replay_paths[0].read_text())
    assert_random_replay(replay)


def assert_random_replay(replay: dict) -> None:
    """Verify the persisted random-bot attempt against its known seeded history.

    Args:
        replay: Scenario value for replay.
    """
    # Preserve the assert random replay behavior used by this scenario.
    assert replay["game_id"] == "single_game_407_game_0007_attempt_0001"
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
            "controller_roster_player_id": "roster_player_1",
            "type": "bot",
            "runtime": {"kind": "random"},
        },
        {
            "seat_id": "seat_1",
            "roster_player_id": "roster_player_0",
            "controller_roster_player_id": "roster_player_0",
            "type": "human",
            "runtime": {"kind": "human", "location": "local"},
        },
    ]
    assert replay["actions"] == [{"turn_index": 0, "type": 0, "target": 0, "value": 0}]
    assert replay["final_score"] == 1
    assert replay["terminal_reason"] == "normal"
