from __future__ import annotations

import json
from pathlib import Path

import pytest

from hanabi_live.control_api import CreatedSingleGame

from hanabi_live import cli
from hanabi_live.layout import SeededInitialLayout


def test_unified_command_synthesizes_a_five_seat_manual_game(
    tmp_path: Path, monkeypatch
) -> None:
    """Unified command synthesizes a five seat manual game.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the unified command synthesizes a five seat manual game scenario and check
    # its observable outcome.
    artifact_path = tmp_path / "unified.json"

    monkeypatch.setattr(
        cli,
        "resolve_seeded_initial_layout",
        lambda _seed, *, num_players: SeededInitialLayout(
            deck_order=[],
            seat_order=list(range(num_players)),
            roster_player_to_seat_id={
                seat: f"seat_{seat}" for seat in range(num_players)
            },
        ),
    )

    exit_code = cli.main(
        [
            "--unified",
            "--num-players",
            "5",
            "--write-artifact",
            str(artifact_path),
            "--no-start-stack",
        ]
    )

    assert exit_code == 0
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert_five_local_human_seats(payload)


def test_unified_command_marks_the_session_and_includes_felix_for_six_players(
    tmp_path: Path, monkeypatch
) -> None:
    """Unified command marks the session and includes felix for six players.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the unified command marks the session and includes felix for six players
    # scenario and check its observable outcome.
    artifact_path = tmp_path / "unified-six.json"
    monkeypatch.setattr(
        cli,
        "resolve_seeded_initial_layout",
        lambda _seed, *, num_players: SeededInitialLayout(
            deck_order=[],
            seat_order=list(range(num_players)),
            roster_player_to_seat_id={
                seat: f"seat_{seat}" for seat in range(num_players)
            },
        ),
    )

    assert (
        cli.main(
            [
                "--unified",
                "--num-players",
                "6",
                "--write-artifact",
                str(artifact_path),
                "--no-start-stack",
            ]
        )
        == 0
    )

    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert payload["unified"] is True
    assert payload["game"]["seat_display_names"] == [
        "Alice",
        "Bob",
        "Cathy",
        "Donald",
        "Emily",
        "Felix",
    ]


def test_unified_command_opens_only_the_unified_browser_link(
    tmp_path: Path, monkeypatch
) -> None:
    """Unified command opens only the unified browser link.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the unified command opens only the unified browser link scenario and check
    # its observable outcome.
    opened_urls: list[str] = []
    stack_stops: list[str] = []

    monkeypatch.setattr(
        cli,
        "resolve_seeded_initial_layout",
        lambda _seed, *, num_players: SeededInitialLayout(
            deck_order=[],
            seat_order=list(range(num_players)),
            roster_player_to_seat_id={
                seat: f"seat_{seat}" for seat in range(num_players)
            },
        ),
    )

    class FakeStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, compose_file, control_port):
            """Accept the external boundary constructor arguments.

            Args:
                compose_file: Scenario value for compose file.
                control_port: Scenario value for control port.
            """
            # Keep the scenario state on this double for later observations.
            assert compose_file == Path("docker-compose.hanabi-live.yml")
            assert control_port == 8081

        def start(self) -> None:
            """Record external service startup."""
            # Preserve the start behavior used by this scenario.
            pass

        def stop(self, **_kwargs: object) -> None:
            """Record external service shutdown.

            Args:
                _kwargs: Scenario value for kwargs.
            """
            # Preserve the stop behavior used by this scenario.
            stack_stops.append("stop")

    class FakeClient:
        def __init__(self, *, base_url: str, admin_token: str):
            """Accept the external boundary constructor arguments.

            Args:
                base_url: Scenario value for base url.
                admin_token: Scenario value for admin token.
            """
            # Keep the scenario state on this double for later observations.
            assert base_url == "http://127.0.0.1:8081"
            assert admin_token

        def create_single_game(self, payload: dict) -> object:
            """Create single game.

            Args:
                payload: Scenario payload supplied to the boundary.

            Returns:
                The value expected by this scenario's caller.
            """
            # Preserve the create single game behavior used by this scenario.
            assert payload["unified"] is True
            return CreatedSingleGame(
                game_id="single_game_unified",
                mode="single_game",
                game_seed=payload["game"]["game_seed"],
                layout_source="payload",
                seat_order=[0, 1],
                join_links={},
                unified_join_link="http://127.0.0.1:1212/join/unified",
                capabilities=("unified_manual_v1",),
            )

    monkeypatch.setattr(cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")
    monkeypatch.setattr(cli, "run_persistent_single_game", lambda **_kwargs: None)
    monkeypatch.setattr(cli.webbrowser, "open", opened_urls.append)

    assert cli.main(["--unified", "--num-players", "2"]) == 0

    assert opened_urls == ["http://127.0.0.1:1212/join/unified"]
    assert stack_stops == ["stop"]


def test_unified_command_fails_closed_before_opening_browser(
    monkeypatch, capsys
) -> None:
    """Unified command fails closed before opening browser.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the unified command fails closed before opening browser scenario and check
    # its observable outcome.
    opened_urls: list[str] = []
    stack_stops: list[str] = []
    monkeypatch.setattr(
        cli,
        "resolve_seeded_initial_layout",
        lambda _seed, *, num_players: SeededInitialLayout(
            deck_order=[],
            seat_order=list(range(num_players)),
            roster_player_to_seat_id={
                seat: f"seat_{seat}" for seat in range(num_players)
            },
        ),
    )

    class FakeStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, compose_file, control_port):
            """Accept the external boundary constructor arguments.

            Args:
                compose_file: Scenario value for compose file.
                control_port: Scenario value for control port.
            """
            # Keep the scenario state on this double for later observations.
            pass

        def start(self) -> None:
            """Record external service startup."""
            # Preserve the start behavior used by this scenario.
            pass

        def stop(self) -> None:
            """Record external service shutdown."""
            # Preserve the stop behavior used by this scenario.
            stack_stops.append("stop")

    class IncompatibleClient:
        def __init__(self, *, base_url: str, admin_token: str):
            """Accept the external boundary constructor arguments.

            Args:
                base_url: Scenario value for base url.
                admin_token: Scenario value for admin token.
            """
            # Keep the scenario state on this double for later observations.
            pass

        def create_single_game(self, payload: dict) -> object:
            """Create single game.

            Args:
                payload: Scenario payload supplied to the boundary.

            Returns:
                The value expected by this scenario's caller.
            """
            # Supply the deterministic response expected at this test boundary.
            return CreatedSingleGame(
                game_id="single_game_legacy",
                mode="single_game",
                game_seed=payload["game"]["game_seed"],
                layout_source="payload",
                seat_order=[0, 1],
                join_links={"roster_player_0": "http://127.0.0.1:1212/join/alice"},
            )

    monkeypatch.setattr(cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", IncompatibleClient)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")
    monkeypatch.setattr(cli, "run_persistent_single_game", lambda **_kwargs: None)
    monkeypatch.setattr(cli.webbrowser, "open", opened_urls.append)

    assert cli.main(["--unified", "--num-players", "2"]) == 1
    assert opened_urls == []
    assert stack_stops == ["stop"]
    error_output = capsys.readouterr().err
    assert "running Hanabi.live image or protocol is stale" in error_output
    assert "Saved Replay" not in error_output


def test_top_level_help_discovers_the_unified_command(capsys) -> None:
    """Top level help discovers the unified command.

    Args:
        capsys: Fixture capturing the command output.
    """
    # Exercise the top level help discovers the unified command scenario and check its
    # observable outcome.
    with pytest.raises(SystemExit) as help_exit:
        cli.main(["--help"])

    assert help_exit.value.code == 0
    help_output = capsys.readouterr().out
    assert "hanabi-live --unified --num-players 5" in help_output


@pytest.mark.parametrize(
    "override",
    [
        ["--config", "custom.yaml"],
        ["--player1", "random"],
        ["--set", "players.0=random"],
        ["--mode", "pregame_table"],
    ],
)
def test_unified_command_rejects_configuration_and_roster_overrides(
    override: list[str], capsys
) -> None:
    """Unified command rejects configuration and roster overrides.

    Args:
        override: Scenario value for override.
        capsys: Fixture capturing the command output.
    """
    # Exercise the unified command rejects configuration and roster overrides scenario and
    # check its observable outcome.
    exit_code = cli.main(["--unified", "--num-players", "5", *override])

    assert exit_code == 2
    assert (
        "--unified constructs its game without configuration overrides"
        in capsys.readouterr().err
    )


def assert_five_local_human_seats(payload: dict) -> None:
    """Validate the synthesized all-human roster and its fixed physical seat names.

    Args:
        payload: Scenario payload supplied to the boundary.
    """
    # Preserve the assert five local human seats behavior used by this scenario.
    assert payload["mode"] == "single_game"
    assert payload["game"]["identity_display"] == "seat_names"
    assert payload["game"]["seat_display_names"] == [
        "Alice",
        "Bob",
        "Cathy",
        "Donald",
        "Emily",
    ]
    assert [player["type"] for player in payload["roster_players"]] == [
        "human",
        "human",
        "human",
        "human",
        "human",
    ]
    assert [player["required_seat"] for player in payload["roster_players"]] == [
        0,
        1,
        2,
        3,
        4,
    ]
    assert [player["runtime"] for player in payload["roster_players"]] == [
        {"kind": "human", "location": "local"}
    ] * 5
