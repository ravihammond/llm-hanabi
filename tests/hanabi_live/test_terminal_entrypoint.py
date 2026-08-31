from __future__ import annotations

import socket
import subprocess
import webbrowser
from pathlib import Path
from urllib.parse import urlsplit

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_invocation_without_terminal_delegates_arguments_unchanged(
    monkeypatch,
) -> None:
    from hanabi_live.entrypoint import main

    arguments = ["play", "--unified", "--num-players", "5", "--seed", "3"]
    delegated: list[list[str]] = []

    def existing_cli(received) -> int:
        delegated.append(list(received))
        return 17

    monkeypatch.setattr("hanabi_live.entrypoint.cli.main", existing_cli)

    assert main(arguments) == 17
    assert delegated == [arguments]


def test_terminal_requires_browser(capsys) -> None:
    from hanabi_live.entrypoint import main

    assert main(["--terminal", "--no-browser", "--unified"]) == 2
    error = capsys.readouterr().err
    assert "--terminal cannot be used with --no-browser" in error


def test_terminal_is_accepted_by_implicit_play(capsys) -> None:
    from hanabi_live.entrypoint import main

    assert main(["--terminal", "--unified"]) == 2
    assert "--unified requires --num-players" in capsys.readouterr().err


@pytest.mark.parametrize(
    "roster",
    [
        ["--player1", "human", "--player2", "random"],
        ["--player1", "human.local", "--player2", "human.remote"],
    ],
)
def test_hsm_profiler_supports_non_unified_mixed_rosters(
    monkeypatch,
    roster: list[str],
) -> None:
    from hanabi_live.entrypoint import main

    delegated: list[list[str]] = []

    def existing_cli(arguments) -> int:
        delegated.append(list(arguments))
        return 19

    monkeypatch.setattr("hanabi_live.entrypoint.cli.main", existing_cli)

    assert main(["--hsm-profiler", *roster, "--seed", "3"]) == 19
    assert delegated == [[*roster, "--seed", "3"]]


def test_hsm_profiler_coexists_with_repeated_terminal_flags(monkeypatch) -> None:
    from hanabi_live.entrypoint import main

    delegated: list[list[str]] = []
    monkeypatch.setattr(
        "hanabi_live.entrypoint.cli.main",
        lambda arguments: delegated.append(list(arguments)) or 0,
    )

    assert (
        main(
            ["play", "--terminal", "--hsm-profiler", "--hsm-profiler"],
        )
        == 0
    )
    assert delegated == [["play"]]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--hsm-profiler", "--no-browser"], "cannot be used with --no-browser"),
        (["replay", "--hsm-profiler"], "only available for play"),
    ],
)
def test_hsm_profiler_rejects_unsupported_cli_contexts(
    arguments: list[str],
    message: str,
    capsys,
) -> None:
    from hanabi_live.entrypoint import main

    assert main(arguments) == 2
    assert message in capsys.readouterr().err


def test_hsm_profiler_restores_control_client_after_failure(monkeypatch) -> None:
    from hanabi_live import cli
    from hanabi_live.entrypoint import main

    original_control_client = cli.ResearchControlClient
    installed_factories: list[object] = []

    def failing_cli(_arguments) -> int:
        installed_factories.append(cli.ResearchControlClient)
        raise RuntimeError("failed")

    monkeypatch.setattr("hanabi_live.entrypoint.cli.main", failing_cli)

    with pytest.raises(RuntimeError, match="failed"):
        main(["play", "--hsm-profiler"])

    assert installed_factories[0] is not original_control_client
    assert cli.ResearchControlClient is original_control_client


def test_terminal_is_rejected_for_non_play_commands(capsys) -> None:
    from hanabi_live.entrypoint import main

    assert main(["replay", "--terminal"]) == 2
    assert "--terminal is only available for play" in capsys.readouterr().err


def test_play_help_describes_the_local_terminal(capsys) -> None:
    from hanabi_live.entrypoint import main

    with pytest.raises(SystemExit, match="0"):
        main(["play", "--help"])

    assert "--terminal" in capsys.readouterr().out


def test_play_help_describes_hsm_profiler(capsys) -> None:
    from hanabi_live.entrypoint import main

    with pytest.raises(SystemExit, match="0"):
        main(["play", "--help"])

    assert "--hsm-profiler" in capsys.readouterr().out


def test_implicit_play_help_describes_the_local_terminal(capsys) -> None:
    from hanabi_live.entrypoint import main

    with pytest.raises(SystemExit, match="0"):
        main(["--terminal", "--help"])

    assert "--terminal" in capsys.readouterr().out


@pytest.mark.parametrize("wrapper_flag", ["--terminal", "--hsm-profiler"])
def test_terminal_wraps_only_the_first_local_join_and_stops(
    monkeypatch,
    wrapper_flag: str,
) -> None:
    from hanabi_live import cli
    from hanabi_live.entrypoint import main

    original_control_client = cli.ResearchControlClient
    local = "http://127.0.0.1:1212/join/alice"
    second_local = "http://127.0.0.1:1212/join/bob"
    public = "https://example.trycloudflare.com/join/remote"
    opened: list[str] = []

    def existing_cli(arguments) -> int:
        assert list(arguments) == ["play", "--unified", "--num-players", "5"]
        webbrowser.open(public)
        webbrowser.open(local)
        webbrowser.open(second_local)
        return 7

    monkeypatch.setattr("hanabi_live.entrypoint.cli.main", existing_cli)

    def original_open(url: str) -> None:
        opened.append(url)

    monkeypatch.setattr(webbrowser, "open", original_open)

    assert main(["play", wrapper_flag, "--unified", "--num-players", "5"]) == 7

    launch = urlsplit(opened[1])
    assert launch.hostname == "127.0.0.1"
    assert launch.path.startswith("/launch/")
    assert opened[0] == public
    assert opened[2] == second_local
    assert webbrowser.open is original_open
    assert cli.ResearchControlClient is original_control_client
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", launch.port), timeout=0.2)


@pytest.mark.parametrize(
    "failure",
    [RuntimeError("failed"), KeyboardInterrupt()],
)
def test_terminal_restores_browser_adapter_after_cli_failure(
    monkeypatch,
    failure: BaseException,
) -> None:
    from hanabi_live.entrypoint import main

    local = "http://127.0.0.1:1212/join/alice"
    opened: list[str] = []

    def original_open(url: str) -> None:
        opened.append(url)

    def failing_cli(arguments) -> int:
        webbrowser.open(local)
        raise failure

    monkeypatch.setattr("hanabi_live.entrypoint.cli.main", failing_cli)
    monkeypatch.setattr(webbrowser, "open", original_open)

    with pytest.raises(type(failure)):
        main(["play", "--terminal"])

    assert webbrowser.open is original_open
    launch = urlsplit(opened[0])
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", launch.port), timeout=0.2)


def test_installed_play_command_exposes_terminal_help() -> None:
    completed = subprocess.run(
        ["uv", "run", "hanabi-live", "play", "--help"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "--terminal" in completed.stdout
    assert "--hsm-profiler" in completed.stdout
