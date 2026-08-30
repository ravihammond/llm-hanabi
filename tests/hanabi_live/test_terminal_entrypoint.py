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


def test_terminal_is_rejected_for_non_play_commands(capsys) -> None:
    from hanabi_live.entrypoint import main

    assert main(["replay", "--terminal"]) == 2
    assert "--terminal is only available for play" in capsys.readouterr().err


def test_play_help_describes_the_local_terminal(capsys) -> None:
    from hanabi_live.entrypoint import main

    with pytest.raises(SystemExit, match="0"):
        main(["play", "--help"])

    assert "--terminal" in capsys.readouterr().out


def test_implicit_play_help_describes_the_local_terminal(capsys) -> None:
    from hanabi_live.entrypoint import main

    with pytest.raises(SystemExit, match="0"):
        main(["--terminal", "--help"])

    assert "--terminal" in capsys.readouterr().out


def test_terminal_wraps_only_the_first_local_join_and_stops(
    monkeypatch,
) -> None:
    from hanabi_live.entrypoint import main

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

    assert main(["play", "--terminal", "--unified", "--num-players", "5"]) == 7

    launch = urlsplit(opened[1])
    assert launch.hostname == "127.0.0.1"
    assert launch.path.startswith("/launch/")
    assert opened[0] == public
    assert opened[2] == second_local
    assert webbrowser.open is original_open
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
