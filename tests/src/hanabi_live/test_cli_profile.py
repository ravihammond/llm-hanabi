"""CLI profiling and external resource cleanup regression tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from hanabi_live import cli
from tests.src.hanabi_live.cli_profile_test_support import (
    FailingCreationClient,
    ProfileControlServer,
    ProfileStack,
    install_profile_docker,
    profile_config,
    unused_control_port,
)


def test_profile_runs_real_startup_to_bot_readiness_and_prints_one_report(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Exercise actual process startup, HTTP readiness, and one complete timing report.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the profile runs real startup to bot readiness and prints one report scenario
    # and check its observable outcome.
    config_path = profile_config(tmp_path, ["human", "random"])
    marker, _log = install_profile_docker(tmp_path, monkeypatch)
    with ProfileControlServer(marker, expect_random_bot=True) as server:
        exit_code = cli.main(
            [
                "profile",
                "--config",
                str(config_path),
                "--control-port",
                str(server.port),
                "--replay-dir",
                str(tmp_path / "replays"),
            ]
        )

    assert server.started.is_set()
    assert server.errors == []
    assert exit_code == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out.count("HANABI LIVE LIFECYCLE TIMING") == 1
    for phase in (
        "config.load",
        "config.resolve",
        "stack.preflight",
        "stack.inspect_existing",
        "stack.compose_up",
        "stack.wait_control_api",
        "session.create",
        "bot.roster_player_1.start_process",
        "bot.roster_player_1.wait_ready",
        "bot.roster_player_1.start_game",
        "shutdown.bot.roster_player_1",
        "shutdown.stack",
    ):
        assert phase in captured.out
    assert "Result: OK" in captured.out
    assert "OPERATIONALLY READY" in captured.out
    assert "Configuration\n" not in captured.out


def test_profile_does_not_repeat_stack_cleanup_after_play_cleanup_started(
    monkeypatch, capsys
) -> None:
    """Leave cleanup with the normal play lifecycle after it has already started.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    stack = ProfileStack()

    def fail_after_play_cleanup(args) -> None:
        """Finish the play-owned cleanup before surfacing a bot startup failure.

        Args:
            args: Positional values forwarded by the caller.
        """
        # Preserve the fail after play cleanup behavior used by this scenario.
        args._profile_cleanup_started = True
        with cli.timing.span("shutdown.stack"):
            stack.stop()
        raise RuntimeError("bot startup failed")

    monkeypatch.setattr(cli, "_build_stack", lambda _args: stack)
    monkeypatch.setattr(cli, "_run_play", fail_after_play_cleanup)

    exit_code = cli.main(["profile", "--config", "profile.yaml"])

    assert exit_code == 1
    assert stack.stop_calls == 1  # Normal play cleanup is the sole cleanup owner.
    captured = capsys.readouterr()
    assert captured.err == ""
    assert (
        sum(line.startswith("shutdown.stack ") for line in captured.out.splitlines())
        == 1
    )


def test_profile_does_not_repeat_stack_cleanup_after_stack_owned_start_failure(
    monkeypatch,
) -> None:
    """Avoid acquiring cleanup ownership when stack startup already failed.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the profile does not repeat stack cleanup after stack owned start failure
    # scenario and check its observable outcome.
    stack = ProfileStack()

    def fail_during_stack_start(args) -> None:
        """Fail before the CLI acquires ownership of the external stack.

        Args:
            args: Positional values forwarded by the caller.
        """
        # Preserve the fail during stack start behavior used by this scenario.
        assert not args._stack_started
        raise RuntimeError("compose up failed")

    monkeypatch.setattr(cli, "_build_stack", lambda _args: stack)
    monkeypatch.setattr(cli, "_run_play", fail_during_stack_start)

    assert cli.main(["profile", "--config", "profile.yaml"]) == 1
    assert stack.stop_calls == 0


def test_profile_records_session_creation_failure_cleanup_owner(monkeypatch) -> None:
    """Record play cleanup ownership when Single Game creation fails.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the profile records session creation failure cleanup owner scenario and check
    # its observable outcome.
    stack = ProfileStack()
    args = cli.argparse.Namespace(
        control_port=8081,
        profile=True,
        _stack_started=False,
        _profile_cleanup_started=False,
    )
    monkeypatch.setattr(cli, "ResearchControlClient", FailingCreationClient)

    with pytest.raises(RuntimeError, match="create failed"):
        cli._start_stack_and_create_single_game(args, {}, stack=stack)

    assert args._stack_started
    assert args._profile_cleanup_started
    assert stack.stop_calls == 1


def test_pregame_creation_failure_stops_the_started_stack(monkeypatch) -> None:
    """Stop the owned stack when Pregame Table creation fails.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the pregame creation failure stops the started stack scenario and check its
    # observable outcome.
    stack = ProfileStack()
    args = cli.argparse.Namespace(control_port=8081, profile=False)
    monkeypatch.setattr(cli, "ResearchControlClient", FailingCreationClient)

    with pytest.raises(RuntimeError, match="create table failed"):
        cli._start_stack_and_create_pregame_table(args, {}, stack=stack)

    assert stack.stop_calls == 1


def test_profile_compose_failure_prints_one_partial_report_and_cleans_up_once(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Report Compose failure once and retain the existing stack cleanup owner.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the profile compose failure prints one partial report and cleans up once
    # scenario and check its observable outcome.
    config_path = profile_config(tmp_path, ["human", "human"])
    _marker, docker_log = install_profile_docker(
        tmp_path, monkeypatch, failure="compose"
    )
    control_port = unused_control_port()

    exit_code = cli.main(
        [
            "profile",
            "--config",
            str(config_path),
            "--control-port",
            str(control_port),
        ]
    )

    assert exit_code == 1
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out.count("HANABI LIVE LIFECYCLE TIMING") == 1
    assert "Result: FAILED" in captured.out
    assert "Failure phase: stack.compose_up" in captured.out
    assert (
        "Error: Docker Compose startup failed: simulated compose failure"
        in captured.out
    )
    assert (
        "OPERATIONALLY READY                              NOT REACHED" in captured.out
    )
    assert "shutdown.stack " not in captured.out
    assert "stack.compose_down" in captured.out
    assert "process.exit" in captured.out
    docker_commands = docker_log.read_text(encoding="utf-8").splitlines()
    assert sum(" down " in f" {command} " for command in docker_commands) == 1


def test_profile_tunnel_failure_keeps_stack_cleanup_inside_the_report(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Include tunnel failure and its stack cleanup in one lifecycle report.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the profile tunnel failure keeps stack cleanup inside the report scenario and
    # check its observable outcome.
    config_path = profile_config(tmp_path, ["human", {"human": "remote"}])
    marker, docker_log = install_profile_docker(tmp_path, monkeypatch, failure="tunnel")
    with ProfileControlServer(marker, expect_random_bot=False) as server:
        exit_code = cli.main(
            [
                "profile",
                "--config",
                str(config_path),
                "--control-port",
                str(server.port),
            ]
        )

    assert exit_code == 1
    captured = capsys.readouterr()
    assert captured.err == ""
    assert "Failure phase: tunnel.start" in captured.out
    assert "shutdown.stack " not in captured.out
    assert "stack.compose_down" in captured.out
    docker_commands = docker_log.read_text(encoding="utf-8").splitlines()
    assert sum(" down " in f" {command} " for command in docker_commands) == 1
