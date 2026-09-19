from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import pytest
import yaml

from hanabi_live import timing
from hanabi_live import willflame as willflame_module
from hanabi_live.bot_protocol import BotFailureError
from hanabi_live.compose_progress import ComposeProgressEvent
from hanabi_live.control_api import CreatedBotJoinSession
from hanabi_live.willflame import (
    DockerComposeWillflameRuntime,
    WillflameRuntimeSpec,
)


def _join_session(
    roster_player_id: str = "roster_player_1",
    join_credential: str = "bot-token",
    server_url: str = "http://127.0.0.1:1212",
) -> CreatedBotJoinSession:
    """Exercise join session at the test boundary.

    Args:
        roster_player_id: Scenario value for roster player id.
        join_credential: Scenario value for join credential.
        server_url: Scenario value for server url.

    Returns:
        The value expected by this scenario's caller.
    """
    # Supply the deterministic response expected at this test boundary.
    return CreatedBotJoinSession(
        game_id="single_game_102",
        roster_player_id=roster_player_id,
        join_credential=join_credential,
        server_url=server_url,
        our_player_index=0,
    )


def _as_compose_runner(
    command_runner: willflame_module.CommandRunner,
) -> willflame_module.ComposeRunner:
    """Exercise as compose runner at the test boundary.

    Args:
        command_runner: Scenario value for command runner.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the as compose runner behavior used by this scenario.
    def run(command: list[str], *, on_event) -> subprocess.CompletedProcess:
        """Exercise run at the test boundary.

        Args:
            command: Command supplied by the production runner.
            on_event: Callback receiving the simulated progress event.

        Returns:
            The value expected by this scenario's caller.
        """
        # Supply the deterministic response expected at this test boundary.
        return command_runner(command)

    return run


def test_native_willflame_runtime_is_removed() -> None:
    """Verify native willflame runtime is removed using the scenario doubles.
    """
    # Exercise the native willflame runtime is removed scenario and check its observable
    # outcome.
    assert not hasattr(willflame_module, "NativeWillflameRuntime")


def test_default_willflame_command_runner_captures_compose_output(monkeypatch) -> None:
    """Verify default willflame command runner captures compose output using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the default willflame command runner captures compose output scenario and
    # check its observable outcome.
    calls: list[dict] = []

    def fake_run(command, **kwargs):
        """Exercise fake run at the test boundary.

        Args:
            command: Command supplied by the production runner.
            kwargs: Keyword values forwarded by the caller.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fake run behavior used by this scenario.
        calls.append({"command": command, **kwargs})
        return subprocess.CompletedProcess(command, 0, stdout="compose progress\n")

    monkeypatch.setattr(willflame_module.subprocess, "run", fake_run)

    completed = DockerComposeWillflameRuntime(
        compose_file=Path("compose.yml")
    ).command_runner(["docker", "compose", "up"])

    assert completed.returncode == 0
    assert calls == [
        {
            "command": ["docker", "compose", "up"],
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
        }
    ]


def test_compose_willflame_runtime_writes_session_override_and_starts_services(
    tmp_path: Path,
) -> None:
    """Verify compose willflame runtime writes session override and starts services using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the compose willflame runtime writes session override and starts services
    # scenario and check its observable outcome.
    base_compose = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    base_compose.write_text("services: {}\n", encoding="utf-8")
    env_file.write_text("HANABI_LIVE_PORT=1212\n", encoding="utf-8")
    quiet_calls: list[list[str]] = []
    compose_calls: list[list[str]] = []

    def run_compose(command, *, on_event) -> subprocess.CompletedProcess:
        """Exercise run compose at the test boundary.

        Args:
            command: Command supplied by the production runner.
            on_event: Callback receiving the simulated progress event.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run compose behavior used by this scenario.
        compose_calls.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    runtime = DockerComposeWillflameRuntime(
        compose_file=base_compose,
        env_file=env_file,
        override_dir=tmp_path,
        command_runner=lambda command: quiet_calls.append(command)
        or subprocess.CompletedProcess(command, 0, "", ""),
        compose_runner=run_compose,
    )

    _compose_willflame_runtime_writes_session_override_and_starts_services_expected_outcome_1(runtime)

    override_files = sorted(tmp_path.glob("willflame-*.compose.yml"))
    assert len(override_files) == 1
    override = yaml.safe_load(override_files[0].read_text(encoding="utf-8"))
    assert sorted(override["services"]) == [
        "willflame-roster-player-1",
        "willflame-roster-player-2",
    ]
    first = override["services"]["willflame-roster-player-1"]
    assert first["profiles"] == []
    assert first["extends"] == {
        "file": str(base_compose.resolve()),
        "service": "willflame-runtime",
    }
    assert first["command"] == [
        "server_url=http://hanabi-live-server",
        "join_credential=token-1",
        "convention=HGroup",
        "level=1",
    ]
    second = override["services"]["willflame-roster-player-2"]
    assert second["profiles"] == []
    assert second["command"] == [
        "server_url=http://hanabi-live-server",
        "join_credential=token-2",
        "convention=RefSieve",
    ]
    assert quiet_calls == []
    _compose_willflame_runtime_writes_session_override_and_starts_services_expected_outcome(base_compose, compose_calls, env_file, override_files)


def test_compose_willflame_runtime_reports_streamed_resource_timing(
    tmp_path: Path, monkeypatch
) -> None:
    """Verify compose willflame runtime reports streamed resource timing using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the compose willflame runtime reports streamed resource timing scenario and
    # check its observable outcome.
    base_compose = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    base_compose.write_text("services: {}\n", encoding="utf-8")
    env_file.write_text("HANABI_LIVE_PORT=1212\n", encoding="utf-8")
    clock_values = _compose_willflame_runtime_reports_streamed_resource_timing_clock_values()
    monkeypatch.setattr(time, "perf_counter_ns", lambda: next(clock_values))
    progress = _compose_willflame_runtime_reports_streamed_resource_timing_progress()

    def run_compose(command, *, on_event) -> subprocess.CompletedProcess:
        """Exercise run compose at the test boundary.

        Args:
            command: Command supplied by the production runner.
            on_event: Callback receiving the simulated progress event.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run compose behavior used by this scenario.
        for resource_id, status, text, observed_ns in progress:
            on_event(
                ComposeProgressEvent(
                    resource_id=resource_id,
                    status=status,
                    text=text,
                    observed_ns=observed_ns,
                )
            )
        return subprocess.CompletedProcess(command, 0, "", "")

    runtime = DockerComposeWillflameRuntime(
        compose_file=base_compose,
        env_file=env_file,
        override_dir=tmp_path,
        command_runner=lambda command: subprocess.CompletedProcess(command, 0, "", ""),
        compose_runner=run_compose,
    )
    specs = _compose_willflame_runtime_reports_streamed_resource_timing_specs()

    timing.enable()
    try:
        runtime.start(specs)
        timing.mark("operational_ready")
        timing.mark("process.exit")
        report = timing.render()
    finally:
        timing.disable()

    expected_details = _compose_willflame_runtime_reports_streamed_resource_timing_expected_details()
    detail_rows = _compose_willflame_runtime_reports_streamed_resource_timing_detail_rows(expected_details, report)
    assert detail_rows == expected_details
    player_1_start = _compose_willflame_runtime_reports_streamed_resource_timing_player_1_start(report)
    player_2_start = _compose_willflame_runtime_reports_streamed_resource_timing_player_2_start(report)
    server_wait = _compose_willflame_runtime_reports_streamed_resource_timing_server_wait(report)
    _compose_willflame_runtime_reports_streamed_resource_timing_expected_outcome(server_wait)
    _compose_willflame_runtime_reports_streamed_resource_timing_expected_outcome_11(player_1_start)
    _compose_willflame_runtime_reports_streamed_resource_timing_expected_outcome_12(player_2_start)
    assert "project-untracked" not in report
    _compose_willflame_runtime_reports_streamed_resource_timing_expected_outcome_13(report)


def test_compose_willflame_runtime_streams_shutdown_resource_timing(
    tmp_path: Path,
) -> None:
    """Verify compose willflame runtime streams shutdown resource timing using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the compose willflame runtime streams shutdown resource timing scenario and
    # check its observable outcome.
    base_compose = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    base_compose.write_text("services: {}\n", encoding="utf-8")
    env_file.write_text("HANABI_LIVE_PORT=1212\n", encoding="utf-8")
    compose_calls: list[list[str]] = []

    def run_compose(command, *, on_event) -> subprocess.CompletedProcess:
        """Exercise run compose at the test boundary.

        Args:
            command: Command supplied by the production runner.
            on_event: Callback receiving the simulated progress event.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run compose behavior used by this scenario.
        compose_calls.append(command)
        if "stop" in command:
            progress = [('Container project-willflame-roster-player-1-1', 'Working', 'Stopping'), ('Container project-willflame-roster-player-2-1', 'Working', 'Stopping'), ('Container project-untracked-1', 'Working', 'Stopping'), ('Container project-willflame-roster-player-1-1', 'Done', 'Stopped'), ('Container project-willflame-roster-player-2-1', 'Warning', 'stop warning')]
        elif "rm" in command:
            progress = [('Container project-willflame-roster-player-1-1', 'Working', 'Removing'), ('Container project-willflame-roster-player-2-1', 'Working', 'Removing'), ('Container project-willflame-roster-player-1-1', 'Done', 'Removed'), ('Container project-willflame-roster-player-2-1', 'Done', 'Removed')]
        else:
            progress = []
        for resource_id, status, text in progress:
            on_event(
                ComposeProgressEvent(
                    resource_id=resource_id,
                    status=status,
                    text=text,
                    observed_ns=time.perf_counter_ns(),
                )
            )
        return subprocess.CompletedProcess(command, 0, "compose output\n", "")

    runtime = DockerComposeWillflameRuntime(compose_file=base_compose, env_file=env_file, override_dir=tmp_path, command_runner=lambda command: (_ for _ in ()).throw(AssertionError(f'unexpected quiet command: {command}')), compose_runner=run_compose)
    specs = _compose_willflame_runtime_streams_shutdown_resource_timing_specs()

    timing.enable()
    try:
        runtime.start(specs)
        timing.mark("operational_ready")
        runtime.shutdown()
        timing.mark("process.exit")
        report = timing.render()
    finally:
        timing.disable()

    override_file = sorted(tmp_path.glob("willflame-*.compose.yml"))[0]
    progress_prefix = _compose_willflame_runtime_streams_shutdown_resource_timing_progress_prefix(base_compose, env_file, override_file)
    services = _compose_willflame_runtime_streams_shutdown_resource_timing_services()
    _compose_willflame_runtime_streams_shutdown_resource_timing_expected_outcome(compose_calls, progress_prefix, services)
    expected_shutdown_rows = _compose_willflame_runtime_streams_shutdown_resource_timing_expected_shutdown_rows()
    teardown_section = report.split("TEARDOWN", 1)[1].split("process.exit", 1)[0]
    for row_name in expected_shutdown_rows:
        assert row_name in teardown_section
    assert "project-untracked" not in report


def test_compose_willflame_runtime_preserves_stack_environment(
    tmp_path: Path, monkeypatch
) -> None:
    """Verify compose willflame runtime preserves stack environment using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the compose willflame runtime preserves stack environment scenario and check
    # its observable outcome.
    base_compose = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    base_compose.write_text("services: {}\n", encoding="utf-8")
    env_file.write_text("HANABI_LIVE_PORT=1212\n", encoding="utf-8")
    observed_tokens: list[str | None] = []

    def fake_runner(command: list[str]) -> subprocess.CompletedProcess:
        """Exercise fake runner at the test boundary.

        Args:
            command: Command supplied by the production runner.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fake runner behavior used by this scenario.
        observed_tokens.append(os.environ.get("HANABI_LIVE_ADMIN_TOKEN"))
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setenv("HANABI_LIVE_ADMIN_TOKEN", "stale-token")
    runtime = DockerComposeWillflameRuntime(
        compose_file=base_compose,
        env_file=env_file,
        override_dir=tmp_path,
        command_runner=fake_runner,
        compose_runner=_as_compose_runner(fake_runner),
        compose_environment={"HANABI_LIVE_ADMIN_TOKEN": "fresh-token"},
    )

    runtime.start(
        [
            WillflameRuntimeSpec(
                roster_player_id="roster_player_1",
                runtime={"kind": "willflame", "convention": "h-group", "level": 1},
                join_session=_join_session(),
            )
        ]
    )
    runtime.assert_healthy()
    runtime.shutdown()

    assert observed_tokens == [
        "fresh-token",
        "fresh-token",
        "fresh-token",
        "fresh-token",
    ]
    assert os.environ["HANABI_LIVE_ADMIN_TOKEN"] == "stale-token"


def test_compose_willflame_runtime_shutdown_is_idempotent(tmp_path: Path) -> None:
    """Verify compose willflame runtime shutdown is idempotent using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the compose willflame runtime shutdown is idempotent scenario and check its
    # observable outcome.
    base_compose = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    base_compose.write_text("services: {}\n", encoding="utf-8")
    env_file.write_text("HANABI_LIVE_PORT=1212\n", encoding="utf-8")
    calls: list[list[str]] = []

    runtime = DockerComposeWillflameRuntime(
        compose_file=base_compose,
        env_file=env_file,
        override_dir=tmp_path,
        command_runner=lambda command: calls.append(command)
        or subprocess.CompletedProcess(command, 0, "", ""),
        compose_runner=_as_compose_runner(
            lambda command: calls.append(command)
            or subprocess.CompletedProcess(command, 0, "", "")
        ),
    )
    runtime.start(
        [
            WillflameRuntimeSpec(
                roster_player_id="roster_player_1",
                runtime={"kind": "willflame", "convention": "h-group", "level": 1},
                join_session=_join_session(),
            )
        ]
    )

    runtime.shutdown()
    runtime.shutdown()

    assert len(calls) == 3
    assert calls[0][-3:] == ["up", "-d", "willflame-roster-player-1"]
    assert calls[1][-2:] == ["stop", "willflame-roster-player-1"]
    assert calls[2][-3:] == ["rm", "-f", "willflame-roster-player-1"]


def test_compose_willflame_runtime_attempts_removal_and_reports_shutdown_failures(
    tmp_path: Path,
) -> None:
    """Verify compose willflame runtime attempts removal and reports shutdown failures using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the compose willflame runtime attempts removal and reports shutdown failures
    # scenario and check its observable outcome.
    base_compose = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    base_compose.write_text("services: {}\n", encoding="utf-8")
    env_file.write_text("HANABI_LIVE_PORT=1212\n", encoding="utf-8")
    calls: list[list[str]] = []

    def run_compose(command, *, on_event) -> subprocess.CompletedProcess:
        """Exercise run compose at the test boundary.

        Args:
            command: Command supplied by the production runner.
            on_event: Callback receiving the simulated progress event.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run compose behavior used by this scenario.
        calls.append(command)
        if "stop" in command:
            return subprocess.CompletedProcess(command, 17, "stop output\n", "")
        if "rm" in command:
            return subprocess.CompletedProcess(command, 23, "rm output\n", "")
        return subprocess.CompletedProcess(command, 0, "", "")

    runtime = DockerComposeWillflameRuntime(
        compose_file=base_compose,
        env_file=env_file,
        override_dir=tmp_path,
        command_runner=lambda command: (_ for _ in ()).throw(
            AssertionError(f"unexpected quiet command: {command}")
        ),
        compose_runner=run_compose,
    )
    runtime.start(
        [
            WillflameRuntimeSpec(
                roster_player_id="roster_player_1",
                runtime={"kind": "willflame", "convention": "h-group", "level": 1},
                join_session=_join_session(),
            )
        ]
    )

    with pytest.raises(BotFailureError) as error:
        runtime.shutdown()

    stop_command, remove_command = calls[-2:]
    assert stop_command[-2:] == ["stop", "willflame-roster-player-1"]
    assert remove_command[-3:] == ["rm", "-f", "willflame-roster-player-1"]
    _compose_willflame_runtime_attempts_removal_and_reports_shutdown_failures_expected_outcome(error, remove_command, stop_command)


def test_compose_willflame_runtime_retries_after_failed_removal(
    tmp_path: Path,
) -> None:
    """Verify compose willflame runtime retries after failed removal using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the compose willflame runtime retries after failed removal scenario and check
    # its observable outcome.
    base_compose = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    base_compose.write_text("services: {}\n", encoding="utf-8")
    env_file.write_text("HANABI_LIVE_PORT=1212\n", encoding="utf-8")
    operations: list[str] = []
    remove_attempts = 0

    def run_compose(command, *, on_event) -> subprocess.CompletedProcess:
        """Exercise run compose at the test boundary.

        Args:
            command: Command supplied by the production runner.
            on_event: Callback receiving the simulated progress event.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run compose behavior used by this scenario.
        nonlocal remove_attempts
        operation = next(name for name in ("up", "stop", "rm") if name in command)
        operations.append(operation)
        if operation == "rm":
            remove_attempts += 1
            return subprocess.CompletedProcess(
                command,
                1 if remove_attempts == 1 else 0,
                "removal failed\n" if remove_attempts == 1 else "",
                "",
            )
        return subprocess.CompletedProcess(command, 0, "", "")

    runtime = DockerComposeWillflameRuntime(
        compose_file=base_compose,
        env_file=env_file,
        override_dir=tmp_path,
        compose_runner=run_compose,
    )
    runtime.start(
        [
            WillflameRuntimeSpec(
                roster_player_id="roster_player_1",
                runtime={"kind": "willflame", "convention": "h-group", "level": 1},
                join_session=_join_session(),
            )
        ]
    )

    with pytest.raises(BotFailureError):
        runtime.shutdown()
    runtime.shutdown()
    runtime.shutdown()

    assert operations == ["up", "stop", "rm", "stop", "rm"]


def test_compose_willflame_runtime_clears_state_after_successful_removal(
    tmp_path: Path,
) -> None:
    """Verify compose willflame runtime clears state after successful removal using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the compose willflame runtime clears state after successful removal scenario
    # and check its observable outcome.
    base_compose = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    base_compose.write_text("services: {}\n", encoding="utf-8")
    env_file.write_text("HANABI_LIVE_PORT=1212\n", encoding="utf-8")
    operations: list[str] = []

    def run_compose(command, *, on_event) -> subprocess.CompletedProcess:
        """Exercise run compose at the test boundary.

        Args:
            command: Command supplied by the production runner.
            on_event: Callback receiving the simulated progress event.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run compose behavior used by this scenario.
        operation = next(name for name in ("up", "stop", "rm") if name in command)
        operations.append(operation)
        return subprocess.CompletedProcess(
            command,
            1 if operation == "stop" else 0,
            "stop failed\n" if operation == "stop" else "",
            "",
        )

    runtime = DockerComposeWillflameRuntime(
        compose_file=base_compose,
        env_file=env_file,
        override_dir=tmp_path,
        compose_runner=run_compose,
    )
    runtime.start(
        [
            WillflameRuntimeSpec(
                roster_player_id="roster_player_1",
                runtime={"kind": "willflame", "convention": "h-group", "level": 1},
                join_session=_join_session(),
            )
        ]
    )

    with pytest.raises(BotFailureError):
        runtime.shutdown()
    runtime.shutdown()

    assert operations == ["up", "stop", "rm"]


def test_willflame_runtime_reports_compose_started_without_claiming_joined(
    tmp_path: Path,
) -> None:
    """Verify willflame runtime reports compose started without claiming joined using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the willflame runtime reports compose started without claiming joined
    # scenario and check its observable outcome.
    base_compose = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    base_compose.write_text("services: {}\n", encoding="utf-8")
    env_file.write_text("HANABI_LIVE_PORT=1212\n", encoding="utf-8")
    runtime = DockerComposeWillflameRuntime(
        compose_file=base_compose,
        env_file=env_file,
        override_dir=tmp_path,
        command_runner=lambda command: subprocess.CompletedProcess(command, 0, "", ""),
        compose_runner=_as_compose_runner(
            lambda command: subprocess.CompletedProcess(command, 0, "", "")
        ),
    )

    timing.enable()
    try:
        runtime.start(
            [
                WillflameRuntimeSpec(
                    roster_player_id="roster_player_1",
                    runtime={
                        "kind": "willflame",
                        "convention": "h-group",
                        "level": 1,
                    },
                    join_session=_join_session(),
                )
            ]
        )
        runtime.assert_healthy()
        runtime.shutdown()
        timing.mark("process.exit")
        report = timing.render()
    finally:
        timing.disable()

    assert "willflame.compose_up" in report
    assert "willflame.compose_started" in report
    assert "willflame.check_healthy" in report
    assert "OPERATIONALLY READY                              NOT OBSERVABLE" in report
    assert "shutdown.willflame" in report


def test_compose_willflame_runtime_reports_startup_failures(tmp_path: Path) -> None:
    """Verify compose willflame runtime reports startup failures using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the compose willflame runtime reports startup failures scenario and check its
    # observable outcome.
    base_compose = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    base_compose.write_text("services: {}\n", encoding="utf-8")
    env_file.write_text("HANABI_LIVE_PORT=1212\n", encoding="utf-8")

    runtime = DockerComposeWillflameRuntime(
        compose_file=base_compose,
        env_file=env_file,
        override_dir=tmp_path,
        command_runner=lambda command: (_ for _ in ()).throw(
            AssertionError(f"unexpected quiet command: {command}")
        ),
        compose_runner=lambda command, *, on_event: subprocess.CompletedProcess(
            command, 1, "willflame service failed\n", ""
        ),
    )

    try:
        runtime.start(
            [
                WillflameRuntimeSpec(
                    roster_player_id="roster_player_1",
                    runtime={
                        "kind": "willflame",
                        "convention": "h-group",
                        "level": 1,
                    },
                    join_session=_join_session(),
                )
            ]
        )
    except Exception as exc:
        failure = exc
    else:
        raise AssertionError("expected compose startup failure")

    assert failure.report["failure_type"] == "willflame_compose_startup_failure"
    assert failure.report["services"] == ["willflame-roster-player-1"]
    assert failure.report["stdout_excerpt"] == "willflame service failed"
    assert failure.report["stderr_excerpt"] == "willflame service failed"


def test_compose_willflame_runtime_reports_exited_services(tmp_path: Path) -> None:
    """Verify compose willflame runtime reports exited services using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the compose willflame runtime reports exited services scenario and check its
    # observable outcome.
    base_compose = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    base_compose.write_text("services: {}\n", encoding="utf-8")
    env_file.write_text("HANABI_LIVE_PORT=1212\n", encoding="utf-8")
    calls: list[list[str]] = []

    def fake_runner(command: list[str]) -> subprocess.CompletedProcess:
        """Exercise fake runner at the test boundary.

        Args:
            command: Command supplied by the production runner.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fake runner behavior used by this scenario.
        calls.append(command)
        if "up" in command:
            return subprocess.CompletedProcess(command, 0, "", "")
        if "ps" in command:
            return subprocess.CompletedProcess(command, 0, "deadbeef\n", "")
        raise AssertionError(f"unexpected compose command: {command}")

    runtime = DockerComposeWillflameRuntime(
        compose_file=base_compose,
        env_file=env_file,
        override_dir=tmp_path,
        command_runner=fake_runner,
        compose_runner=_as_compose_runner(fake_runner),
    )
    runtime.start(
        [
            WillflameRuntimeSpec(
                roster_player_id="roster_player_1",
                runtime={"kind": "willflame", "convention": "h-group", "level": 1},
                join_session=_join_session(),
            )
        ]
    )

    try:
        runtime.assert_healthy()
    except BotFailureError as exc:
        failure = exc
    else:
        raise AssertionError("expected compose process crash")

    assert failure.report["failure_type"] == "willflame_compose_process_crash"
    assert failure.report["services"] == ["willflame-roster-player-1"]
    assert failure.report["exited_containers"] == ["deadbeef"]
    _compose_willflame_runtime_reports_exited_services_expected_outcome(base_compose, calls, env_file, tmp_path)


def test_compose_willflame_runtime_reports_health_check_output(
    tmp_path: Path,
) -> None:
    """Verify compose willflame runtime reports health check output using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the compose willflame runtime reports health check output scenario and check
    # its observable outcome.
    base_compose = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    base_compose.write_text("services: {}\n", encoding="utf-8")
    env_file.write_text("HANABI_LIVE_PORT=1212\n", encoding="utf-8")

    def fake_runner(command: list[str]) -> subprocess.CompletedProcess:
        """Exercise fake runner at the test boundary.

        Args:
            command: Command supplied by the production runner.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fake runner behavior used by this scenario.
        if "up" in command:
            return subprocess.CompletedProcess(command, 0, "", "")
        if "ps" in command:
            return subprocess.CompletedProcess(
                command,
                1,
                "partial ps output",
                "no such service: willflame-roster-player-1",
            )
        raise AssertionError(f"unexpected compose command: {command}")

    runtime = DockerComposeWillflameRuntime(
        compose_file=base_compose,
        env_file=env_file,
        override_dir=tmp_path,
        command_runner=fake_runner,
        compose_runner=_as_compose_runner(fake_runner),
    )
    runtime.start(
        [
            WillflameRuntimeSpec(
                roster_player_id="roster_player_1",
                runtime={"kind": "willflame", "convention": "h-group", "level": 1},
                join_session=_join_session(),
            )
        ]
    )

    try:
        runtime.assert_healthy()
    except BotFailureError as exc:
        failure = exc
    else:
        raise AssertionError("expected compose health check failure")

    assert "no such service: willflame-roster-player-1" in str(failure)
    assert failure.report["failure_type"] == "willflame_compose_health_check_failure"
    assert failure.report["stdout_excerpt"] == "partial ps output"
    assert failure.report["stderr_excerpt"] == "no such service: willflame-roster-player-1"


def test_willflame_client_uses_research_join_credential_websocket() -> None:
    """Verify willflame client uses research join credential websocket using the scenario doubles.
    """
    # Exercise the willflame client uses research join credential websocket scenario and
    # check its observable outcome.
    client = Path("src/hanabi_live/willflame_client.ts").read_text(encoding="utf-8")

    assert "researchMagicJoin" in client
    assert "join_credential" in client
    assert "new Bot" in client
    assert "HANABI_USERNAME" not in client
    assert "HANABI_PASSWORD" not in client


def _compose_willflame_runtime_writes_session_override_and_starts_services_expected_outcome(base_compose, compose_calls, env_file, override_files):
    """Check the scenario outcome without changing its assertions.

    Args:
        base_compose: Existing value from the test scenario.
        compose_calls: Existing value from the test scenario.
        env_file: Existing value from the test scenario.
        override_files: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert compose_calls == [['docker', 'compose', '--progress', 'json', '--env-file', str(env_file), '-f', str(base_compose), '-f', str(override_files[0]), 'up', '-d', 'willflame-roster-player-1', 'willflame-roster-player-2']]


def _compose_willflame_runtime_writes_session_override_and_starts_services_expected_outcome_1(runtime):
    """Check the scenario outcome without changing its assertions.

    Args:
        runtime: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    runtime.start([WillflameRuntimeSpec(roster_player_id='roster_player_1', runtime={'kind': 'willflame', 'convention': 'h-group', 'level': 1}, join_session=_join_session('roster_player_1', 'token-1')), WillflameRuntimeSpec(roster_player_id='roster_player_2', runtime={'kind': 'willflame', 'convention': 'ref-sieve'}, join_session=_join_session('roster_player_2', 'token-2'))])


def _compose_willflame_runtime_reports_streamed_resource_timing_progress():
    """Build the progress scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return [
        ('Image node:22-bookworm', 'Working', 'Pulling', 1002000000),
        ('Container project-hanabi-live-db-1', 'Working', 'Waiting', 1003000000),
        ('Container project-hanabi-live-server-1', 'Working', 'Waiting', 1004000000),
        ('Container project-willflame-roster-player-1-1', 'Working', 'Creating', 1005000000),
        ('Image node:22-bookworm', 'Done', 'Pulled', 1006000000),
        ('Container project-willflame-roster-player-2-1', 'Working', 'Creating', 1006000000),
        ('Container project-hanabi-live-db-1', 'Done', 'Healthy', 1008000000),
        ('Container project-willflame-roster-player-1-1', 'Done', 'Created', 1009000000),
        ('Container project-hanabi-live-server-1', 'Done', 'Healthy', 1010000000),
        ('Container project-willflame-roster-player-1-1', 'Working', 'Starting', 1011000000),
        ('Container project-willflame-roster-player-2-1', 'Done', 'Created', 1012000000),
        ('Container project-willflame-roster-player-2-1', 'Working', 'Starting', 1012000000),
        ('Container project-untracked-1', 'Working', 'Starting', 1013000000),
        ('Container project-willflame-roster-player-1-1', 'Done', 'Started', 1014000000),
        ('Container project-untracked-1', 'Done', 'Started', 1015000000),
        ('Container project-willflame-roster-player-2-1', 'Done', 'Started', 1019000000),
        ('Container project-willflame-roster-player-2-1', 'Done', 'Running', 1019500000),
    ]


def _compose_willflame_runtime_reports_streamed_resource_timing_specs():
    """Build the specs scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return [
        WillflameRuntimeSpec(roster_player_id='roster_player_1', runtime={'kind': 'willflame', 'convention': 'h-group', 'level': 1}, join_session=_join_session('roster_player_1', 'token-1')),
        WillflameRuntimeSpec(roster_player_id='roster_player_2', runtime={'kind': 'willflame', 'convention': 'ref-sieve'}, join_session=_join_session('roster_player_2', 'token-2')),
    ]


def _compose_willflame_runtime_reports_streamed_resource_timing_clock_values():
    """Build the clock values scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return iter([1000000000, 1001000000, 1020000000, 1020000000, 1021000000, 1021000000])


def _compose_willflame_runtime_reports_streamed_resource_timing_expected_details():
    """Build the expected details scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return [
        'willflame.compose.image_pull',
        'willflame.compose.db_wait_healthy',
        'willflame.compose.server_wait_healthy',
        'willflame.roster_player_1.create',
        'willflame.roster_player_2.create',
        'willflame.roster_player_1.start',
        'willflame.roster_player_2.start',
    ]


def _compose_willflame_runtime_reports_streamed_resource_timing_detail_rows(expected_details, report):
    """Build the detail rows scenario value.

    Args:
        expected_details: Existing value from the test scenario.
        report: Existing value from the test scenario.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return [name for line in report.splitlines() for name in expected_details if line.startswith(name)]


def _compose_willflame_runtime_reports_streamed_resource_timing_player_1_start(report):
    """Build the player 1 start scenario value.

    Args:
        report: Existing value from the test scenario.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return next((line for line in report.splitlines() if line.startswith('willflame.roster_player_1.start')))


def _compose_willflame_runtime_reports_streamed_resource_timing_player_2_start(report):
    """Build the player 2 start scenario value.

    Args:
        report: Existing value from the test scenario.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return next((line for line in report.splitlines() if line.startswith('willflame.roster_player_2.start')))


def _compose_willflame_runtime_reports_streamed_resource_timing_server_wait(report):
    """Build the server wait scenario value.

    Args:
        report: Existing value from the test scenario.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return next((line for line in report.splitlines() if line.startswith('willflame.compose.server_wait_healthy')))


def _compose_willflame_runtime_reports_streamed_resource_timing_expected_outcome(server_wait):
    """Check the scenario outcome without changing its assertions.

    Args:
        server_wait: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert server_wait.split() == ['willflame.compose.server_wait_healthy', '0.004s', '0.006s']


def _compose_willflame_runtime_reports_streamed_resource_timing_expected_outcome_11(player_1_start):
    """Check the scenario outcome without changing its assertions.

    Args:
        player_1_start: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert player_1_start.split() == ['willflame.roster_player_1.start', '0.011s', '0.003s']


def _compose_willflame_runtime_reports_streamed_resource_timing_expected_outcome_12(player_2_start):
    """Check the scenario outcome without changing its assertions.

    Args:
        player_2_start: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert player_2_start.split() == ['willflame.roster_player_2.start', '0.012s', '0.007s']


def _compose_willflame_runtime_reports_streamed_resource_timing_expected_outcome_13(report):
    """Check the scenario outcome without changing its assertions.

    Args:
        report: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert 'Slowest startup detail: willflame.roster_player_2.start (0.007s, 33.3%)' in report


def _compose_willflame_runtime_streams_shutdown_resource_timing_specs():
    """Build the specs scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return [
        WillflameRuntimeSpec(roster_player_id='roster_player_1', runtime={'kind': 'willflame', 'convention': 'h-group', 'level': 1}, join_session=_join_session('roster_player_1', 'token-1')),
        WillflameRuntimeSpec(roster_player_id='roster_player_2', runtime={'kind': 'willflame', 'convention': 'ref-sieve'}, join_session=_join_session('roster_player_2', 'token-2')),
    ]


def _compose_willflame_runtime_streams_shutdown_resource_timing_progress_prefix(base_compose, env_file, override_file):
    """Build the progress prefix scenario value.

    Args:
        base_compose: Existing value from the test scenario.
        env_file: Existing value from the test scenario.
        override_file: Existing value from the test scenario.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return [
        'docker',
        'compose',
        '--progress',
        'json',
        '--env-file',
        str(env_file),
        '-f',
        str(base_compose),
        '-f',
        str(override_file),
    ]


def _compose_willflame_runtime_streams_shutdown_resource_timing_expected_shutdown_rows():
    """Build the expected shutdown rows scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return [
        'willflame.compose_stop',
        'willflame.roster_player_1.stop',
        'willflame.roster_player_2.stop',
        'willflame.compose_rm',
        'willflame.roster_player_1.remove',
        'willflame.roster_player_2.remove',
    ]


def _compose_willflame_runtime_streams_shutdown_resource_timing_expected_outcome(compose_calls, progress_prefix, services):
    """Check the scenario outcome without changing its assertions.

    Args:
        compose_calls: Existing value from the test scenario.
        progress_prefix: Existing value from the test scenario.
        services: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert compose_calls == [[*progress_prefix, 'up', '-d', *services], [*progress_prefix, 'stop', *services], [*progress_prefix, 'rm', '-f', *services]]


def _compose_willflame_runtime_streams_shutdown_resource_timing_services():
    """Build the services scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return [
        'willflame-roster-player-1',
        'willflame-roster-player-2',
    ]


def _compose_willflame_runtime_attempts_removal_and_reports_shutdown_failures_expected_outcome(error, remove_command, stop_command):
    """Check the scenario outcome without changing its assertions.

    Args:
        error: Existing value from the test scenario.
        remove_command: Existing value from the test scenario.
        stop_command: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert error.value.report == {'failure_type': 'willflame_compose_shutdown_failure', 'services': ['willflame-roster-player-1'], 'failed_commands': [{'operation': 'stop', 'command': stop_command, 'returncode': 17, 'stdout_excerpt': 'stop output', 'stderr_excerpt': 'stop output'}, {'operation': 'rm', 'command': remove_command, 'returncode': 23, 'stdout_excerpt': 'rm output', 'stderr_excerpt': 'rm output'}]}


def _compose_willflame_runtime_reports_exited_services_expected_outcome(base_compose, calls, env_file, tmp_path):
    """Check the scenario outcome without changing its assertions.

    Args:
        base_compose: Existing value from the test scenario.
        calls: Existing value from the test scenario.
        env_file: Existing value from the test scenario.
        tmp_path: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert calls[-1] == ['docker', 'compose', '--env-file', str(env_file), '-f', str(base_compose), '-f', str(sorted(tmp_path.glob('willflame-*.compose.yml'))[0]), 'ps', '--status', 'exited', '-q', 'willflame-roster-player-1']
