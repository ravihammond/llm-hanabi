from __future__ import annotations

import os
import subprocess
from pathlib import Path

import yaml

from hanabi_live import timing
from hanabi_live import willflame as willflame_module
from hanabi_live.bot_protocol import BotFailureError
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
    return CreatedBotJoinSession(
        game_id="single_game_102",
        roster_player_id=roster_player_id,
        join_credential=join_credential,
        server_url=server_url,
        our_player_index=0,
    )


def test_native_willflame_runtime_is_removed() -> None:
    assert not hasattr(willflame_module, "NativeWillflameRuntime")


def test_default_willflame_command_runner_captures_compose_output(monkeypatch) -> None:
    calls: list[dict] = []

    def fake_run(command, **kwargs):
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
    )

    runtime.start(
        [
            WillflameRuntimeSpec(
                roster_player_id="roster_player_1",
                runtime={"kind": "willflame", "convention": "h-group", "level": 1},
                join_session=_join_session("roster_player_1", "token-1"),
            ),
            WillflameRuntimeSpec(
                roster_player_id="roster_player_2",
                runtime={"kind": "willflame", "convention": "ref-sieve"},
                join_session=_join_session("roster_player_2", "token-2"),
            ),
        ]
    )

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
    assert calls == [
        [
            "docker",
            "compose",
            "--env-file",
            str(env_file),
            "-f",
            str(base_compose),
            "-f",
            str(override_files[0]),
            "up",
            "-d",
            "willflame-roster-player-1",
            "willflame-roster-player-2",
        ]
    ]


def test_compose_willflame_runtime_preserves_stack_environment(
    tmp_path: Path, monkeypatch
) -> None:
    base_compose = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    base_compose.write_text("services: {}\n", encoding="utf-8")
    env_file.write_text("HANABI_LIVE_PORT=1212\n", encoding="utf-8")
    observed_tokens: list[str | None] = []

    def fake_runner(command: list[str]) -> subprocess.CompletedProcess:
        observed_tokens.append(os.environ.get("HANABI_LIVE_ADMIN_TOKEN"))
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setenv("HANABI_LIVE_ADMIN_TOKEN", "stale-token")
    runtime = DockerComposeWillflameRuntime(
        compose_file=base_compose,
        env_file=env_file,
        override_dir=tmp_path,
        command_runner=fake_runner,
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

    assert observed_tokens == ["fresh-token", "fresh-token", "fresh-token", "fresh-token"]
    assert os.environ["HANABI_LIVE_ADMIN_TOKEN"] == "stale-token"


def test_compose_willflame_runtime_shutdown_is_idempotent(tmp_path: Path) -> None:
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


def test_willflame_runtime_reports_compose_started_without_claiming_joined(
    tmp_path: Path,
) -> None:
    base_compose = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    base_compose.write_text("services: {}\n", encoding="utf-8")
    env_file.write_text("HANABI_LIVE_PORT=1212\n", encoding="utf-8")
    runtime = DockerComposeWillflameRuntime(
        compose_file=base_compose,
        env_file=env_file,
        override_dir=tmp_path,
        command_runner=lambda command: subprocess.CompletedProcess(command, 0, "", ""),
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
    base_compose = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    base_compose.write_text("services: {}\n", encoding="utf-8")
    env_file.write_text("HANABI_LIVE_PORT=1212\n", encoding="utf-8")

    runtime = DockerComposeWillflameRuntime(
        compose_file=base_compose,
        env_file=env_file,
        override_dir=tmp_path,
        command_runner=lambda command: subprocess.CompletedProcess(
            command,
            1,
            "",
            "willflame service failed",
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
    assert failure.report["stderr_excerpt"] == "willflame service failed"


def test_compose_willflame_runtime_reports_exited_services(tmp_path: Path) -> None:
    base_compose = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    base_compose.write_text("services: {}\n", encoding="utf-8")
    env_file.write_text("HANABI_LIVE_PORT=1212\n", encoding="utf-8")
    calls: list[list[str]] = []

    def fake_runner(command: list[str]) -> subprocess.CompletedProcess:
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
    assert calls[-1] == [
        "docker",
        "compose",
        "--env-file",
        str(env_file),
        "-f",
        str(base_compose),
        "-f",
        str(sorted(tmp_path.glob("willflame-*.compose.yml"))[0]),
        "ps",
        "--status",
        "exited",
        "-q",
        "willflame-roster-player-1",
    ]


def test_compose_willflame_runtime_reports_health_check_output(
    tmp_path: Path,
) -> None:
    base_compose = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    base_compose.write_text("services: {}\n", encoding="utf-8")
    env_file.write_text("HANABI_LIVE_PORT=1212\n", encoding="utf-8")

    def fake_runner(command: list[str]) -> subprocess.CompletedProcess:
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
    client = Path("src/hanabi_live/willflame_client.ts").read_text(encoding="utf-8")

    assert "researchMagicJoin" in client
    assert "join_credential" in client
    assert "new Bot" in client
    assert "HANABI_USERNAME" not in client
    assert "HANABI_PASSWORD" not in client
