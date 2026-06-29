from __future__ import annotations

import subprocess
from pathlib import Path

import yaml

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
    assert first["extends"] == {"service": "willflame-runtime"}
    assert first["command"] == [
        "server_url=http://hanabi-live-server",
        "join_credential=token-1",
        "convention=HGroup",
        "level=1",
    ]
    second = override["services"]["willflame-roster-player-2"]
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


def test_willflame_client_uses_research_join_credential_websocket() -> None:
    client = Path("src/hanabi_live/willflame_client.ts").read_text(encoding="utf-8")

    assert "researchMagicJoin" in client
    assert "join_credential" in client
    assert "new Bot" in client
    assert "HANABI_USERNAME" not in client
    assert "HANABI_PASSWORD" not in client
