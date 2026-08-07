from __future__ import annotations

import builtins
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import importlib
import importlib.abc
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from hanabi_live import cli
from hanabi_live import stack as stack_module
from hanabi_live.layout import CARD_COUNTS_BY_RANK, NUM_COLORS
from hanabi_live.layout import SeededInitialLayout

REPO_ROOT = Path(__file__).resolve().parents[2]


class _TtyStringIO(io.StringIO):
    def isatty(self) -> bool:
        return True


def _valid_deck() -> list[tuple[int, int]]:
    deck = []
    for color in range(NUM_COLORS):
        for rank, count in enumerate(CARD_COUNTS_BY_RANK):
            deck.extend((color, rank) for _ in range(count))
    return deck


def test_unified_command_synthesizes_a_five_seat_manual_game(
    tmp_path: Path, monkeypatch
) -> None:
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
        {"kind": "human", "location": "local"},
        {"kind": "human", "location": "local"},
        {"kind": "human", "location": "local"},
        {"kind": "human", "location": "local"},
        {"kind": "human", "location": "local"},
    ]


def test_unified_command_marks_the_session_and_includes_felix_for_six_players(
    tmp_path: Path, monkeypatch
) -> None:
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


def test_profile_runs_real_startup_to_bot_readiness_and_prints_one_report(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "profile.yaml"
    config_path.write_text(
        json.dumps(
            {
                "mode": "single_game",
                "game": {"seed": 300},
                "players": ["human", "random"],
                "seeded_initial_layout": {
                    "deck_order": [
                        {"color": color, "rank": rank} for color, rank in _valid_deck()
                    ],
                    "seat_order": [0, 1],
                    "roster_player_to_seat_id": {
                        "0": "seat_0",
                        "1": "seat_1",
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    docker_dir = tmp_path / "bin"
    docker_dir.mkdir()
    compose_up_marker = tmp_path / "compose-up"
    fake_docker = docker_dir / "docker"
    fake_docker.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "inspect" ]; then\n'
        "  printf '%s\\n' \"$FAKE_SOURCE_FINGERPRINT\"\n"
        "  exit 0\n"
        "fi\n"
        'case "$*" in\n'
        '  *"ps -q hanabi-live-server"*) echo "server-container"; exit 0 ;;\n'
        "esac\n"
        'for argument in "$@"; do\n'
        '  if [ "$argument" = "up" ]; then\n'
        '    : > "$FAKE_DOCKER_UP_MARKER"\n'
        "  fi\n"
        "done\n"
        "exit 0\n",
        encoding="utf-8",
    )
    fake_docker.chmod(0o755)
    monkeypatch.setenv(
        "PATH",
        f"{docker_dir}{os.pathsep}{os.environ.get('PATH', '')}",
    )
    monkeypatch.setenv("FAKE_DOCKER_UP_MARKER", str(compose_up_marker))
    monkeypatch.setenv("FAKE_SOURCE_FINGERPRINT", "profile-test-source")
    monkeypatch.setattr(
        stack_module,
        "source_fingerprint",
        lambda _repo: "profile-test-source",
    )

    with socket.socket() as port_reservation:
        port_reservation.bind(("127.0.0.1", 0))
        control_port = int(port_reservation.getsockname()[1])

    class ControlApiHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - stdlib handler contract.
            assert self.path == "/health"
            self._send_json({"status": "ok"})

        def do_POST(self) -> None:  # noqa: N802 - stdlib handler contract.
            assert self.path == "/research/single-game"
            content_length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(content_length))
            assert payload["mode"] == "single_game"
            assert payload["roster_players"][1]["runtime"]["kind"] == "random"
            self._send_json(
                {
                    "game_id": "single_game_300",
                    "mode": "single_game",
                    "game_seed": 300,
                    "layout_source": "payload",
                    "seat_order": [0, 1],
                    "join_links": {"roster_player_0": "http://localhost/join/human"},
                    "table_id": 1,
                },
                status=201,
            )

        def log_message(self, _format: str, *_args: object) -> None:
            return None

        def _send_json(self, payload: dict, *, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    stop_server = threading.Event()
    server_started = threading.Event()
    servers: list[ThreadingHTTPServer] = []
    server_errors: list[BaseException] = []

    def serve_after_compose_up() -> None:
        while not compose_up_marker.exists():
            if stop_server.wait(0.01):
                return
        try:
            server = ThreadingHTTPServer(("127.0.0.1", control_port), ControlApiHandler)
            servers.append(server)
            server_started.set()
            server.serve_forever()
        except BaseException as exc:
            server_errors.append(exc)
            server_started.set()

    server_thread = threading.Thread(target=serve_after_compose_up, daemon=True)
    server_thread.start()
    try:
        exit_code = cli.main(
            [
                "profile",
                "--config",
                str(config_path),
                "--control-port",
                str(control_port),
                "--replay-dir",
                str(tmp_path / "replays"),
            ]
        )
    finally:
        stop_server.set()
        if servers:
            servers[0].shutdown()
            servers[0].server_close()
        server_thread.join(timeout=2)

    assert server_started.is_set()
    assert server_errors == []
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
    class FakeStack:
        def __init__(self) -> None:
            self.stop_calls = 0

        def stop(self) -> None:
            self.stop_calls += 1

    stack = FakeStack()

    def fail_after_play_cleanup(args) -> None:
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
    class FakeStack:
        def __init__(self) -> None:
            self.stop_calls = 0

        def stop(self) -> None:
            self.stop_calls += 1

    stack = FakeStack()

    def fail_during_stack_start(args) -> None:
        assert not args._stack_started
        raise RuntimeError("compose up failed")

    monkeypatch.setattr(cli, "_build_stack", lambda _args: stack)
    monkeypatch.setattr(cli, "_run_play", fail_during_stack_start)

    assert cli.main(["profile", "--config", "profile.yaml"]) == 1
    assert stack.stop_calls == 0


def test_profile_records_session_creation_failure_cleanup_owner(monkeypatch) -> None:
    class FakeStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self) -> None:
            self.stop_calls = 0

        def start(self) -> None:
            pass

        def stop(self) -> None:
            self.stop_calls += 1

    class FailingClient:
        def __init__(self, *, base_url: str, admin_token: str) -> None:
            pass

        def create_single_game(self, payload: dict) -> object:
            raise RuntimeError("create failed")

    stack = FakeStack()
    args = cli.argparse.Namespace(
        control_port=8081,
        profile=True,
        _stack_started=False,
        _profile_cleanup_started=False,
    )
    monkeypatch.setattr(cli, "ResearchControlClient", FailingClient)

    with pytest.raises(RuntimeError, match="create failed"):
        cli._start_stack_and_create_single_game(args, {}, stack=stack)

    assert args._stack_started
    assert args._profile_cleanup_started
    assert stack.stop_calls == 1


def test_pregame_creation_failure_stops_the_started_stack(monkeypatch) -> None:
    class FakeStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self) -> None:
            self.stop_calls = 0

        def start(self) -> None:
            pass

        def stop(self) -> None:
            self.stop_calls += 1

    class FailingClient:
        def __init__(self, *, base_url: str, admin_token: str) -> None:
            pass

        def create_pregame_table(self, payload: dict) -> object:
            raise RuntimeError("create table failed")

    stack = FakeStack()
    args = cli.argparse.Namespace(control_port=8081, profile=False)
    monkeypatch.setattr(cli, "ResearchControlClient", FailingClient)

    with pytest.raises(RuntimeError, match="create table failed"):
        cli._start_stack_and_create_pregame_table(args, {}, stack=stack)

    assert stack.stop_calls == 1


def test_profile_compose_failure_prints_one_partial_report_and_cleans_up_once(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "profile.yaml"
    config_path.write_text(
        json.dumps(
            {
                "mode": "single_game",
                "game": {"seed": 300},
                "players": ["human", "human"],
                "seeded_initial_layout": {
                    "deck_order": [
                        {"color": color, "rank": rank} for color, rank in _valid_deck()
                    ],
                    "seat_order": [0, 1],
                    "roster_player_to_seat_id": {
                        "0": "seat_0",
                        "1": "seat_1",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    docker_dir = tmp_path / "bin"
    docker_dir.mkdir()
    docker_log = tmp_path / "docker.log"
    fake_docker = docker_dir / "docker"
    fake_docker.write_text(
        "#!/bin/sh\n"
        'printf \'%s\\n\' "$*" >> "$FAKE_DOCKER_LOG"\n'
        'for argument in "$@"; do\n'
        '  if [ "$argument" = "up" ]; then\n'
        "    echo 'simulated compose failure' >&2\n"
        "    exit 42\n"
        "  fi\n"
        "done\n"
        "exit 0\n",
        encoding="utf-8",
    )
    fake_docker.chmod(0o755)
    monkeypatch.setenv(
        "PATH",
        f"{docker_dir}{os.pathsep}{os.environ.get('PATH', '')}",
    )
    monkeypatch.setenv("FAKE_DOCKER_LOG", str(docker_log))
    with socket.socket() as port_reservation:
        port_reservation.bind(("127.0.0.1", 0))
        control_port = int(port_reservation.getsockname()[1])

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
    config_path = tmp_path / "profile.yaml"
    config_path.write_text(
        json.dumps(
            {
                "mode": "single_game",
                "game": {"seed": 300},
                "players": ["human", {"human": "remote"}],
                "seeded_initial_layout": {
                    "deck_order": [
                        {"color": color, "rank": rank} for color, rank in _valid_deck()
                    ],
                    "seat_order": [0, 1],
                    "roster_player_to_seat_id": {
                        "0": "seat_0",
                        "1": "seat_1",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    docker_dir = tmp_path / "bin"
    docker_dir.mkdir()
    docker_log = tmp_path / "docker.log"
    compose_up_marker = tmp_path / "compose-up"
    fake_docker = docker_dir / "docker"
    fake_docker.write_text(
        "#!/bin/sh\n"
        'printf \'%s\\n\' "$*" >> "$FAKE_DOCKER_LOG"\n'
        'if [ "$1" = "inspect" ]; then\n'
        "  printf '%s\\n' \"$FAKE_SOURCE_FINGERPRINT\"\n"
        "  exit 0\n"
        "fi\n"
        'case "$*" in\n'
        '  *"ps -q hanabi-live-server"*) echo "server-container"; exit 0 ;;\n'
        "esac\n"
        "remote=0\n"
        "up=0\n"
        'for argument in "$@"; do\n'
        '  if [ "$argument" = "remote" ]; then remote=1; fi\n'
        '  if [ "$argument" = "up" ]; then up=1; fi\n'
        "done\n"
        'if [ "$remote" = 1 ] && [ "$up" = 1 ]; then\n'
        "  echo 'simulated tunnel failure' >&2\n"
        "  exit 42\n"
        "fi\n"
        'if [ "$up" = 1 ]; then : > "$FAKE_DOCKER_UP_MARKER"; fi\n'
        "exit 0\n",
        encoding="utf-8",
    )
    fake_docker.chmod(0o755)
    monkeypatch.setenv(
        "PATH",
        f"{docker_dir}{os.pathsep}{os.environ.get('PATH', '')}",
    )
    monkeypatch.setenv("FAKE_DOCKER_LOG", str(docker_log))
    monkeypatch.setenv("FAKE_DOCKER_UP_MARKER", str(compose_up_marker))
    monkeypatch.setenv("FAKE_SOURCE_FINGERPRINT", "profile-test-source")
    monkeypatch.setattr(
        stack_module,
        "source_fingerprint",
        lambda _repo: "profile-test-source",
    )
    with socket.socket() as port_reservation:
        port_reservation.bind(("127.0.0.1", 0))
        control_port = int(port_reservation.getsockname()[1])

    class ControlApiHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - stdlib handler contract.
            self._send_json({"status": "ok"})

        def do_POST(self) -> None:  # noqa: N802 - stdlib handler contract.
            content_length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(content_length)
            self._send_json(
                {
                    "game_id": "single_game_300",
                    "mode": "single_game",
                    "game_seed": 300,
                    "layout_source": "payload",
                    "seat_order": [0, 1],
                    "join_links": {
                        "roster_player_0": "http://localhost/join/local",
                        "roster_player_1": "http://localhost/join/remote",
                    },
                    "table_id": 1,
                },
                status=201,
            )

        def log_message(self, _format: str, *_args: object) -> None:
            return None

        def _send_json(self, payload: dict, *, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    stop_server = threading.Event()
    servers: list[ThreadingHTTPServer] = []

    def serve_after_compose_up() -> None:
        while not compose_up_marker.exists():
            if stop_server.wait(0.01):
                return
        server = ThreadingHTTPServer(("127.0.0.1", control_port), ControlApiHandler)
        servers.append(server)
        server.serve_forever()

    server_thread = threading.Thread(target=serve_after_compose_up, daemon=True)
    server_thread.start()
    try:
        exit_code = cli.main(
            [
                "profile",
                "--config",
                str(config_path),
                "--control-port",
                str(control_port),
            ]
        )
    finally:
        stop_server.set()
        if servers:
            servers[0].shutdown()
            servers[0].server_close()
        server_thread.join(timeout=2)

    assert exit_code == 1
    captured = capsys.readouterr()
    assert captured.err == ""
    assert "Failure phase: tunnel.start" in captured.out
    assert "shutdown.stack " not in captured.out
    assert "stack.compose_down" in captured.out
    docker_commands = docker_log.read_text(encoding="utf-8").splitlines()
    assert sum(" down " in f" {command} " for command in docker_commands) == 1


def test_play_prints_overview_before_resolving_seeded_layout(
    monkeypatch, capsys
) -> None:
    events: list[str] = []
    original_print = builtins.print

    def recording_print(*args: object, **kwargs: object) -> None:
        text = " ".join(str(arg) for arg in args)
        if text == "Hanabi Live":
            events.append("print_title")
        elif text == "Configuration":
            events.append("print_configuration")
        original_print(*args, **kwargs)

    def fake_layout(seed: int, *, num_players: int):
        assert seed
        assert num_players == 3
        events.append("resolve_layout")
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[0, 1, 2],
            roster_player_to_seat_id={0: "seat_0", 1: "seat_1", 2: "seat_2"},
        )

    monkeypatch.setattr(builtins, "print", recording_print)
    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)

    exit_code = cli.main(
        [
            "--player1",
            "human",
            "--player2",
            "willflame",
            "--player3",
            "human.remote",
            "--no-start-stack",
        ]
    )

    assert exit_code == 0
    assert events.count("print_title") == 1
    assert events.index("print_title") < events.index("resolve_layout")
    assert events.index("print_configuration") < events.index("resolve_layout")
    output = capsys.readouterr().out
    assert "players: human.local, willflame.h-group.level1, human.remote" in output


def test_setup_status_formatter_uses_clockwise_two_character_indicators() -> None:
    output = io.StringIO()

    assert cli._format_setup_indicator("wait", file=output) == "--"
    assert [
        cli._format_setup_indicator("running", file=output, running_frame=frame)
        for frame in range(4)
    ] == [": ", "\u02d9\u02d9", " :", ".."]
    assert cli._format_setup_indicator("done", file=output) == "OK"
    assert cli._format_setup_indicator("failed", file=output) == "!!"
    assert (
        cli._format_setup_status(
            "running",
            "Start Hanabi.live stack",
            "building local server",
            file=output,
            running_frame=0,
        )
        == "  :  Start Hanabi.live stack  building local server"
    )

    combined = "\n".join(
        cli._format_setup_status(status, "Start Hanabi.live stack", file=output)
        for status in ["wait", "running", "done", "failed"]
    )
    for old_status in ["[WAIT]", "[RUN ]", "[DONE]", "[FAIL]"]:
        assert old_status not in combined


def test_setup_indicator_color_ignores_no_color_in_interactive_terminal(
    monkeypatch,
) -> None:
    output = _TtyStringIO()
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("TERM", "xterm-256color")

    assert cli._format_setup_indicator("done", file=output) == "\033[32mOK\033[0m"
    assert cli._style("OK", "32", file=output) == "OK"


def test_setup_reporter_noninteractive_output_prints_final_rows_only() -> None:
    output = io.StringIO()
    reporter = cli._SetupReporter(
        [cli._SetupTask("stack", "Start Hanabi.live stack")],
        file=output,
        animation_interval_seconds=0.001,
    )

    with reporter:
        reporter.update("stack", "running", "building local server")
        reporter.update("stack", "done", "http://127.0.0.1:8081")

    text = output.getvalue()
    assert "\033[" not in text
    assert "building local server" not in text
    assert "  OK Start Hanabi.live stack  http://127.0.0.1:8081\n" in text


def test_setup_reporter_animates_running_rows_in_interactive_terminal(
    monkeypatch,
) -> None:
    output = _TtyStringIO()
    monkeypatch.setenv("TERM", "xterm-256color")
    reporter = cli._SetupReporter(
        [cli._SetupTask("stack", "Start Hanabi.live stack")],
        file=output,
        animation_interval_seconds=0.001,
    )

    with reporter:
        reporter.update("stack", "running", "building local server")
        deadline = time.monotonic() + 1.0
        while "\033[34m..\033[0m" not in output.getvalue():
            if time.monotonic() > deadline:
                raise AssertionError("setup reporter did not animate running row")
            time.sleep(0.01)
        reporter.update("stack", "done", "http://127.0.0.1:8081")

    text = output.getvalue()
    assert "\033[1F" in text
    assert "\033[32mOK\033[0m Start Hanabi.live stack" in text
    assert reporter._animation_thread is not None
    assert not reporter._animation_thread.is_alive()


def test_setup_reporter_reveals_tasks_in_running_order_for_interactive_terminal(
    monkeypatch,
) -> None:
    output = _TtyStringIO()
    monkeypatch.setenv("TERM", "xterm-256color")
    reporter = cli._SetupReporter(
        [
            cli._SetupTask("stack", "Start Hanabi.live stack"),
            cli._SetupTask("tunnel", "Start Cloudflare tunnel"),
            cli._SetupTask("verify_tunnel", "Verify public tunnel"),
        ],
        file=output,
        animation_interval_seconds=60,
    )

    with reporter:
        assert output.getvalue() == ""
        reporter.update("verify_tunnel", "done", "blocked")
        assert output.getvalue() == ""
        reporter.update("tunnel", "running", "waiting for Cloudflare")
        reporter.update("stack", "running", "building local server")
        reporter.update("tunnel", "done", "URL discovered")

    text = output.getvalue()
    assert "Verify public tunnel" not in text
    assert "Start Cloudflare tunnel" in text
    assert "Start Hanabi.live stack" in text
    assert text.rfind("Start Cloudflare tunnel") < text.rfind("Start Hanabi.live stack")


def test_build_command_builds_compose_images(monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(stack_module.subprocess, "run", fake_run)

    assert cli.main(["build"]) == 0
    assert calls == [
        [
            "docker",
            "compose",
            "--project-name",
            "llm-hanabi",
            "--env-file",
            "configs/hanabi_live/hanabi-live.local.env",
            "-f",
            "docker-compose.hanabi-live.yml",
            "build",
        ]
    ]


def test_play_help_does_not_expose_build_cache_flags(capsys) -> None:
    with pytest.raises(SystemExit) as help_exit:
        cli.main(["play", "--help"])

    assert help_exit.value.code == 0
    help_output = capsys.readouterr().out
    assert "--no-build-stack" not in help_output
    assert "--build-stack" not in help_output


def test_cli_links_are_clickable_and_colored_in_interactive_terminal(
    monkeypatch,
) -> None:
    output = _TtyStringIO()
    monkeypatch.setenv("TERM", "xterm-256color")

    link = cli._format_cli_link("https://example.test/join/player", file=output)

    assert link == (
        "\033]8;;https://example.test/join/player\033\\"
        "\033[34;4mhttps://example.test/join/player\033[0m"
        "\033]8;;\033\\"
    )


def test_shutdown_reporter_uses_setup_style(monkeypatch) -> None:
    output = io.StringIO()
    stopped = []

    class FakeStack:
        def stop(self, **_kwargs: object) -> None:
            stopped.append(True)

    monkeypatch.setattr(cli.sys, "stderr", output)

    cli._stop_stack_with_shutdown_reporter(
        FakeStack(),
        running_detail="Ctrl-C received",
    )

    text = output.getvalue()
    assert stopped == [True]
    assert text.startswith("\n\nShutdown\n")
    assert "Shutdown" in text
    assert "Ctrl-C received" not in text
    assert "  OK Stop Hanabi.live stack   stopped" in text


def test_interrupt_cleanup_shows_parallel_shutdown_progress(monkeypatch) -> None:
    output = _TtyStringIO()
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setattr(cli.sys, "stderr", output)
    cleanup_can_finish = threading.Event()
    started: list[str] = []

    class FakeTunnel:
        def shutdown(self) -> None:
            started.append("tunnel")
            cleanup_can_finish.wait(timeout=1)

    class FakeWillflameRuntime:
        def shutdown(self) -> None:
            started.append("willflame")
            cleanup_can_finish.wait(timeout=1)

    class FakeStack:
        def stop(self, **_kwargs: object) -> None:
            started.append("stack")
            cleanup_can_finish.wait(timeout=1)

    cleanup_thread = threading.Thread(
        target=cli._cleanup_play_session_with_shutdown_reporter,
        kwargs={
            "tunnel": FakeTunnel(),
            "willflame_runtime": FakeWillflameRuntime(),
            "stack": FakeStack(),
            "owns_stack": True,
        },
    )

    cleanup_thread.start()
    try:
        deadline = time.monotonic() + 1.0
        while len(started) < 3:
            if time.monotonic() > deadline:
                raise AssertionError(f"cleanup tasks did not all start: {started}")
            time.sleep(0.01)

        text = output.getvalue()
        assert "Shutdown" in text
        assert "Stop Cloudflare tunnel" in text
        assert "Stop Willflame bots" in text
        assert "Stop Hanabi.live stack" in text
    finally:
        cleanup_can_finish.set()
        cleanup_thread.join(timeout=1)

    assert not cleanup_thread.is_alive()


def test_shutdown_stack_avoids_services_stopped_by_parallel_tasks() -> None:
    stack_stop_calls: list[dict[str, bool]] = []

    class FakeTunnel:
        def shutdown(self) -> None:
            pass

    class FakeWillflameRuntime:
        def shutdown(self) -> None:
            pass

    class FakeStack:
        def stop(
            self,
            *,
            include_remote_profile: bool = True,
            remove_orphans: bool = True,
        ) -> None:
            stack_stop_calls.append(
                {
                    "include_remote_profile": include_remote_profile,
                    "remove_orphans": remove_orphans,
                }
            )

    cli._cleanup_play_session_with_shutdown_reporter(
        tunnel=FakeTunnel(),
        willflame_runtime=FakeWillflameRuntime(),
        stack=FakeStack(),
        owns_stack=True,
    )

    assert stack_stop_calls == [
        {"include_remote_profile": False, "remove_orphans": False}
    ]


def test_join_link_section_pluralizes_only_for_multiple_rows() -> None:
    output = io.StringIO()

    cli._print_join_link_section(
        "Local human link",
        [
            ("roster_player_0", "http://localhost:1212/join/a"),
            ("roster_player_1", "http://localhost:1212/join/b"),
        ],
        file=output,
    )
    cli._print_join_link_section(
        "Remote human link",
        [("roster_player_2", "https://example.test/join/c")],
        file=output,
    )

    text = output.getvalue()
    assert "Local human links" in text
    assert "Remote human link\n" in text
    assert "Remote human links" not in text


def test_play_cli_does_not_expose_runner_selection(capsys) -> None:
    with pytest.raises(SystemExit) as help_exit:
        cli.main(["play", "--help"])
    assert help_exit.value.code == 0
    help_output = capsys.readouterr().out

    assert "--runner" not in help_output
    assert "native" not in help_output

    with pytest.raises(SystemExit) as parse_exit:
        cli.main(["play", "--runner", "compose", "--no-start-stack"])
    assert parse_exit.value.code == 2
    assert "unrecognized arguments: --runner" in capsys.readouterr().err


def test_local_model_bot_configs_run_through_compose_stack(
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
    stopped_ports: list[int] = []
    live_slice_timeouts: list[float | None] = []

    def fake_layout(seed: int, *, num_players: int):
        layout_seeds.append(seed)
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
            self.control_port = control_port

        def is_control_api_running(self) -> bool:
            return False

        def start(self) -> None:
            started_ports.append(self.control_port)

        def stop(self, **_kwargs: object) -> None:
            stopped_ports.append(self.control_port)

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
    monkeypatch.setattr(cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")
    monkeypatch.setattr(cli, "run_persistent_single_game", fake_live_slice)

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
    assert stopped_ports == [8081, 8081]
    assert live_slice_timeouts == [None, None]
    assert len(layout_seeds) == 2
    assert created_payloads[0]["game"]["seed"] == layout_seeds[0]
    assert created_payloads[0]["game"]["game_index"] == 0
    assert created_payloads[1]["game"]["seed"] == layout_seeds[1]
    assert created_payloads[1]["game"]["game_index"] == 0
    assert created_payloads[1]["game"]["game_seed"] == layout_seeds[1]
    assert [
        payload["roster_players"][1]["runtime"]["path"] for payload in created_payloads
    ] == [
        "src/obl/obl_train/outputs/2026-06-16/06-16-12",
        "src/obl/obl_train/outputs/2026-06-16/06-16-12",
    ]


def test_play_delegates_existing_stack_replacement_to_stack_start(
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

        def __init__(self, *, compose_file, control_port):
            assert compose_file == Path("docker-compose.hanabi-live.yml")
            assert control_port == 8081
            self.running = True

        def is_control_api_running(self) -> bool:
            return self.running

        def stop(self, **_kwargs: object) -> None:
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
    monkeypatch.setattr(cli, "DockerComposeStack", ExistingStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "fresh-token")
    monkeypatch.setattr(cli, "run_persistent_single_game", fake_live_slice)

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
    assert lifecycle == ["started", "stopped"]
    output = capsys.readouterr()
    assert "stopping existing stack" not in output.out
    assert "Previous Session Cleanup" not in output.out
    assert "Stop previous Hanabi.live services" not in output.out
    assert "Startup" in output.out
    assert "\nSetup\n" not in output.out
    assert "Start Hanabi.live stack" in output.out
    assert "Create single game" in output.out
    assert "single_game_1300" in output.out


def test_play_delegates_existing_stack_replacement_even_with_admin_token(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "play.yaml"
    config_path.write_text("""
mode: single_game
game:
  seed: 1301
players:
  - human
  - random
""".strip())
    lifecycle: list[str] = []

    def fake_layout(seed: int, *, num_players: int):
        assert seed == 1301
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    class ExistingStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, compose_file, control_port):
            assert compose_file == Path("docker-compose.hanabi-live.yml")
            assert control_port == 8081
            self.running = True

        def is_control_api_running(self) -> bool:
            return self.running

        def stop(self, **_kwargs: object) -> None:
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
                game_id="single_game_1301",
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

    monkeypatch.setenv("HANABI_LIVE_ADMIN_TOKEN", "stale-token")
    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr(cli, "DockerComposeStack", ExistingStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "fresh-token")
    monkeypatch.setattr(cli, "run_persistent_single_game", fake_live_slice)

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
    assert lifecycle == ["started", "stopped"]
    output = capsys.readouterr()
    assert "stopping existing stack" not in output.out
    assert "Previous Session Cleanup" not in output.out
    assert "Stop previous Hanabi.live services" not in output.out
    assert "Start Hanabi.live stack" in output.out
    assert "Create single game" in output.out
    assert "single_game_1301" in output.out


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


def test_play_prints_physical_seat_names_and_writes_controller_binding(
    tmp_path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "seat-names.yaml"
    artifact_path = tmp_path / "resolved.json"
    config_path.write_text(
        """
mode: single_game
game:
  seed: 100
  identity_display: seat_names
  seat_display_names: [Alice, Bob]
players:
  - human:
      location: local
      required_seat: 0
  - random
""".strip(),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        cli,
        "resolve_seeded_initial_layout",
        lambda seed, *, num_players: SeededInitialLayout(
            deck_order=[(0, 0)],
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        ),
    )

    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--identity-display",
            "seat_names",
            "--write-artifact",
            str(artifact_path),
            "--no-start-stack",
        ]
    )

    assert exit_code == 0
    assert "physical seats: 0 Alice, 1 Bob" in capsys.readouterr().out
    payload = json.loads(artifact_path.read_text())
    assert payload["controller_seat_assignments"] == {
        "roster_player_0": "seat_0",
        "roster_player_1": "seat_1",
    }


def test_play_uses_configured_seeded_initial_layout_without_recomputing(
    tmp_path: Path, monkeypatch
) -> None:
    config_path = tmp_path / "play.yaml"
    artifact_path = tmp_path / "resolved.json"
    configured_layout = {
        "deck_order": [{"color": color, "rank": rank} for color, rank in _valid_deck()],
        "seat_order": [1, 0],
        "roster_player_to_seat_id": {"0": "seat_1", "1": "seat_0"},
    }
    config_path.write_text(
        json.dumps(
            {
                "mode": "single_game",
                "game": {"seed": 300},
                "players": ["human", "willflame"],
                "seeded_initial_layout": configured_layout,
            }
        ),
        encoding="utf-8",
    )

    def fail_if_recomputed(seed: int, *, num_players: int):
        raise AssertionError("layout should come from config")

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fail_if_recomputed)

    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--write-artifact",
            str(artifact_path),
            "--no-start-stack",
        ]
    )

    assert exit_code == 0
    payload = json.loads(artifact_path.read_text())
    assert payload["seeded_initial_layout"] == configured_layout


def test_play_write_artifact_preserves_player_name_aliases(
    tmp_path: Path, monkeypatch
) -> None:
    config_path = tmp_path / "play.yaml"
    artifact_path = tmp_path / "resolved.json"
    config_path.write_text("""
mode: single_game
game:
  seed: 120
players:
  - human:
      name: Ravi
  - human:
      location: remote
      name: Alicia
  - human:
      location: remote
      name: Zach
  - willflame:
      name: Willflame
""".strip())

    def fake_layout(seed: int, *, num_players: int):
        assert seed == 120
        assert num_players == 4
        return SeededInitialLayout(
            deck_order=[],
            seat_order=[0, 1, 2, 3],
            roster_player_to_seat_id={
                0: "seat_0",
                1: "seat_1",
                2: "seat_2",
                3: "seat_3",
            },
        )

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)

    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--write-artifact",
            str(artifact_path),
            "--no-start-stack",
        ]
    )

    assert exit_code == 0
    payload = json.loads(artifact_path.read_text())
    assert [player["display_name"] for player in payload["roster_players"]] == [
        "Ravi",
        "Alicia",
        "Zach",
        "Willflame",
    ]
    assert [player["runtime"] for player in payload["roster_players"]] == [
        {"kind": "human", "location": "local"},
        {"kind": "human", "location": "remote"},
        {"kind": "human", "location": "remote"},
        {"kind": "willflame", "convention": "h-group", "level": 1},
    ]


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
            seat_order=[0, 1, 2],
            roster_player_to_seat_id={0: "seat_0", 1: "seat_1", 2: "seat_2"},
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
            seat_order=[0, 1],
            roster_player_to_seat_id={0: "seat_0", 1: "seat_1"},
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
            seat_order=[0, 1],
            roster_player_to_seat_id={0: "seat_0", 1: "seat_1"},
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
    stopped: list[object] = []
    created_payloads: list[dict] = []
    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)

    class FakeStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, compose_file, control_port):
            assert compose_file == compose_path
            assert control_port == 8081

        def start(self) -> None:
            started.append(self)

        def stop(self, **_kwargs: object) -> None:
            stopped.append(self)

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
        replay_path = tmp_path / "replay.json"
        print(f"replay written: {replay_path}")
        return replay_path

    monkeypatch.setattr(cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")
    monkeypatch.setattr(cli, "run_persistent_single_game", fake_live_slice)

    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--compose-file",
            str(compose_path),
            "--no-browser",
        ]
    )

    assert exit_code == 0
    assert len(started) == 1
    assert stopped == started
    assert live_slice_delays == [cli.DEFAULT_BOT_ACTION_DELAY_SECONDS]
    assert created_payloads[0]["game"]["game_seed"] == 300
    assert created_payloads[0]["seeded_initial_layout"]["seat_order"] == [1, 0]
    output = capsys.readouterr().out
    assert "Create single game" in output
    assert "single_game_300" in output
    assert "  join Local Human: http://127.0.0.1:8081/join/roster_player_0" in output
    assert f"replay written: {tmp_path / 'replay.json'}" in output


def test_unified_command_opens_only_the_unified_browser_link(
    tmp_path: Path, monkeypatch
) -> None:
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
            assert compose_file == Path("docker-compose.hanabi-live.yml")
            assert control_port == 8081

        def start(self) -> None:
            pass

        def stop(self, **_kwargs: object) -> None:
            stack_stops.append("stop")

    class FakeClient:
        def __init__(self, *, base_url: str, admin_token: str):
            assert base_url == "http://127.0.0.1:8081"
            assert admin_token

        def create_single_game(self, payload: dict) -> object:
            assert payload["unified"] is True
            return cli.CreatedSingleGame(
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
            pass

        def start(self) -> None:
            pass

        def stop(self) -> None:
            stack_stops.append("stop")

    class IncompatibleClient:
        def __init__(self, *, base_url: str, admin_token: str):
            pass

        def create_single_game(self, payload: dict) -> object:
            return cli.CreatedSingleGame(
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
    exit_code = cli.main(["--unified", "--num-players", "5", *override])

    assert exit_code == 2
    assert (
        "--unified constructs its game without configuration overrides"
        in capsys.readouterr().err
    )


def test_play_mints_willflame_join_sessions_after_game_creation(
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

    class FakeStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, compose_file, control_port):
            assert compose_file == Path("docker-compose.hanabi-live.yml")
            assert control_port == 8081

        def is_control_api_running(self) -> bool:
            return False

        def start(self) -> None:
            sequence.append("stack_start")

        def stop(self, **_kwargs: object) -> None:
            sequence.append("stack_stop")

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
        def __init__(self, *, compose_file: Path, override_dir: Path):
            assert compose_file == Path("docker-compose.hanabi-live.yml")
            assert override_dir == tmp_path
            sequence.append("runtime_built")

        def start(self, specs: list[object]) -> None:
            assert len(specs) == 1
            sequence.append("willflame_services_start")

        def assert_healthy(self) -> None:
            sequence.append("willflame_healthy")

        def shutdown(self) -> None:
            sequence.append("willflame_shutdown")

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
        willflame_runtime_started,
    ) -> Path:
        sequence.append("live_slice")
        assert created_game.game_id == "single_game_310"
        assert isinstance(willflame_runtime, FakeWillflameRuntime)
        assert len(willflame_specs) == 1
        assert willflame_runtime_started is True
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
    monkeypatch.setattr(cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli, "DockerComposeWillflameRuntime", FakeWillflameRuntime)
    monkeypatch.setattr(cli, "run_persistent_single_game", fake_live_slice)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")

    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--replay-dir",
            str(tmp_path),
            "--no-browser",
        ]
    )

    assert exit_code == 0
    assert sequence == [
        "stack_start",
        "create_game",
        "mint_roster_player_1",
        "runtime_built",
        "willflame_services_start",
        "willflame_healthy",
        "live_slice",
        "willflame_shutdown",
        "stack_stop",
    ]


def test_top_level_player_flags_default_to_single_game_with_generated_seed(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    def fake_layout(seed: int, *, num_players: int):
        assert seed == 4242
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    sequence: list[str] = []

    class FakeStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, compose_file, control_port):
            assert compose_file == Path("docker-compose.hanabi-live.yml")
            assert control_port == 8081

        def is_control_api_running(self) -> bool:
            return False

        def start(self) -> None:
            sequence.append("stack_start")

        def stop(self, **_kwargs: object) -> None:
            sequence.append("stack_stop")

    class FakeClient:
        def __init__(self, *, base_url: str, admin_token: str):
            assert base_url == "http://127.0.0.1:8081"
            assert admin_token

        def create_single_game(self, payload: dict) -> object:
            sequence.append("create_game")
            assert payload["mode"] == "single_game"
            assert payload["game"]["seed"] == 4242
            assert payload["game"]["game_index"] == 0
            assert payload["game"]["game_seed"] == 4242
            assert payload["roster_players"][0]["runtime"] == {
                "kind": "human",
                "location": "local",
            }
            assert payload["roster_players"][1]["runtime"] == {
                "kind": "willflame",
                "convention": "h-group",
                "level": 1,
            }
            return cli.CreatedSingleGame(
                game_id="single_game_4242",
                mode="single_game",
                game_seed=4242,
                layout_source="payload",
                seat_order=[1, 0],
                join_links={
                    "roster_player_0": "http://127.0.0.1:8081/join/local-human"
                },
            )

        def create_bot_join_session(
            self, game_id: str, *, roster_player_id: str
        ) -> object:
            assert game_id == "single_game_4242"
            sequence.append(f"mint_{roster_player_id}")
            return cli.CreatedBotJoinSession(
                game_id=game_id,
                roster_player_id=roster_player_id,
                join_credential="bot-token",
                server_url="http://127.0.0.1:1212",
                our_player_index=0,
            )

    class FakeWillflameRuntime:
        def __init__(self, *, compose_file: Path, override_dir: Path):
            assert compose_file == Path("docker-compose.hanabi-live.yml")
            assert override_dir == tmp_path
            sequence.append("runtime_built")

        def start(self, specs: list[object]) -> None:
            assert len(specs) == 1
            sequence.append("willflame_services_start")

        def assert_healthy(self) -> None:
            sequence.append("willflame_healthy")

        def shutdown(self) -> None:
            sequence.append("willflame_shutdown")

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
        willflame_runtime_started,
    ) -> Path:
        sequence.append("live_slice")
        assert created_game.game_id == "single_game_4242"
        assert replay_dir == tmp_path
        assert isinstance(willflame_runtime, FakeWillflameRuntime)
        assert len(willflame_specs) == 1
        assert willflame_runtime_started is True
        assert willflame_specs[0].roster_player_id == "roster_player_1"
        return tmp_path / "replay.json"

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr(cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli, "DockerComposeWillflameRuntime", FakeWillflameRuntime)
    monkeypatch.setattr(cli, "run_persistent_single_game", fake_live_slice)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")
    monkeypatch.setattr("hanabi_live.config.secrets.randbelow", lambda _n: 4242)

    exit_code = cli.main(
        [
            "--player1",
            "human",
            "--player2",
            "willflame",
            "--replay-dir",
            str(tmp_path),
            "--no-browser",
        ]
    )

    assert exit_code == 0
    assert sequence == [
        "stack_start",
        "create_game",
        "mint_roster_player_1",
        "runtime_built",
        "willflame_services_start",
        "willflame_healthy",
        "live_slice",
        "willflame_shutdown",
        "stack_stop",
    ]
    assert "generated seed: 4242" in capsys.readouterr().out


def test_explicit_play_player_flags_work_without_config(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    artifact_path = tmp_path / "resolved.json"

    def fake_layout(seed: int, *, num_players: int):
        assert seed == 5150
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr("hanabi_live.config.secrets.randbelow", lambda _n: 5150)

    exit_code = cli.main(
        [
            "play",
            "--player1",
            "human",
            "--player2",
            "willflame",
            "--write-artifact",
            str(artifact_path),
            "--no-start-stack",
        ]
    )

    assert exit_code == 0
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert payload["mode"] == "single_game"
    assert payload["game"]["seed"] == 5150
    assert payload["game"]["game_index"] == 0
    assert payload["game"]["game_seed"] == 5150
    assert payload["roster_players"][0]["runtime"] == {
        "kind": "human",
        "location": "local",
    }
    assert payload["roster_players"][1]["runtime"] == {
        "kind": "willflame",
        "convention": "h-group",
        "level": 1,
    }
    assert "generated seed: 5150" in capsys.readouterr().out


def test_no_config_player_flags_fill_omitted_lower_slots_with_local_humans(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    artifact_path = tmp_path / "resolved.json"

    def fake_layout(seed: int, *, num_players: int):
        assert seed == 6160
        assert num_players == 3
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[2, 1, 0],
            roster_player_to_seat_id={
                0: "seat_2",
                1: "seat_1",
                2: "seat_0",
            },
        )

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr("hanabi_live.config.secrets.randbelow", lambda _n: 6160)

    exit_code = cli.main(
        [
            "--player2",
            "human.remote",
            "--player3",
            "willflame",
            "--write-artifact",
            str(artifact_path),
            "--no-start-stack",
        ]
    )

    assert exit_code == 0
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert payload["mode"] == "single_game"
    assert payload["game"]["seed"] == 6160
    assert [player["runtime"] for player in payload["roster_players"]] == [
        {"kind": "human", "location": "local"},
        {"kind": "human", "location": "remote"},
        {"kind": "willflame", "convention": "h-group", "level": 1},
    ]
    output = capsys.readouterr().out
    assert "Hanabi Live" in output
    assert "Configuration" in output
    assert "generated seed: 6160" in output
    assert "players: human.local, human.remote, willflame.h-group.level1" in output


def test_pregame_lobby_flag_is_not_supported(monkeypatch, capsys) -> None:
    def fake_layout(seed: int, *, num_players: int):
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)

    with pytest.raises(SystemExit) as excinfo:
        cli.main(
            [
                "--pregame-lobby",
                "--player1",
                "human",
                "--player2",
                "random",
                "--no-start-stack",
            ]
        )

    assert excinfo.value.code == 2
    assert "unrecognized arguments: --pregame-lobby" in capsys.readouterr().err


def test_play_compose_starts_willflame_after_join_sessions_are_minted(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "play.yaml"
    compose_path = tmp_path / "compose.yml"
    config_path.write_text("""
mode: single_game
game:
  seed: 311
players:
  - human:
      name: Ravi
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

        def stop(self, **_kwargs: object) -> None:
            sequence.append("base_stack_stop")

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

        def assert_healthy(self) -> None:
            sequence.append("willflame_healthy")

        def shutdown(self) -> None:
            sequence.append("willflame_shutdown")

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
        willflame_runtime_started,
    ) -> Path:
        sequence.append("live_slice")
        assert willflame_specs[0].runtime == {
            "kind": "willflame",
            "convention": "ref-sieve",
        }
        assert willflame_runtime_started is True
        return tmp_path / "replay.json"

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr(cli, "DockerComposeStack", FakeComposeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(
        cli, "DockerComposeWillflameRuntime", FakeComposeWillflameRuntime
    )
    monkeypatch.setattr(cli, "run_persistent_single_game", fake_live_slice)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")

    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--compose-file",
            str(compose_path),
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
        "willflame_services_start",
        "willflame_healthy",
        "live_slice",
        "willflame_shutdown",
        "base_stack_stop",
    ]
    output = capsys.readouterr().out
    willflame_setup = output.find("Start Willflame bots")
    ready = output.find("Ready")
    assert willflame_setup != -1
    assert ready != -1
    assert willflame_setup < ready
    assert "  join Ravi: http://127.0.0.1:8081/join/local-human" in output
    assert "join Local Human:" not in output
    assert "Keep this terminal open while the session is active." in output
    assert "Press Ctrl-C when finished to shut down the game." in output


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


def test_unified_browser_open_helper_never_falls_back_to_player_links(
    monkeypatch,
) -> None:
    opened_urls: list[str] = []
    created_game = cli.CreatedSingleGame(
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

    with pytest.raises(cli.UnifiedProtocolError, match="protocol is stale"):
        cli._open_local_human_links(created_game, payload)

    assert opened_urls == []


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

        def stop(self, **_kwargs: object) -> None:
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

    def interrupt_persistent_runner(**_kwargs) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr(cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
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


def test_play_rewrites_only_remote_human_links_through_verified_cloudflare(
    tmp_path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "play.yaml"
    compose_path = tmp_path / "compose.yml"
    config_path.write_text("""
mode: single_game
game:
  seed: 301
players:
  - human:
      name: Ravi
  - human:
      location: remote
      name: Alicia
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

        def stop(self, **_kwargs: object) -> None:
            lifecycle.append("stack_stopped")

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
        def __init__(self, *, compose_file: Path):
            assert compose_file == compose_path
            self.public_base_url = "https://quiet-river-123.trycloudflare.com"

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
    monkeypatch.setattr(cli, "CloudflareQuickTunnel", FakeTunnel)
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: opened_urls.append(url))
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")
    monkeypatch.setattr(cli, "run_persistent_single_game", fake_live_slice)

    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--compose-file",
            str(compose_path),
        ]
    )

    assert exit_code == 0
    assert opened_urls == ["http://127.0.0.1:8081/join/local-human"]
    assert created_payloads[0]["roster_players"][1]["location"] == "remote"
    assert "stack_started" in lifecycle
    assert lifecycle.index("tunnel_started") < lifecycle.index("tunnel_verified")
    assert lifecycle.index("tunnel_verified") < lifecycle.index("tunnel_shutdown")
    assert lifecycle.index("tunnel_shutdown") < lifecycle.index("stack_stopped")
    output = capsys.readouterr().out
    assert f"{'Ravi':<16} http://127.0.0.1:8081/join/local-human" in output
    assert (
        f"{'Alicia':<16} " "https://quiet-river-123.trycloudflare.com/join/remote-human"
    ) in output
    assert "Remote Human URL:" not in output
    assert "/models/random" not in output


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
        if text.strip().startswith("Local Human"):
            events.append("print_local")
        elif text.strip().startswith("Remote Human"):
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

        def stop(self, **_kwargs: object) -> None:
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
        def __init__(self, *, compose_file: Path):
            assert compose_file == compose_path
            self.public_base_url = "https://quiet-river-123.trycloudflare.com"

        def start(self) -> None:
            events.append("tunnel_started")

        def verify(self) -> None:
            events.append("tunnel_verified")

        def shutdown(self) -> None:
            events.append("tunnel_shutdown")

    def open_browser(url: str) -> None:
        opened_urls.append(url)
        events.append("open_local")

    def interrupt_persistent_runner(**_kwargs) -> None:
        events.append("persistent_runner")
        raise KeyboardInterrupt

    monkeypatch.setattr(builtins, "print", recording_print)
    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr(cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli, "CloudflareQuickTunnel", FakeTunnel)
    monkeypatch.setattr(cli, "run_persistent_single_game", interrupt_persistent_runner)
    monkeypatch.setattr(cli.webbrowser, "open", open_browser)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")

    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--compose-file",
            str(compose_path),
        ]
    )

    assert exit_code == 130
    assert opened_urls == ["http://127.0.0.1:8081/join/local-human"]
    assert events.index("print_local") > events.index("tunnel_verified")
    assert events.index("open_local") > events.index("tunnel_verified")
    assert events.index("print_remote") > events.index("tunnel_verified")
    output = capsys.readouterr().out
    assert f"{'Local Human':<16} http://127.0.0.1:8081/join/local-human" in output
    assert (
        f"{'Remote Human':<16} "
        "https://quiet-river-123.trycloudflare.com/join/remote-human"
    ) in output


def test_play_cleanup_stops_owned_stack_when_tunnel_shutdown_is_interrupted() -> None:
    events: list[str] = []

    class FakeTunnel:
        def shutdown(self) -> None:
            events.append("tunnel_shutdown")
            raise KeyboardInterrupt

    class FakeStack:
        def stop(self, **_kwargs: object) -> None:
            events.append("stack_stopped")

    with pytest.raises(KeyboardInterrupt):
        cli._cleanup_play_session(
            tunnel=FakeTunnel(),
            stack=FakeStack(),
            interrupted=True,
            owns_stack=True,
        )

    assert events == ["tunnel_shutdown", "stack_stopped"]


def test_play_cleanup_stops_owned_stack_after_normal_completion() -> None:
    events: list[object] = []

    class FakeTunnel:
        def shutdown(self) -> None:
            events.append("tunnel_shutdown")

    class FakeWillflameRuntime:
        def shutdown(self) -> None:
            events.append("willflame_shutdown")

    class FakeStack:
        def stop(self, **kwargs: object) -> None:
            events.append(("stack_stopped", kwargs))

    cli._cleanup_play_session(
        tunnel=FakeTunnel(),
        willflame_runtime=FakeWillflameRuntime(),
        stack=FakeStack(),
        interrupted=False,
        owns_stack=True,
    )

    assert events == [
        "tunnel_shutdown",
        "willflame_shutdown",
        (
            "stack_stopped",
            {"include_remote_profile": False, "remove_orphans": False},
        ),
    ]


def test_willflame_start_failure_shuts_remote_access_and_owned_stack(
    tmp_path: Path,
    monkeypatch,
) -> None:
    events: list[object] = []

    class FakeTunnel:
        def shutdown(self) -> None:
            events.append("tunnel_shutdown")

    class FakeStack:
        def stop(self, **kwargs: object) -> None:
            events.append(("stack_stopped", kwargs))

    def fail_willflame_start(*_args, **_kwargs):
        raise RuntimeError("willflame failed")

    monkeypatch.setattr(
        cli,
        "_start_willflame_runtime_for_session",
        fail_willflame_start,
    )
    args = cli.argparse.Namespace(profile=False)

    with pytest.raises(RuntimeError, match="willflame failed"):
        cli._start_willflame_runtime_with_session_cleanup(
            args,
            control_client=object(),
            session_id="single_game_1",
            payload={},
            replay_dir=tmp_path,
            tunnel=FakeTunnel(),
            stack=FakeStack(),
            owns_stack=True,
        )

    assert events == [
        "tunnel_shutdown",
        (
            "stack_stopped",
            {"include_remote_profile": False, "remove_orphans": True},
        ),
    ]


def test_play_cleanup_starts_owned_shutdown_tasks_concurrently(monkeypatch) -> None:
    output = io.StringIO()
    lock = threading.Lock()
    all_started = threading.Event()
    started: list[str] = []
    completed: list[str] = []
    timed_out: list[str] = []

    def shutdown_action(name: str) -> None:
        with lock:
            started.append(name)
            if len(started) == 3:
                all_started.set()
        if not all_started.wait(timeout=1):
            with lock:
                timed_out.append(name)
        with lock:
            completed.append(name)

    class FakeTunnel:
        def shutdown(self) -> None:
            shutdown_action("tunnel")

    class FakeWillflameRuntime:
        def shutdown(self) -> None:
            shutdown_action("willflame")

    class FakeStack:
        def stop(self, **_kwargs: object) -> None:
            shutdown_action("stack")

    monkeypatch.setattr(cli.sys, "stderr", output)

    cli._cleanup_play_session(
        tunnel=FakeTunnel(),
        willflame_runtime=FakeWillflameRuntime(),
        stack=FakeStack(),
        interrupted=True,
        owns_stack=True,
    )

    assert timed_out == []
    assert sorted(started) == ["stack", "tunnel", "willflame"]
    assert sorted(completed) == ["stack", "tunnel", "willflame"]


def test_play_cleanup_interactive_output_animates_shutdown_rows(
    monkeypatch,
) -> None:
    output = _TtyStringIO()
    lock = threading.Lock()
    all_started = threading.Event()
    release = threading.Event()
    started: list[str] = []

    def shutdown_action(name: str) -> None:
        with lock:
            started.append(name)
            if len(started) == 3:
                all_started.set()
        assert all_started.wait(timeout=1)
        assert release.wait(timeout=1)

    class FakeTunnel:
        def shutdown(self) -> None:
            shutdown_action("tunnel")

    class FakeWillflameRuntime:
        def shutdown(self) -> None:
            shutdown_action("willflame")

    class FakeStack:
        def stop(self, **_kwargs: object) -> None:
            shutdown_action("stack")

    def release_after_all_started() -> None:
        assert all_started.wait(timeout=1)
        release.set()

    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setattr(cli.sys, "stderr", output)
    release_thread = threading.Thread(target=release_after_all_started)
    release_thread.start()

    cli._cleanup_play_session(
        tunnel=FakeTunnel(),
        willflame_runtime=FakeWillflameRuntime(),
        stack=FakeStack(),
        interrupted=True,
        owns_stack=True,
    )
    release_thread.join()

    text = output.getvalue()
    assert "Stop Cloudflare tunnel" in text
    assert "Stop Willflame bots" in text
    assert "Stop Hanabi.live stack" in text
    assert "\033[" in text
    assert "\033[2K" in text
    assert "\033[32mOK\033[0m Stop Cloudflare tunnel" in text
    assert "\033[32mOK\033[0m Stop Willflame bots" in text
    assert "\033[32mOK\033[0m Stop Hanabi.live stack" in text


def test_play_cleanup_reports_and_stops_all_owned_services(monkeypatch) -> None:
    output = io.StringIO()
    events: list[str] = []

    class FakeTunnel:
        def shutdown(self) -> None:
            events.append("tunnel_shutdown")

    class FakeWillflameRuntime:
        def shutdown(self) -> None:
            events.append("willflame_shutdown")

    class FakeStack:
        def stop(self, **_kwargs: object) -> None:
            events.append("stack_stopped")

    monkeypatch.setattr(cli.sys, "stderr", output)

    cli._cleanup_play_session(
        tunnel=FakeTunnel(),
        willflame_runtime=FakeWillflameRuntime(),
        stack=FakeStack(),
        interrupted=True,
        owns_stack=True,
    )

    assert events == [
        "tunnel_shutdown",
        "willflame_shutdown",
        "stack_stopped",
    ]
    text = output.getvalue()
    assert "Shutdown" in text
    assert "  OK Stop Cloudflare tunnel   stopped" in text
    assert "  OK Stop Willflame bots      stopped" in text
    assert "  OK Stop Hanabi.live stack   stopped" in text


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
    stack_instances: list[FakeStack] = []

    class FakeStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, compose_file, control_port):
            stack_instances.append(self)
            return None

        def start(self) -> None:
            lifecycle.append("stack_started")

        def stop(self, **_kwargs: object) -> None:
            lifecycle.append("stack_stopped")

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
        public_base_url = "https://broken-tunnel.trycloudflare.com"

        def __init__(self, *, compose_file: Path):
            assert compose_file == Path("docker-compose.hanabi-live.yml")
            return None

        def start(self) -> None:
            lifecycle.append("tunnel_started")

        def verify(self) -> None:
            lifecycle.append("tunnel_verify_failed")
            raise RuntimeError("HTTP reachability check failed")

        def shutdown(self) -> None:
            lifecycle.append("tunnel_shutdown")

    def fail_if_called(**_kwargs):
        raise AssertionError(
            "single game should not run when tunnel verification fails"
        )

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr(cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli, "CloudflareQuickTunnel", FailingTunnel)
    monkeypatch.setattr(cli, "run_persistent_single_game", fail_if_called)

    exit_code = cli.main(["play", "--config", str(config_path), "--no-browser"])

    assert exit_code == 1
    assert "stack_started" in lifecycle
    assert lifecycle.index("tunnel_started") < lifecycle.index("tunnel_verify_failed")
    assert lifecycle.index("tunnel_verify_failed") < lifecycle.index("tunnel_shutdown")
    assert lifecycle.index("tunnel_shutdown") < lifecycle.index("stack_stopped")
    assert len(stack_instances) == 1
    output = capsys.readouterr()
    assert "Start Cloudflare tunnel" in output.out
    assert "https://broken-tunnel.trycloudflare.com" not in output.out
    assert "Verify public tunnel" in output.out
    assert "Remote Human URL:" not in output.out
    assert "HTTP reachability check failed" in output.err


def test_play_remote_human_uses_cloudflare_tunnel_without_ngrok_token_by_default(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "play.yaml"
    replay_dir = tmp_path / "replays"
    config_path.write_text("""
mode: single_game
game:
  seed: 309
players:
  - human: remote
  - random
""".strip())
    events: list[str] = []

    def fake_layout(seed: int, *, num_players: int):
        events.append("layout")
        assert seed == 309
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

        def is_control_api_running(self) -> bool:
            return False

        def start(self) -> None:
            events.append("stack_start")

        def stop(self, **_kwargs: object) -> None:
            events.append("stack_stop")

    class FakeClient:
        def __init__(self, *, base_url: str, admin_token: str):
            assert base_url == "http://127.0.0.1:8081"
            assert admin_token

        def create_single_game(self, payload: dict) -> object:
            events.append("create_game")
            return cli.CreatedSingleGame(
                game_id="single_game_309",
                mode="single_game",
                game_seed=309,
                layout_source="payload",
                seat_order=[1, 0],
                join_links={
                    "roster_player_0": "http://127.0.0.1:8081/join/remote-human",
                },
            )

    class FakeCloudflareTunnel:
        public_base_url = "https://quiet-river-123.trycloudflare.com"

        def __init__(self, *, compose_file: Path):
            assert compose_file == Path("docker-compose.hanabi-live.yml")

        def start(self) -> None:
            events.append("tunnel_start")

        def verify(self) -> None:
            events.append("tunnel_verify")

        def shutdown(self) -> None:
            events.append("tunnel_shutdown")

    def fake_live_slice(**_kwargs) -> Path:
        events.append("live_slice")
        return replay_dir / "replay.json"

    monkeypatch.delenv("HANABI_LIVE_TUNNEL_PROVIDER", raising=False)
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr(cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(
        cli, "CloudflareQuickTunnel", FakeCloudflareTunnel, raising=False
    )
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")
    monkeypatch.setattr(cli, "run_persistent_single_game", fake_live_slice)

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

    output = capsys.readouterr()
    assert exit_code == 0
    assert events.index("tunnel_start") < events.index("tunnel_verify")
    assert events.index("tunnel_shutdown") < events.index("stack_stop")
    assert "https://quiet-river-123.trycloudflare.com/join/remote-human" in output.out
    assert "NGROK_AUTHTOKEN" not in output.out
    assert "NGROK_AUTHTOKEN" not in output.err
    assert "ngrok" not in output.out.lower()


def test_remote_setup_starts_cloudflare_after_stack_start_and_prints_summary(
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
        if text.strip().startswith("Remote Human"):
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

        def __init__(self, *, compose_file, control_port):
            assert compose_file == Path("docker-compose.hanabi-live.yml")
            assert control_port == 8081

        def is_control_api_running(self) -> bool:
            return False

        def start(self) -> None:
            events.append("stack_start_begin")
            if tunnel_started.wait(timeout=0.2):
                events.append("tunnel_raced_stack_start")
            events.append("stack_start_end")

        def stop(self, **_kwargs: object) -> None:
            events.append("stack_stop")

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
        public_base_url = "https://quiet-river-123.trycloudflare.com"

        def __init__(self, *, compose_file: Path):
            assert compose_file == Path("docker-compose.hanabi-live.yml")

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
    monkeypatch.setattr(cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli, "CloudflareQuickTunnel", FakeTunnel)
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: opened_urls.append(url))
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")
    monkeypatch.setattr(cli, "run_persistent_single_game", fake_live_slice)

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
    assert "tunnel_raced_stack_start" not in events
    assert events.index("stack_start_end") < events.index("tunnel_start")
    assert events.index("tunnel_start") < events.index("tunnel_verify")
    assert events.index("tunnel_verify") > events.index("create_game")
    assert events.index("summary_remote_link") > events.index("create_game")
    assert events.index("summary_remote_link") > events.index("tunnel_verify")
    assert events.index("tunnel_shutdown") < events.index("stack_stop")
    assert opened_urls == ["http://127.0.0.1:8081/join/local-human"]
    output = capsys.readouterr().out
    assert "Status: ready" in output
    assert "Startup complete" not in output
    assert "single_game single_game_304" not in output
    assert "Local human link" in output
    assert "Local human links" not in output
    assert f"{'Local Human':<16} http://127.0.0.1:8081/join/local-human" in output
    assert "Remote human link" in output
    assert "Remote human links" not in output
    assert (
        f"{'Remote Human':<16} "
        "https://quiet-river-123.trycloudflare.com/join/remote-human"
    ) in output
    assert (
        output.count("https://quiet-river-123.trycloudflare.com/join/remote-human") == 1
    )
    assert "Remote Human URL:" not in output
    assert "Next steps" not in output
    assert "Keep this terminal open while the session is active." in output
    assert "Press Ctrl-C when finished to shut down the game." in output
    assert "/models" not in output


def test_play_multiple_remote_humans_share_one_cloudflare_base_with_distinct_links(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "play.yaml"
    replay_dir = tmp_path / "replays"
    config_path.write_text("""
mode: single_game
game:
  seed: 306
players:
  - human:
      location: remote
      name: Alicia
  - human:
      location: remote
      name: Zach
  - random
""".strip())
    events: list[str] = []
    tunnel_instances: list[object] = []

    def fake_layout(seed: int, *, num_players: int):
        assert seed == 306
        assert num_players == 3
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[2, 1, 0],
            roster_player_to_seat_id={0: "seat_2", 1: "seat_1", 2: "seat_0"},
        )

    class FakeStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, compose_file, control_port):
            assert compose_file == Path("docker-compose.hanabi-live.yml")
            assert control_port == 8081

        def is_control_api_running(self) -> bool:
            return False

        def start(self) -> None:
            events.append("stack_start")

        def stop(self, **_kwargs: object) -> None:
            events.append("stack_stop")

    class FakeClient:
        def __init__(self, *, base_url: str, admin_token: str):
            assert base_url == "http://127.0.0.1:8081"
            assert admin_token

        def create_single_game(self, payload: dict) -> object:
            events.append("create_game")
            return cli.CreatedSingleGame(
                game_id="single_game_306",
                mode="single_game",
                game_seed=306,
                layout_source="payload",
                seat_order=[2, 1, 0],
                join_links={
                    "roster_player_0": "http://127.0.0.1:8081/join/remote-human-a",
                    "roster_player_1": "http://127.0.0.1:8081/join/remote-human-b",
                },
            )

    class FakeTunnel:
        public_base_url = "https://quiet-river-123.trycloudflare.com"

        def __init__(self, *, compose_file: Path):
            assert compose_file == Path("docker-compose.hanabi-live.yml")
            tunnel_instances.append(self)

        def start(self) -> None:
            events.append("tunnel_start")

        def verify(self) -> None:
            events.append("tunnel_verify")

        def shutdown(self) -> None:
            events.append("tunnel_shutdown")

    def fake_live_slice(**_kwargs) -> Path:
        events.append("live_slice")
        return replay_dir / "replay.json"

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr(cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(cli, "CloudflareQuickTunnel", FakeTunnel)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")
    monkeypatch.setattr(cli, "run_persistent_single_game", fake_live_slice)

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

    assert exit_code == 0
    assert len(tunnel_instances) == 1
    assert events.count("tunnel_start") == 1
    assert events.count("tunnel_verify") == 1
    assert events.count("tunnel_shutdown") == 1
    assert events.index("tunnel_verify") < events.index("live_slice")
    assert events.index("live_slice") < events.index("tunnel_shutdown")
    assert events.index("tunnel_shutdown") < events.index("stack_stop")
    output = capsys.readouterr().out
    assert "Remote human links" in output
    assert (
        f"{'Alicia':<16} "
        "https://quiet-river-123.trycloudflare.com/join/remote-human-a"
    ) in output
    assert (
        f"{'Zach':<16} " "https://quiet-river-123.trycloudflare.com/join/remote-human-b"
    ) in output
    assert output.count("https://quiet-river-123.trycloudflare.com/join/") == 2
    assert "remote-human-a" in output
    assert "remote-human-b" in output
    assert "http://127.0.0.1:8081/join/remote-human" not in output


def test_remote_setup_does_not_start_tunnel_when_stack_start_fails(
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

        def __init__(self, *, compose_file, control_port):
            assert compose_file == Path("docker-compose.hanabi-live.yml")
            assert control_port == 8081

        def is_control_api_running(self) -> bool:
            return False

        def start(self) -> None:
            events.append("stack_failed")
            raise RuntimeError("stack startup failed")

        def stop(self) -> None:
            events.append("stack_stop")

    class LateStartingTunnel:
        public_base_url = "https://quiet-river-123.trycloudflare.com"

        def __init__(self, *, compose_file: Path):
            assert compose_file == Path("docker-compose.hanabi-live.yml")
            self.running = False
            self.shutdown_calls = 0
            tunnel_instances.append(self)

        def start(self) -> None:
            events.append("tunnel_start")
            self.running = True

        def verify(self) -> None:
            events.append("tunnel_verify")

        def shutdown(self) -> None:
            self.shutdown_calls += 1
            events.append("tunnel_shutdown")
            if self.running:
                self.running = False

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr(cli, "DockerComposeStack", FailingStack)
    monkeypatch.setattr(cli, "CloudflareQuickTunnel", LateStartingTunnel)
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
    # Stack.start owns cleanup and ownership-release for its own failure path.
    assert events == ["stack_failed"]
    assert len(tunnel_instances) == 1
    assert not tunnel_instances[0].running
    assert tunnel_instances[0].shutdown_calls == 0
    output = capsys.readouterr()
    assert "Remote Human URL:" not in output.out
    assert "stack startup failed" in output.err


def test_remote_join_access_shuts_down_on_keyboard_interrupt(
    tmp_path: Path, monkeypatch
) -> None:
    events: list[str] = []

    class InterruptingTunnel:
        public_base_url = "https://quiet-river-123.trycloudflare.com"

        def __init__(
            self, *, compose_file: Path = Path("docker-compose.hanabi-live.yml")
        ):
            assert compose_file == Path("docker-compose.hanabi-live.yml")

        def start(self) -> None:
            events.append("tunnel_started")

        def verify(self) -> None:
            events.append("tunnel_verify_interrupted")
            raise KeyboardInterrupt

        def shutdown(self) -> None:
            events.append("tunnel_shutdown")

    monkeypatch.setattr(cli, "CloudflareQuickTunnel", InterruptingTunnel)

    with pytest.raises(KeyboardInterrupt):
        cli._start_remote_join_access()

    assert events == [
        "tunnel_started",
        "tunnel_verify_interrupted",
        "tunnel_shutdown",
    ]


def test_remote_join_access_retries_unreachable_cloudflare_url(monkeypatch) -> None:
    events: list[str] = []
    start_calls = 0

    class FlakyTunnel:
        public_base_url: str | None = None

        def __init__(
            self, *, compose_file: Path = Path("docker-compose.hanabi-live.yml")
        ):
            assert compose_file == Path("docker-compose.hanabi-live.yml")

        def start(self) -> None:
            nonlocal start_calls
            start_calls += 1
            self.public_base_url = (
                "https://cached-nxdomain.trycloudflare.com"
                if start_calls == 1
                else "https://quiet-river-123.trycloudflare.com"
            )
            events.append(f"start:{self.public_base_url}")

        def verify(self) -> None:
            events.append(f"verify:{self.public_base_url}")
            if self.public_base_url == "https://cached-nxdomain.trycloudflare.com":
                raise cli.CloudflareTunnelError(
                    "HTTP reachability check failed for Cloudflare Quick Tunnel."
                )

        def shutdown(self) -> None:
            events.append(f"shutdown:{self.public_base_url}")
            self.public_base_url = None

    monkeypatch.setattr(cli, "CloudflareQuickTunnel", FlakyTunnel)

    remote_access = cli._start_remote_join_access()
    assert remote_access.public_base_url == "https://quiet-river-123.trycloudflare.com"

    remote_access.shutdown()

    assert events == [
        "start:https://cached-nxdomain.trycloudflare.com",
        "verify:https://cached-nxdomain.trycloudflare.com",
        "shutdown:https://cached-nxdomain.trycloudflare.com",
        "start:https://quiet-river-123.trycloudflare.com",
        "verify:https://quiet-river-123.trycloudflare.com",
        "shutdown:https://quiet-river-123.trycloudflare.com",
    ]


def test_play_does_not_start_tunnel_for_bot_only_single_game(
    tmp_path, monkeypatch, capsys
) -> None:
    stack_stops: list[str] = []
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

        def stop(self, **_kwargs: object) -> None:
            stack_stops.append("stop")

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
        def __init__(self, **_kwargs):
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
    tmp_path: Path, monkeypatch, capsys
) -> None:
    for module_name in (
        "hanabi_live.hsm_capability",
        "hanabi_live.hsm_diagnostics",
        "hanabi_live.hsm_inspector",
    ):
        assert importlib.util.find_spec(module_name) is None

    class MissingHSMModules(importlib.abc.MetaPathFinder):
        """Reject imports of modules unavailable to the normal live route."""

        def find_spec(self, fullname, path, target=None):
            """Raise when normal live execution reaches an HSM module."""

            if fullname in {
                "hanabi_live.hsm_diagnostics",
                "hanabi_live.hsm_inspector",
            } or fullname.startswith("obl.obl_train.conventions.h_group"):
                raise ModuleNotFoundError(f"{fullname} is unavailable")
            return None

    for module_name in tuple(sys.modules):
        if module_name in {
            "hanabi_live.cli",
            "hanabi_live.config",
            "hanabi_live.single_game",
            "hanabi_live.hsm_diagnostics",
            "hanabi_live.hsm_inspector",
        } or module_name.startswith("obl.obl_train.conventions.h_group"):
            monkeypatch.delitem(sys.modules, module_name)
    monkeypatch.setattr(sys, "meta_path", [MissingHSMModules(), *sys.meta_path])
    live_cli = importlib.import_module("hanabi_live.cli")

    stack_stops: list[str] = []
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

        def stop(self, **_kwargs: object) -> None:
            stack_stops.append("stop")

    class FakeClient:
        submitted_actions: list[dict] = []
        status_calls = 0

        def __init__(self, *, base_url: str, admin_token: str):
            assert base_url == "http://127.0.0.1:8081"
            assert admin_token

        def create_single_game(self, payload: dict) -> object:
            return live_cli.CreatedSingleGame(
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
            if self.status_calls > 2:
                raise KeyboardInterrupt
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

    monkeypatch.setattr(live_cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr(live_cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(live_cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(live_cli.secrets, "token_urlsafe", lambda _n: "token")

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

        def stop(self, **_kwargs: object) -> None:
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
    monkeypatch.setattr(cli, "run_persistent_single_game", interrupting_live_slice)
    monkeypatch.setattr(cli.webbrowser, "open", lambda _url: None)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")

    exit_code = cli.main(["play", "--config", str(config_path)])

    assert exit_code == 130
    assert len(stack_instances) == 1
    assert stack_instances[0].started
    assert stack_instances[0].stopped


def test_play_creates_pregame_table_and_runs_repeated_slice(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    stack_stops: list[str] = []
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

        def stop(self, **_kwargs: object) -> None:
            stack_stops.append("stop")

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
        ]
    )

    assert exit_code == 0
    assert stack_stops == ["stop"]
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
    assert "Create pregame table" in output
    assert "pregame_table_800" in output
    assert "current game index: 0" in output
    assert "  join Local Human: http://127.0.0.1:8081/join/local-human" in output
    assert "Keep this terminal open while the session is active." in output
    assert "Press Ctrl-C when finished to shut down the game." in output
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

        def stop(self, **_kwargs: object) -> None:
            lifecycle.append("stack_stopped")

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
        def __init__(self, *, compose_file: Path):
            assert compose_file == Path("docker-compose.hanabi-live.yml")
            return None

        public_base_url = "https://quiet-river-123.trycloudflare.com"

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
    monkeypatch.setattr(cli, "CloudflareQuickTunnel", FakeTunnel)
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
        ]
    )

    assert exit_code == 0
    assert "stack_started" in lifecycle
    assert lifecycle.index("tunnel_started") < lifecycle.index("tunnel_verified")
    assert lifecycle.index("tunnel_verified") < lifecycle.index("pregame_slice_started")
    assert lifecycle.index("pregame_slice_started") < lifecycle.index("tunnel_shutdown")
    assert lifecycle.index("tunnel_shutdown") < lifecycle.index("stack_stopped")
    assert [payload["game_seed"] for payload in published_layouts] == [900, 901]
    output = capsys.readouterr().out
    assert "Remote human link" in output
    assert "Remote human links" not in output
    assert (
        f"{'Remote Human':<16} "
        "https://quiet-river-123.trycloudflare.com/join/remote-human"
    ) in output
    assert "Remote Human URL:" not in output
    assert "Press Ctrl-C when finished to shut down the game." in output
