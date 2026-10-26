"""External process and HTTP fixtures for lifecycle profiling tests."""

from __future__ import annotations

import json
import os
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Self

from hanabi_live import stack as stack_module
from tests.src.hanabi_live.cli_test_support import _valid_deck

PROFILE_DOCKER_SCRIPT = """#!/bin/sh
printf '%s\\n' "$*" >> "$FAKE_DOCKER_LOG"
if [ "$FAKE_DOCKER_FAILURE" != "compose" ]; then
  if [ "$1" = "inspect" ]; then
    printf '%s\\n' "$FAKE_SOURCE_FINGERPRINT"
    exit 0
  fi
  case "$*" in
    *"ps -q hanabi-live-server"*) echo "server-container"; exit 0 ;;
  esac
fi
remote=0
up=0
for argument in "$@"; do
  if [ "$argument" = "remote" ]; then remote=1; fi
  if [ "$argument" = "up" ]; then up=1; fi
done
if [ "$FAKE_DOCKER_FAILURE" = "compose" ] && [ "$up" = 1 ]; then
  echo 'simulated compose failure' >&2
  exit 42
fi
if [ "$FAKE_DOCKER_FAILURE" = "tunnel" ] && [ "$remote" = 1 ] && [ "$up" = 1 ]; then
  echo 'simulated tunnel failure' >&2
  exit 42
fi
if [ "$up" = 1 ]; then : > "$FAKE_DOCKER_UP_MARKER"; fi
exit 0
"""


def profile_config(tmp_path: Path, players: list) -> Path:
    """Write a deterministic two-seat game without invoking JAX.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        players: Scenario value for players.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the profile config behavior used by this scenario.
    path = tmp_path / "profile.yaml"
    path.write_text(
        json.dumps(
            {
                "mode": "single_game",
                "game": {"seed": 300},
                "players": players,
                "seeded_initial_layout": {
                    "deck_order": [
                        {"color": color, "rank": rank} for color, rank in _valid_deck()
                    ],
                    "seat_order": [0, 1],
                    "roster_player_to_seat_id": {"0": "seat_0", "1": "seat_1"},
                },
            }
        ),
        encoding="utf-8",
    )
    return path


def install_profile_docker(
    tmp_path: Path, monkeypatch, *, failure: str = ""
) -> tuple[Path, Path]:
    """Install a fake Docker executable that records calls and models the chosen failure.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        failure: Scenario value for failure.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the install profile docker behavior used by this scenario.
    docker_dir = tmp_path / "bin"
    docker_dir.mkdir()
    executable = docker_dir / "docker"
    executable.write_text(PROFILE_DOCKER_SCRIPT, encoding="utf-8")
    executable.chmod(0o755)
    marker, log = tmp_path / "compose-up", tmp_path / "docker.log"
    monkeypatch.setenv("PATH", f"{docker_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("FAKE_DOCKER_UP_MARKER", str(marker))
    monkeypatch.setenv("FAKE_DOCKER_LOG", str(log))
    monkeypatch.setenv("FAKE_DOCKER_FAILURE", failure)
    monkeypatch.setenv("FAKE_SOURCE_FINGERPRINT", "profile-test-source")
    monkeypatch.setattr(
        stack_module, "source_fingerprint", lambda _repo: "profile-test-source"
    )
    return marker, log


def unused_control_port() -> int:
    """Reserve an ephemeral loopback port for the delayed control API startup.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the unused control port behavior used by this scenario.
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        return int(reservation.getsockname()[1])


class ProfileControlHandler(BaseHTTPRequestHandler):
    """Serve the two control endpoints used by actual profile startup."""

    def do_GET(self) -> None:
        """Answer the stack's real HTTP readiness probe."""
        # Preserve the do GET behavior used by this scenario.
        assert self.path == "/health"
        self._send_json({"status": "ok"})

    def do_POST(self) -> None:
        """Validate the create request and return the configured participant links."""
        # Preserve the do POST behavior used by this scenario.
        assert self.path == "/research/single-game"
        payload = json.loads(
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
        )
        assert payload["mode"] == "single_game"
        if self.server.expect_random_bot:
            assert payload["roster_players"][1]["runtime"]["kind"] == "random"
            links = {"roster_player_0": "http://localhost/join/human"}
        else:
            links = {
                "roster_player_0": "http://localhost/join/local",
                "roster_player_1": "http://localhost/join/remote",
            }
        self._send_json(
            {
                "game_id": "single_game_300",
                "mode": "single_game",
                "game_seed": 300,
                "layout_source": "payload",
                "seat_order": [0, 1],
                "join_links": links,
                "table_id": 1,
            },
            status=201,
        )

    def log_message(self, _format: str, *_args: object) -> None:
        """Keep ordinary HTTP access logging out of captured CLI output.

        Args:
            _format: Scenario value for format.
            _args: Scenario value for args.
        """
        # Supply the deterministic response expected at this test boundary.
        return

    def _send_json(self, payload: dict, *, status: int = 200) -> None:
        """Write one real HTTP JSON response.

        Args:
            payload: Scenario payload supplied to the boundary.
            status: Scenario value for status.
        """
        # Preserve the send json behavior used by this scenario.
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class ProfileControlServer:
    """Start the HTTP authority only after the fake Compose process launches it."""

    def __init__(self, marker: Path, *, expect_random_bot: bool) -> None:
        """Retain readiness signals and an unused control API port.

        Args:
            marker: Scenario value for marker.
            expect_random_bot: Scenario value for expect random bot.
        """
        # Keep the scenario state on this double for later observations.
        self.marker = marker
        self.expect_random_bot = expect_random_bot
        self.port = unused_control_port()
        self.stop = threading.Event()
        self.started = threading.Event()
        self.errors: list[BaseException] = []
        self.server: ThreadingHTTPServer | None = None
        self.thread = threading.Thread(target=self._serve, daemon=True)

    def __enter__(self) -> Self:
        """Begin watching for the Compose startup marker.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the enter behavior used by this scenario.
        self.thread.start()
        return self

    def __exit__(self, *_exception) -> None:
        """Stop and join every server resource created by this fixture.

        Args:
            _exception: Scenario value for exception.
        """
        # Preserve the exit behavior used by this scenario.
        self.stop.set()
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
        self.thread.join(timeout=2)

    def _serve(self) -> None:
        """Bind the real HTTP server after its external process reports startup."""
        # Preserve the serve behavior used by this scenario.
        while not self.marker.exists():
            if self.stop.wait(0.01):
                return
        try:
            self.server = ThreadingHTTPServer(
                ("127.0.0.1", self.port), ProfileControlHandler
            )
            self.server.expect_random_bot = self.expect_random_bot
            self.started.set()
            self.server.serve_forever()
        except (OSError, RuntimeError) as error:
            self.errors.append(error)
            self.started.set()


class ProfileStack:
    """Count cleanup ownership without invoking an external process."""

    control_base_url = "http://127.0.0.1:8081"

    def __init__(self) -> None:
        """Start with no completed cleanup operations."""
        # Keep the scenario state on this double for later observations.
        self.stop_calls = 0

    def start(self) -> None:
        # Preserve the start behavior used by this scenario.
        """Represent a successful authority startup."""

    def stop(self) -> None:
        """Record one stack cleanup operation."""
        # Preserve the stop behavior used by this scenario.
        self.stop_calls += 1


class FailingCreationClient:
    """Fail at the HTTP creation boundary after stack startup."""

    def __init__(self, *, base_url: str, admin_token: str) -> None:
        # Keep the scenario state on this double for later observations.
        """Accept the ordinary authenticated client constructor.

        Args:
            base_url: Scenario value for base url.
            admin_token: Scenario value for admin token.
        """

    def create_single_game(self, payload: dict) -> object:
        """Expose the Single Game creation failure to lifecycle cleanup.

        Args:
            payload: Scenario payload supplied to the boundary.
        """
        # Reproduce the boundary failure that the caller must handle.
        raise RuntimeError("create failed")

    def create_pregame_table(self, payload: dict) -> object:
        """Expose the Pregame Table creation failure to lifecycle cleanup.

        Args:
            payload: Scenario payload supplied to the boundary.
        """
        # Reproduce the boundary failure that the caller must handle.
        raise RuntimeError("create table failed")
