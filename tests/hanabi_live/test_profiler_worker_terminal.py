"""Exercise the worker shell through the browser terminal wire protocol."""

import json
import os
import re
from pathlib import Path
from urllib.request import urlopen

from websockets.sync.client import connect

from hanabi_live.browser_terminal import BrowserTerminal


def terminal_endpoint(terminal: BrowserTerminal) -> str:
    """Read the browser bootstrap's public WebSocket endpoint."""
    target = "http://127.0.0.1:1212/join/local-viewer"
    with urlopen(terminal.launch_url(target), timeout=2) as response:
        assignment = re.search(
            r"window\.name=(.*);location\.replace", response.read().decode()
        )
    return json.loads(json.loads(assignment.group(1)))["endpoint"]


def receive_output(connection, marker: bytes) -> bytes:
    """Read terminal output until the requested command has printed its marker."""
    output = bytearray()
    while marker not in output:
        try:
            message = connection.recv(timeout=5)
        except TimeoutError:
            raise AssertionError(
                f"Terminal did not print {marker!r}; received {bytes(output)!r}"
            ) from None
        if isinstance(message, bytes):
            output.extend(message)
    return bytes(output)


def test_worker_and_turn_shells_keep_independent_child_environments(
    tmp_path: Path, monkeypatch
) -> None:
    """Switch between real shells without sharing environment or rerunning jobs."""
    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    monkeypatch.delenv("HSM_PROFILER_SOCKET", raising=False)
    with BrowserTerminal(repository_root=tmp_path, profiler=True) as terminal:
        terminal.reset_sessions()
        terminal.start_session("worker", ("printf", "worker-ready"))
        terminal.start_session(
            0,
            ("sh", "-c", 'printf "socket=%s\\n" "$HSM_PROFILER_SOCKET"'),
            environment={"HSM_PROFILER_SOCKET": "/tmp/turn-worker.sock"},
        )
        with connect(
            terminal_endpoint(terminal), origin="http://127.0.0.1:1212", proxy=None
        ) as connection:
            assert b"socket=/tmp/turn-worker.sock" in receive_output(
                connection, b"socket=/tmp/turn-worker.sock"
            )
            connection.send(
                json.dumps({"type": "select-boundary", "boundary": "worker"})
            )
            receive_output(connection, b"worker-ready")
            connection.send(
                b'printf "worker-socket=%s\\n" "${HSM_PROFILER_SOCKET-unset}"\n'
            )
            receive_output(connection, b"worker-socket=unset")
            connection.send(json.dumps({"type": "select-boundary", "boundary": 0}))
            receive_output(connection, b"socket=/tmp/turn-worker.sock")
    assert "HSM_PROFILER_SOCKET" not in os.environ


def test_reset_replaces_the_attempt_socket_directory(tmp_path: Path) -> None:
    """Replacement attempts discard their socket location and terminal history."""
    with BrowserTerminal(repository_root=tmp_path, profiler=True) as terminal:
        terminal.reset_sessions()
        previous = terminal.session_directory
        (previous / "hsm.sock").touch()
        terminal.reset_sessions()
        current = terminal.session_directory
        assert current.is_dir()
        assert current != previous
        assert not previous.exists()
    assert not current.exists()
