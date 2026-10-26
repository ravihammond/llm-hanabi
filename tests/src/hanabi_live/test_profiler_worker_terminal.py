"""Exercise the worker shell through the browser terminal wire protocol."""

import json
import os
import re
from pathlib import Path
from urllib.request import urlopen

import psutil
from websockets.sync.client import connect

from hanabi_live.browser_terminal import BrowserTerminal


def terminal_endpoint(terminal: BrowserTerminal) -> str:
    """Read the browser bootstrap's public WebSocket endpoint.

    Args:
        terminal: Scenario value for terminal.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the terminal endpoint behavior used by this scenario.
    target = "http://127.0.0.1:1212/join/local-viewer"
    with urlopen(terminal.launch_url(target), timeout=2) as response:
        assignment = re.search(
            r"window\.name=(.*);location\.replace", response.read().decode()
        )
    return json.loads(json.loads(assignment.group(1)))["endpoint"]


def receive_output(connection, marker: bytes) -> bytes:
    """Read terminal output until the requested command has printed its marker.

    Args:
        connection: Scenario value for connection.
        marker: Scenario value for marker.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the receive output behavior used by this scenario.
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
    """Switch between real shells without sharing environment or rerunning jobs.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the worker and turn shells keep independent child environments scenario and
    # check its observable outcome.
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
    """Replacement attempts discard their socket location and terminal history.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the reset replaces the attempt socket directory scenario and check its
    # observable outcome.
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


def _shell_identity(connection) -> tuple[int, bytes]:
    """Read the selected persistent shell's PID and retained environment.

    Args:
        connection: Attached browser terminal WebSocket.

    Returns:
        Shell PID and output through its unique completion marker.
    """
    # Octal spelling keeps echoed input from masquerading as completed output.
    connection.send(
        b'printf "\\167\\157\\162\\153\\145\\162-proof:%s:%s\\037\\n" '
        b'"$$" "${WORKER_TOKEN-unset}"\n'
    )
    output = receive_output(connection, b"\x1f")
    match = re.search(rb"worker-proof:(\d+):([^\r\n]+)", output)
    assert match is not None, output
    return int(match.group(1)), output


def test_reset_preserves_worker_and_discards_previous_attempt(
    tmp_path: Path, monkeypatch
) -> None:
    """Retain the worker shell while replacing turn shells and their history.

    Args:
        tmp_path: Isolated shell startup directory.
        monkeypatch: Environment isolation for the real terminal subprocesses.
    """
    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    with BrowserTerminal(repository_root=tmp_path, profiler=True) as terminal:
        terminal.reset_sessions()
        directory = terminal.session_directory
        socket_marker = directory / "hsm.sock"
        socket_marker.touch()
        terminal.start_session("worker", ("printf", "previous-worker-output"))
        terminal.start_session(0, ("printf", "previous-turn-output"))
        endpoint = terminal_endpoint(terminal)
        with connect(endpoint, origin="http://127.0.0.1:1212", proxy=None) as browser:
            receive_output(browser, b"previous-turn-output")
            turn_pid, _ = _shell_identity(browser)
            browser.send(json.dumps({"type": "select-boundary", "boundary": "worker"}))
            receive_output(browser, b"previous-worker-output")
            browser.send(b"export WORKER_TOKEN=saved-worker\n")
            worker_pid, _ = _shell_identity(browser)

        # A compatible restart keeps the actual worker and its socket location.
        terminal.reset_sessions(preserve_worker=True)
        assert terminal.session_directory == directory
        assert socket_marker.exists()
        assert not psutil.pid_exists(turn_pid)
        terminal.start_session(0, ("printf", "replacement-turn-output"))
        with connect(endpoint, origin="http://127.0.0.1:1212", proxy=None) as browser:
            output = receive_output(browser, b"replacement-turn-output")
            assert b"previous-turn-output" not in output
            browser.send(json.dumps({"type": "select-boundary", "boundary": "worker"}))
            retained_pid, output = _shell_identity(browser)
            assert retained_pid == worker_pid
            assert b":saved-worker" in output
            assert b"previous-worker-output" not in output

    # Ordinary shutdown still owns and removes every retained resource.
    assert not directory.exists()
    assert not psutil.pid_exists(worker_pid)
