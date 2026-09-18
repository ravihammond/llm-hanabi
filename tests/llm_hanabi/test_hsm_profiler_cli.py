"""Public command behavior for lightweight profiler clients."""

import subprocess
import sys
import json
import os
import socket
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("arguments", (["--num-games", "1"], ["--inspect-boundary"]))
def test_standalone_computation_owns_cache_diagnostics(monkeypatch, arguments):
    """Wrap each standalone calculation in the shared diagnostic scope.

    Args:
        monkeypatch: Replace external computation and diagnostic output boundaries.
        arguments: Public rollout or inspection command arguments.
    """
    from rl.hsm_profiler.command import main

    # Keep this dispatch test lightweight while observing the scope around work.
    events = []

    @contextmanager
    def diagnostics():
        """Record entry and exit around the ordinary calculation call.

        Yields:
            None while the enclosed workload runs.
        """

        # Record entry before yielding to the workload and record exit when that workload
        # completes.
        events.append("enter")
        yield
        events.append("exit")

    def run(config):
        """Stand in for the expensive workload at its existing module boundary.

        Args:
            config: Parsed profiler configuration received by the inert workload.

        Returns:
            Zero, representing successful completion of the inert workload.
        """

        # Record dispatch at the workload boundary and return the successful stub status.
        events.append("run")
        return 0

    monkeypatch.delenv("HSM_PROFILER_SOCKET", raising=False)
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", "/private/tmp/dispatch-unused")
    monkeypatch.setenv("XLA_FLAGS", "")
    monkeypatch.setitem(
        sys.modules,
        "rl.hsm_profiler.cache_diagnostics",
        SimpleNamespace(compilation_diagnostics=diagnostics),
    )
    monkeypatch.setitem(
        sys.modules,
        "rl.conventions.h_group.profiler.command",
        SimpleNamespace(run=run),
    )
    assert main(arguments) == 0
    assert events == ["enter", "run", "exit"]


def test_worker_socket_is_hidden_until_it_can_accept_connections() -> None:
    """Clients cannot discover the address during the bind-to-listen window.

    """

    # Hold socket activation in a child process and verify that clients cannot discover an
    # unready address.
    source = """
from pathlib import Path
import socketserver
import sys
from time import sleep
from rl.hsm_profiler.command import main
def wait_before_listening(server):
    'Pause at the operating-system activation boundary.'
    Path(sys.argv[2]).touch()
    while True:
        sleep(0.01)
socketserver.TCPServer.server_activate = wait_before_listening
raise SystemExit(main(['--serve', '--socket', sys.argv[1]]))
"""
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        address = Path(directory) / "worker.sock"
        activation = Path(directory) / "activating"
        process = subprocess.Popen(
            [sys.executable, "-c", source, str(address), str(activation)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            deadline = monotonic() + 10
            while not activation.exists():
                assert process.poll() is None
                assert monotonic() < deadline
                sleep(0.01)
            assert not address.exists()
        finally:
            process.terminate()
            process.wait(timeout=10)


def _reply(listener: socket.socket, document: dict) -> None:
    """Serve one response at the external socket boundary.

    Args:
        listener: Bound listening socket accepting the test client's request.
        document: Complete response mapping serialized onto the accepted socket.
    """

    # Accept one request, verify its empty history, and flush the supplied response
    # through the socket.
    try:
        connection, _ = listener.accept()
    except OSError:
        return
    with connection, connection.makefile("rwb") as stream:
        request = json.loads(stream.readline())
        assert request["preset_actions"] == []
        stream.write(json.dumps(document).encode() + b"\n")
        stream.flush()


def test_worker_command_help_does_not_initialize_jax() -> None:
    """Users can discover worker options without loading the computation stack.

    """

    # Read worker help in a fresh process and check that no computation package was
    # imported.
    source = """
import sys
from rl.hsm_profiler.command import main
try:
    main(["--help"])
except SystemExit as error:
    assert error.code == 0
assert "jax" not in sys.modules
assert "jaxlib" not in sys.modules
"""
    completed = subprocess.run(
        [sys.executable, "-c", source], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr
    assert "--serve" in completed.stdout
    assert "--socket" in completed.stdout


def test_session_command_prints_plain_report_and_writes_json(tmp_path) -> None:
    """A session command receives its report without importing computation code.

    Args:
        tmp_path: Temporary destination for the structured report.
    """
    # Receive a worker report, then check the terminal footer and unchanged JSON.
    source = """
import importlib.abc
import sys
class NoJax(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        'Reject computation imports in the session client process.'
        if fullname.split('.')[0] in {'jax', 'jaxlib'}:
            raise AssertionError('session client imported JAX')
sys.meta_path.insert(0, NoJax())
from rl.hsm_profiler.command import main
raise SystemExit(main(sys.argv[1:]))
"""
    document = {"schema": "hsm-profiler-boundary-v8", "result": {"turn": 0}}
    response = {"text": "RUN CONTEXT\nPlayed actions: none\n", "document": document}
    destination = tmp_path / "report.json"
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        address = directory + "/worker.sock"
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(address)
            listener.listen()
            listener.settimeout(2)
            thread = threading.Thread(target=_reply, args=(listener, response))
            thread.start()
            completed = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    source,
                    "--inspect-boundary",
                    "--json-output",
                    str(destination),
                ],
                env={**os.environ, "HSM_PROFILER_SOCKET": address},
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
            thread.join()
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == (
        response["text"]
        + "\nuv run hsm-profiler --capture-game --seed 0 --num-players 5 "
        "--preset-actions ''\n"
    )
    assert json.loads(destination.read_text()) == document


def test_dead_worker_socket_fails_without_standalone_fallback() -> None:
    """A stopped worker produces an ordinary command error without loading JAX.

    """

    # Leave a stale socket address and verify that the client fails without starting local
    # computation.
    source = """
import sys
from rl.hsm_profiler.command import main
try:
    main(["--inspect-boundary"])
except ConnectionRefusedError:
    assert "jax" not in sys.modules
    assert "jaxlib" not in sys.modules
    raise
"""
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        address = directory + "/stopped.sock"
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(address)
        completed = subprocess.run(
            [sys.executable, "-c", source],
            env={**os.environ, "HSM_PROFILER_SOCKET": address},
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    assert completed.returncode != 0
    assert "ConnectionRefusedError" in completed.stderr
    assert completed.stdout == ""


def test_worker_refuses_to_replace_an_existing_socket() -> None:
    """Starting another worker preserves the listener already using its address.

    """

    # Keep the original listener open while a second worker attempts to claim its address.
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        address = directory + "/active.sock"
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(address)
            listener.listen()
            listener.settimeout(2)
            completed = subprocess.run(
                ["hsm-profiler", "--serve", "--socket", address],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            assert completed.returncode != 0
            assert "FileExistsError" in completed.stderr
            with socket.socket(socket.AF_UNIX) as client:
                client.connect(address)
                accepted, _ = listener.accept()
                accepted.close()
