"""Worker startup behavior through its standalone CLI and socket."""

from contextlib import contextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
import pty
import signal
import socket
import subprocess
import sys
import tempfile
import threading
from time import monotonic, sleep

import pytest

from rl.hsm_profiler.configuration import parse_args

_BLOCKED_IMPORT = '''
import importlib.abc
from pathlib import Path
import sys
from time import sleep

class DependencyGate(importlib.abc.MetaPathFinder):
    """Hold an external dependency import until the test releases it."""

    def find_spec(self, fullname, path, target=None):
        """Emit dependency diagnostics and then fail after release."""
        if fullname != "jax":
            return None
        print("Importing submoduled environments...")
        print("Submoduled environments imported successfully.")
        print("Submoduled environments not found. Skipping import.")
        print("Retained dependency diagnostic", flush=True)
        print("Dependency warning", file=sys.stderr, flush=True)
        Path(sys.argv[2]).touch()
        while not Path(sys.argv[3]).exists():
            sleep(0.01)
        raise ImportError("dependency startup failed")

sys.meta_path.insert(0, DependencyGate())
from rl.hsm_profiler.command import main
raise SystemExit(main(["--serve", "--socket", sys.argv[1]]))
'''


def _wait_for_import(process, marker: Path) -> None:
    """Wait for the child to enter its dependency import.

    Args:
        process: Child worker process that must stay alive until its import marker appears.
        marker: File touched when the child enters its gated dependency import.
    """

    # Poll the import marker while requiring a live child and a bounded wait.
    deadline = monotonic() + 10
    while not marker.exists():
        assert process.poll() is None
        assert monotonic() < deadline, "worker did not start importing"
        sleep(0.01)


@contextmanager
def _blocked_worker():
    """Launch an independent worker whose external dependency is held.

    Yields:
        Child process, temporary working directory, and worker socket path.
    """

    # Start the gated worker and expose its paths, then stop and reap it on every exit
    # path.
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        root = Path(directory)
        address = root / "worker.sock"
        with (root / "stdout").open("w") as out, (root / "stderr").open("w") as err:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    _BLOCKED_IMPORT,
                    str(address),
                    str(root / "importing"),
                    str(root / "release"),
                ],
                stdout=out,
                stderr=err,
            )
            try:
                _wait_for_import(process, root / "importing")
                yield process, root, address
            finally:
                if process.poll() is None:
                    process.terminate()
                process.wait(timeout=10)


def test_worker_accepts_requests_during_import_and_preserves_diagnostics() -> None:
    """Startup is visible while the socket serves and failures remain ordinary.

    """

    # Query the listening worker during its gated import, then release the failure and
    # check retained diagnostics.
    with _blocked_worker() as (process, root, address):
        output = (root / "stdout").read_text()
        assert "Startup\n" in output
        assert "Retained dependency diagnostic" not in output
        assert "Dependency warning" in (root / "stderr").read_text()
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(5)
            client.connect(str(address))
            request = asdict(parse_args(["--inspect-boundary", "--seed", "999"]))
            client.sendall(json.dumps(request).encode() + b"\n")
            reply = json.loads(client.makefile("rb").readline())
        assert "differs from this worker" in reply["error"]
        (root / "release").touch()
        assert process.wait(timeout=10) == 1
        output = (root / "stdout").read_text()
        assert "submoduled" not in output.lower()
        assert output.count("Retained dependency diagnostic") == 1
        assert "\x1b[" not in output
        assert "ImportError: dependency startup failed" in (root / "stderr").read_text()
        assert "Profiler boundary 0 ready." not in output
        assert not address.exists()


def test_interrupt_during_import_preserves_output_and_removes_socket() -> None:
    """Ctrl-C stops startup normally without discarding captured diagnostics.

    """

    # Interrupt the gated worker and check clean shutdown, preserved diagnostics, and
    # socket removal.
    with _blocked_worker() as (process, root, address):
        process.send_signal(signal.SIGINT)
        assert process.wait(timeout=10) == 0
        output = (root / "stdout").read_text()
        assert output.count("Retained dependency diagnostic") == 1
        assert "submoduled" not in output.lower()
        assert "Dependency warning" in (root / "stderr").read_text()
        assert "Traceback" not in (root / "stderr").read_text()
        assert "Profiler boundary 0 ready." not in output
        assert not address.exists()


def _capture_terminal(master: int, chunks: list[bytes]) -> None:
    """Drain terminal output continuously so the child cannot block on writes.

    Args:
        master: Master pseudoterminal descriptor receiving the child's output.
        chunks: Mutable list receiving output bytes in read order.
    """

    # Drain each available terminal chunk until the child closes its output stream.
    while True:
        try:
            chunk = os.read(master, 65536)
        except OSError:
            break
        if not chunk:
            break
        chunks.append(chunk)


@pytest.mark.parametrize("interrupt", [False, True])
def test_terminal_animation_stops_before_exit_diagnostics(interrupt: bool) -> None:
    """Errors and Ctrl-C leave diagnostics after the final animated frame.

    Args:
        interrupt: Whether to send Ctrl-C instead of releasing the dependency failure.
    """

    # Capture a real terminal while startup fails or is interrupted, then separate
    # animation from final diagnostics.
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        root = Path(directory)
        master, slave = pty.openpty()
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _BLOCKED_IMPORT,
                str(root / "worker.sock"),
                str(root / "importing"),
                str(root / "release"),
            ],
            stdout=slave,
            stderr=slave,
            env={**os.environ, "TERM": "xterm-256color"},
        )
        os.close(slave)
        chunks = []
        reader = threading.Thread(target=_capture_terminal, args=(master, chunks))
        reader.start()
        try:
            _wait_for_import(process, root / "importing")
            sleep(0.35)
            if interrupt:
                process.send_signal(signal.SIGINT)
            else:
                (root / "release").touch()
            assert process.wait(timeout=10) == (0 if interrupt else 1)
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=10)
            reader.join(timeout=10)
            os.close(master)
            assert not reader.is_alive()
    output = b"".join(chunks).decode("utf-8")
    assert "Retained dependency diagnostic" in output, output
    frames, diagnostics = output.split("Retained dependency diagnostic", 1)
    assert "\x1b[1F" in frames and "\x1b[34m" in frames
    assert "\x1b[" not in diagnostics
    assert ("ImportError: dependency startup failed" in diagnostics) != interrupt


def test_startup_reports_one_combined_compilation_interval(monkeypatch, capsys):
    """Count overlapping HSM and action-analysis preparation as one interval.

    Args:
        monkeypatch: Supply deterministic progress timestamps without compiling.
        capsys: Capture the ordinary noninteractive startup rows.
    """
    from rl.cli import cli_progress
    from rl.hsm_profiler.startup import WorkerStartup

    # Selected and catalogue callbacks overlap, so only their outer interval counts.
    timestamps = iter((10.0, 14.0, 20.0, 21.0))
    monkeypatch.setattr(cli_progress, "perf_counter", lambda: next(timestamps))
    startup = WorkerStartup()
    startup._progress("selected", "running")
    startup._progress("catalogue", "running")
    startup._progress("selected", "done")
    startup._progress("catalogue", "done")
    startup._progress("authority", "running")
    startup._progress("authority", "done")
    startup.finish()
    output = capsys.readouterr().out
    assert output.count("Compile HSM + analysis") == 1
    assert "4.0 s" in output
    assert "Compile HSM step" not in output
    assert "Compile action analysis" not in output
    assert "Compile game step" in output and "1.0 s" in output
