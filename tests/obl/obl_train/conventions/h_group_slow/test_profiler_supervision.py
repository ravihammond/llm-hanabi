"""Shared profiler supervision and process-fault behavior."""

from __future__ import annotations

import json
import os
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

import psutil
from obl.obl_train.conventions.h_group.profiler.protocol import (
    BOUNDARY_CATALOGUE_PHASES,
    FRAME_MAGIC,
    MAX_DECODED_PAYLOAD_BYTES,
    PROTOCOL_VERSION,
)
from tests.obl.obl_train.conventions.h_group.profiler_command_test_support import (
    host_result as _host_result,
    protocol_worker_source as _protocol_worker_source,
    run_command as _run_command,
)


def test_success_retains_bounded_worker_stream_evidence(tmp_path: Path) -> None:
    """Successful stdout/stderr are drained and counted within the same cap."""

    host_result = _host_result()
    worker = tmp_path / "stream_evidence_worker.py"
    worker.write_text(
        _protocol_worker_source(
            "os.write(1, b'benign output\\n')",
            "os.write(2, b'private diagnostic\\n')",
            *(f"send(1, {{'phase': '{phase.value}'}})" for phase in BOUNDARY_CATALOGUE_PHASES),
            f"send(2, {{'outcome': 'success', 'host_result': {host_result!r}}})",
        ),
        encoding="utf-8",
    )

    completed, report = _run_command(tmp_path, (sys.executable, str(worker)))

    resources = report["outcome"]["resources"]
    assert completed.returncode == 0
    assert resources["captured_stdout_bytes"] == len(b"benign output\n")
    assert resources["captured_stderr_bytes"] == len(b"private diagnostic\n")
    assert resources["stream_capture_limit_bytes"] == 256 * 1024
    assert "benign output\n" in completed.stdout
    assert "private diagnostic" not in (completed.stdout + completed.stderr)


def test_normal_success_still_cleans_a_detached_descendant(tmp_path: Path) -> None:
    """Unconditional cleanup runs after a valid terminal success and exit."""

    host_result = _host_result()
    worker = tmp_path / "successful_parent_worker.py"
    child_pid_path = tmp_path / "successful-child.pid"
    child_source = (
        "import signal,time;"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN);"
        "time.sleep(60)"
    )
    worker.write_text(
        _protocol_worker_source(
            "from pathlib import Path",
            "import subprocess",
            "import sys",
            (
                f"child = subprocess.Popen([sys.executable, '-c', {child_source!r}], "
                "start_new_session=True)"
            ),
            "Path(sys.argv[1]).write_text(str(child.pid), encoding='utf-8')",
            *(f"send(1, {{'phase': '{phase.value}'}})" for phase in BOUNDARY_CATALOGUE_PHASES),
            f"send(2, {{'outcome': 'success', 'host_result': {host_result!r}}})",
        ),
        encoding="utf-8",
    )

    completed, report = _run_command(
        tmp_path,
        (sys.executable, str(worker), str(child_pid_path)),
    )

    child_pid = int(child_pid_path.read_text(encoding="utf-8"))
    assert completed.returncode == 0, completed.stderr
    assert report["outcome"]["kind"] == "success"
    assert report["outcome"]["terminal"]["cleanup_succeeded"] is True
    assert not psutil.pid_exists(child_pid)


def test_malformed_protocol_cannot_publish_partial_success(tmp_path: Path) -> None:
    """Malformed framing produces one failure envelope and no semantic rows."""

    worker = tmp_path / "malformed_worker.py"
    worker.write_text(
        "\n".join(
            (
                "import os",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "os.write(fd, b'not-a-profiler-frame')",
            )
        ),
        encoding="utf-8",
    )

    completed, report = _run_command(tmp_path, (sys.executable, str(worker)))

    outcome = report["outcome"]
    assert completed.returncode == 1
    assert outcome["kind"] == "failure"
    assert outcome["code"] == "MALFORMED_PROTOCOL"
    assert "framing was not recognized" in completed.stderr
    assert "beliefs" not in outcome
    assert "classifications" not in outcome
    assert "completed successfully" not in (completed.stdout + completed.stderr)
    assert "protocol" not in completed.stderr.lower()
    assert "worker" not in completed.stderr.lower()


def test_oversized_protocol_payload_is_rejected_before_materialization(
    tmp_path: Path,
) -> None:
    """An oversized declared response is rejected without reading its body."""

    worker = tmp_path / "oversized_worker.py"
    header = struct.pack(
        "!4sBBI",
        FRAME_MAGIC,
        PROTOCOL_VERSION,
        2,
        MAX_DECODED_PAYLOAD_BYTES + 1,
    )
    worker.write_text(
        "\n".join(
            (
                "import os",
                f"header = {header!r}",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "os.write(fd, header)",
            )
        ),
        encoding="utf-8",
    )

    completed, report = _run_command(tmp_path, (sys.executable, str(worker)))

    outcome = report["outcome"]
    assert completed.returncode == 1
    assert outcome["code"] == "MALFORMED_PROTOCOL"
    assert "exceeded its safe size limit" in completed.stderr
    assert "beliefs" not in outcome
    assert "classifications" not in outcome


def test_worker_failure_cannot_mix_partial_semantics_into_failure(
    tmp_path: Path,
) -> None:
    """A worker failure publishes terminal evidence but no semantic rows."""

    worker = tmp_path / "failed_worker.py"
    worker.write_text(
        _protocol_worker_source(
            (
                "send(2, {'outcome': 'failure', 'failure_type': 'run_failure', "
                "'host_failure': {'code': 'ARCHIVE_REPLAY', "
                "'message': 'history diverged', 'timings': {}, "
                "'classifications': [{'action_id': 3}], "
                "'beliefs': [{'hand_slot': 0}]}})"
            ),
            "raise SystemExit(1)",
        ),
        encoding="utf-8",
    )

    completed, report = _run_command(tmp_path, (sys.executable, str(worker)))

    outcome = report["outcome"]
    assert completed.returncode == 1
    assert outcome["code"] == "ARCHIVE_REPLAY"
    assert outcome["execution"]["compiled_action_local_plans"] == 0
    assert "history diverged" in completed.stderr
    assert "beliefs" not in outcome
    assert "classifications" not in outcome
    assert "action_id" not in json.dumps(outcome)


def test_malformed_host_result_becomes_an_atomic_failure(tmp_path: Path) -> None:
    """Report construction rejects incomplete semantic rows before projection."""

    host_result = _host_result()
    del host_result["classifications"][0]["description"]  # type: ignore[index]
    worker = tmp_path / "malformed_host_worker.py"
    worker.write_text(
        _protocol_worker_source(
            *(f"send(1, {{'phase': '{phase.value}'}})" for phase in BOUNDARY_CATALOGUE_PHASES),
            f"send(2, {{'outcome': 'success', 'host_result': {host_result!r}}})",
        ),
        encoding="utf-8",
    )

    completed, report = _run_command(tmp_path, (sys.executable, str(worker)))

    outcome = report["outcome"]
    assert completed.returncode == 1
    assert outcome["code"] == "MALFORMED_HOST_RESULT"
    assert "beliefs" not in outcome
    assert "classifications" not in outcome


def test_worker_crash_cannot_publish_partial_success(tmp_path: Path) -> None:
    """A nonzero exit without a terminal frame becomes an atomic failure."""

    worker = tmp_path / "crashing_worker.py"
    worker.write_text("raise SystemExit(7)\n", encoding="utf-8")

    completed, report = _run_command(tmp_path, (sys.executable, str(worker)))

    outcome = report["outcome"]
    assert completed.returncode == 1
    assert outcome["code"] == "UNEXPECTED_EXIT"
    assert "stopped before it finished" in completed.stderr
    assert "beliefs" not in outcome
    assert "classifications" not in outcome


def test_timeout_measures_and_escalates_cleanup_for_the_process_tree(
    tmp_path: Path,
) -> None:
    """Timeout samples descendants, escalates, and leaves no owned process."""

    worker = tmp_path / "timeout_worker.py"
    parent_pid_path = tmp_path / "parent.pid"
    child_pid_path = tmp_path / "child.pid"
    child_source = (
        "import signal,time;"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN);"
        "time.sleep(60)"
    )
    worker.write_text(
        "\n".join(
            (
                "import os",
                "from pathlib import Path",
                "import subprocess",
                "import sys",
                "import time",
                f"child = subprocess.Popen([sys.executable, '-c', {child_source!r}])",
                "Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8')",
                "Path(sys.argv[2]).write_text(str(child.pid), encoding='utf-8')",
                "time.sleep(60)",
            )
        ),
        encoding="utf-8",
    )

    completed, report = _run_command(
        tmp_path,
        (
            sys.executable,
            str(worker),
            str(parent_pid_path),
            str(child_pid_path),
        ),
        "--timeout-seconds",
        "0.3",
        "--sample-interval-seconds",
        "0.01",
        "--termination-grace-seconds",
        "0.05",
    )

    parent_pid = int(parent_pid_path.read_text(encoding="utf-8"))
    child_pid = int(child_pid_path.read_text(encoding="utf-8"))
    outcome = report["outcome"]
    assert completed.returncode == 1
    assert outcome["code"] == "TIMEOUT"
    assert outcome["resources"]["sampled_process_count"] >= 2
    assert outcome["resources"]["sampled_rss_bytes"] > 0
    assert any("SIGTERM" in action for action in outcome["terminal"]["cleanup_actions"])
    assert any("SIGKILL" in action for action in outcome["terminal"]["cleanup_actions"])
    assert outcome["terminal"]["cleanup_succeeded"] is True
    assert not psutil.pid_exists(parent_pid)
    assert not psutil.pid_exists(child_pid)
    assert "beliefs" not in outcome
    assert "classifications" not in outcome


def test_cleanup_discovers_a_late_detached_descendant(tmp_path: Path) -> None:
    """Ownership-token discovery catches a descendant created during shutdown."""

    worker = tmp_path / "late_descendant_worker.py"
    child_pid_path = tmp_path / "late-child.pid"
    child_source = (
        "import signal,time;"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN);"
        "time.sleep(60)"
    )
    worker.write_text(
        "\n".join(
            (
                "from pathlib import Path",
                "import signal",
                "import subprocess",
                "import sys",
                "import time",
                "def stop(_signum, _frame):",
                (
                    f"    child = subprocess.Popen([sys.executable, '-c', {child_source!r}], "
                    "start_new_session=True)"
                ),
                "    Path(sys.argv[1]).write_text(str(child.pid), encoding='utf-8')",
                "    raise SystemExit(0)",
                "signal.signal(signal.SIGTERM, stop)",
                "time.sleep(60)",
            )
        ),
        encoding="utf-8",
    )

    completed, report = _run_command(
        tmp_path,
        (sys.executable, str(worker), str(child_pid_path)),
        "--timeout-seconds",
        "0.2",
        "--sample-interval-seconds",
        "0.01",
        "--termination-grace-seconds",
        "0.1",
    )

    child_pid = int(child_pid_path.read_text(encoding="utf-8"))
    assert completed.returncode == 1
    assert report["outcome"]["code"] == "TIMEOUT"
    assert report["outcome"]["terminal"]["cleanup_succeeded"] is True
    assert not psutil.pid_exists(child_pid)


def test_interruption_unconditionally_cleans_the_owned_worker(tmp_path: Path) -> None:
    """An interrupt after spawn cannot strand the worker or publish success."""

    worker = tmp_path / "interrupt_worker.py"
    worker_pid_path = tmp_path / "interrupt-worker.pid"
    report_path = tmp_path / "interrupt-report.json"
    harness = tmp_path / "interrupt_harness.py"
    worker.write_text(
        "\n".join(
            (
                "import os",
                "from pathlib import Path",
                "import sys",
                "import time",
                "Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8')",
                "time.sleep(60)",
            )
        ),
        encoding="utf-8",
    )
    harness.write_text(
        "\n".join(
            (
                "import signal",
                "import sys",
                "from unittest import mock",
                "from obl.obl_train.conventions.h_group.profiler import command",
                "def interrupt(_signum, _frame):",
                "    raise KeyboardInterrupt",
                "signal.signal(signal.SIGTERM, interrupt)",
                "worker = (sys.executable, sys.argv[1], sys.argv[2])",
                "with mock.patch.object(command, 'profile_worker_command', return_value=worker):",
                (
                    "    command.main(('--preset-actions', '', '--json-output', "
                    "sys.argv[3], '--timeout-seconds', '60', "
                    "'--sample-interval-seconds', '0.01', "
                    "'--termination-grace-seconds', '0.05'))"
                ),
            )
        ),
        encoding="utf-8",
    )
    parent = subprocess.Popen(
        (
            sys.executable,
            str(harness),
            str(worker),
            str(worker_pid_path),
            str(report_path),
        ),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    worker_pid: int | None = None
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not worker_pid_path.exists():
            time.sleep(0.01)
        worker_pid = int(worker_pid_path.read_text(encoding="utf-8"))
        os.kill(parent.pid, signal.SIGTERM)
        parent.wait(timeout=5.0)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and psutil.pid_exists(worker_pid):
            time.sleep(0.01)
        assert parent.returncode != 0
        assert not psutil.pid_exists(worker_pid)
        assert not report_path.exists()
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait()
        if worker_pid is not None and psutil.pid_exists(worker_pid):
            try:
                os.killpg(worker_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_stdout_and_stderr_capture_remain_bounded_on_failure(tmp_path: Path) -> None:
    """Noisy worker streams are drained but retain only fixed prefixes."""

    worker = tmp_path / "noisy_worker.py"
    worker.write_text(
        "\n".join(
            (
                "import os",
                "import time",
                "chunk = b'x' * 65536",
                "for _ in range(16):",
                "    os.write(1, chunk)",
                "    os.write(2, chunk)",
                "time.sleep(60)",
            )
        ),
        encoding="utf-8",
    )

    completed, report = _run_command(
        tmp_path,
        (sys.executable, str(worker)),
        "--timeout-seconds",
        "2",
        "--sample-interval-seconds",
        "0.01",
        "--termination-grace-seconds",
        "0.05",
    )

    outcome = report["outcome"]
    resources = outcome["resources"]
    assert completed.returncode == 1
    assert outcome["code"] == "STREAM_CAPTURE_LIMIT"
    assert resources["captured_stdout_bytes"] <= 256 * 1024
    assert resources["captured_stderr_bytes"] <= 256 * 1024
    assert "x" * 100 not in completed.stderr
    assert "beliefs" not in outcome
    assert "classifications" not in outcome


def test_cleanup_failure_discards_an_otherwise_complete_host_result(
    tmp_path: Path,
) -> None:
    """Cleanup truth wins over a terminal success without mixing its facts."""

    worker = tmp_path / "cleanup_failure_worker.py"
    host_result = _host_result()
    worker.write_text(
        _protocol_worker_source(
            *(f"send(1, {{'phase': '{phase.value}'}})" for phase in BOUNDARY_CATALOGUE_PHASES),
            f"send(2, {{'outcome': 'success', 'host_result': {host_result!r}}})",
        ),
        encoding="utf-8",
    )
    harness = tmp_path / "cleanup_failure_harness.py"
    report_path = tmp_path / "cleanup-failure.json"
    harness.write_text(
        "\n".join(
            (
                "import json",
                "import sys",
                "from unittest import mock",
                "from obl.obl_train.conventions.h_group.profiler import command, supervision",
                "from obl.obl_train.conventions.h_group.profiler.resources import ProcessCleanup",
                "worker = tuple(json.loads(sys.argv[1]))",
                "failed = ProcessCleanup(False, ('cleanup failed to stop all observed processes',))",
                "with mock.patch.object(command, 'profile_worker_command', return_value=worker), \\",
                "     mock.patch.object(supervision, 'terminate_process_group', return_value=failed):",
                (
                    "    raise SystemExit(command.main(('--preset-actions', '', "
                    "'--json-output', sys.argv[2])))"
                ),
            )
        ),
        encoding="utf-8",
    )

    completed = subprocess.run(
        (
            sys.executable,
            str(harness),
            json.dumps((sys.executable, str(worker))),
            str(report_path),
        ),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=5.0,
        check=False,
    )

    outcome = json.loads(report_path.read_text(encoding="utf-8"))["outcome"]
    assert completed.returncode == 1
    assert outcome["code"] == "CLEANUP_FAILURE"
    assert outcome["terminal"]["cleanup_succeeded"] is False
    assert "beliefs" not in outcome
    assert "classifications" not in outcome
    assert "completed successfully" not in (completed.stdout + completed.stderr)
