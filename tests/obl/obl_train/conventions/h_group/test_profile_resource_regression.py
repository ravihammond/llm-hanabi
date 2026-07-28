"""Owner-run resource acceptance for installed HSM profiler commands."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import psutil
import pytest

REPO_ROOT = Path(__file__).resolve().parents[5]
RESOURCE_OPT_IN = "HSM_PROFILER_RESOURCE_REGRESSION"
MEMORY_LIMIT_BYTES = 8 * 1024**3
ACCEPTANCE_TIMEOUT_SECONDS = 120.0
HARNESS_TIMEOUT_SECONDS = 125.0
SAMPLE_INTERVAL_SECONDS = 0.1
TERMINATION_GRACE_SECONDS = 2.0
MAX_CAPTURE_BYTES = 1024 * 1024

pytestmark = (
    pytest.mark.jax,
    pytest.mark.skipif(
        os.environ.get(RESOURCE_OPT_IN) != "1",
        reason=(
            "owner-run resource acceptance; set "
            f"{RESOURCE_OPT_IN}=1 and select exactly one test node"
        ),
    ),
)


@dataclass(frozen=True)
class _CapturedStream:
    """One bounded process stream captured through an on-disk file."""

    text: str
    size_bytes: int
    truncated: bool


@dataclass(frozen=True)
class _CommandObservation:
    """External evidence collected for one installed-command process tree."""

    command: tuple[str, ...]
    returncode: int
    elapsed_seconds: float
    peak_memory_bytes: int
    peak_process_count: int
    observed_process_ids: tuple[int, ...]
    termination_reason: str | None
    orphans_before_cleanup: tuple[int, ...]
    survivors_after_cleanup: tuple[int, ...]
    stdout: _CapturedStream
    stderr: _CapturedStream

    def evidence(self) -> str:
        """Render bounded failure evidence for a pytest assertion."""

        peak_gib = self.peak_memory_bytes / 1024**3
        orphans = self.orphans_before_cleanup
        survivors = self.survivors_after_cleanup
        return "\n".join(
            (
                f"command: {self.command!r}",
                f"termination reason: {self.termination_reason or 'none'}",
                f"exit status: {self.returncode}",
                f"elapsed: {self.elapsed_seconds:.3f} s",
                f"peak combined RSS: {peak_gib:.3f} GiB",
                f"peak process count: {self.peak_process_count}",
                f"observed process IDs: {self.observed_process_ids!r}",
                f"orphans before cleanup: {orphans!r}",
                f"survivors after cleanup: {survivors!r}",
                (
                    f"stdout: {self.stdout.size_bytes} bytes"
                    f"{' (bounded tail)' if self.stdout.truncated else ''}"
                ),
                self.stdout.text,
                (
                    f"stderr: {self.stderr.size_bytes} bytes"
                    f"{' (bounded tail)' if self.stderr.truncated else ''}"
                ),
                self.stderr.text,
            )
        )


def _process_identity(process: psutil.Process) -> tuple[int, float] | None:
    """Return a PID-reuse-safe identity for a live process."""

    try:
        return process.pid, process.create_time()
    except psutil.Error:
        return None


def _sample_process_tree(
    root_pid: int,
    observed: dict[tuple[int, float], psutil.Process],
) -> tuple[int, int]:
    """Sample RSS and retain every process identity seen in the tree."""

    try:
        root = psutil.Process(root_pid)
        processes = (root, *root.children(recursive=True))
    except psutil.Error:
        return 0, 0

    memory_bytes = 0
    process_count = 0
    for process in processes:
        identity = _process_identity(process)
        if identity is None:
            continue
        observed[identity] = process
        try:
            memory_bytes += process.memory_info().rss
            process_count += 1
        except psutil.Error:
            continue
    return memory_bytes, process_count


def _live_process_ids(
    observed: dict[tuple[int, float], psutil.Process],
) -> tuple[int, ...]:
    """Return observed processes whose original identities remain alive."""

    live: list[int] = []
    for (pid, create_time), process in observed.items():
        try:
            if (
                process.is_running()
                and process.status() != psutil.STATUS_ZOMBIE
                and process.create_time() == create_time
            ):
                live.append(pid)
        except psutil.Error:
            continue
    return tuple(sorted(live))


def _terminate_process_tree(
    process: subprocess.Popen[bytes],
    observed: dict[tuple[int, float], psutil.Process],
) -> None:
    """Terminate the isolated group and any observed detached descendants."""

    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    elif process.poll() is None:
        process.terminate()

    deadline = time.monotonic() + TERMINATION_GRACE_SECONDS
    while process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)

    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif process.poll() is None:
        process.kill()

    killed_descendants: list[psutil.Process] = []
    for identity, descendant in observed.items():
        if identity[0] == process.pid:
            continue
        try:
            original_identity = descendant.create_time() == identity[1]
            if descendant.is_running() and original_identity:
                descendant.kill()
                killed_descendants.append(descendant)
        except psutil.Error:
            continue
    if killed_descendants:
        psutil.wait_procs(
            killed_descendants,
            timeout=TERMINATION_GRACE_SECONDS,
        )


def _capture_stream(path: Path) -> _CapturedStream:
    """Read a complete small stream or a bounded diagnostic tail."""

    size_bytes = path.stat().st_size
    with path.open("rb") as stream:
        if size_bytes > MAX_CAPTURE_BYTES:
            stream.seek(-MAX_CAPTURE_BYTES, os.SEEK_END)
        payload = stream.read(MAX_CAPTURE_BYTES)
    return _CapturedStream(
        text=payload.decode("utf-8", errors="replace"),
        size_bytes=size_bytes,
        truncated=size_bytes > MAX_CAPTURE_BYTES,
    )


def _observe_installed_command(
    tmp_path: Path,
    arguments: tuple[str, ...],
) -> _CommandObservation:
    """Launch and independently bound one real installed profiler command."""

    command = ("uv", "run", "hsm-profiler", *arguments)
    stdout_path = tmp_path / "stdout.txt"
    stderr_path = tmp_path / "stderr.txt"
    observed: dict[tuple[int, float], psutil.Process] = {}
    peak_memory_bytes = 0
    peak_process_count = 0
    termination_reason: str | None = None
    started = time.monotonic()

    with (
        stdout_path.open("wb") as stdout_stream,
        stderr_path.open("wb") as stderr_stream,
    ):
        process = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            stdin=subprocess.DEVNULL,
            stdout=stdout_stream,
            stderr=stderr_stream,
            start_new_session=os.name == "posix",
        )
        while process.poll() is None:
            memory_bytes, process_count = _sample_process_tree(
                process.pid,
                observed,
            )
            peak_memory_bytes = max(peak_memory_bytes, memory_bytes)
            peak_process_count = max(peak_process_count, process_count)
            elapsed_seconds = time.monotonic() - started
            if memory_bytes >= MEMORY_LIMIT_BYTES:
                termination_reason = (
                    "outer combined-memory ceiling reached "
                    f"({memory_bytes} >= {MEMORY_LIMIT_BYTES} bytes)"
                )
                _terminate_process_tree(process, observed)
                break
            if elapsed_seconds >= HARNESS_TIMEOUT_SECONDS:
                termination_reason = (
                    "outer wall-time ceiling reached "
                    f"({elapsed_seconds:.3f} >= "
                    f"{HARNESS_TIMEOUT_SECONDS:.3f} seconds)"
                )
                _terminate_process_tree(process, observed)
                break
            time.sleep(SAMPLE_INTERVAL_SECONDS)

        returncode = process.wait()

    elapsed_seconds = time.monotonic() - started
    orphans_before_cleanup = tuple(
        pid for pid in _live_process_ids(observed) if pid != process.pid
    )
    if orphans_before_cleanup:
        _terminate_process_tree(process, observed)
    survivors_after_cleanup = tuple(
        pid for pid in _live_process_ids(observed) if pid != process.pid
    )
    observed_pids = {identity[0] for identity in observed}
    observed_process_ids = tuple(sorted(observed_pids))

    return _CommandObservation(
        command=command,
        returncode=returncode,
        elapsed_seconds=elapsed_seconds,
        peak_memory_bytes=peak_memory_bytes,
        peak_process_count=peak_process_count,
        observed_process_ids=observed_process_ids,
        termination_reason=termination_reason,
        orphans_before_cleanup=orphans_before_cleanup,
        survivors_after_cleanup=survivors_after_cleanup,
        stdout=_capture_stream(stdout_path),
        stderr=_capture_stream(stderr_path),
    )


def _assert_complete_bounded_report(observation: _CommandObservation) -> None:
    """Require one exact completed report and complete cleanup evidence."""

    evidence = observation.evidence()
    assert observation.termination_reason is None, evidence
    assert observation.returncode == 0, evidence
    assert observation.elapsed_seconds < ACCEPTANCE_TIMEOUT_SECONDS, evidence
    assert observation.peak_memory_bytes < MEMORY_LIMIT_BYTES, evidence
    assert observation.peak_process_count > 0, evidence
    assert observation.orphans_before_cleanup == (), evidence
    assert observation.survivors_after_cleanup == (), evidence
    assert not observation.stdout.truncated, evidence
    assert not observation.stderr.truncated, evidence
    assert observation.stderr.text == "", evidence

    report = observation.stdout.text
    assert report.count("HSM PROFILER\n") == 1, evidence
    assert "HSM PROFILER SUPERVISOR\nResult: FAILED" not in report, evidence
    required_literals = (
        "HSM PROFILER\nResult: OK\nMeasurements: COMPLETE",
        "\nReplay Boundary: 0\n",
        "\nTraversal Source: preset\n",
        "\nHistorical Roots: 0\n",
        "\nConvention Sources: 0\n",
        "\nMistaken Action Pass Bound: 0\n",
        "\nSHARED HSM STAGE LIFECYCLE\n",
        "\nWORK\n",
        "\nSUPERVISION\n",
        "\nPHASE RESOURCE OBSERVATIONS\n",
        "Whole-Command Elapsed:",
        "Peak Process-Tree Memory:",
        "Peak Process-Tree Size:",
    )
    for literal in required_literals:
        assert literal in report, evidence

    timed_phases = (
        "JAX / XLA Compilation",
        "Single Evaluation",
        "Final Synchronization",
        "Host Report Materialization",
        "Observer Replay Projection",
        "Chronological Knowledge Compilation",
        "Multi-Root Semantic Compilation",
        "Exact Solving / Result Projection",
    )
    for phase in timed_phases:
        assert re.search(
            rf"^{re.escape(phase)}: \d+\.\d{{3}} s$",
            report,
            flags=re.MULTILINE,
        ), evidence


def test_default_two_player_boundary_zero_installed_command(
    tmp_path: Path,
) -> None:
    """The default installed Boundary 0 command meets final resource limits."""

    observation = _observe_installed_command(
        tmp_path,
        ("--preset-actions", ""),
    )

    _assert_complete_bounded_report(observation)


def test_four_player_boundary_zero_installed_command(tmp_path: Path) -> None:
    """The four-player installed command meets final resource limits."""

    observation = _observe_installed_command(
        tmp_path,
        ("--num-players", "4", "--preset-actions", ""),
    )

    _assert_complete_bounded_report(observation)
