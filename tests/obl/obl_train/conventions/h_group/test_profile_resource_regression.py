"""Bound installed HSM profiler commands for owner-run resource acceptance.

The real JAX cases require an explicit environment opt-in and single-node
selection. Lightweight harness contract tests remain safe for normal targeted
execution.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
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

RESOURCE_SKIP_MARK = pytest.mark.skipif(
    os.environ.get(RESOURCE_OPT_IN) != "1",
    reason=(
        "owner-run resource acceptance; set "
        f"{RESOURCE_OPT_IN}=1 and select exactly one test node"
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
    returncode: int | None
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
        """Render bounded failure evidence for a pytest assertion.

        Returns:
            A newline-delimited account of resources, exit state, cleanup, and
            captured stream tails.
        """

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
    """Sample RSS and retain every process identity seen in the tree.

    The mapping is mutated so a descendant remains attributable to this
    command after reparenting or creating a nested session.

    Args:
        root_pid: PID and POSIX session ID assigned to the launched command.
        observed: PID-reuse-safe identities previously attributed to the tree.

    Returns:
        The combined resident memory and live process count for this sample.
    """

    candidates = dict(observed)
    try:
        root = psutil.Process(root_pid)
        current_tree = (root, *root.children(recursive=True))
    except psutil.Error:
        current_tree = ()
    for process in current_tree:
        identity = _process_identity(process)
        if identity is not None:
            candidates[identity] = process

    if os.name == "posix":
        for process in psutil.process_iter():
            try:
                if os.getsid(process.pid) == root_pid:
                    identity = _process_identity(process)
                    if identity is not None:
                        candidates[identity] = process
            except (OSError, psutil.Error):
                continue

    memory_bytes = 0
    process_count = 0
    for identity, process in candidates.items():
        observed[identity] = process
        try:
            if (
                not process.is_running()
                or process.status() == psutil.STATUS_ZOMBIE
                or process.create_time() != identity[1]
            ):
                continue
            memory_bytes += process.memory_info().rss
            process_count += 1
        except psutil.Error:
            continue
    return memory_bytes, process_count


def _live_process_ids(
    observed: dict[tuple[int, float], psutil.Process],
) -> tuple[int, ...]:
    """Return observed processes whose original identities remain alive.

    Args:
        observed: Processes keyed by PID and creation time so a reused PID
            cannot be mistaken for a leaked command descendant.

    Returns:
        Sorted live, non-zombie PIDs that still match their observed identity.
    """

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
    *,
    grace_seconds: float = TERMINATION_GRACE_SECONDS,
) -> None:
    """Terminate the isolated group and any observed detached descendants.

    Args:
        process: Root command launched into its own POSIX session when
            supported.
        observed: PID-reuse-safe identities attributed to the command.
        grace_seconds: Maximum wait for each graceful or forced cleanup phase.
    """

    if os.name == "posix":
        # `start_new_session` makes the root PID the process-group ID, so group
        # signals cannot affect the pytest process that owns this harness.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    elif process.poll() is None:
        process.terminate()

    deadline = time.monotonic() + grace_seconds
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
            timeout=grace_seconds,
        )


def _capture_stream(path: Path) -> _CapturedStream:
    """Read a complete small stream or a bounded diagnostic tail.

    Args:
        path: On-disk stream capture to inspect after process cleanup.

    Returns:
        Decoded stream text, original byte size, and truncation state.
    """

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


def _observe_command(
    tmp_path: Path,
    command: tuple[str, ...],
    *,
    memory_limit_bytes: int = MEMORY_LIMIT_BYTES,
    harness_timeout_seconds: float = HARNESS_TIMEOUT_SECONDS,
    termination_grace_seconds: float = TERMINATION_GRACE_SECONDS,
) -> _CommandObservation:
    """Launch and independently bound one subprocess command.

    Args:
        tmp_path: Directory that owns bounded stdout and stderr captures.
        command: Complete subprocess argument vector.
        memory_limit_bytes: Combined resident-memory ceiling for the process
            tree.
        harness_timeout_seconds: Independent outer wall-time ceiling.
        termination_grace_seconds: Maximum wait for each cleanup phase.

    Returns:
        External resource, exit, stream, and cleanup evidence for the command.
    """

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
            if memory_bytes >= memory_limit_bytes:
                termination_reason = (
                    "outer combined-memory ceiling reached "
                    f"({memory_bytes} >= {memory_limit_bytes} bytes)"
                )
                _terminate_process_tree(
                    process,
                    observed,
                    grace_seconds=termination_grace_seconds,
                )
                break
            if elapsed_seconds >= harness_timeout_seconds:
                termination_reason = (
                    "outer wall-time ceiling reached "
                    f"({elapsed_seconds:.3f} >= "
                    f"{harness_timeout_seconds:.3f} seconds)"
                )
                _terminate_process_tree(
                    process,
                    observed,
                    grace_seconds=termination_grace_seconds,
                )
                break
            time.sleep(SAMPLE_INTERVAL_SECONDS)

        try:
            returncode = process.wait(timeout=termination_grace_seconds)
        except subprocess.TimeoutExpired:
            returncode = None
            if termination_reason is None:
                termination_reason = (
                    "outer process-reaping ceiling reached "
                    f"after {termination_grace_seconds:.3f} seconds"
                )

    elapsed_seconds = time.monotonic() - started
    _sample_process_tree(process.pid, observed)
    orphans_before_cleanup = tuple(
        pid for pid in _live_process_ids(observed) if pid != process.pid
    )
    if orphans_before_cleanup:
        _terminate_process_tree(
            process,
            observed,
            grace_seconds=termination_grace_seconds,
        )
    survivors_after_cleanup = _live_process_ids(observed)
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


def _observe_installed_command(
    tmp_path: Path,
    arguments: tuple[str, ...],
) -> _CommandObservation:
    """Launch the real installed profiler through the bounded harness.

    Args:
        tmp_path: Directory that owns bounded stdout and stderr captures.
        arguments: Arguments appended to the installed profiler command.

    Returns:
        External resource, exit, stream, and cleanup evidence.
    """

    return _observe_command(
        tmp_path,
        ("uv", "run", "hsm-profiler", *arguments),
    )


def _assert_complete_bounded_report(
    observation: _CommandObservation,
    *,
    replay_boundary: int = 0,
) -> None:
    """Require one exact completed report and complete cleanup evidence.

    Args:
        observation: External command evidence to validate.

    Raises:
        AssertionError: If execution, resources, cleanup, or report contents
            violate the final acceptance contract.
    """

    evidence = observation.evidence()
    assert observation.termination_reason is None, evidence
    assert observation.returncode == 0, evidence
    assert observation.elapsed_seconds < ACCEPTANCE_TIMEOUT_SECONDS, evidence
    assert observation.peak_memory_bytes < MEMORY_LIMIT_BYTES, evidence
    assert observation.peak_process_count > 0, evidence
    assert observation.orphans_before_cleanup == (), evidence
    assert observation.survivors_after_cleanup == (), evidence
    assert not observation.stdout.truncated, evidence

    report = observation.stdout.text
    assert report.count("HANABI CONVENTION PROFILER\n") == 1, evidence
    required_literals = (
        "HANABI CONVENTION PROFILER\n\nRUN CONTEXT\n",
        "\nStatus: completed successfully\n",
        (
            "\nPlayed actions: none\n"
            if replay_boundary == 0
            else "\nPlayed actions: 5\n"
        ),
        f"\nInspected state: boundary {replay_boundary}\n",
        "\nNo policy supplied.\n",
        (
            f"\nTurn {replay_boundary}  •  Replay Boundary {replay_boundary}  •  "
            f"{replay_boundary} action"
        ),
        "\nPlayers: 2\n",
        "\nObserver: Alice\n",
        "\nActing now: Alice\n",
        "\nGAME STATE\n",
        "\nHSM CARD BELIEFS\n",
        "\nThese are exact possibilities, not probabilities.\n",
        "\nACTIONS\n",
        "Play slot 1 (ID 5)",
        "\nTECHNICAL APPENDIX\n",
        "\nGames profiled: 1\n",
        "\nAction storage: fixed size\n",
        "\nCompiled step programs built: 1\n",
        f"\nGame steps run: {replay_boundary}\n",
        "\nBoundary environment steps run: 0\n",
        "\nEarlier turns analyzed for conventions: 0\n",
        "\nBoundary action catalogues analyzed for conventions: 1\n",
        (
            "\nSame compiled step reused across turns: yes\n"
            if replay_boundary
            else "\nSame compiled step reused across turns: not applicable\n"
        ),
        "\nTIME MEASURED BY THIS COMPUTER\n",
        "\nJAX/XLA TIMING\n",
        "\nComplete convention analysis: n/a\n",
        "Compiled operations can overlap or be rearranged",
        "\nHSM SEARCH\n",
        "\nIndependent calculations from the observer's viewpoint: 1\n",
        "\nExact solver invocations:",
        "\nPossible values tried:",
        "\nHSM CARD FEASIBILITY\n",
        "\nRule-and-card combinations tried:",
        "\nComplete card-matching traversals:",
        "\nHSM REUSE AND SCHEDULING\n",
        "\nCompleted calculations reused:",
        "\nMost simultaneous work branches:",
        "\nRESULT ACCOUNTING\n",
        "\nHow results are established:",
        "\nRESOURCE SAFETY\n",
        "\nRESOURCES BY STEP\n",
        "Whole command time:",
        "Highest memory used while calculating:",
        "Most calculation processes running at once:",
    )
    for literal in required_literals:
        assert literal in report, evidence
    exact_solver_match = re.search(
        r"\nExact solver invocations: (?P<count>\d+)\n",
        report,
    )
    assert exact_solver_match is not None, evidence
    assert int(exact_solver_match.group("count")) > 1, evidence
    assert "Policy choice result:" not in report, evidence
    assert "CHOSEN ACTION" not in report, evidence
    assert "POLICY WOULD CHOOSE" not in report, evidence

    timed_phases = (
        "Start-up",
        "Preparing the run",
        "Turning the game step into executable work",
        "Compiling the game logic",
        "Advancing to the requested turn",
        "Starting the analyzed turn",
        "Waiting for the analyzed turn",
        "Building this report",
    )
    for phase in timed_phases:
        assert re.search(
            rf"^{re.escape(phase)}: \d+\.\d{{3}} s$",
            report,
            flags=re.MULTILINE,
        ), evidence
    assert "HSMResult" not in report, evidence
    assert "PLAY_RESPONSE" not in report, evidence
    assert "_mask" not in report, evidence
    assert "DETAILED SEARCH CHOICES" not in report, evidence
    assert "Diagnoses:" not in report, evidence


def _completed_observation(
    *,
    lowering: str = "0.001 s",
    stderr: str = "",
) -> _CommandObservation:
    """Build completed-report evidence for lightweight harness tests."""

    report = f"""HANABI CONVENTION PROFILER

RUN CONTEXT
Status: completed successfully
Played actions: none
Inspected state: boundary 0
No policy supplied.
Turn 0  •  Replay Boundary 0  •  0 actions completed
Players: 2
Observer: Alice
Acting now: Alice

GAME STATE
Authority game state; physical hands show debug truth.

HSM CARD BELIEFS
These are exact possibilities, not probabilities.

ACTIONS
Play slot 1 (ID 5)

TECHNICAL APPENDIX
Games profiled: 1
Action storage: fixed size
Compiled step programs built: 1
Game steps run: 0
Boundary environment steps run: 0
Earlier turns analyzed for conventions: 0
Boundary action catalogues analyzed for conventions: 1
Same compiled step reused across turns: not applicable

TIME MEASURED BY THIS COMPUTER
Start-up: 0.001 s
Preparing the run: 0.001 s
Turning the game step into executable work: {lowering}
Compiling the game logic: 0.001 s
Advancing to the requested turn: 0.001 s
Starting the analyzed turn: 0.001 s
Waiting for the analyzed turn: 0.001 s
Building this report: 0.001 s

JAX/XLA TIMING
Complete convention analysis: n/a
Compiled operations can overlap or be rearranged, so these times cannot be added together.

HSM SEARCH
Independent calculations from the observer's viewpoint: 1
Exact solver invocations: 11
Possible values tried: 0

HSM CARD FEASIBILITY
Rule-and-card combinations tried: 1
Complete card-matching traversals: 1

HSM REUSE AND SCHEDULING
Completed calculations reused: 0
Most simultaneous work branches: 1

RESULT ACCOUNTING
How results are established: every remaining explanation must agree.

RESOURCE SAFETY
Whole command time: 0.001 s
Highest memory used while calculating: 1 bytes
Most calculation processes running at once: 1

RESOURCES BY STEP
"""
    return _CommandObservation(
        command=("uv", "run", "hsm-profiler"),
        returncode=0,
        elapsed_seconds=0.001,
        peak_memory_bytes=1,
        peak_process_count=1,
        observed_process_ids=(1,),
        termination_reason=None,
        orphans_before_cleanup=(),
        survivors_after_cleanup=(),
        stdout=_CapturedStream(report, len(report.encode()), False),
        stderr=_CapturedStream(stderr, len(stderr.encode()), False),
    )


def test_completed_report_requires_real_lowering_measurement() -> None:
    """Require numeric evidence that the installed command crossed lowering."""

    with pytest.raises(AssertionError):
        _assert_complete_bounded_report(
            _completed_observation(lowering="n/a"),
        )


def test_completed_report_retains_benign_stderr_as_evidence() -> None:
    """Accept a complete result when a dependency emits a benign warning."""

    _assert_complete_bounded_report(
        _completed_observation(stderr="runtime warning\n"),
    )


@pytest.mark.skipif(
    os.name != "posix",
    reason="session-wide descendant discovery uses POSIX session IDs",
)
def test_harness_cleans_up_child_spawned_as_root_exits(tmp_path: Path) -> None:
    """Find and clean a late child even after its direct parent exits."""

    script = "\n".join(
        (
            "import subprocess",
            "import sys",
            "subprocess.Popen([sys.executable, '-c', "
            "'import time; time.sleep(30)'])",
        )
    )

    observation = _observe_command(
        tmp_path,
        (sys.executable, "-c", script),
        harness_timeout_seconds=1.0,
        termination_grace_seconds=0.1,
    )

    assert observation.orphans_before_cleanup
    assert observation.survivors_after_cleanup == ()


def test_harness_never_relies_on_unbounded_process_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Return exit evidence without relying on an unbounded OS wait."""

    original_wait = subprocess.Popen.wait

    def bounded_wait(
        process: subprocess.Popen[bytes],
        timeout: float | None = None,
    ) -> int:
        if timeout is None:
            raise AssertionError("the harness requested an unbounded wait")
        return original_wait(process, timeout=timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", bounded_wait)

    observation = _observe_command(
        tmp_path,
        (sys.executable, "-c", "pass"),
        termination_grace_seconds=0.1,
    )

    assert observation.returncode == 0


@pytest.mark.jax
@RESOURCE_SKIP_MARK
def test_default_two_player_boundary_zero_installed_command(
    tmp_path: Path,
) -> None:
    """Verify the default installed Boundary 0 command resource limits."""

    observation = _observe_installed_command(
        tmp_path,
        ("--preset-actions", ""),
    )

    _assert_complete_bounded_report(observation)


@pytest.mark.jax
@RESOURCE_SKIP_MARK
def test_two_player_boundary_one_installed_command(tmp_path: Path) -> None:
    """Verify Boundary 1 reuses the bounded two-player executable."""

    observation = _observe_installed_command(
        tmp_path,
        (
            "--num-players",
            "2",
            "--replay-boundary",
            "1",
            "--preset-actions",
            "5",
        ),
    )

    _assert_complete_bounded_report(observation, replay_boundary=1)
