"""Process-tree supervision and structured protocol for HSM Profiler Runs."""

from __future__ import annotations

import json
import math
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Sequence, TextIO

import psutil

from .profile_protocol import INPUT_FD_ENV, PROTOCOL_FD_ENV, PROTOCOL_VERSION
from .pipeline import HSMExecutionPhase, HSMExecutionStage, HSMStageEvent

DEFAULT_MEMORY_LIMIT_BYTES = 8 * 1024**3
DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 5.0
DEFAULT_SAMPLE_INTERVAL_SECONDS = 0.25
DEFAULT_TERMINATION_GRACE_SECONDS = 2.0


class ProfileWorkerPhase(Enum):
    """Machine-readable phases emitted by an HSM profiler worker."""

    STARTUP = "startup"
    PREPARATION = "preparation"
    TRAVERSAL = "traversal"
    LOWERING = "lowering"
    COMPILATION = "compilation"
    EVALUATION = "evaluation"
    SYNCHRONIZATION = "synchronization"
    REPORT_MATERIALIZATION = "report_materialization"


class ProfileWorkerFailureKind(Enum):
    """Typed terminal failures understood by the parent command."""

    HSM_EVALUATION = "hsm_evaluation"
    RUN_FAILURE = "run_failure"
    UNEXPECTED_EXCEPTION = "unexpected_exception"
    UNEXPECTED_EXIT = "unexpected_exit"
    MALFORMED_PROTOCOL = "malformed_protocol"
    RESOURCE_LIMIT = "resource_limit"


@dataclass(frozen=True)
class ProfilePhaseObservation:
    """Parent-observed resource measurements for one worker phase.

    Attributes:
        phase: Stable outer or shared executable lifecycle phase.
        elapsed_seconds: Accumulated duration across every segment of the phase.
        peak_memory_bytes: Highest sampled combined process-tree RSS.
        peak_process_count: Highest sampled process-tree size.
        sample_count: Number of resource samples attributed to the phase.
    """

    phase: ProfileWorkerPhase
    elapsed_seconds: float
    peak_memory_bytes: int
    peak_process_count: int
    sample_count: int


@dataclass(frozen=True)
class SupervisedProfileRun:
    """Terminal state returned to the parent profiler command.

    Attributes:
        success: Whether the worker published a complete successful report.
        report: Privacy-safe terminal report selected by the parent.
        phases: Ordered outer worker phases observed over the protocol.
        worker_exit_code: Reaped worker process exit status.
        failure_kind: Typed failure category, or ``None`` on success.
        worker_stdout: Captured worker standard output, never published directly.
        worker_stderr: Captured worker standard error, never published directly.
        elapsed_seconds: Whole-command elapsed time observed by the parent.
        peak_memory_bytes: Peak combined RSS of the worker process tree.
        peak_process_count: Peak number of processes in the worker tree.
        stage_events: Ordered shared HSM stage lifecycle events.
        phase_observations: Resource observations ordered by stable phase enum.
    """

    success: bool
    report: str
    phases: tuple[ProfileWorkerPhase, ...]
    worker_exit_code: int
    failure_kind: ProfileWorkerFailureKind | None = None
    worker_stdout: str = ""
    worker_stderr: str = ""
    elapsed_seconds: float = 0.0
    peak_memory_bytes: int = 0
    peak_process_count: int = 0
    stage_events: tuple[HSMStageEvent, ...] = ()
    phase_observations: tuple[ProfilePhaseObservation, ...] = ()


@dataclass
class _ProtocolState:
    phases: list[ProfileWorkerPhase] = field(default_factory=list)
    report: str | None = None
    failure_kind: ProfileWorkerFailureKind | None = None
    orderly_exit: bool = False
    exception_type: str | None = None
    exception_message_bytes: int = 0
    exception_traceback_bytes: int = 0
    input_pending: bool = False
    stage_events: list[HSMStageEvent] = field(default_factory=list)
    timings: dict[str, float | None] = field(default_factory=dict)


def _active_phase(state: _ProtocolState) -> str:
    """Render the active worker phase with live shared-stage attribution."""

    phase = state.phases[-1] if state.phases else ProfileWorkerPhase.STARTUP
    if phase is not ProfileWorkerPhase.EVALUATION or not state.stage_events:
        return phase.value
    active_stage = state.stage_events[-1]
    return f"{phase.value} [{active_stage.stage.value}:{active_stage.phase.value}]"


def _resource_phase(state: _ProtocolState) -> ProfileWorkerPhase:
    """Return the parent resource phase implied by outer and shared-stage events."""

    outer_phase = (
        state.phases[-1] if state.phases else ProfileWorkerPhase.STARTUP
    )
    if outer_phase is not ProfileWorkerPhase.EVALUATION or not state.stage_events:
        return outer_phase
    return {
        HSMExecutionPhase.LOWERING: ProfileWorkerPhase.LOWERING,
        HSMExecutionPhase.COMPILATION: ProfileWorkerPhase.COMPILATION,
        HSMExecutionPhase.EVALUATION: ProfileWorkerPhase.EVALUATION,
        HSMExecutionPhase.SYNCHRONIZATION: ProfileWorkerPhase.SYNCHRONIZATION,
    }[state.stage_events[-1].phase]


@dataclass(frozen=True)
class _TreeSample:
    rss_bytes: int
    process_count: int
    processes: tuple[psutil.Process, ...]


@dataclass
class _PhaseObservation:
    """Mutable accumulator for possibly repeated resource-phase segments.

    Attributes:
        started_elapsed_seconds: Start of the currently active segment.
        completed_elapsed_seconds: Sum of all finished phase segments.
        samples: Number of attributed process-tree samples.
        last_elapsed_seconds: Whole-command time of the latest sample.
        peak_memory_bytes: Highest attributed combined process-tree RSS.
        peak_process_count: Highest attributed process-tree size.
    """

    started_elapsed_seconds: float | None = None
    completed_elapsed_seconds: float = 0.0
    samples: int = 0
    last_elapsed_seconds: float = 0.0
    peak_memory_bytes: int = 0
    peak_process_count: int = 0

    def start(self, elapsed_seconds: float) -> None:
        """Record the first parent-observed instant for this phase."""

        if self.started_elapsed_seconds is None:
            self.started_elapsed_seconds = elapsed_seconds

    def finish(self, elapsed_seconds: float) -> None:
        """Record the terminal parent-observed instant for this phase."""

        if self.started_elapsed_seconds is None:
            return
        self.completed_elapsed_seconds += max(
            0.0,
            elapsed_seconds - self.started_elapsed_seconds,
        )
        self.started_elapsed_seconds = None

    def record(self, *, elapsed_seconds: float, sample: _TreeSample) -> None:
        """Retain bounded, privacy-safe resource data for one active phase."""

        self.samples += 1
        self.start(elapsed_seconds)
        self.last_elapsed_seconds = elapsed_seconds
        self.peak_memory_bytes = max(self.peak_memory_bytes, sample.rss_bytes)
        self.peak_process_count = max(
            self.peak_process_count,
            sample.process_count,
        )

    def elapsed_seconds(self) -> float:
        """Return the accumulated parent-observed duration."""

        active_elapsed = (
            0.0
            if self.started_elapsed_seconds is None
            else max(
                0.0,
                self.last_elapsed_seconds - self.started_elapsed_seconds,
            )
        )
        return self.completed_elapsed_seconds + active_elapsed


def _public_phase_observations(
    observations: dict[ProfileWorkerPhase, _PhaseObservation],
) -> tuple[ProfilePhaseObservation, ...]:
    """Materialize stable worker-phase observations for the terminal report."""

    return tuple(
        ProfilePhaseObservation(
            phase=phase,
            elapsed_seconds=observation.elapsed_seconds(),
            peak_memory_bytes=observation.peak_memory_bytes,
            peak_process_count=observation.peak_process_count,
            sample_count=observation.samples,
        )
        for phase in ProfileWorkerPhase
        if (observation := observations.get(phase)) is not None
    )


class _ProtocolError(ValueError):
    """A worker message violated the profiler protocol."""


def _read_message(line: str) -> dict[str, Any]:
    try:
        message = json.loads(line)
    except json.JSONDecodeError as error:
        raise _ProtocolError("worker emitted malformed JSON") from error
    if not isinstance(message, dict) or message.get("version") != PROTOCOL_VERSION:
        raise _ProtocolError("worker emitted an unsupported protocol message")
    return message


def _close_descriptors(*descriptors: int) -> None:
    """Close owned descriptors while preserving the original failure."""

    for descriptor in descriptors:
        try:
            os.close(descriptor)
        except OSError:
            pass


def _read_protocol(stream: TextIO, messages: queue.Queue[tuple[str, Any]]) -> None:
    """Read a blocking pipe outside the sampling loop."""

    try:
        for line in stream:
            messages.put(("line", line))
    except (OSError, ValueError) as error:
        messages.put(("error", str(error)))
    finally:
        messages.put(("eof", None))


def _read_parent_input(
    prompt: str,
    input_fn: Callable[[str], str],
    messages: queue.Queue[tuple[str, Any]],
) -> None:
    """Read terminal input without suspending process-tree supervision."""

    try:
        response = input_fn(prompt)
    except (EOFError, KeyboardInterrupt) as error:
        input_message = {
            "version": PROTOCOL_VERSION,
            "kind": "input_error",
            "message": str(error),
        }
    except BaseException as error:
        messages.put(("input_failure", error))
        return
    else:
        if not isinstance(response, str):
            messages.put(
                ("input_failure", _ProtocolError("parent input response is not text"))
            )
            return
        input_message = {
            "version": PROTOCOL_VERSION,
            "kind": "input_response",
            "value": response,
        }
    messages.put(("input", input_message))


def _process_tree_sample(worker_pid: int) -> _TreeSample:
    """Return one race-safe RSS sample for the worker and descendants."""

    try:
        root = psutil.Process(worker_pid)
        candidates = (root, *root.children(recursive=True))
    except psutil.Error:
        return _TreeSample(rss_bytes=0, process_count=0, processes=())
    processes: list[psutil.Process] = []
    rss_bytes = 0
    seen: set[int] = set()
    for process in candidates:
        if process.pid in seen:
            continue
        try:
            rss_bytes += process.memory_info().rss
        except psutil.Error:
            continue
        seen.add(process.pid)
        processes.append(process)
    return _TreeSample(
        rss_bytes=rss_bytes,
        process_count=len(processes),
        processes=tuple(processes),
    )


def _apply_message(
    message: dict[str, Any],
    state: _ProtocolState,
) -> str | None:
    """Apply one protocol message to the parent-owned terminal state."""

    kind = message.get("kind")
    if kind == "phase":
        if state.orderly_exit or state.report is not None:
            raise _ProtocolError("worker emitted a phase after completion")
        try:
            phase = ProfileWorkerPhase(message.get("phase"))
        except ValueError as error:
            raise _ProtocolError("worker emitted an unknown phase") from error
        # Declaration order defines the protocol's monotonic phase order.
        phase_order = tuple(ProfileWorkerPhase)
        if state.phases and phase_order.index(phase) <= phase_order.index(
            state.phases[-1]
        ):
            raise _ProtocolError("worker phases are out of order")
        state.phases.append(phase)
        return None
    if kind == "stage":
        if state.orderly_exit or state.report is not None:
            raise _ProtocolError("worker emitted a stage after completion")
        try:
            event = HSMStageEvent(
                stage=HSMExecutionStage(message.get("stage")),
                phase=HSMExecutionPhase(message.get("phase")),
            )
        except ValueError as error:
            raise _ProtocolError("worker emitted an unknown HSM stage event") from error
        expected = [
            HSMStageEvent(stage=stage, phase=phase)
            for stage in HSMExecutionStage
            for phase in HSMExecutionPhase
        ]
        if len(state.stage_events) >= len(expected) or (
            event != expected[len(state.stage_events)]
        ):
            raise _ProtocolError("worker HSM stage events are out of order")
        state.stage_events.append(event)
        return None
    if kind == "input_request":
        if state.orderly_exit or state.report is not None:
            raise _ProtocolError("worker requested input after completion")
        if state.input_pending:
            raise _ProtocolError("worker repeated an unresolved input request")
        prompt = message.get("prompt")
        if not isinstance(prompt, str):
            raise _ProtocolError("worker input prompt is not text")
        state.input_pending = True
        return prompt
    if kind in {"result", "failure", "exception"}:
        if (
            state.orderly_exit
            or state.report is not None
            or state.failure_kind is not None
        ):
            raise _ProtocolError("worker repeated its terminal result")
        if kind == "result":
            value = message.get("report")
            if not isinstance(value, str):
                raise _ProtocolError("worker result report is not text")
            timings = message.get("timings", {})
            if not isinstance(timings, dict) or any(
                not isinstance(name, str)
                or (
                    elapsed is not None
                    and (
                        not isinstance(elapsed, (int, float))
                        or not math.isfinite(elapsed)
                        or elapsed < 0
                    )
                )
                for name, elapsed in timings.items()
            ):
                raise _ProtocolError("worker result timings are malformed")
            state.report = value
            state.timings = {
                name: None if elapsed is None else float(elapsed)
                for name, elapsed in timings.items()
            }
            return None
        if kind == "failure":
            try:
                state.failure_kind = ProfileWorkerFailureKind(
                    message.get("failure_type")
                )
            except ValueError as error:
                raise _ProtocolError(
                    "worker emitted an unknown failure type"
                ) from error
            value = message.get("report")
            if not isinstance(value, str):
                raise _ProtocolError("worker failure report is not text")
            state.report = value
            return None
        exception_type = message.get("exception_type")
        exception_message = message.get("message")
        traceback_text = message.get("traceback")
        if not all(
            isinstance(value, str)
            for value in (exception_type, exception_message, traceback_text)
        ):
            raise _ProtocolError("worker exception fields must contain text")
        state.failure_kind = ProfileWorkerFailureKind.UNEXPECTED_EXCEPTION
        state.exception_type = exception_type
        state.exception_message_bytes = len(exception_message.encode("utf-8"))
        state.exception_traceback_bytes = len(traceback_text.encode("utf-8"))
        state.report = "\n".join(
            (
                "HSM PROFILER SUPERVISOR",
                "Result: FAILED",
                "Failure: unexpected worker exception",
                f"Exception Type: {exception_type}",
                (
                    "Captured Exception Details: "
                    f"message={state.exception_message_bytes} bytes, "
                    f"traceback={state.exception_traceback_bytes} bytes; "
                    "content withheld by Observer-Legal privacy boundary"
                ),
                "",
            )
        )
        return None
    if kind == "exit":
        if state.orderly_exit:
            raise _ProtocolError("worker repeated its orderly exit")
        if state.report is None:
            raise _ProtocolError("worker exited before a terminal result")
        state.orderly_exit = True
        return None
    raise _ProtocolError("worker emitted an unknown message kind")


def _process_group_exists(process_group_id: int) -> bool:
    """Return whether any process remains in the worker-owned process group."""

    try:
        os.killpg(process_group_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _terminate_process_group(
    process: subprocess.Popen[str],
    observed_processes: tuple[psutil.Process, ...],
    *,
    grace_seconds: float,
) -> tuple[str, ...]:
    """Request graceful group shutdown, then kill and reap every survivor."""

    actions: list[str] = []
    graceful_deadline = time.monotonic() + grace_seconds
    _, initial_survivors = psutil.wait_procs(list(observed_processes), timeout=0)
    if (
        process.poll() is None
        or initial_survivors
        or _process_group_exists(process.pid)
    ):
        try:
            os.killpg(process.pid, signal.SIGTERM)
            actions.append("sent SIGTERM to worker process group")
        except (OSError, ProcessLookupError):
            for member in observed_processes:
                try:
                    member.terminate()
                except psutil.Error:
                    pass
            actions.append("requested graceful termination for observed process tree")
    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        pass
    remaining_grace = max(0.0, graceful_deadline - time.monotonic())
    _, survivors = psutil.wait_procs(list(observed_processes), timeout=remaining_grace)
    if process.poll() is None or survivors or _process_group_exists(process.pid):
        try:
            os.killpg(process.pid, signal.SIGKILL)
            actions.append("sent SIGKILL to surviving worker process group")
        except (OSError, ProcessLookupError):
            for member in observed_processes:
                try:
                    member.kill()
                except psutil.Error:
                    pass
            actions.append("force-terminated surviving observed processes")
        if process.poll() is None:
            process.wait()
    for survivor in survivors:
        try:
            survivor.kill()
        except psutil.Error:
            pass
    if survivors:
        psutil.wait_procs(survivors, timeout=grace_seconds)
        actions.append("reaped surviving descendants")
    else:
        actions.append("reaped worker and observed descendants")
    return tuple(actions)


def _exit_state(exit_code: int) -> str:
    if exit_code < 0:
        return f"signal {-exit_code}"
    return f"status {exit_code}"


def _resource_failure_report(
    *,
    reason: str,
    active_phase: str,
    configured_limit: str,
    elapsed_seconds: float,
    current_memory_bytes: int,
    peak_memory_bytes: int,
    process_count: int,
    worker_exit_code: int,
    termination_actions: tuple[str, ...],
    phases: list[ProfileWorkerPhase],
    exception_details: str | None,
    phase_observations: dict[str, _PhaseObservation],
    captured_worker_error_bytes: int,
) -> str:
    """Render one comprehensive, operational-only supervisor failure."""

    phase_history = " -> ".join(phase.value for phase in phases) or "none"
    details = exception_details.strip() if exception_details else "unavailable"
    observations = "; ".join(
        (
            f"{phase}(samples={observation.samples}, "
            f"last_elapsed={observation.last_elapsed_seconds:.3f}s, "
            f"peak_memory={observation.peak_memory_bytes}B, "
            f"peak_processes={observation.peak_process_count})"
        )
        for phase, observation in phase_observations.items()
    )
    if not observations:
        observations = "none"
    captured_errors = (
        "none"
        if captured_worker_error_bytes == 0
        else (
            f"{captured_worker_error_bytes} bytes captured; content withheld "
            "by Observer-Legal privacy boundary"
        )
    )
    return "\n".join(
        (
            "HSM PROFILER SUPERVISOR",
            "Result: FAILED",
            f"Stop Reason: {reason}",
            f"Active Phase: {active_phase}",
            f"Configured Limit: {configured_limit}",
            f"Elapsed Time: {elapsed_seconds:.3f} s",
            (
                "Current Process-Tree Memory: "
                f"{current_memory_bytes} bytes "
                f"({current_memory_bytes / 1024**3:.3f} GiB)"
            ),
            (
                "Peak Process-Tree Memory: "
                f"{peak_memory_bytes} bytes "
                f"({peak_memory_bytes / 1024**3:.3f} GiB)"
            ),
            f"Process-Tree Size: {process_count}",
            f"Worker Exit State: {_exit_state(worker_exit_code)}",
            f"Termination Actions: {'; '.join(termination_actions)}",
            f"Phase History: {phase_history}",
            f"Per-Phase Observations: {observations}",
            f"Exception Details: {details}",
            f"Captured Worker Errors: {captured_errors}",
            "",
        )
    )


def _failure_evidence_report(
    *,
    active_phase: str,
    elapsed_seconds: float,
    current_sample: _TreeSample,
    peak_memory_bytes: int,
    peak_process_count: int,
    worker_exit_code: int,
    termination_actions: tuple[str, ...],
    phase_observations: tuple[ProfilePhaseObservation, ...],
    captured_worker_error_bytes: int,
) -> str:
    """Render privacy-safe parent evidence for a non-resource failure.

    Args:
        active_phase: Last outer or nested shared-stage phase observed.
        elapsed_seconds: Whole-command duration through worker termination.
        current_sample: Last sampled process-tree state.
        peak_memory_bytes: Highest sampled combined process-tree RSS.
        peak_process_count: Highest sampled process-tree size.
        worker_exit_code: Reaped worker process status.
        termination_actions: Parent actions used to reap the process group.
        phase_observations: Stable per-phase resource attribution.
        captured_worker_error_bytes: Encoded byte count of withheld standard error.

    Returns:
        A newline-terminated operational evidence section.
    """

    observations = "; ".join(
        (
            f"{observation.phase.value}("
            f"duration={observation.elapsed_seconds:.3f}s, "
            f"samples={observation.sample_count}, "
            f"peak_memory={observation.peak_memory_bytes}B, "
            f"peak_processes={observation.peak_process_count})"
        )
        for observation in phase_observations
    ) or "none"
    captured_errors = (
        "none"
        if captured_worker_error_bytes == 0
        else (
            f"{captured_worker_error_bytes} bytes captured; content withheld "
            "by Observer-Legal privacy boundary"
        )
    )
    return "\n".join(
        (
            "SUPERVISION FAILURE EVIDENCE",
            f"Active Phase: {active_phase}",
            f"Elapsed Time: {elapsed_seconds:.3f} s",
            f"Current Process-Tree Memory: {current_sample.rss_bytes} bytes",
            f"Peak Process-Tree Memory: {peak_memory_bytes} bytes",
            (
                "Current Process-Tree Size: "
                f"{current_sample.process_count}"
            ),
            f"Peak Process-Tree Size: {peak_process_count}",
            f"Worker Exit State: {_exit_state(worker_exit_code)}",
            f"Termination Actions: {'; '.join(termination_actions)}",
            f"Phase Resource Observations: {observations}",
            f"Captured Worker Errors: {captured_errors}",
            "",
        )
    )


def _malformed_run(
    message: str,
    *,
    phases: list[ProfileWorkerPhase],
    worker_exit_code: int,
    worker_stdout: str = "",
    worker_stderr: str = "",
    stage_events: list[HSMStageEvent] | None = None,
    failure_evidence: str = "",
    elapsed_seconds: float = 0.0,
    peak_memory_bytes: int = 0,
    peak_process_count: int = 0,
    phase_observations: tuple[ProfilePhaseObservation, ...] = (),
) -> SupervisedProfileRun:
    """Build a typed privacy-safe result for one protocol failure.

    Args:
        message: Parent-owned protocol diagnostic without worker-private data.
        phases: Ordered outer phases observed before the failure.
        worker_exit_code: Reaped worker process status.
        worker_stdout: Captured standard output retained for diagnostics.
        worker_stderr: Captured standard error retained for diagnostics.
        stage_events: Ordered shared-stage events observed before failure.
        failure_evidence: Privacy-safe parent resource evidence.
        elapsed_seconds: Whole-command elapsed duration.
        peak_memory_bytes: Peak combined process-tree RSS.
        peak_process_count: Peak process-tree size.
        phase_observations: Stable per-phase resource attribution.

    Returns:
        A typed malformed-protocol terminal state.
    """

    return SupervisedProfileRun(
        success=False,
        report=(
            "HSM PROFILER SUPERVISOR\n"
            "Result: FAILED\n"
            f"Failure: profiler worker protocol failure ({message})\n"
            f"{failure_evidence}"
        ),
        phases=tuple(phases),
        worker_exit_code=worker_exit_code,
        failure_kind=ProfileWorkerFailureKind.MALFORMED_PROTOCOL,
        worker_stdout=worker_stdout,
        worker_stderr=worker_stderr,
        elapsed_seconds=elapsed_seconds,
        peak_memory_bytes=peak_memory_bytes,
        peak_process_count=peak_process_count,
        stage_events=tuple(stage_events or ()),
        phase_observations=phase_observations,
    )


_LIVE_RUNNING_FRAMES = (": ", "˙˙", " :", "..")
_LIVE_ANIMATION_INTERVAL_SECONDS = 0.16
_LIVE_BODY_WIDTH = 64
_LIVE_PHASE_LABELS = {
    "startup": "Startup",
    "preparation": "Preparation",
    "traversal": "Traversal",
    "lowering": "Lowering",
    "compilation": "JAX / XLA Compilation",
    "evaluation": "Single Evaluation",
    "synchronization": "Final Synchronization",
    "materialization": "Host Report Materialization",
}
_LIVE_STAGE_LABELS = {
    HSMExecutionStage.OBSERVER_REPLAY_PROJECTION: "Observer replay projection",
    HSMExecutionStage.CHRONOLOGICAL_KNOWLEDGE_COMPILATION: (
        "Chronological knowledge compilation"
    ),
    HSMExecutionStage.MULTI_ROOT_SEMANTIC_COMPILATION: (
        "Multi-root semantic compilation"
    ),
    HSMExecutionStage.EXACT_SOLVING_RESULT_PROJECTION: (
        "Exact solving / result projection"
    ),
}
_LIVE_LIFECYCLE_PHASES = {
    HSMExecutionPhase.LOWERING: "lowering",
    HSMExecutionPhase.COMPILATION: "compilation",
    HSMExecutionPhase.EVALUATION: "evaluation",
    HSMExecutionPhase.SYNCHRONIZATION: "synchronization",
}


@dataclass
class _LivePipelineTask:
    """Mutable display state for one authoritative report timing row."""

    key: str
    status: str = "wait"
    elapsed_seconds: float = 0.0
    segment_started_seconds: float | None = None
    detail: str | None = None
    visible: bool = False


class _LivePipeline:
    """Parent-owned ANSI pipeline for one interactive HSM Profiler Run."""

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self.enabled = bool(
            hasattr(stream, "isatty")
            and stream.isatty()
            and os.environ.get("TERM") not in {None, "dumb"}
        )
        self._tasks = {key: _LivePipelineTask(key) for key in _LIVE_PHASE_LABELS}
        self._active_key: str | None = None
        self._active_stage: HSMExecutionStage | None = None
        self._frame = 0
        self._rendered_rows = 0

    def begin(self, elapsed_seconds: float) -> None:
        """Start and reveal the first pipeline row."""

        if not self.enabled:
            return
        print("HSM Profiler", file=self._stream)
        print("", file=self._stream)
        print("Pipeline", file=self._stream)
        self._activate("startup", elapsed_seconds)

    def observe(self, message: dict[str, Any], elapsed_seconds: float) -> None:
        """Apply one validated protocol transition to the live grid."""

        if not self.enabled:
            return
        kind = message.get("kind")
        if kind == "phase":
            phase = ProfileWorkerPhase(message["phase"])
            if phase is ProfileWorkerPhase.STARTUP:
                if self._active_key is None:
                    self._activate("startup", elapsed_seconds)
            elif phase is ProfileWorkerPhase.PREPARATION:
                self._transition("preparation", elapsed_seconds)
            elif phase is ProfileWorkerPhase.TRAVERSAL:
                self._transition("traversal", elapsed_seconds)
            elif phase is ProfileWorkerPhase.EVALUATION:
                self._pause(elapsed_seconds, completed=True)
                for key in (
                    "lowering",
                    "compilation",
                    "evaluation",
                    "synchronization",
                ):
                    self._tasks[key].visible = True
                self._render(elapsed_seconds)
            elif phase is ProfileWorkerPhase.SYNCHRONIZATION:
                if self._active_key is not None:
                    self._pause(elapsed_seconds, completed=True)
                self._render(elapsed_seconds)
            elif phase is ProfileWorkerPhase.REPORT_MATERIALIZATION:
                self._transition("materialization", elapsed_seconds)
            return
        if kind == "stage":
            stage = HSMExecutionStage(message["stage"])
            phase = HSMExecutionPhase(message["phase"])
            if self._active_key is not None:
                completed = (
                    self._active_stage
                    is HSMExecutionStage.EXACT_SOLVING_RESULT_PROJECTION
                )
                self._pause(elapsed_seconds, completed=completed)
            self._active_stage = stage
            self._activate(
                _LIVE_LIFECYCLE_PHASES[phase],
                elapsed_seconds,
                detail=_LIVE_STAGE_LABELS[stage],
            )

    def complete(
        self,
        timings: dict[str, float | None],
        elapsed_seconds: float,
    ) -> None:
        """Settle successful rows with worker-authoritative measurements."""

        if not self.enabled:
            return
        self._pause(elapsed_seconds, completed=True)
        for key, task in self._tasks.items():
            if key in timings:
                task.elapsed_seconds = timings[key] or 0.0
                task.status = "done"
                task.detail = None
                task.visible = True
        self._render(elapsed_seconds)
        print("", file=self._stream, flush=True)

    def fail(self, elapsed_seconds: float) -> None:
        """Freeze the active row as a restrained terminal failure."""

        if not self.enabled:
            return
        if self._active_key is not None:
            failed_key = self._active_key
            self._pause(elapsed_seconds, completed=False)
            self._tasks[failed_key].status = "failed"
        self._render(elapsed_seconds)
        print("", file=self._stream, flush=True)

    def advance(self, elapsed_seconds: float) -> None:
        """Advance the shared two-character loading animation."""

        if not self.enabled or self._active_key is None:
            return
        self._frame = (self._frame + 1) % len(_LIVE_RUNNING_FRAMES)
        self._render(elapsed_seconds)

    def _transition(self, key: str, elapsed_seconds: float) -> None:
        self._pause(elapsed_seconds, completed=True)
        self._active_stage = None
        self._activate(key, elapsed_seconds)

    def _activate(
        self,
        key: str,
        elapsed_seconds: float,
        *,
        detail: str | None = None,
    ) -> None:
        task = self._tasks[key]
        task.status = "running"
        task.segment_started_seconds = elapsed_seconds
        task.detail = detail
        task.visible = True
        self._active_key = key
        self._render(elapsed_seconds)

    def _pause(self, elapsed_seconds: float, *, completed: bool) -> None:
        if self._active_key is None:
            return
        task = self._tasks[self._active_key]
        if task.segment_started_seconds is not None:
            task.elapsed_seconds += max(
                0.0, elapsed_seconds - task.segment_started_seconds
            )
        task.segment_started_seconds = None
        task.status = "done" if completed else "wait"
        task.detail = None
        self._active_key = None

    def _render(self, elapsed_seconds: float) -> None:
        visible = [task for task in self._tasks.values() if task.visible]
        if not visible:
            return
        if self._rendered_rows:
            print(f"\033[{self._rendered_rows}F", end="", file=self._stream)
        for task in visible:
            print(
                "\033[2K" + self._format_task(task, elapsed_seconds),
                file=self._stream,
            )
        self._rendered_rows = len(visible)
        self._stream.flush()

    def _format_task(
        self,
        task: _LivePipelineTask,
        elapsed_seconds: float,
    ) -> str:
        indicator = {
            "wait": self._style("--", "2"),
            "done": self._style("OK", "32"),
            "failed": self._style("!!", "31"),
        }.get(
            task.status,
            self._style(
                _LIVE_RUNNING_FRAMES[self._frame % len(_LIVE_RUNNING_FRAMES)],
                "34",
            ),
        )
        elapsed = task.elapsed_seconds
        if task.segment_started_seconds is not None:
            elapsed += max(0.0, elapsed_seconds - task.segment_started_seconds)
        body = _LIVE_PHASE_LABELS[task.key]
        if task.detail:
            body += f"  {task.detail}"
        duration = f"{elapsed:.3f} s"
        return f"  {indicator} {body:<{_LIVE_BODY_WIDTH}}{duration}"

    @staticmethod
    def _style(text: str, code: str) -> str:
        return f"\033[{code}m{text}\033[0m"


def supervise_profile_worker(
    command: Sequence[str],
    *,
    input_fn: Callable[[str], str] = input,
    memory_limit_bytes: int = DEFAULT_MEMORY_LIMIT_BYTES,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    heartbeat_interval_seconds: float = DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    sample_interval_seconds: float = DEFAULT_SAMPLE_INTERVAL_SECONDS,
    termination_grace_seconds: float = DEFAULT_TERMINATION_GRACE_SECONDS,
    command_started: float | None = None,
    progress_stream: TextIO | None = None,
) -> SupervisedProfileRun:
    """Run and supervise one protocol-speaking profiler process tree.

    The worker runs in a new process group. This function samples the complete
    descendant tree, emits parent-owned heartbeats, enforces resource ceilings,
    terminates and reaps the group on failure, and withholds raw worker streams
    from the returned terminal report.

    Args:
        command: Worker executable and arguments.
        input_fn: Parent-owned terminal input boundary for manual traversal.
        memory_limit_bytes: Maximum combined resident memory for the process tree.
        timeout_seconds: Whole-command wall-time ceiling.
        heartbeat_interval_seconds: Interval between standard-output progress rows.
        sample_interval_seconds: Maximum delay between process-tree samples.
        termination_grace_seconds: Grace period before forced group termination.
        command_started: Optional earlier monotonic start for whole-command timing.
        progress_stream: Destination for live progress; defaults to standard output.

    Returns:
        Complete parent-owned terminal state with privacy-safe reporting evidence.
    """

    started = time.monotonic() if command_started is None else command_started
    progress_stream = sys.stdout if progress_stream is None else progress_stream
    live_pipeline = _LivePipeline(progress_stream)
    live_pipeline.begin(0.0)
    read_fd, write_fd = os.pipe()
    input_read_fd, input_write_fd = os.pipe()
    environment = os.environ.copy()
    environment[PROTOCOL_FD_ENV] = str(write_fd)
    environment[INPUT_FD_ENV] = str(input_read_fd)
    state = _ProtocolState()
    protocol_error: str | None = None
    resource_reason: str | None = None
    configured_limit = ""
    breach_elapsed_seconds = 0.0
    peak_memory_bytes = 0
    peak_process_count = 0
    current_sample = _TreeSample(0, 0, ())
    phase_observations: dict[str, _PhaseObservation] = {}
    worker_phase_observations = {
        ProfileWorkerPhase.STARTUP: _PhaseObservation(started_elapsed_seconds=0.0)
    }
    observed: dict[int, psutil.Process] = {}
    termination_actions: tuple[str, ...] = ()

    with (
        tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as worker_stdout,
        tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as worker_stderr,
    ):
        try:
            process = subprocess.Popen(
                tuple(command),
                env=environment,
                pass_fds=(write_fd, input_read_fd),
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=worker_stdout,
                stderr=worker_stderr,
                close_fds=True,
                text=True,
            )
        except OSError as error:
            _close_descriptors(read_fd, write_fd, input_read_fd, input_write_fd)
            live_pipeline.fail(time.monotonic() - started)
            return SupervisedProfileRun(
                success=False,
                report="\n".join(
                    (
                        "HSM PROFILER SUPERVISOR",
                        "Result: FAILED",
                        "Failure: profiler worker failed to start",
                        f"Exception Type: {type(error).__name__}",
                        "",
                    )
                ),
                phases=(),
                worker_exit_code=-1,
                failure_kind=ProfileWorkerFailureKind.UNEXPECTED_EXCEPTION,
            )
        _close_descriptors(write_fd, input_read_fd)
        messages: queue.Queue[tuple[str, Any]] = queue.Queue()
        with (
            os.fdopen(read_fd, mode="r", encoding="utf-8") as stream,
            os.fdopen(
                input_write_fd, mode="w", encoding="utf-8", buffering=1
            ) as input_stream,
        ):
            reader = threading.Thread(
                target=_read_protocol,
                args=(stream, messages),
                name="hsm-profiler-protocol-reader",
                daemon=True,
            )
            reader.start()
            protocol_eof = False
            next_heartbeat = started + heartbeat_interval_seconds
            next_animation = (
                started + _LIVE_ANIMATION_INTERVAL_SECONDS
                if live_pipeline.enabled
                else math.inf
            )
            while True:
                while True:
                    try:
                        event, payload = messages.get_nowait()
                    except queue.Empty:
                        break
                    if event == "line":
                        try:
                            previous_phase = _resource_phase(state)
                            message = _read_message(payload)
                            prompt = _apply_message(
                                message,
                                state,
                            )
                            transition_elapsed = time.monotonic() - started
                            live_pipeline.observe(message, transition_elapsed)
                            current_phase = _resource_phase(state)
                            if current_phase is not previous_phase:
                                worker_phase_observations.setdefault(
                                    previous_phase,
                                    _PhaseObservation(),
                                ).finish(transition_elapsed)
                                worker_phase_observations.setdefault(
                                    current_phase,
                                    _PhaseObservation(),
                                ).start(transition_elapsed)
                            if prompt is not None:
                                threading.Thread(
                                    target=_read_parent_input,
                                    args=(prompt, input_fn, messages),
                                    name="hsm-profiler-input-reader",
                                    daemon=True,
                                ).start()
                        except (OSError, TypeError, ValueError) as error:
                            protocol_error = str(error)
                            break
                    elif event == "error":
                        protocol_error = str(payload)
                        break
                    elif event == "input":
                        try:
                            input_stream.write(
                                json.dumps(payload, separators=(",", ":")) + "\n"
                            )
                        except OSError as error:
                            protocol_error = str(error)
                            break
                        state.input_pending = False
                    elif event == "input_failure":
                        protocol_error = (
                            "parent input failed "
                            f"({type(payload).__name__}: {payload})"
                        )
                        break
                    else:
                        protocol_eof = True
                if protocol_error is not None:
                    break
                now = time.monotonic()
                elapsed = now - started
                current_sample = _process_tree_sample(process.pid)
                for member in current_sample.processes:
                    observed[member.pid] = member
                peak_memory_bytes = max(peak_memory_bytes, current_sample.rss_bytes)
                peak_process_count = max(
                    peak_process_count, current_sample.process_count
                )
                active_phase = _active_phase(state)
                phase_observations.setdefault(
                    active_phase,
                    _PhaseObservation(),
                ).record(elapsed_seconds=elapsed, sample=current_sample)
                worker_phase = _resource_phase(state)
                worker_phase_observations.setdefault(
                    worker_phase,
                    _PhaseObservation(),
                ).record(elapsed_seconds=elapsed, sample=current_sample)
                if current_sample.rss_bytes > memory_limit_bytes:
                    resource_reason = "combined-memory ceiling exceeded"
                    breach_elapsed_seconds = elapsed
                    configured_limit = (
                        f"{memory_limit_bytes} bytes "
                        f"({memory_limit_bytes / 1024**3:.3f} GiB)"
                    )
                    break
                if elapsed >= timeout_seconds:
                    resource_reason = "wall-time ceiling exceeded"
                    breach_elapsed_seconds = elapsed
                    configured_limit = f"{timeout_seconds:.3f} s"
                    break
                if now >= next_heartbeat:
                    if not live_pipeline.enabled:
                        print(
                            "HSM PROFILER HEARTBEAT "
                            f"phase={active_phase} elapsed={elapsed:.3f}s "
                            f"memory={current_sample.rss_bytes}B "
                            f"processes={current_sample.process_count}",
                            file=progress_stream,
                            flush=True,
                        )
                    next_heartbeat = now + heartbeat_interval_seconds
                if live_pipeline.enabled and now >= next_animation:
                    live_pipeline.advance(elapsed)
                    next_animation = now + _LIVE_ANIMATION_INTERVAL_SECONDS
                if process.poll() is not None and protocol_eof and messages.empty():
                    break
                time.sleep(
                    min(
                        sample_interval_seconds,
                        max(0.0, started + timeout_seconds - now),
                        max(0.0, next_heartbeat - now),
                        max(0.0, next_animation - now),
                    )
                )

            if resource_reason is not None or protocol_error is not None:
                termination_actions = _terminate_process_group(
                    process,
                    tuple(observed.values()),
                    grace_seconds=termination_grace_seconds,
                )
            else:
                process.wait()
                termination_actions = _terminate_process_group(
                    process,
                    tuple(observed.values()),
                    grace_seconds=termination_grace_seconds,
                )
            reader.join(timeout=termination_grace_seconds)
            terminal_elapsed = time.monotonic() - started
            terminal_phase = _resource_phase(state)
            worker_phase_observations.setdefault(
                terminal_phase,
                _PhaseObservation(),
            ).finish(terminal_elapsed)

        worker_exit_code = process.returncode
        worker_stdout.seek(0)
        captured_stdout = worker_stdout.read()
        worker_stderr.seek(0)
        captured_stderr = worker_stderr.read()

    completed_successfully = (
        resource_reason is None
        and protocol_error is None
        and worker_exit_code == 0
        and state.orderly_exit
        and state.report is not None
        and state.failure_kind is None
    )
    if completed_successfully:
        live_pipeline.complete(state.timings, terminal_elapsed)
    else:
        live_pipeline.fail(terminal_elapsed)

    if resource_reason is not None:
        active_phase = _active_phase(state)
        return SupervisedProfileRun(
            success=False,
            report=_resource_failure_report(
                reason=resource_reason,
                active_phase=active_phase,
                configured_limit=configured_limit,
                elapsed_seconds=breach_elapsed_seconds,
                current_memory_bytes=current_sample.rss_bytes,
                peak_memory_bytes=peak_memory_bytes,
                process_count=max(current_sample.process_count, peak_process_count),
                worker_exit_code=worker_exit_code,
                termination_actions=termination_actions,
                phases=state.phases,
                exception_details=(
                    (
                        f"{state.exception_type}; "
                        f"message={state.exception_message_bytes} bytes and "
                        f"traceback={state.exception_traceback_bytes} bytes captured; "
                        "content withheld by Observer-Legal privacy boundary"
                    )
                    if state.exception_type is not None
                    else None
                ),
                phase_observations=phase_observations,
                captured_worker_error_bytes=len(captured_stderr.encode("utf-8")),
            ),
            phases=tuple(state.phases),
            worker_exit_code=worker_exit_code,
            failure_kind=ProfileWorkerFailureKind.RESOURCE_LIMIT,
            worker_stdout=captured_stdout,
            worker_stderr=captured_stderr,
            elapsed_seconds=breach_elapsed_seconds,
            peak_memory_bytes=peak_memory_bytes,
            peak_process_count=peak_process_count,
            stage_events=tuple(state.stage_events),
            phase_observations=_public_phase_observations(
                worker_phase_observations
            ),
        )
    public_observations = _public_phase_observations(worker_phase_observations)
    failure_evidence = _failure_evidence_report(
        active_phase=_active_phase(state),
        elapsed_seconds=terminal_elapsed,
        current_sample=current_sample,
        peak_memory_bytes=peak_memory_bytes,
        peak_process_count=peak_process_count,
        worker_exit_code=worker_exit_code,
        termination_actions=termination_actions,
        phase_observations=public_observations,
        captured_worker_error_bytes=len(captured_stderr.encode("utf-8")),
    )
    if protocol_error is not None:
        return _malformed_run(
            protocol_error,
            phases=state.phases,
            worker_exit_code=worker_exit_code,
            worker_stdout=captured_stdout,
            worker_stderr=captured_stderr,
            stage_events=state.stage_events,
            failure_evidence=failure_evidence,
            elapsed_seconds=terminal_elapsed,
            peak_memory_bytes=peak_memory_bytes,
            peak_process_count=peak_process_count,
            phase_observations=public_observations,
        )
    if worker_exit_code != 0:
        return SupervisedProfileRun(
            success=False,
            report=(
                "HSM PROFILER SUPERVISOR\n"
                "Result: FAILED\n"
                "Failure: unexpected worker exit\n"
                + failure_evidence
            ),
            phases=tuple(state.phases),
            worker_exit_code=worker_exit_code,
            failure_kind=ProfileWorkerFailureKind.UNEXPECTED_EXIT,
            worker_stdout=captured_stdout,
            worker_stderr=captured_stderr,
            elapsed_seconds=terminal_elapsed,
            peak_memory_bytes=peak_memory_bytes,
            peak_process_count=peak_process_count,
            stage_events=tuple(state.stage_events),
            phase_observations=public_observations,
        )
    if not state.orderly_exit:
        return _malformed_run(
            "worker closed without an orderly exit message",
            phases=state.phases,
            worker_exit_code=worker_exit_code,
            worker_stdout=captured_stdout,
            worker_stderr=captured_stderr,
            stage_events=state.stage_events,
            failure_evidence=failure_evidence,
            elapsed_seconds=terminal_elapsed,
            peak_memory_bytes=peak_memory_bytes,
            peak_process_count=peak_process_count,
            phase_observations=public_observations,
        )
    if state.report is None:
        return _malformed_run(
            "worker exited without a result",
            phases=state.phases,
            worker_exit_code=worker_exit_code,
            worker_stdout=captured_stdout,
            worker_stderr=captured_stderr,
            stage_events=state.stage_events,
            failure_evidence=failure_evidence,
            elapsed_seconds=terminal_elapsed,
            peak_memory_bytes=peak_memory_bytes,
            peak_process_count=peak_process_count,
            phase_observations=public_observations,
        )
    report = state.report
    if state.failure_kind is not None:
        report += failure_evidence
    return SupervisedProfileRun(
        success=state.failure_kind is None,
        report=report,
        phases=tuple(state.phases),
        worker_exit_code=worker_exit_code,
        failure_kind=state.failure_kind,
        worker_stdout=captured_stdout,
        worker_stderr=captured_stderr,
        elapsed_seconds=terminal_elapsed,
        peak_memory_bytes=peak_memory_bytes,
        peak_process_count=peak_process_count,
        stage_events=tuple(state.stage_events),
        phase_observations=public_observations,
    )
