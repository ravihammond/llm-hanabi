"""Process-tree supervision and structured protocol for HSM Profiler Runs."""

from __future__ import annotations

import json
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
    """Parent-observed resource measurements for one worker phase."""

    phase: ProfileWorkerPhase
    elapsed_seconds: float
    peak_memory_bytes: int
    peak_process_count: int
    sample_count: int


@dataclass(frozen=True)
class SupervisedProfileRun:
    """Terminal state returned to the parent profiler command."""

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


def _active_phase(state: _ProtocolState) -> str:
    """Render the active worker phase with live shared-stage attribution."""

    phase = state.phases[-1] if state.phases else ProfileWorkerPhase.STARTUP
    if phase is not ProfileWorkerPhase.EVALUATION or not state.stage_events:
        return phase.value
    active_stage = state.stage_events[-1]
    return f"{phase.value} [{active_stage.stage.value}:{active_stage.phase.value}]"


@dataclass(frozen=True)
class _TreeSample:
    rss_bytes: int
    process_count: int
    processes: tuple[psutil.Process, ...]


@dataclass
class _PhaseObservation:
    started_elapsed_seconds: float | None = None
    finished_elapsed_seconds: float | None = None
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

        self.start(elapsed_seconds)
        self.finished_elapsed_seconds = elapsed_seconds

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
        """Return the bounded parent-observed duration."""

        if self.started_elapsed_seconds is None:
            return 0.0
        finished = (
            self.last_elapsed_seconds
            if self.finished_elapsed_seconds is None
            else self.finished_elapsed_seconds
        )
        return max(0.0, finished - self.started_elapsed_seconds)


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
            state.report = value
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


def _malformed_run(
    message: str,
    *,
    phases: list[ProfileWorkerPhase],
    worker_exit_code: int,
    worker_stdout: str = "",
    worker_stderr: str = "",
    stage_events: list[HSMStageEvent] | None = None,
) -> SupervisedProfileRun:
    return SupervisedProfileRun(
        success=False,
        report=f"profiler worker protocol failure: {message}\n",
        phases=tuple(phases),
        worker_exit_code=worker_exit_code,
        failure_kind=ProfileWorkerFailureKind.MALFORMED_PROTOCOL,
        worker_stdout=worker_stdout,
        worker_stderr=worker_stderr,
        stage_events=tuple(stage_events or ()),
    )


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
    """Run and supervise one protocol-speaking profiler process tree."""

    started = time.monotonic() if command_started is None else command_started
    progress_stream = sys.stdout if progress_stream is None else progress_stream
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
            return SupervisedProfileRun(
                success=False,
                report=(
                    "profiler worker failed to start "
                    f"({type(error).__name__}: {error})\n"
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
            while True:
                while True:
                    try:
                        event, payload = messages.get_nowait()
                    except queue.Empty:
                        break
                    if event == "line":
                        try:
                            previous_phase = (
                                state.phases[-1]
                                if state.phases
                                else ProfileWorkerPhase.STARTUP
                            )
                            prompt = _apply_message(
                                _read_message(payload),
                                state,
                            )
                            current_phase = (
                                state.phases[-1]
                                if state.phases
                                else ProfileWorkerPhase.STARTUP
                            )
                            if current_phase is not previous_phase:
                                transition_elapsed = time.monotonic() - started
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
                worker_phase = (
                    state.phases[-1]
                    if state.phases
                    else ProfileWorkerPhase.STARTUP
                )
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
                    print(
                        "HSM PROFILER HEARTBEAT "
                        f"phase={active_phase} elapsed={elapsed:.3f}s "
                        f"memory={current_sample.rss_bytes}B "
                        f"processes={current_sample.process_count}",
                        file=progress_stream,
                        flush=True,
                    )
                    next_heartbeat = now + heartbeat_interval_seconds
                if process.poll() is not None and protocol_eof and messages.empty():
                    break
                time.sleep(
                    min(
                        sample_interval_seconds,
                        max(0.0, started + timeout_seconds - now),
                        max(0.0, next_heartbeat - now),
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
            terminal_phase = (
                state.phases[-1] if state.phases else ProfileWorkerPhase.STARTUP
            )
            worker_phase_observations.setdefault(
                terminal_phase,
                _PhaseObservation(),
            ).finish(terminal_elapsed)

        worker_exit_code = process.returncode
        worker_stdout.seek(0)
        captured_stdout = worker_stdout.read()
        worker_stderr.seek(0)
        captured_stderr = worker_stderr.read()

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
    if protocol_error is not None:
        return _malformed_run(
            protocol_error,
            phases=state.phases,
            worker_exit_code=worker_exit_code,
            worker_stdout=captured_stdout,
            worker_stderr=captured_stderr,
            stage_events=state.stage_events,
        )
    if worker_exit_code != 0:
        return SupervisedProfileRun(
            success=False,
            report=(
                "profiler worker exited unexpectedly with "
                f"status {worker_exit_code}\n"
            ),
            phases=tuple(state.phases),
            worker_exit_code=worker_exit_code,
            failure_kind=ProfileWorkerFailureKind.UNEXPECTED_EXIT,
            worker_stdout=captured_stdout,
            worker_stderr=captured_stderr,
            stage_events=tuple(state.stage_events),
        )
    if not state.orderly_exit:
        return _malformed_run(
            "worker closed without an orderly exit message",
            phases=state.phases,
            worker_exit_code=worker_exit_code,
            worker_stdout=captured_stdout,
            worker_stderr=captured_stderr,
            stage_events=state.stage_events,
        )
    if state.report is None:
        return _malformed_run(
            "worker exited without a result",
            phases=state.phases,
            worker_exit_code=worker_exit_code,
            worker_stdout=captured_stdout,
            worker_stderr=captured_stderr,
            stage_events=state.stage_events,
        )
    return SupervisedProfileRun(
        success=state.failure_kind is None,
        report=state.report,
        phases=tuple(state.phases),
        worker_exit_code=worker_exit_code,
        failure_kind=state.failure_kind,
        worker_stdout=captured_stdout,
        worker_stderr=captured_stderr,
        elapsed_seconds=time.monotonic() - started,
        peak_memory_bytes=peak_memory_bytes,
        peak_process_count=peak_process_count,
        stage_events=tuple(state.stage_events),
        phase_observations=_public_phase_observations(worker_phase_observations),
    )
