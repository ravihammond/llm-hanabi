"""Process-tree supervision and structured protocol for HSM Profiler Runs."""

from __future__ import annotations

import contextlib
import math
import os
import queue
import secrets
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, BinaryIO, TextIO

import psutil

from .profile_protocol import (
    FRAME_HEADER_BYTES,
    PROTOCOL_FD_ENV,
    ProfileWorkerFailureKind,
    ProfileWorkerPhase,
    ProtocolFrameKind,
    decode_header,
    decode_payload,
)

if TYPE_CHECKING:
    from .profile import ProfileConfig

DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 5.0
DEFAULT_SAMPLE_INTERVAL_SECONDS = 0.25
DEFAULT_TERMINATION_GRACE_SECONDS = 2.0
DEFAULT_STREAM_CAPTURE_LIMIT_BYTES = 256 * 1024
_SUPERVISOR_EVENT_POLL_INTERVAL_SECONDS = 0.01
_OWNERSHIP_TOKEN_ENV = "HSM_PROFILER_OWNERSHIP_TOKEN"


_PHASE_DISPLAY_NAMES = {
    ProfileWorkerPhase.STARTUP: "Starting the game",
    ProfileWorkerPhase.PREPARATION: "Preparing the game state",
    ProfileWorkerPhase.LOWERING: "Preparing executable game logic",
    ProfileWorkerPhase.COMPILATION: "Compiling the game logic",
    ProfileWorkerPhase.BOUNDARY_ADVANCEMENT: "Replaying earlier actions",
    ProfileWorkerPhase.TARGET_DISPATCH: "Starting inspection",
    ProfileWorkerPhase.TARGET_SYNCHRONIZATION: "Inspecting boundary",
    ProfileWorkerPhase.REPORT_MATERIALIZATION: "Building the explanation",
}


def _phase_display_name(value: str | ProfileWorkerPhase) -> str:
    """Translate a lifecycle coordinate into its reader-facing step name."""

    try:
        phase = (
            value
            if isinstance(value, ProfileWorkerPhase)
            else ProfileWorkerPhase(value)
        )
    except ValueError:
        return "an unrecognized calculation step"
    return _PHASE_DISPLAY_NAMES[phase]


_PROFILE_TIMING_KEYS = (
    "initialization",
    "startup",
    "preparation",
    "lowering",
    "compilation",
    "boundary_advancement",
    "target_dispatch",
    "target_synchronization",
    "replay",
    "catalogue_dispatch",
    "catalogue_synchronization",
    "host_projection",
    "rendering",
    "materialization",
)
_HSM_SEARCH_COUNTER_KEYS = (
    "exact_solver_invocations",
    "decision_choice_attempts",
    "semantic_cells_verified",
)


@dataclass(frozen=True)
class ProfilePhaseObservation:
    """Parent-observed resource measurements for one worker phase.

    Attributes:
        phase: Stable host-observable unified-run lifecycle phase.
        elapsed_seconds: Accumulated duration across every segment of the phase.
        peak_memory_bytes: Highest sampled summed process-tree RSS.
        peak_process_count: Highest sampled process-tree size.
        sample_count: Number of resource samples attributed to the phase.
    """

    phase: ProfileWorkerPhase
    elapsed_seconds: float
    peak_memory_bytes: int
    peak_process_count: int
    sample_count: int


@dataclass(frozen=True)
class ProfileSupervisorEvidence:
    """Bounded parent-owned operational measurements for one run.

    Attributes:
        maximum_sample_lateness_seconds: Greatest delay between a configured
            monotonic sampling deadline and the sample taken for that deadline.
        supervisor_cpu_seconds: CPU time consumed by the parent supervisor.
        cleanup_elapsed_seconds: Wall time spent terminating and reaping the
            owned process tree after the supervision loop.
        stream_capture_limit_bytes: Maximum retained prefix size for each worker
            output stream.
        captured_stdout_bytes: Raw bytes retained from the worker stdout prefix.
        captured_stderr_bytes: Raw bytes retained from the worker stderr prefix.
    """

    maximum_sample_lateness_seconds: float = 0.0
    supervisor_cpu_seconds: float = 0.0
    cleanup_elapsed_seconds: float = 0.0
    stream_capture_limit_bytes: int = DEFAULT_STREAM_CAPTURE_LIMIT_BYTES
    captured_stdout_bytes: int = 0
    captured_stderr_bytes: int = 0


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
        peak_memory_bytes: Highest sampled summed process-tree RSS.
        peak_process_count: Peak number of processes in the worker tree.
        phase_observations: Resource observations ordered by stable phase enum.
        timings: Worker phase timings used to enrich the report envelope.
        hsm_search_counters: Compact counters used by live supervision.
        structured_result: Versioned command-owned report envelope.
        evidence: Bounded parent-owned operational measurements.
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
    phase_observations: tuple[ProfilePhaseObservation, ...] = ()
    timings: dict[str, float | None] = field(default_factory=dict)
    hsm_search_counters: dict[str, int] = field(default_factory=dict)
    structured_result: dict[str, Any] = field(default_factory=dict)
    evidence: ProfileSupervisorEvidence = field(
        default_factory=ProfileSupervisorEvidence
    )


@dataclass
class _ProtocolState:
    phases: list[ProfileWorkerPhase] = field(default_factory=list)
    report: str | None = None
    failure_kind: ProfileWorkerFailureKind | None = None
    terminal_received: bool = False
    timings: dict[str, float | None] = field(default_factory=dict)
    hsm_search_counters: dict[str, int] = field(default_factory=dict)
    structured_result: dict[str, Any] = field(default_factory=dict)


def _active_phase(state: _ProtocolState) -> str:
    """Render the active host-observable worker phase."""

    phase = state.phases[-1] if state.phases else ProfileWorkerPhase.STARTUP
    return phase.value


def _resource_phase(state: _ProtocolState) -> ProfileWorkerPhase:
    """Return the current host-observable resource phase."""

    return state.phases[-1] if state.phases else ProfileWorkerPhase.STARTUP


@dataclass(frozen=True)
class _TreeSample:
    rss_bytes: int
    process_count: int
    processes: tuple[psutil.Process, ...]


@dataclass(frozen=True)
class _ProcessCleanup:
    """The typed outcome and display evidence from owned-process cleanup."""

    succeeded: bool
    actions: tuple[str, ...]


@dataclass
class _BoundedStreamCapture:
    """Drain one worker stream while retaining only a fixed byte prefix."""

    limit_bytes: int = DEFAULT_STREAM_CAPTURE_LIMIT_BYTES
    retained: bytearray = field(default_factory=bytearray)
    total_bytes: int = 0
    exceeded: threading.Event = field(default_factory=threading.Event)

    def append(self, chunk: bytes) -> None:
        """Count all bytes and retain at most the configured prefix."""

        self.total_bytes += len(chunk)
        remaining = self.limit_bytes - len(self.retained)
        if remaining > 0:
            self.retained.extend(chunk[:remaining])
        if self.total_bytes > self.limit_bytes:
            self.exceeded.set()

    def text(self) -> str:
        """Decode the bounded diagnostic prefix without raising."""

        return self.retained.decode("utf-8", errors="replace")


def _drain_worker_stream(
    stream: BinaryIO,
    capture: _BoundedStreamCapture,
) -> None:
    """Continuously drain a worker pipe into one bounded capture."""

    try:
        while chunk := stream.read(64 * 1024):
            capture.append(chunk)
    except OSError:
        pass


@dataclass
class _PhaseObservation:
    """Mutable accumulator for possibly repeated resource-phase segments.

    Attributes:
        started_elapsed_seconds: Start of the currently active segment.
        completed_elapsed_seconds: Sum of all finished phase segments.
        samples: Number of attributed process-tree samples.
        last_elapsed_seconds: Whole-command time of the latest sample.
        peak_memory_bytes: Highest attributed summed process-tree RSS.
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


def _terminal_mapping(message: dict[str, Any], name: str) -> dict[str, Any]:
    """Return one optional same-version mapping without field revalidation.

    The worker and parent ship together, so transport checks only the container
    shape needed by live progress. The command-owned report layer remains the
    authority for timing and counter semantics.
    """

    value = message.get(name, {})
    return value if isinstance(value, dict) else {}


def _validated_failure_result(message: dict[str, Any]) -> dict[str, Any]:
    """Check only the failure discriminator and unavailable-result invariant.

    Returns:
        The command-owned structured failure, or an empty mapping when the
        worker failed before it could construct one.

    Raises:
        _ProtocolError: If the failure shape is ambiguous or publishes beliefs
            or classifications that are unavailable on failed profiling.
    """

    structured_result = message.get("structured_result", {})
    if not isinstance(structured_result, dict):
        raise _ProtocolError("worker structured result is malformed")
    if not structured_result:
        return {}
    outcome = structured_result.get("outcome")
    if not isinstance(outcome, dict) or outcome.get("kind") != "failure":
        raise _ProtocolError("worker failure outcome is malformed")
    if {"beliefs", "classifications"} & set(outcome):
        raise _ProtocolError("worker failure published unavailable results")
    return structured_result


def _read_message(payload: bytes | bytearray) -> dict[str, Any]:
    """Decode one bounded JSON object or report malformed structure.

    Raises:
        _ProtocolError: If the bounded payload is not a JSON object.
    """

    try:
        return decode_payload(payload)
    except ValueError as error:
        raise _ProtocolError(str(error)) from error


def _close_descriptors(*descriptors: int) -> None:
    """Close owned descriptors while preserving the original failure."""

    for descriptor in descriptors:
        try:
            os.close(descriptor)
        except OSError:
            pass


def _read_exact(stream: BinaryIO, size: int) -> bytearray:
    """Read one already-bounded field or fail on premature pipe closure.

    The caller must validate ``size`` before entry because this function
    allocates the complete destination buffer once.

    Raises:
        _ProtocolError: If the worker closes the pipe before ``size`` bytes.
    """

    payload = bytearray(size)
    view = memoryview(payload)
    offset = 0
    while offset < size:
        received = stream.readinto(view[offset:])
        if not received:
            raise _ProtocolError("worker closed in the middle of a protocol frame")
        offset += received
    return payload


def _queue_protocol_event(
    messages: queue.Queue[tuple[str, Any]],
    stop: threading.Event,
    event: tuple[str, Any],
) -> bool:
    """Queue one event with backpressure until the supervisor stops reading.

    Returns:
        ``True`` after enqueueing, or ``False`` when shutdown wins the race.
    """

    while not stop.is_set():
        try:
            messages.put(event, timeout=0.05)
            return True
        except queue.Full:
            continue
    return False


def _read_protocol(
    stream: BinaryIO,
    messages: queue.Queue[tuple[str, Any]],
    stop: threading.Event,
) -> None:
    """Incrementally read bounded frames outside the sampling loop.

    The reader owns no process lifecycle. It blocks on the pipe, retains at
    most one decoded frame while the bounded queue is full, and stops enqueueing
    once ``stop`` is set. All parse failures become one ``error`` event.
    """

    try:
        while True:
            first = stream.read(1)
            if not first:
                break
            header = first + bytes(_read_exact(stream, FRAME_HEADER_BYTES - 1))
            try:
                kind, payload_bytes = decode_header(header)
            except ValueError as error:
                raise _ProtocolError(str(error)) from error
            payload = _read_exact(stream, payload_bytes)
            if not _queue_protocol_event(
                messages,
                stop,
                ("frame", (kind, payload)),
            ):
                return
    except (OSError, ValueError) as error:
        _queue_protocol_event(messages, stop, ("error", str(error)))
    finally:
        _queue_protocol_event(messages, stop, ("eof", None))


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
    frame_kind: ProtocolFrameKind,
    message: dict[str, Any],
    state: _ProtocolState,
) -> str | None:
    """Apply one protocol message to the parent-owned terminal state.

    The function mutates ``state`` only in protocol order: phases precede the
    sole terminal envelope. It deliberately checks transport discriminators and
    privacy, not the recursively nested command report semantics.

    Raises:
        _ProtocolError: If the message violates ordering, required terminal
            presence, recognized discriminators, or failure privacy.
    """

    if frame_kind is ProtocolFrameKind.PHASE:
        if state.terminal_received:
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
    if frame_kind is ProtocolFrameKind.TERMINAL:
        if state.terminal_received:
            raise _ProtocolError("worker repeated its terminal result")
        state.terminal_received = True
        outcome = message.get("outcome")
        if outcome == "success":
            value = message.get("report")
            if not isinstance(value, str):
                raise _ProtocolError("worker result report is not text")
            if tuple(state.phases) != tuple(ProfileWorkerPhase):
                raise _ProtocolError(
                    "worker result omitted the complete unified phase sequence"
                )
            state.report = value
            state.timings = _terminal_mapping(message, "timings")
            state.hsm_search_counters = _terminal_mapping(
                message,
                "hsm_search_counters",
            )
            structured_result = message.get("structured_result", {})
            if not isinstance(structured_result, dict):
                raise _ProtocolError("worker structured result is malformed")
            state.structured_result = structured_result
            return None
        if outcome == "failure":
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
            state.timings = _terminal_mapping(message, "timings")
            state.structured_result = _validated_failure_result(message)
            return None
        raise _ProtocolError("worker terminal outcome is not recognized")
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


def _discover_owned_processes(
    ownership_token: str,
) -> tuple[psutil.Process, ...]:
    """Find worker descendants even after they detach or become orphaned.

    The random token is inherited through the worker environment and is unique
    to one supervision call. Processes that the current user cannot inspect are
    omitted rather than weakening the process-group cleanup path.

    Args:
        ownership_token: Per-run token assigned before worker creation.

    Returns:
        Currently visible processes carrying the per-run ownership token.
    """

    owned: list[psutil.Process] = []
    for candidate in psutil.process_iter():
        try:
            if candidate.environ().get(_OWNERSHIP_TOKEN_ENV) == ownership_token:
                owned.append(candidate)
        except psutil.Error:
            continue
    return tuple(owned)


def _terminate_process_group(
    process: subprocess.Popen[bytes],
    observed_processes: tuple[psutil.Process, ...],
    *,
    grace_seconds: float,
    ownership_token: str,
) -> _ProcessCleanup:
    """Request graceful group shutdown, then kill and reap every survivor.

    Args:
        process: Direct worker process created by the supervisor.
        observed_processes: Descendants retained from scheduled RSS samples.
        grace_seconds: Time allowed for each graceful or forced cleanup stage.
        ownership_token: Per-run marker inherited by detached descendants.

    Returns:
        Typed cleanup success and privacy-safe actions for failure reporting.
    """

    actions: list[str] = []
    graceful_deadline = time.monotonic() + grace_seconds
    tracked = {member.pid: member for member in observed_processes}
    try:
        root = psutil.Process(process.pid)
        tracked[root.pid] = root
    except psutil.Error:
        root = None
    for owned in _discover_owned_processes(ownership_token):
        tracked[owned.pid] = owned
    _, initial_survivors = psutil.wait_procs(list(tracked.values()), timeout=0)
    if (
        process.poll() is None
        or initial_survivors
        or _process_group_exists(process.pid)
    ):
        try:
            os.killpg(process.pid, signal.SIGTERM)
            actions.append("sent SIGTERM to worker process group")
        except (OSError, ProcessLookupError):
            for member in tracked.values():
                try:
                    member.terminate()
                except psutil.Error:
                    pass
            actions.append("requested graceful termination for observed process tree")

    # Keep discovering descendants while the direct worker handles SIGTERM.
    # The ownership-token scan below also finds children reparented after exit.
    while time.monotonic() < graceful_deadline and process.poll() is None:
        if root is not None:
            try:
                descendants = root.children(recursive=True)
            except psutil.Error:
                descendants = []
            for descendant in descendants:
                if descendant.pid in tracked:
                    continue
                tracked[descendant.pid] = descendant
                try:
                    descendant.terminate()
                except psutil.Error:
                    pass
        time.sleep(min(0.01, max(0.0, graceful_deadline - time.monotonic())))
    for owned in _discover_owned_processes(ownership_token):
        tracked[owned.pid] = owned
        try:
            owned.terminate()
        except psutil.Error:
            pass
    remaining_grace = max(0.0, graceful_deadline - time.monotonic())
    _, survivors = psutil.wait_procs(list(tracked.values()), timeout=remaining_grace)
    if process.poll() is None or survivors or _process_group_exists(process.pid):
        try:
            os.killpg(process.pid, signal.SIGKILL)
            actions.append("sent SIGKILL to surviving worker process group")
        except (OSError, ProcessLookupError):
            for member in tracked.values():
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
    remaining: list[psutil.Process] = []
    if survivors:
        _, remaining = psutil.wait_procs(survivors, timeout=grace_seconds)
    late_cleanup_deadline = time.monotonic() + grace_seconds
    while late_owned := _discover_owned_processes(ownership_token):
        for owned in late_owned:
            try:
                owned.kill()
            except psutil.Error:
                pass
        _, remaining = psutil.wait_procs(
            list(late_owned),
            timeout=max(0.0, late_cleanup_deadline - time.monotonic()),
        )
        if time.monotonic() >= late_cleanup_deadline:
            break
    cleanup_failed = (
        process.poll() is None
        or bool(remaining)
        or _process_group_exists(process.pid)
        or bool(_discover_owned_processes(ownership_token))
    )
    if cleanup_failed:
        actions.append("cleanup failed to stop all observed processes")
    elif survivors:
        actions.append("reaped surviving descendants")
    else:
        actions.append("reaped worker and observed descendants")
    return _ProcessCleanup(
        succeeded=not cleanup_failed,
        actions=tuple(actions),
    )


def _cleanup_owned_process_group(
    process: subprocess.Popen[bytes],
    observed_processes: dict[int, psutil.Process],
    *,
    grace_seconds: float,
    ownership_token: str,
) -> None:
    """Unconditionally stop the owned group before its pipes are closed.

    Args:
        process: Direct worker process created by the supervisor.
        observed_processes: Mutable descendants retained by resource sampling.
        grace_seconds: Time allowed for each cleanup stage.
        ownership_token: Per-run marker inherited by detached descendants.
    """

    if (
        process.poll() is None
        or _process_group_exists(process.pid)
        or _discover_owned_processes(ownership_token)
    ):
        _terminate_process_group(
            process,
            tuple(observed_processes.values()),
            grace_seconds=grace_seconds,
            ownership_token=ownership_token,
        )


def _exit_state(exit_code: int) -> str:
    if exit_code < 0:
        return f"stopped by the operating system (signal {-exit_code})"
    return f"finished with status {exit_code}"


def _plain_termination_actions(actions: tuple[str, ...]) -> str:
    """Translate cleanup evidence without exposing command-level names."""

    translations = {
        "sent SIGTERM to worker process group": (
            "asked all calculation processes to stop"
        ),
        "requested graceful termination for observed process tree": (
            "asked all calculation processes to stop"
        ),
        "sent SIGKILL to surviving worker process group": (
            "forced the remaining calculation processes to stop"
        ),
        "force-terminated surviving observed processes": (
            "forced the remaining calculation processes to stop"
        ),
        "reaped surviving descendants": (
            "confirmed that no calculation process remained"
        ),
        "reaped worker and observed descendants": (
            "confirmed that no calculation process remained"
        ),
        "cleanup failed to stop all observed processes": (
            "could not confirm that every calculation process stopped"
        ),
    }
    return "; ".join(translations.get(action, action) for action in actions)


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

    phase_history = (
        " → ".join(_PHASE_DISPLAY_NAMES[phase] for phase in phases) or "none"
    )
    reason_label = {
        "wall-time ceiling exceeded": "The command exceeded its time limit.",
        "worker-output capture limit exceeded": (
            "The calculation process exceeded its output limit."
        ),
    }.get(reason, "A resource safety limit stopped the command.")
    limit_label = {
        "wall-time ceiling exceeded": "Time limit",
        "worker-output capture limit exceeded": "Output limit",
    }.get(reason, "Resource limit")
    observations = [
        (
            f"{_phase_display_name(phase)}: "
            f"{observation.samples} checks; "
            f"last check at {observation.last_elapsed_seconds:.3f} s; "
            f"most memory {observation.peak_memory_bytes} bytes; "
            f"most processes {observation.peak_process_count}"
        )
        for phase, observation in phase_observations.items()
    ]
    if not observations:
        observations.append("No per-step resource checks were recorded.")
    captured_errors = (
        "none"
        if captured_worker_error_bytes == 0
        else (
            f"{captured_worker_error_bytes} bytes captured; content withheld "
            "to protect hidden game information"
        )
    )
    return "\n".join(
        (
            "HANABI CONVENTION PROFILER",
            "",
            "RUN CONTEXT",
            "───────────",
            "Status: could not complete",
            "",
            "WHAT HAPPENED",
            "─────────────",
            reason_label,
            f"Working on: {_phase_display_name(active_phase)}",
            f"{limit_label}: {configured_limit}",
            "No partial card belief or action result was published.",
            "",
            "TECHNICAL APPENDIX",
            "──────────────────",
            "RESOURCE SAFETY",
            "───────────────",
            f"Whole command time: {elapsed_seconds:.3f} s",
            (
                "Latest sampled summed process-tree RSS: "
                f"{current_memory_bytes} bytes "
                f"({current_memory_bytes / 1024**3:.3f} GiB)"
            ),
            (
                "Highest sampled summed process-tree RSS: "
                f"{peak_memory_bytes} bytes "
                f"({peak_memory_bytes / 1024**3:.3f} GiB)"
            ),
            f"Most calculation processes running at once: {process_count}",
            f"Calculation process: {_exit_state(worker_exit_code)}",
            (
                "How remaining calculation work was stopped: "
                f"{_plain_termination_actions(termination_actions)}"
            ),
            f"Steps reached: {phase_history}",
            (
                "Additional error information captured: "
                + ("no" if exception_details is None else "yes; content withheld")
            ),
            f"Captured calculation-process messages: {captured_errors}",
            "",
            "RESOURCES BY STEP",
            "─────────────────",
            *observations,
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
        active_phase: Last host-observable unified-run phase observed.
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

    observations = [
        (
            f"{_PHASE_DISPLAY_NAMES[observation.phase]}: "
            f"{observation.elapsed_seconds:.3f} s; "
            f"{observation.sample_count} resource checks; "
            f"most memory {observation.peak_memory_bytes} bytes; "
            f"most processes {observation.peak_process_count}"
        )
        for observation in phase_observations
    ]
    if not observations:
        observations.append("No per-step resource checks were recorded.")
    captured_errors = (
        "none"
        if captured_worker_error_bytes == 0
        else (
            f"{captured_worker_error_bytes} bytes captured; content withheld "
            "to protect hidden game information"
        )
    )
    return "\n".join(
        (
            "RESOURCE SAFETY",
            "───────────────",
            f"Working on when stopped: {_phase_display_name(active_phase)}",
            f"Whole command time: {elapsed_seconds:.3f} s",
            (
                "Latest sampled summed process-tree RSS: "
                f"{current_sample.rss_bytes} bytes"
            ),
            (
                "Highest sampled summed process-tree RSS: "
                f"{peak_memory_bytes} bytes"
            ),
            (
                "Calculation processes running when stopped: "
                f"{current_sample.process_count}"
            ),
            (
                "Most calculation processes running at once: "
                f"{peak_process_count}"
            ),
            f"Calculation process: {_exit_state(worker_exit_code)}",
            (
                "How remaining calculation work was stopped: "
                f"{_plain_termination_actions(termination_actions)}"
            ),
            f"Captured calculation-process messages: {captured_errors}",
            "",
            "RESOURCES BY STEP",
            "─────────────────",
            *observations,
            "",
        )
    )


def _plain_protocol_issue(message: str) -> str:
    """Translate a protocol diagnostic into one bounded public explanation."""

    if "size bound" in message:
        return "A progress update exceeded the protocol's safe size limit."
    if "framing is not recognized" in message:
        return "A progress update's framing was not recognized."
    if "unavailable results" in message:
        return "A failed calculation tried to publish unavailable results."
    if "exited without a result" in message:
        return "The calculation ended without a final progress update."
    if "repeated its terminal result" in message:
        return "The calculation sent more than one final progress update."
    if "malformed JSON" in message or "malformed protocol payload" in message:
        return "A bounded progress-update payload could not be decoded."
    if "complete unified phase sequence" in message:
        return "The completed run skipped one or more progress steps."
    if "message kind" in message or "unsupported protocol message" in message:
        return "A progress update used an unsupported format."
    if "phase" in message:
        return "The progress steps arrived in an invalid order."
    if "terminal" in message or "result" in message or "completion" in message:
        return "The final progress update was incomplete or repeated."
    return "A progress update could not be read safely."


def _malformed_run(
    message: str,
    *,
    phases: list[ProfileWorkerPhase],
    worker_exit_code: int,
    worker_stdout: str = "",
    worker_stderr: str = "",
    failure_evidence: str = "",
    elapsed_seconds: float = 0.0,
    peak_memory_bytes: int = 0,
    peak_process_count: int = 0,
    phase_observations: tuple[ProfilePhaseObservation, ...] = (),
    evidence: ProfileSupervisorEvidence | None = None,
) -> SupervisedProfileRun:
    """Build a typed privacy-safe result for one protocol failure.

    Args:
        message: Parent-owned protocol diagnostic without worker-private data.
        phases: Ordered outer phases observed before the failure.
        worker_exit_code: Reaped worker process status.
        worker_stdout: Captured standard output retained for diagnostics.
        worker_stderr: Captured standard error retained for diagnostics.
        failure_evidence: Privacy-safe parent resource evidence.
        elapsed_seconds: Whole-command elapsed duration.
        peak_memory_bytes: Peak combined process-tree RSS.
        peak_process_count: Peak process-tree size.
        phase_observations: Stable per-phase resource attribution.
        evidence: Bounded parent-owned operational measurements.

    Returns:
        A typed malformed-protocol terminal state.
    """

    return SupervisedProfileRun(
        success=False,
        report=(
            "HANABI CONVENTION PROFILER\n\n"
            "RUN CONTEXT\n"
            "───────────\n"
            "Status: could not complete\n\n"
            "WHAT HAPPENED\n"
            "─────────────\n"
            "The calculation's progress updates could not be accepted.\n"
            f"Explanation: {_plain_protocol_issue(message)}\n"
            "No partial card belief or action result was published.\n\n"
            "TECHNICAL APPENDIX\n"
            "──────────────────\n"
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
        phase_observations=phase_observations,
        evidence=evidence or ProfileSupervisorEvidence(),
    )


_LIVE_RUNNING_FRAMES = (": ", "˙˙", " :", "..")
_LIVE_ANIMATION_INTERVAL_SECONDS = 0.16
_LIVE_FALLBACK_TERMINAL_COLUMNS = 80
_LIVE_ELLIPSIS = "…"
_LIVE_PHASE_LABELS = {
    (
        "materialization"
        if phase is ProfileWorkerPhase.REPORT_MATERIALIZATION
        else phase.value
    ): label
    for phase, label in _PHASE_DISPLAY_NAMES.items()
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
            and "CI" not in os.environ
        )
        self._tasks = {key: _LivePipelineTask(key) for key in _LIVE_PHASE_LABELS}
        self._active_key: str | None = None
        self._frame = 0
        self._rendered_rows = 0
        self._rendered_columns: int | None = None

    def begin(self, elapsed_seconds: float) -> None:
        """Start and reveal the first pipeline row."""

        if not self.enabled:
            return
        print("Hanabi Convention Profiler", file=self._stream)
        print("", file=self._stream)
        print("Progress", file=self._stream)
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
            elif phase is ProfileWorkerPhase.REPORT_MATERIALIZATION:
                self._transition("materialization", elapsed_seconds)
            elif phase is ProfileWorkerPhase.TARGET_SYNCHRONIZATION:
                self._pause(elapsed_seconds, completed=True)
                self._activate(
                    phase.value,
                    elapsed_seconds,
                    detail=("Convention calculations: pending completion"),
                )
            else:
                self._transition(phase.value, elapsed_seconds)
        elif kind == "result":
            counters = _terminal_mapping(message, "hsm_search_counters")
            if not all(name in counters for name in _HSM_SEARCH_COUNTER_KEYS):
                return
            task = self._tasks["target_synchronization"]
            task.detail = (
                "Convention calculations: available; "
                "complete calculations: "
                f"{counters['exact_solver_invocations']}; "
                "possible values tried: "
                f"{counters['decision_choice_attempts']}; "
                "rule-and-card combinations proved possible: "
                f"{counters['semantic_cells_verified']}"
            )
            task.visible = True
            self._render(elapsed_seconds)

    def complete(
        self,
        timings: dict[str, float | None],
        elapsed_seconds: float,
        hsm_search_counters: dict[str, int],
    ) -> None:
        """Settle successful rows with worker-authoritative measurements."""

        if not self.enabled:
            return
        self._pause(elapsed_seconds, completed=True)
        for key, task in self._tasks.items():
            if key in timings:
                task.elapsed_seconds = timings[key] or 0.0
                task.status = "done"
                if key != "target_synchronization":
                    task.detail = None
                task.visible = True
        synchronized = self._tasks["target_synchronization"]
        if all(name in hsm_search_counters for name in _HSM_SEARCH_COUNTER_KEYS):
            synchronized.detail = (
                "Convention calculations: available; "
                "complete calculations: "
                f"{hsm_search_counters['exact_solver_invocations']}; "
                "possible values tried: "
                f"{hsm_search_counters['decision_choice_attempts']}; "
                "rule-and-card combinations proved possible: "
                f"{hsm_search_counters['semantic_cells_verified']}"
            )
        self._render(elapsed_seconds)
        print("", file=self._stream, flush=True)

    def fail(
        self,
        elapsed_seconds: float,
        timings: dict[str, float | None] | None = None,
    ) -> None:
        """Freeze failure state while settling measured completed rows."""

        if not self.enabled:
            return
        failed_key = self._active_key
        if self._active_key is not None:
            self._pause(elapsed_seconds, completed=False)
        for key, authoritative_elapsed in (timings or {}).items():
            if authoritative_elapsed is None or key not in self._tasks:
                continue
            task = self._tasks[key]
            task.elapsed_seconds = authoritative_elapsed
            task.status = "done"
            task.detail = None
            task.visible = True
        if failed_key is not None:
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
        terminal_columns = self._terminal_columns()
        # Reserve the rightmost column because writing there may auto-wrap.
        maximum_row_width = max(0, terminal_columns - 1)
        duration_width = min(
            maximum_row_width,
            max(
                len(self._format_duration(task, elapsed_seconds))
                for task in visible
            ),
        )
        # A width change may have reflowed the old block into different rows.
        if self._rendered_rows and self._rendered_columns == terminal_columns:
            print(f"\033[{self._rendered_rows}F", end="", file=self._stream)
        for task in visible:
            print(
                "\033[2K"
                + self._format_task(
                    task,
                    elapsed_seconds,
                    maximum_row_width=maximum_row_width,
                    duration_width=duration_width,
                ),
                file=self._stream,
            )
        self._rendered_rows = len(visible)
        self._rendered_columns = terminal_columns
        self._stream.flush()

    def _format_task(
        self,
        task: _LivePipelineTask,
        elapsed_seconds: float,
        *,
        maximum_row_width: int,
        duration_width: int,
    ) -> str:
        """Format one task within the current terminal row budget."""

        indicator_text, indicator_code = {
            "wait": ("--", "2"),
            "done": ("OK", "32"),
            "failed": ("!!", "31"),
        }.get(
            task.status,
            (
                _LIVE_RUNNING_FRAMES[self._frame % len(_LIVE_RUNNING_FRAMES)],
                "34",
            ),
        )
        indicator = self._style(indicator_text, indicator_code)
        duration = self._ellipsize(
            self._format_duration(task, elapsed_seconds),
            duration_width,
        )
        timer_column = maximum_row_width - duration_width
        standard_prefix_width = 5
        body_width = timer_column - standard_prefix_width
        if body_width <= 2:
            prefix = self._compact_prefix(indicator, timer_column)
            return prefix + duration

        phase = _LIVE_PHASE_LABELS[task.key]
        content_width = body_width - 1
        body = phase
        if task.detail:
            detail_width = content_width - len(phase) - 2
            # Only retain detail when its identity remains recognizable.
            if detail_width >= len("Convention calculations") + 1:
                body += f"  {self._ellipsize(task.detail, detail_width)}"
        body = self._ellipsize(body, content_width).ljust(body_width)
        return f"  {indicator} {body}{duration}"

    @staticmethod
    def _ellipsize(text: str, width: int) -> str:
        """Fit text within a visible character budget."""

        if width <= 0:
            return ""
        if len(text) <= width:
            return text
        if width == 1:
            return _LIVE_ELLIPSIS
        return text[: width - 1].rstrip() + _LIVE_ELLIPSIS

    @staticmethod
    def _compact_prefix(indicator: str, width: int) -> str:
        """Fit the status indicator before a compact row's timer column."""

        if width >= 5:
            return f"  {indicator} " + " " * (width - 5)
        if width >= 3:
            return f"{indicator} " + " " * (width - 3)
        return " " * width

    @staticmethod
    def _format_duration(
        task: _LivePipelineTask,
        elapsed_seconds: float,
    ) -> str:
        """Format the task's authoritative or currently observed duration."""

        elapsed = task.elapsed_seconds
        if task.segment_started_seconds is not None:
            elapsed += max(0.0, elapsed_seconds - task.segment_started_seconds)
        return f"{elapsed:.3f} s"

    def _terminal_columns(self) -> int:
        """Return the progress stream terminal's current column count."""

        try:
            descriptor = self._stream.fileno()
            columns = os.get_terminal_size(descriptor).columns
        except (AttributeError, OSError, ValueError):
            columns = _LIVE_FALLBACK_TERMINAL_COLUMNS
        return max(1, columns)

    @staticmethod
    def _style(text: str, code: str) -> str:
        return f"\033[{code}m{text}\033[0m"


def supervise_profile_worker(
    config: ProfileConfig,
    *,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    heartbeat_interval_seconds: float = DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    sample_interval_seconds: float = DEFAULT_SAMPLE_INTERVAL_SECONDS,
    termination_grace_seconds: float = DEFAULT_TERMINATION_GRACE_SECONDS,
    command_started: float | None = None,
    progress_stream: TextIO | None = None,
) -> SupervisedProfileRun:
    """Run and supervise one protocol-speaking profiler process tree.

    The worker runs in a new process group. This function samples the complete
    descendant tree at a best-effort monotonic cadence, emits parent-owned
    heartbeats, enforces resource ceilings, terminates and reaps the group on
    failure, and withholds raw worker streams from the returned terminal report.

    Args:
        config: Parsed coordinates and operational limits for the canonical worker.
        timeout_seconds: Whole-command wall-time ceiling.
        heartbeat_interval_seconds: Interval between standard-output progress rows.
        sample_interval_seconds: Target monotonic cadence for process-tree samples.
        termination_grace_seconds: Grace period before forced group termination.
        command_started: Optional earlier monotonic start for whole-command timing.
        progress_stream: Destination for live progress; defaults to standard output.

    Returns:
        Complete parent-owned terminal state with privacy-safe reporting evidence.
    """

    from .profile import _profile_worker_command

    command = _profile_worker_command(config)
    supervisor_cpu_started = time.process_time()
    started = time.monotonic() if command_started is None else command_started
    progress_stream = sys.stdout if progress_stream is None else progress_stream
    live_pipeline = _LivePipeline(progress_stream)
    live_pipeline.begin(0.0)
    read_fd, write_fd = os.pipe()
    environment = os.environ.copy()
    environment[PROTOCOL_FD_ENV] = str(write_fd)
    ownership_token = secrets.token_hex(16)
    # The unique token follows descendants across process-group changes, so a
    # child orphaned between tree samples remains attributable during cleanup.
    environment[_OWNERSHIP_TOKEN_ENV] = ownership_token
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
    cleanup_failed = False
    cleanup_elapsed_seconds = 0.0
    maximum_sample_lateness_seconds = 0.0
    stdout_capture = _BoundedStreamCapture()
    stderr_capture = _BoundedStreamCapture()

    with contextlib.ExitStack() as process_ownership:
        stream = process_ownership.enter_context(os.fdopen(read_fd, mode="rb"))
        # Defer Ctrl-C until the process has a registered ownership callback.
        # Otherwise an interrupt can strand the worker between ``Popen`` and the
        # finally-equivalent cleanup registration below.
        previous_signal_mask = signal.pthread_sigmask(
            signal.SIG_BLOCK,
            {signal.SIGINT},
        )
        try:
            try:
                process = subprocess.Popen(
                    tuple(command),
                    env=environment,
                    pass_fds=(write_fd,),
                    start_new_session=True,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    close_fds=True,
                )
            except OSError:
                _close_descriptors(read_fd, write_fd)
                live_pipeline.fail(time.monotonic() - started)
                return SupervisedProfileRun(
                    success=False,
                    report="\n".join(
                        (
                            "HANABI CONVENTION PROFILER",
                            "",
                            "RUN CONTEXT",
                            "───────────",
                            "Status: could not complete",
                            "",
                            "WHAT HAPPENED",
                            "─────────────",
                            "The calculation process could not start.",
                            "No partial card belief or action result was published.",
                            "",
                            "TECHNICAL APPENDIX",
                            "──────────────────",
                            "Additional operating-system details were withheld.",
                            "",
                        )
                    ),
                    phases=(),
                    worker_exit_code=-1,
                    failure_kind=ProfileWorkerFailureKind.UNEXPECTED_EXCEPTION,
                )
            process_ownership.callback(
                _cleanup_owned_process_group,
                process,
                observed,
                grace_seconds=termination_grace_seconds,
                ownership_token=ownership_token,
            )
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous_signal_mask)
        _close_descriptors(write_fd)
        assert process.stdout is not None
        assert process.stderr is not None
        stream_readers = (
            threading.Thread(
                target=_drain_worker_stream,
                args=(process.stdout, stdout_capture),
                name="hsm-profiler-stdout-reader",
                daemon=True,
            ),
            threading.Thread(
                target=_drain_worker_stream,
                args=(process.stderr, stderr_capture),
                name="hsm-profiler-stderr-reader",
                daemon=True,
            ),
        )
        for stream_reader in stream_readers:
            stream_reader.start()
        # One queued frame plus the frame being decoded bounds reader materialization.
        messages: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)
        stop_reader = threading.Event()
        reader = threading.Thread(
            target=_read_protocol,
            args=(stream, messages, stop_reader),
            name="hsm-profiler-protocol-reader",
            daemon=True,
        )
        reader.start()
        protocol_eof = False
        next_sample = started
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
                if event == "frame":
                    try:
                        previous_phase = _resource_phase(state)
                        frame_kind, encoded_payload = payload
                        message = _read_message(encoded_payload)
                        _apply_message(
                            frame_kind,
                            message,
                            state,
                        )
                        transition_elapsed = time.monotonic() - started
                        display_message = {
                            "kind": (
                                "phase"
                                if frame_kind is ProtocolFrameKind.PHASE
                                else (
                                    "result"
                                    if message.get("outcome") == "success"
                                    else "failure"
                                )
                            ),
                            **message,
                        }
                        live_pipeline.observe(
                            display_message,
                            transition_elapsed,
                        )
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
                    except (OSError, TypeError, ValueError) as error:
                        protocol_error = str(error)
                        break
                elif event == "error":
                    protocol_error = str(payload)
                    break
                else:
                    protocol_eof = True
            if protocol_error is not None:
                break
            now = time.monotonic()
            elapsed = now - started
            if stdout_capture.exceeded.is_set() or stderr_capture.exceeded.is_set():
                resource_reason = "worker-output capture limit exceeded"
                breach_elapsed_seconds = elapsed
                configured_limit = (
                    f"{DEFAULT_STREAM_CAPTURE_LIMIT_BYTES} bytes per stream"
                )
                break
            active_phase = _active_phase(state)
            if now >= next_sample:
                maximum_sample_lateness_seconds = max(
                    maximum_sample_lateness_seconds,
                    max(0.0, now - next_sample),
                )
                current_sample = _process_tree_sample(process.pid)
                for member in current_sample.processes:
                    observed[member.pid] = member
                peak_memory_bytes = max(
                    peak_memory_bytes,
                    current_sample.rss_bytes,
                )
                peak_process_count = max(
                    peak_process_count,
                    current_sample.process_count,
                )
                phase_observations.setdefault(
                    active_phase,
                    _PhaseObservation(),
                ).record(elapsed_seconds=elapsed, sample=current_sample)
                worker_phase = _resource_phase(state)
                worker_phase_observations.setdefault(
                    worker_phase,
                    _PhaseObservation(),
                ).record(elapsed_seconds=elapsed, sample=current_sample)
                while next_sample <= now:
                    next_sample += sample_interval_seconds
            if elapsed >= timeout_seconds:
                resource_reason = "wall-time ceiling exceeded"
                breach_elapsed_seconds = elapsed
                configured_limit = f"{timeout_seconds:.3f} s"
                break
            if now >= next_heartbeat:
                if not live_pipeline.enabled:
                    calculation_status = (
                        "waiting for completion"
                        if active_phase
                        == ProfileWorkerPhase.TARGET_SYNCHRONIZATION.value
                        else "not available yet"
                    )
                    print(
                        "Progress — "
                        f"{_phase_display_name(active_phase)} — "
                        f"{elapsed:.3f} s — "
                        f"memory {current_sample.rss_bytes} bytes — "
                        "calculation processes "
                        f"{current_sample.process_count} — "
                        "convention calculations "
                        f"{calculation_status}",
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
                    _SUPERVISOR_EVENT_POLL_INTERVAL_SECONDS,
                    max(0.0, next_sample - now),
                    max(0.0, started + timeout_seconds - now),
                    max(0.0, next_heartbeat - now),
                    max(0.0, next_animation - now),
                )
            )

        if resource_reason is not None or protocol_error is not None:
            stop_reader.set()
            cleanup_started = time.monotonic()
            cleanup = _terminate_process_group(
                process,
                tuple(observed.values()),
                grace_seconds=termination_grace_seconds,
                ownership_token=ownership_token,
            )
        else:
            process.wait()
            cleanup_started = time.monotonic()
            cleanup = _terminate_process_group(
                process,
                tuple(observed.values()),
                grace_seconds=termination_grace_seconds,
                ownership_token=ownership_token,
            )
        termination_actions = cleanup.actions
        cleanup_elapsed_seconds = time.monotonic() - cleanup_started
        cleanup_failed = not cleanup.succeeded
        stop_reader.set()
        reader.join(timeout=termination_grace_seconds)
        for stream_reader in stream_readers:
            stream_reader.join(timeout=termination_grace_seconds)
        terminal_elapsed = time.monotonic() - started
        terminal_phase = _resource_phase(state)
        worker_phase_observations.setdefault(
            terminal_phase,
            _PhaseObservation(),
        ).finish(terminal_elapsed)

    worker_exit_code = process.returncode
    captured_stdout = stdout_capture.text()
    captured_stderr = stderr_capture.text()
    evidence = ProfileSupervisorEvidence(
        maximum_sample_lateness_seconds=maximum_sample_lateness_seconds,
        supervisor_cpu_seconds=max(
            0.0,
            time.process_time() - supervisor_cpu_started,
        ),
        cleanup_elapsed_seconds=cleanup_elapsed_seconds,
        captured_stdout_bytes=len(stdout_capture.retained),
        captured_stderr_bytes=len(stderr_capture.retained),
    )
    _close_descriptors(read_fd, write_fd)

    completed_successfully = (
        resource_reason is None
        and protocol_error is None
        and worker_exit_code == 0
        and state.terminal_received
        and state.report is not None
        and state.failure_kind is None
    )
    if completed_successfully:
        live_pipeline.complete(
            state.timings,
            terminal_elapsed,
            state.hsm_search_counters,
        )
    else:
        live_pipeline.fail(terminal_elapsed, state.timings)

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
                exception_details=None,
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
            phase_observations=_public_phase_observations(worker_phase_observations),
            evidence=evidence,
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
    if cleanup_failed:
        return SupervisedProfileRun(
            success=False,
            report=(
                "HANABI CONVENTION PROFILER\n\n"
                "RUN CONTEXT\n"
                "───────────\n"
                "Status: could not complete\n\n"
                "WHAT HAPPENED\n"
                "─────────────\n"
                "The calculation processes could not all be cleaned up.\n"
                "No partial card belief or action result was published.\n\n"
                "TECHNICAL APPENDIX\n"
                "──────────────────\n"
                + failure_evidence
            ),
            phases=tuple(state.phases),
            worker_exit_code=worker_exit_code,
            failure_kind=ProfileWorkerFailureKind.UNEXPECTED_EXCEPTION,
            worker_stdout=captured_stdout,
            worker_stderr=captured_stderr,
            elapsed_seconds=terminal_elapsed,
            peak_memory_bytes=peak_memory_bytes,
            peak_process_count=peak_process_count,
            phase_observations=public_observations,
            evidence=evidence,
        )
    if protocol_error is not None:
        return _malformed_run(
            protocol_error,
            phases=state.phases,
            worker_exit_code=worker_exit_code,
            worker_stdout=captured_stdout,
            worker_stderr=captured_stderr,
            failure_evidence=failure_evidence,
            elapsed_seconds=terminal_elapsed,
            peak_memory_bytes=peak_memory_bytes,
            peak_process_count=peak_process_count,
            phase_observations=public_observations,
            evidence=evidence,
        )
    if worker_exit_code != 0 and state.failure_kind is None:
        return SupervisedProfileRun(
            success=False,
            report=(
                "HANABI CONVENTION PROFILER\n\n"
                "RUN CONTEXT\n"
                "───────────\n"
                "Status: could not complete\n\n"
                "WHAT HAPPENED\n"
                "─────────────\n"
                "The calculation process stopped before it finished.\n"
                "No partial card belief or action result was published.\n\n"
                "TECHNICAL APPENDIX\n"
                "──────────────────\n"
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
            phase_observations=public_observations,
            evidence=evidence,
        )
    if not state.terminal_received or state.report is None:
        return _malformed_run(
            "worker exited without a result",
            phases=state.phases,
            worker_exit_code=worker_exit_code,
            worker_stdout=captured_stdout,
            worker_stderr=captured_stderr,
            failure_evidence=failure_evidence,
            elapsed_seconds=terminal_elapsed,
            peak_memory_bytes=peak_memory_bytes,
            peak_process_count=peak_process_count,
            phase_observations=public_observations,
            evidence=evidence,
        )
    if state.failure_kind is not None and worker_exit_code == 0:
        return _malformed_run(
            "worker failure terminal used a successful process exit",
            phases=state.phases,
            worker_exit_code=worker_exit_code,
            worker_stdout=captured_stdout,
            worker_stderr=captured_stderr,
            failure_evidence=failure_evidence,
            elapsed_seconds=terminal_elapsed,
            peak_memory_bytes=peak_memory_bytes,
            peak_process_count=peak_process_count,
            phase_observations=public_observations,
            evidence=evidence,
        )
    return SupervisedProfileRun(
        success=state.failure_kind is None,
        report=state.report,
        phases=tuple(state.phases),
        worker_exit_code=worker_exit_code,
        failure_kind=state.failure_kind,
        worker_stdout=captured_stdout,
        worker_stderr=captured_stderr,
        elapsed_seconds=terminal_elapsed,
        peak_memory_bytes=peak_memory_bytes,
        peak_process_count=peak_process_count,
        phase_observations=public_observations,
        timings=state.timings,
        hsm_search_counters=state.hsm_search_counters,
        structured_result=state.structured_result,
        evidence=evidence,
    )
