"""Supervise one isolated profiler worker and own process truth."""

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
from dataclasses import dataclass, field
from typing import Any, TextIO

import psutil

from .cleanup import cleanup_owned_process_group, terminate_process_group
from .progress import (
    LIVE_ANIMATION_INTERVAL_SECONDS,
    BoundaryCatalogueProgressPlan,
    LifecycleProgress,
    ProfilerProgress,
    ProgressPlan,
    ProgressTermination,
    SelectedRolloutTimingProgressPlan,
    TimedTurnCompleted,
    TimedTurnStarted,
)
from .protocol import (
    PROTOCOL_FD_ENV,
    ProfileWorkerFailureKind,
    ProfileWorkerPhase,
    ProfilerWorkload,
    ProtocolFrameKind,
)
from .resources import (
    DEFAULT_STREAM_CAPTURE_LIMIT_BYTES,
    OWNERSHIP_TOKEN_ENV,
    SUPERVISOR_EVENT_POLL_INTERVAL_SECONDS,
    PhaseObservation,
    ProcessCleanup,
    ProfilePhaseObservation,
    ProfileSupervisorEvidence,
    process_tree_sample,
    public_phase_observations,
)
from .streams import BoundedStreamCapture, drain_worker_stream
from .transport import (
    ProtocolState,
    active_phase,
    apply_message,
    close_descriptors,
    read_message,
    read_protocol,
)


@dataclass(frozen=True)
class SupervisedRun:
    """Authoritative process and transport outcome returned to composition."""

    success: bool
    phases: tuple[ProfileWorkerPhase, ...]
    worker_exit_code: int
    failure_kind: ProfileWorkerFailureKind | None = None
    failure_code: str | None = None
    failure_message: str | None = None
    host_result: dict[str, Any] | None = None
    host_failure: dict[str, Any] | None = None
    worker_stdout: str = ""
    worker_stderr: str = ""
    elapsed_seconds: float = 0.0
    peak_memory_bytes: int = 0
    peak_process_count: int = 0
    phase_observations: tuple[ProfilePhaseObservation, ...] = ()
    evidence: ProfileSupervisorEvidence = field(
        default_factory=ProfileSupervisorEvidence
    )
    termination_actions: tuple[str, ...] = ()
    cleanup_succeeded: bool = False


@dataclass(frozen=True)
class MonitorOutcome:
    """Bounded process truth accumulated by the supervision loop."""

    protocol_error: str | None
    resource_reason: str | None
    peak_memory_bytes: int
    peak_process_count: int
    maximum_sample_lateness_seconds: float


@dataclass
class _SupervisionRuntime:
    """Mutable owners shared across spawn, monitoring, cleanup, and projection."""

    started: float
    progress: ProfilerProgress
    state: ProtocolState
    stdout_capture: BoundedStreamCapture
    stderr_capture: BoundedStreamCapture
    observations: dict[ProfileWorkerPhase, PhaseObservation]
    observed: dict[int, psutil.Process]
    ownership_token: str


@dataclass(frozen=True)
class _CompletedMonitoring:
    """Process facts finalized after reader shutdown and progress termination."""

    monitor: MonitorOutcome
    cleanup: ProcessCleanup
    cleanup_elapsed_seconds: float
    terminal_elapsed: float


def _progress_workload(plan: ProgressPlan) -> ProfilerWorkload:
    """Map one closed progress plan to its private transport discriminator."""

    if isinstance(plan, SelectedRolloutTimingProgressPlan):
        return ProfilerWorkload.SELECTED_ROLLOUT_TIMING
    return ProfilerWorkload.BOUNDARY_CATALOGUE_INSPECTION


def _drain_messages(
    messages: queue.Queue[tuple[str, Any]],
    state: ProtocolState,
    *,
    started: float,
    progress: ProfilerProgress,
    observations: dict[ProfileWorkerPhase, PhaseObservation],
    protocol_error: str | None,
    protocol_eof: bool,
) -> tuple[str | None, bool]:
    """Apply every queued frame without delaying resource sampling."""

    while True:
        try:
            event, payload = messages.get_nowait()
        except queue.Empty:
            break
        if event == "frame":
            try:
                previous_phase = active_phase(state)
                frame_kind, encoded_payload, received_at = payload
                message = read_message(encoded_payload)
                apply_message(frame_kind, message, state)
                elapsed = time.monotonic() - started
                if frame_kind is ProtocolFrameKind.PHASE:
                    progress.observe(
                        LifecycleProgress(ProfileWorkerPhase(message["phase"]), elapsed)
                    )
                elif frame_kind is ProtocolFrameKind.TIMED_TURN:
                    if message["event"] == "start":
                        progress.observe(
                            TimedTurnStarted(
                                turn=message["turn"],
                                received_at_seconds=received_at - started,
                                observed_at_seconds=elapsed,
                            )
                        )
                    else:
                        progress.observe(
                            TimedTurnCompleted(
                                turn=message["turn"],
                                duration_ns=message["duration_ns"],
                            )
                        )
                current_phase = active_phase(state)
                if current_phase is not previous_phase:
                    observations.setdefault(previous_phase, PhaseObservation()).finish(
                        elapsed
                    )
                    observations.setdefault(current_phase, PhaseObservation()).start(
                        elapsed
                    )
            except (OSError, TypeError, ValueError) as error:
                protocol_error = str(error)
                break
        elif event == "error":
            protocol_error = str(payload)
            break
        else:
            protocol_eof = True
    return protocol_error, protocol_eof


def _failure_outcome(
    *,
    process: subprocess.Popen[bytes],
    state: ProtocolState,
    code: str,
    message: str,
    kind: ProfileWorkerFailureKind,
    stdout_capture: BoundedStreamCapture,
    stderr_capture: BoundedStreamCapture,
    elapsed_seconds: float,
    peak_memory_bytes: int,
    peak_process_count: int,
    observations: dict[ProfileWorkerPhase, PhaseObservation],
    evidence: ProfileSupervisorEvidence,
    termination_actions: tuple[str, ...],
    cleanup_succeeded: bool,
) -> SupervisedRun:
    """Discard every partial host success when process truth is failure."""

    return SupervisedRun(
        success=False,
        phases=tuple(state.phases),
        worker_exit_code=int(process.returncode),
        failure_kind=kind,
        failure_code=code,
        failure_message=message,
        host_failure=(
            state.host_failure
            if isinstance(state.host_failure, dict)
            and code == str(state.host_failure.get("code"))
            else None
        ),
        worker_stdout=stdout_capture.text(),
        worker_stderr=stderr_capture.text(),
        elapsed_seconds=elapsed_seconds,
        peak_memory_bytes=peak_memory_bytes,
        peak_process_count=peak_process_count,
        phase_observations=public_phase_observations(observations),
        evidence=evidence,
        termination_actions=termination_actions,
        cleanup_succeeded=cleanup_succeeded,
    )


def _project_outcome(
    *,
    timeout_seconds: float,
    process: subprocess.Popen[bytes],
    state: ProtocolState,
    resource_reason: str | None,
    protocol_error: str | None,
    cleanup_succeeded: bool,
    termination_actions: tuple[str, ...],
    stdout_capture: BoundedStreamCapture,
    stderr_capture: BoundedStreamCapture,
    elapsed_seconds: float,
    peak_memory_bytes: int,
    peak_process_count: int,
    observations: dict[ProfileWorkerPhase, PhaseObservation],
    evidence: ProfileSupervisorEvidence,
) -> SupervisedRun:
    """Resolve terminal process truth without interpreting host semantics."""

    common = {
        "process": process,
        "state": state,
        "stdout_capture": stdout_capture,
        "stderr_capture": stderr_capture,
        "elapsed_seconds": elapsed_seconds,
        "peak_memory_bytes": peak_memory_bytes,
        "peak_process_count": peak_process_count,
        "observations": observations,
        "evidence": evidence,
        "termination_actions": termination_actions,
        "cleanup_succeeded": cleanup_succeeded,
    }
    if not cleanup_succeeded:
        return _failure_outcome(
            code="CLEANUP_FAILURE",
            message="The calculation processes could not all be cleaned up.",
            kind=ProfileWorkerFailureKind.UNEXPECTED_EXCEPTION,
            **common,
        )
    if resource_reason == "wall-time ceiling exceeded":
        return _failure_outcome(
            code="TIMEOUT",
            message=f"The command exceeded its {timeout_seconds:.3f} s time limit.",
            kind=ProfileWorkerFailureKind.RESOURCE_LIMIT,
            **common,
        )
    if resource_reason == "worker-output capture limit exceeded":
        return _failure_outcome(
            code="STREAM_CAPTURE_LIMIT",
            message=(
                "The calculation process exceeded its "
                f"{DEFAULT_STREAM_CAPTURE_LIMIT_BYTES}-byte output limit."
            ),
            kind=ProfileWorkerFailureKind.RESOURCE_LIMIT,
            **common,
        )
    if protocol_error is not None:
        return _failure_outcome(
            code="MALFORMED_PROTOCOL",
            message=protocol_error,
            kind=ProfileWorkerFailureKind.MALFORMED_PROTOCOL,
            **common,
        )
    if process.returncode != 0 and state.failure_kind is None:
        return _failure_outcome(
            code="UNEXPECTED_EXIT",
            message="The calculation process stopped before it finished.",
            kind=ProfileWorkerFailureKind.UNEXPECTED_EXIT,
            **common,
        )
    if not state.terminal_received:
        return _failure_outcome(
            code="MALFORMED_PROTOCOL",
            message="The worker exited without a terminal result.",
            kind=ProfileWorkerFailureKind.MALFORMED_PROTOCOL,
            **common,
        )
    if state.failure_kind is not None:
        if process.returncode == 0:
            return _failure_outcome(
                code="MALFORMED_PROTOCOL",
                message="A worker failure used a successful process exit.",
                kind=ProfileWorkerFailureKind.MALFORMED_PROTOCOL,
                **common,
            )
        host_failure = state.host_failure or {}
        return _failure_outcome(
            code=str(host_failure.get("code", "WORKER_FAILURE")),
            message=str(
                host_failure.get("message", "The calculation did not complete.")
            ),
            kind=state.failure_kind,
            **common,
        )
    if process.returncode != 0 or state.host_result is None:
        return _failure_outcome(
            code="UNEXPECTED_EXIT",
            message="The calculation process stopped before it finished.",
            kind=ProfileWorkerFailureKind.UNEXPECTED_EXIT,
            **common,
        )
    return SupervisedRun(
        success=True,
        phases=tuple(state.phases),
        worker_exit_code=int(process.returncode),
        host_result=state.host_result,
        worker_stdout=stdout_capture.text(),
        worker_stderr=stderr_capture.text(),
        elapsed_seconds=elapsed_seconds,
        peak_memory_bytes=peak_memory_bytes,
        peak_process_count=peak_process_count,
        phase_observations=public_phase_observations(observations),
        evidence=evidence,
        termination_actions=termination_actions,
        cleanup_succeeded=True,
    )


def _monitor_worker(
    process: subprocess.Popen[bytes],
    state: ProtocolState,
    messages: queue.Queue[tuple[str, Any]],
    *,
    started: float,
    timeout_seconds: float,
    heartbeat_interval_seconds: float,
    sample_interval_seconds: float,
    progress: ProfilerProgress,
    stdout_capture: BoundedStreamCapture,
    stderr_capture: BoundedStreamCapture,
    observations: dict[ProfileWorkerPhase, PhaseObservation],
    observed: dict[int, psutil.Process],
) -> MonitorOutcome:
    """Observe transport, deadlines, output, and process-tree resources."""

    protocol_error: str | None = None
    resource_reason: str | None = None
    protocol_eof = False
    peak_memory_bytes = 0
    peak_process_count = 0
    maximum_sample_lateness_seconds = 0.0
    next_sample = started
    next_heartbeat = started + heartbeat_interval_seconds
    next_animation = (
        started + LIVE_ANIMATION_INTERVAL_SECONDS if progress.enabled else math.inf
    )
    while True:
        protocol_error, protocol_eof = _drain_messages(
            messages,
            state,
            started=started,
            progress=progress,
            observations=observations,
            protocol_error=protocol_error,
            protocol_eof=protocol_eof,
        )
        if protocol_error is not None:
            break
        now = time.monotonic()
        elapsed = now - started
        if stdout_capture.exceeded.is_set() or stderr_capture.exceeded.is_set():
            resource_reason = "worker-output capture limit exceeded"
            break
        if now >= next_sample:
            maximum_sample_lateness_seconds = max(
                maximum_sample_lateness_seconds, max(0.0, now - next_sample)
            )
            sample = process_tree_sample(process.pid)
            for member in sample.processes:
                observed[member.pid] = member
            peak_memory_bytes = max(peak_memory_bytes, sample.rss_bytes)
            peak_process_count = max(peak_process_count, sample.process_count)
            observations.setdefault(active_phase(state), PhaseObservation()).record(
                elapsed_seconds=elapsed, sample=sample
            )
            while next_sample <= now:
                next_sample += sample_interval_seconds
        if elapsed >= timeout_seconds:
            resource_reason = "wall-time ceiling exceeded"
            break
        if now >= next_heartbeat:
            if not progress.enabled:
                progress.tick(
                    elapsed,
                    resource_detail=(
                        f"memory {peak_memory_bytes} bytes — calculation processes "
                        f"{peak_process_count} — convention calculations not "
                        "available yet"
                    ),
                )
            next_heartbeat = now + heartbeat_interval_seconds
        if progress.enabled and now >= next_animation:
            progress.tick(elapsed)
            next_animation = now + LIVE_ANIMATION_INTERVAL_SECONDS
        if process.poll() is not None and protocol_eof and messages.empty():
            break
        time.sleep(
            min(
                SUPERVISOR_EVENT_POLL_INTERVAL_SECONDS,
                max(0.0, next_sample - now),
                max(0.0, started + timeout_seconds - now),
                max(0.0, next_heartbeat - now),
                max(0.0, next_animation - now),
            )
        )
    return MonitorOutcome(
        protocol_error=protocol_error,
        resource_reason=resource_reason,
        peak_memory_bytes=peak_memory_bytes,
        peak_process_count=peak_process_count,
        maximum_sample_lateness_seconds=maximum_sample_lateness_seconds,
    )


def _spawn_worker(
    command: tuple[str, ...],
    environment: dict[str, str],
    write_fd: int,
    ownership: contextlib.ExitStack,
    runtime: _SupervisionRuntime,
    termination_grace_seconds: float,
) -> subprocess.Popen[bytes]:
    """Spawn one isolated worker while blocking interrupt inheritance."""

    previous_signal_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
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
        ownership.callback(
            cleanup_owned_process_group,
            process,
            runtime.observed,
            grace_seconds=termination_grace_seconds,
            ownership_token=runtime.ownership_token,
        )
        return process
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous_signal_mask)


def _terminate_progress(
    runtime: _SupervisionRuntime,
    process: subprocess.Popen[bytes],
    monitor: MonitorOutcome,
    cleanup: ProcessCleanup,
    terminal_elapsed: float,
) -> None:
    """Finalize presentation from process truth without constructing a report."""

    successful = (
        monitor.resource_reason is None
        and monitor.protocol_error is None
        and process.returncode == 0
        and runtime.state.failure_kind is None
        and runtime.state.host_result is not None
        and cleanup.succeeded
    )
    payload = runtime.state.host_result if successful else runtime.state.host_failure
    payload = payload if isinstance(payload, dict) else {}
    runtime.progress.terminate(
        ProgressTermination(
            success=successful,
            phase_durations=payload.get("timings", {}),
            boundary_search=(payload.get("search", {}) if successful else None),
        ),
        terminal_elapsed,
    )


def _monitor_owned_worker(
    process: subprocess.Popen[bytes],
    stream: Any,
    runtime: _SupervisionRuntime,
    *,
    timeout_seconds: float,
    heartbeat_interval_seconds: float,
    sample_interval_seconds: float,
    termination_grace_seconds: float,
) -> _CompletedMonitoring:
    """Run readers, monitor resources, clean up, and finalize progress."""

    assert process.stdout is not None and process.stderr is not None
    stream_readers = tuple(
        threading.Thread(
            target=drain_worker_stream,
            args=(worker_stream, capture),
            name=name,
            daemon=True,
        )
        for worker_stream, capture, name in (
            (process.stdout, runtime.stdout_capture, "hsm-profiler-stdout-reader"),
            (process.stderr, runtime.stderr_capture, "hsm-profiler-stderr-reader"),
        )
    )
    for reader_thread in stream_readers:
        reader_thread.start()
    messages: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)
    stop_reader = threading.Event()
    protocol_reader = threading.Thread(
        target=read_protocol,
        args=(stream, messages, stop_reader),
        name="hsm-profiler-protocol-reader",
        daemon=True,
    )
    protocol_reader.start()
    monitor = _monitor_worker(
        process,
        runtime.state,
        messages,
        started=runtime.started,
        timeout_seconds=timeout_seconds,
        heartbeat_interval_seconds=heartbeat_interval_seconds,
        sample_interval_seconds=sample_interval_seconds,
        progress=runtime.progress,
        stdout_capture=runtime.stdout_capture,
        stderr_capture=runtime.stderr_capture,
        observations=runtime.observations,
        observed=runtime.observed,
    )
    cleanup_started = time.monotonic()
    cleanup = terminate_process_group(
        process,
        tuple(runtime.observed.values()),
        grace_seconds=termination_grace_seconds,
        ownership_token=runtime.ownership_token,
    )
    cleanup_elapsed_seconds = time.monotonic() - cleanup_started
    stop_reader.set()
    protocol_reader.join(timeout=termination_grace_seconds)
    for reader_thread in stream_readers:
        reader_thread.join(timeout=termination_grace_seconds)
    terminal_elapsed = time.monotonic() - runtime.started
    runtime.observations.setdefault(active_phase(runtime.state), PhaseObservation()).finish(
        terminal_elapsed
    )
    _terminate_progress(runtime, process, monitor, cleanup, terminal_elapsed)
    return _CompletedMonitoring(
        monitor, cleanup, cleanup_elapsed_seconds, terminal_elapsed
    )


def supervise_profile_worker(
    *,
    command: tuple[str, ...],
    timeout_seconds: float,
    heartbeat_interval_seconds: float,
    sample_interval_seconds: float,
    termination_grace_seconds: float,
    command_started: float | None = None,
    progress_stream: TextIO | None = None,
    progress_plan: ProgressPlan | None = None,
) -> SupervisedRun:
    """Own timeout, sampling, protocol ordering, and unconditional cleanup.

    Args:
        progress_plan: Closed workload plan. Defaults to Boundary Catalogue Inspection.
    """

    supervisor_cpu_started = time.process_time()
    started = time.monotonic() if command_started is None else command_started
    startup_observation = PhaseObservation(started_elapsed_seconds=0.0)
    progress_stream = sys.stdout if progress_stream is None else progress_stream
    selected_plan = progress_plan or BoundaryCatalogueProgressPlan()
    progress = ProfilerProgress(selected_plan, progress_stream)
    progress.start(0.0)
    read_fd, write_fd = os.pipe()
    environment = os.environ.copy()
    environment[PROTOCOL_FD_ENV] = str(write_fd)
    ownership_token = secrets.token_hex(16)
    environment[OWNERSHIP_TOKEN_ENV] = ownership_token
    runtime = _SupervisionRuntime(
        started=started,
        progress=progress,
        state=ProtocolState(workload=_progress_workload(selected_plan)),
        stdout_capture=BoundedStreamCapture(),
        stderr_capture=BoundedStreamCapture(),
        observations={ProfileWorkerPhase.STARTUP: startup_observation},
        observed={},
        ownership_token=ownership_token,
    )

    with contextlib.ExitStack() as ownership:
        stream = ownership.enter_context(os.fdopen(read_fd, mode="rb"))
        ownership.callback(close_descriptors, write_fd)
        try:
            process = _spawn_worker(
                command,
                environment,
                write_fd,
                ownership,
                runtime,
                termination_grace_seconds,
            )
        except OSError:
            close_descriptors(read_fd, write_fd)
            failure = ProgressTermination(success=False)
            progress.terminate(failure, time.monotonic() - started)
            return SupervisedRun(
                success=False,
                phases=(),
                worker_exit_code=-1,
                failure_kind=ProfileWorkerFailureKind.UNEXPECTED_EXCEPTION,
                failure_code="START_FAILURE",
                failure_message="The calculation process could not start.",
                elapsed_seconds=time.monotonic() - started,
            )
        close_descriptors(write_fd)
        completed = _monitor_owned_worker(
            process,
            stream,
            runtime,
            timeout_seconds=timeout_seconds,
            heartbeat_interval_seconds=heartbeat_interval_seconds,
            sample_interval_seconds=sample_interval_seconds,
            termination_grace_seconds=termination_grace_seconds,
        )

    maximum_lateness = completed.monitor.maximum_sample_lateness_seconds
    evidence = ProfileSupervisorEvidence(
        maximum_sample_lateness_seconds=maximum_lateness,
        supervisor_cpu_seconds=max(0.0, time.process_time() - supervisor_cpu_started),
        cleanup_elapsed_seconds=completed.cleanup_elapsed_seconds,
        captured_stdout_bytes=len(runtime.stdout_capture.retained),
        captured_stderr_bytes=len(runtime.stderr_capture.retained),
    )
    return _project_outcome(
        timeout_seconds=timeout_seconds,
        process=process,
        state=runtime.state,
        resource_reason=completed.monitor.resource_reason,
        protocol_error=completed.monitor.protocol_error,
        cleanup_succeeded=completed.cleanup.succeeded,
        termination_actions=completed.cleanup.actions,
        stdout_capture=runtime.stdout_capture,
        stderr_capture=runtime.stderr_capture,
        elapsed_seconds=completed.terminal_elapsed,
        peak_memory_bytes=completed.monitor.peak_memory_bytes,
        peak_process_count=completed.monitor.peak_process_count,
        observations=runtime.observations,
        evidence=evidence,
    )
