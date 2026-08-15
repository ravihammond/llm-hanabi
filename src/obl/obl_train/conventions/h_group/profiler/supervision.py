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
from .progress import LIVE_ANIMATION_INTERVAL_SECONDS, LivePipeline, phase_display_name
from .protocol import PROTOCOL_FD_ENV, ProfileWorkerFailureKind, ProfileWorkerPhase
from .resources import (
    DEFAULT_STREAM_CAPTURE_LIMIT_BYTES,
    OWNERSHIP_TOKEN_ENV,
    SUPERVISOR_EVENT_POLL_INTERVAL_SECONDS,
    PhaseObservation,
    ProfilePhaseObservation,
    ProfileSupervisorEvidence,
    TreeSample,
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


def _drain_messages(
    messages: queue.Queue[tuple[str, Any]],
    state: ProtocolState,
    *,
    started: float,
    live_pipeline: LivePipeline,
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
                frame_kind, encoded_payload = payload
                message = read_message(encoded_payload)
                apply_message(frame_kind, message, state)
                elapsed = time.monotonic() - started
                live_pipeline.observe(
                    {
                        "kind": (
                            "phase"
                            if message.get("phase") is not None
                            else (
                                "result"
                                if message.get("outcome") == "success"
                                else "failure"
                            )
                        ),
                        **message,
                    },
                    elapsed,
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
    live_pipeline: LivePipeline,
    progress_stream: TextIO,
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
        started + LIVE_ANIMATION_INTERVAL_SECONDS if live_pipeline.enabled else math.inf
    )
    while True:
        protocol_error, protocol_eof = _drain_messages(
            messages,
            state,
            started=started,
            live_pipeline=live_pipeline,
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
            if not live_pipeline.enabled:
                print(
                    "Progress — "
                    f"{phase_display_name(active_phase(state))} — "
                    f"{elapsed:.3f} s — memory {peak_memory_bytes} bytes — "
                    f"calculation processes {peak_process_count} — "
                    "convention calculations not available yet",
                    file=progress_stream,
                    flush=True,
                )
            next_heartbeat = now + heartbeat_interval_seconds
        if live_pipeline.enabled and now >= next_animation:
            live_pipeline.advance(elapsed)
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


def supervise_profile_worker(
    *,
    command: tuple[str, ...],
    timeout_seconds: float,
    heartbeat_interval_seconds: float,
    sample_interval_seconds: float,
    termination_grace_seconds: float,
    command_started: float | None = None,
    progress_stream: TextIO | None = None,
) -> SupervisedRun:
    """Own timeout, sampling, protocol ordering, and unconditional cleanup."""

    supervisor_cpu_started = time.process_time()
    started = time.monotonic() if command_started is None else command_started
    progress_stream = sys.stdout if progress_stream is None else progress_stream
    live_pipeline = LivePipeline(progress_stream)
    live_pipeline.begin(0.0)
    read_fd, write_fd = os.pipe()
    environment = os.environ.copy()
    environment[PROTOCOL_FD_ENV] = str(write_fd)
    ownership_token = secrets.token_hex(16)
    environment[OWNERSHIP_TOKEN_ENV] = ownership_token
    state = ProtocolState()
    stdout_capture = BoundedStreamCapture()
    stderr_capture = BoundedStreamCapture()
    observations = {
        ProfileWorkerPhase.STARTUP: PhaseObservation(started_elapsed_seconds=0.0)
    }
    observed: dict[int, psutil.Process] = {}

    with contextlib.ExitStack() as ownership:
        stream = ownership.enter_context(os.fdopen(read_fd, mode="rb"))
        ownership.callback(close_descriptors, write_fd)
        previous_signal_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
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
                signal.pthread_sigmask(signal.SIG_SETMASK, previous_signal_mask)
                close_descriptors(read_fd, write_fd)
                live_pipeline.fail(time.monotonic() - started)
                return SupervisedRun(
                    success=False,
                    phases=(),
                    worker_exit_code=-1,
                    failure_kind=ProfileWorkerFailureKind.UNEXPECTED_EXCEPTION,
                    failure_code="START_FAILURE",
                    failure_message="The calculation process could not start.",
                    elapsed_seconds=time.monotonic() - started,
                )
            ownership.callback(
                cleanup_owned_process_group,
                process,
                observed,
                grace_seconds=termination_grace_seconds,
                ownership_token=ownership_token,
            )
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous_signal_mask)
        close_descriptors(write_fd)
        assert process.stdout is not None and process.stderr is not None
        stream_readers = tuple(
            threading.Thread(
                target=drain_worker_stream,
                args=(worker_stream, capture),
                name=name,
                daemon=True,
            )
            for worker_stream, capture, name in (
                (process.stdout, stdout_capture, "hsm-profiler-stdout-reader"),
                (process.stderr, stderr_capture, "hsm-profiler-stderr-reader"),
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
            state,
            messages,
            started=started,
            timeout_seconds=timeout_seconds,
            heartbeat_interval_seconds=heartbeat_interval_seconds,
            sample_interval_seconds=sample_interval_seconds,
            live_pipeline=live_pipeline,
            progress_stream=progress_stream,
            stdout_capture=stdout_capture,
            stderr_capture=stderr_capture,
            observations=observations,
            observed=observed,
        )

        cleanup_started = time.monotonic()
        cleanup = terminate_process_group(
            process,
            tuple(observed.values()),
            grace_seconds=termination_grace_seconds,
            ownership_token=ownership_token,
        )
        cleanup_elapsed_seconds = time.monotonic() - cleanup_started
        stop_reader.set()
        protocol_reader.join(timeout=termination_grace_seconds)
        for reader_thread in stream_readers:
            reader_thread.join(timeout=termination_grace_seconds)
        terminal_elapsed = time.monotonic() - started
        observations.setdefault(active_phase(state), PhaseObservation()).finish(
            terminal_elapsed
        )
        if (
            monitor.resource_reason is None
            and monitor.protocol_error is None
            and process.returncode == 0
            and state.failure_kind is None
            and state.host_result is not None
            and cleanup.succeeded
        ):
            live_pipeline.complete(state.host_result, terminal_elapsed)
        else:
            failure_timings = (
                state.host_failure.get("timings", {})
                if isinstance(state.host_failure, dict)
                else {}
            )
            live_pipeline.fail(terminal_elapsed, failure_timings)

    evidence = ProfileSupervisorEvidence(
        maximum_sample_lateness_seconds=monitor.maximum_sample_lateness_seconds,
        supervisor_cpu_seconds=max(0.0, time.process_time() - supervisor_cpu_started),
        cleanup_elapsed_seconds=cleanup_elapsed_seconds,
        captured_stdout_bytes=len(stdout_capture.retained),
        captured_stderr_bytes=len(stderr_capture.retained),
    )
    return _project_outcome(
        timeout_seconds=timeout_seconds,
        process=process,
        state=state,
        resource_reason=monitor.resource_reason,
        protocol_error=monitor.protocol_error,
        cleanup_succeeded=cleanup.succeeded,
        termination_actions=cleanup.actions,
        stdout_capture=stdout_capture,
        stderr_capture=stderr_capture,
        elapsed_seconds=terminal_elapsed,
        peak_memory_bytes=monitor.peak_memory_bytes,
        peak_process_count=monitor.peak_process_count,
        observations=observations,
        evidence=evidence,
    )
