"""Orchestrate one isolated worker and publish failure-atomic evidence."""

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

from .protocol import (
    FRAME_HEADER_BYTES,
    PROTOCOL_FD_ENV,
    ProfileWorkerFailureKind,
    ProfileWorkerPhase,
    ProtocolFrameKind,
    decode_header,
    decode_payload,
)

if TYPE_CHECKING:
    from .model import ProfileConfig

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


from .live_progress import LIVE_ANIMATION_INTERVAL_SECONDS, LivePipeline
from .process_cleanup import (
    cleanup_owned_process_group,
    plain_termination_actions,
    process_group_exists,
    terminate_process_group,
)
from .supervision_models import (
    ProfileSupervisorEvidence,
    SupervisedProfileRun,
    BoundedStreamCapture,
    PhaseObservation,
    ProtocolState,
    TreeSample,
    active_phase,
    drain_worker_stream,
    phase_display_name,
    public_phase_observations,
    resource_phase,
)
from .supervision_protocol import (
    apply_message,
    close_descriptors,
    queue_protocol_event,
    read_message,
    read_protocol,
    process_tree_sample,
)
from .supervision_reports import (
    failure_evidence_report,
    malformed_run,
    plain_protocol_issue,
    resource_failure_report,
)


def _project_supervised_outcome(
    process,
    stdout_capture,
    stderr_capture,
    maximum_sample_lateness_seconds,
    cleanup_elapsed_seconds,
    supervisor_cpu_started,
    read_fd,
    write_fd,
    resource_reason,
    protocol_error,
    state,
    terminal_elapsed,
    live_pipeline,
    breach_elapsed_seconds,
    peak_memory_bytes,
    peak_process_count,
    worker_phase_observations,
    configured_limit,
    termination_actions,
    phase_observations,
    current_sample,
    cleanup_failed,
) -> SupervisedProfileRun:
    """Project monitored worker state into one failure-atomic public outcome."""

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
    close_descriptors(read_fd, write_fd)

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
        active_phase_name = active_phase(state)
        return SupervisedProfileRun(
            success=False,
            report=resource_failure_report(
                reason=resource_reason,
                active_phase=active_phase_name,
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
            phase_observations=public_phase_observations(worker_phase_observations),
            evidence=evidence,
        )
    public_observations = public_phase_observations(worker_phase_observations)
    failure_evidence = failure_evidence_report(
        active_phase=active_phase(state),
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
                "──────────────────\n" + failure_evidence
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
        return malformed_run(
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
                "──────────────────\n" + failure_evidence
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
        return malformed_run(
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
        return malformed_run(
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


def _drain_protocol_messages(
    messages,
    state,
    started,
    live_pipeline,
    worker_phase_observations,
    protocol_error,
    protocol_eof,
):
    """Apply all currently queued worker protocol frames."""

    while True:
        try:
            event, payload = messages.get_nowait()
        except queue.Empty:
            break
        if event == "frame":
            try:
                previous_phase = resource_phase(state)
                frame_kind, encoded_payload = payload
                message = read_message(encoded_payload)
                apply_message(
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
                current_phase = resource_phase(state)
                if current_phase is not previous_phase:
                    worker_phase_observations.setdefault(
                        previous_phase,
                        PhaseObservation(),
                    ).finish(transition_elapsed)
                    worker_phase_observations.setdefault(
                        current_phase,
                        PhaseObservation(),
                    ).start(transition_elapsed)
            except (OSError, TypeError, ValueError) as error:
                protocol_error = str(error)
                break
        elif event == "error":
            protocol_error = str(payload)
            break
        else:
            protocol_eof = True
    return protocol_error, protocol_eof


def supervise_profile_worker(
    config: ProfileConfig,
    *,
    command: tuple[str, ...],
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    heartbeat_interval_seconds: float = DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    sample_interval_seconds: float = DEFAULT_SAMPLE_INTERVAL_SECONDS,
    termination_grace_seconds: float = DEFAULT_TERMINATION_GRACE_SECONDS,
    command_started: float | None = None,
    progress_stream: TextIO | None = None,
) -> SupervisedProfileRun:
    """Run and supervise one bounded protocol-speaking profiler process tree.

    Args:
        config: Parsed coordinates and operational limits for the canonical worker.
        command: Command-owned isolated worker invocation.
        timeout_seconds: Whole-command wall-time ceiling.
        heartbeat_interval_seconds: Interval between standard-output progress rows.
        sample_interval_seconds: Target monotonic cadence for process-tree samples.
        termination_grace_seconds: Grace period before forced group termination.
        command_started: Optional earlier monotonic start for whole-command timing.
        progress_stream: Destination for live progress; defaults to standard output.

    Returns:
        Complete parent-owned terminal state with privacy-safe reporting evidence.
    """
    supervisor_cpu_started = time.process_time()
    started = time.monotonic() if command_started is None else command_started
    progress_stream = sys.stdout if progress_stream is None else progress_stream
    live_pipeline = LivePipeline(progress_stream)
    live_pipeline.begin(0.0)
    read_fd, write_fd = os.pipe()
    environment = os.environ.copy()
    environment[PROTOCOL_FD_ENV] = str(write_fd)
    ownership_token = secrets.token_hex(16)
    # The unique token follows descendants across process-group changes, so a
    # child orphaned between tree samples remains attributable during cleanup.
    environment[_OWNERSHIP_TOKEN_ENV] = ownership_token
    state = ProtocolState()
    protocol_error: str | None = None
    resource_reason: str | None = None
    configured_limit = ""
    breach_elapsed_seconds = 0.0
    peak_memory_bytes = 0
    peak_process_count = 0
    current_sample = TreeSample(0, 0, ())
    phase_observations: dict[str, PhaseObservation] = {}
    worker_phase_observations = {
        ProfileWorkerPhase.STARTUP: PhaseObservation(started_elapsed_seconds=0.0)
    }
    observed: dict[int, psutil.Process] = {}
    termination_actions: tuple[str, ...] = ()
    cleanup_failed = False
    cleanup_elapsed_seconds = 0.0
    maximum_sample_lateness_seconds = 0.0
    stdout_capture = BoundedStreamCapture()
    stderr_capture = BoundedStreamCapture()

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
                close_descriptors(read_fd, write_fd)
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
                cleanup_owned_process_group,
                process,
                observed,
                grace_seconds=termination_grace_seconds,
                ownership_token=ownership_token,
            )
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous_signal_mask)
        close_descriptors(write_fd)
        assert process.stdout is not None
        assert process.stderr is not None
        stream_readers = (
            threading.Thread(
                target=drain_worker_stream,
                args=(process.stdout, stdout_capture),
                name="hsm-profiler-stdout-reader",
                daemon=True,
            ),
            threading.Thread(
                target=drain_worker_stream,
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
            target=read_protocol,
            args=(stream, messages, stop_reader),
            name="hsm-profiler-protocol-reader",
            daemon=True,
        )
        reader.start()
        protocol_eof = False
        next_sample = started
        next_heartbeat = started + heartbeat_interval_seconds
        next_animation = (
            started + LIVE_ANIMATION_INTERVAL_SECONDS
            if live_pipeline.enabled
            else math.inf
        )
        while True:
            protocol_error, protocol_eof = _drain_protocol_messages(
                messages,
                state,
                started,
                live_pipeline,
                worker_phase_observations,
                protocol_error,
                protocol_eof,
            )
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
            active_phase_name = active_phase(state)
            if now >= next_sample:
                maximum_sample_lateness_seconds = max(
                    maximum_sample_lateness_seconds,
                    max(0.0, now - next_sample),
                )
                current_sample = process_tree_sample(process.pid)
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
                    active_phase_name,
                    PhaseObservation(),
                ).record(elapsed_seconds=elapsed, sample=current_sample)
                worker_phase = resource_phase(state)
                worker_phase_observations.setdefault(
                    worker_phase,
                    PhaseObservation(),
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
                        if active_phase_name
                        == ProfileWorkerPhase.TARGET_SYNCHRONIZATION.value
                        else "not available yet"
                    )
                    print(
                        "Progress — "
                        f"{phase_display_name(active_phase_name)} — "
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
                next_animation = now + LIVE_ANIMATION_INTERVAL_SECONDS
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
            cleanup = terminate_process_group(
                process,
                tuple(observed.values()),
                grace_seconds=termination_grace_seconds,
                ownership_token=ownership_token,
            )
        else:
            process.wait()
            cleanup_started = time.monotonic()
            cleanup = terminate_process_group(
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
        terminal_phase = resource_phase(state)
        worker_phase_observations.setdefault(
            terminal_phase,
            PhaseObservation(),
        ).finish(terminal_elapsed)

    return _project_supervised_outcome(
        process,
        stdout_capture,
        stderr_capture,
        maximum_sample_lateness_seconds,
        cleanup_elapsed_seconds,
        supervisor_cpu_started,
        read_fd,
        write_fd,
        resource_reason,
        protocol_error,
        state,
        terminal_elapsed,
        live_pipeline,
        breach_elapsed_seconds,
        peak_memory_bytes,
        peak_process_count,
        worker_phase_observations,
        configured_limit,
        termination_actions,
        phase_observations,
        current_sample,
        cleanup_failed,
    )
