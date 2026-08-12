"""Render privacy-safe supervisor and protocol failure reports."""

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


from .supervision_models import (
    PhaseObservation,
    ProfilePhaseObservation,
    ProfileSupervisorEvidence,
    ProcessCleanup,
    ProtocolState,
    SupervisedProfileRun,
    TreeSample,
    phase_display_name,
)
from .process_cleanup import exit_state, plain_termination_actions


def resource_failure_report(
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
    phase_observations: dict[str, PhaseObservation],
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
            f"{phase_display_name(phase)}: "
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
            f"Working on: {phase_display_name(active_phase)}",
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
            f"Calculation process: {exit_state(worker_exit_code)}",
            (
                "How remaining calculation work was stopped: "
                f"{plain_termination_actions(termination_actions)}"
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


def failure_evidence_report(
    *,
    active_phase: str,
    elapsed_seconds: float,
    current_sample: TreeSample,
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
            f"Working on when stopped: {phase_display_name(active_phase)}",
            f"Whole command time: {elapsed_seconds:.3f} s",
            (
                "Latest sampled summed process-tree RSS: "
                f"{current_sample.rss_bytes} bytes"
            ),
            ("Highest sampled summed process-tree RSS: " f"{peak_memory_bytes} bytes"),
            (
                "Calculation processes running when stopped: "
                f"{current_sample.process_count}"
            ),
            ("Most calculation processes running at once: " f"{peak_process_count}"),
            f"Calculation process: {exit_state(worker_exit_code)}",
            (
                "How remaining calculation work was stopped: "
                f"{plain_termination_actions(termination_actions)}"
            ),
            f"Captured calculation-process messages: {captured_errors}",
            "",
            "RESOURCES BY STEP",
            "─────────────────",
            *observations,
            "",
        )
    )


def plain_protocol_issue(message: str) -> str:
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


def malformed_run(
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
            f"Explanation: {plain_protocol_issue(message)}\n"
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
