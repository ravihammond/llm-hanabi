"""Validate worker protocol frames and apply terminal messages."""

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
    ProfileSupervisorEvidence,
    ProfilePhaseObservation,
    PhaseObservation,
    TreeSample,
    ProtocolError,
    ProtocolState,
    active_phase,
    public_phase_observations,
    resource_phase,
)


def terminal_mapping(message: dict[str, Any], name: str) -> dict[str, Any]:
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
        ProtocolError: If the failure shape is ambiguous or publishes beliefs
            or classifications that are unavailable on failed profiling.
    """

    structured_result = message.get("structured_result", {})
    if not isinstance(structured_result, dict):
        raise ProtocolError("worker structured result is malformed")
    if not structured_result:
        return {}
    outcome = structured_result.get("outcome")
    if not isinstance(outcome, dict) or outcome.get("kind") != "failure":
        raise ProtocolError("worker failure outcome is malformed")
    if {"beliefs", "classifications"} & set(outcome):
        raise ProtocolError("worker failure published unavailable results")
    return structured_result


def read_message(payload: bytes | bytearray) -> dict[str, Any]:
    """Decode one bounded JSON object or report malformed structure.

    Raises:
        ProtocolError: If the bounded payload is not a JSON object.
    """

    try:
        return decode_payload(payload)
    except ValueError as error:
        raise ProtocolError(str(error)) from error


def close_descriptors(*descriptors: int) -> None:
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
        ProtocolError: If the worker closes the pipe before ``size`` bytes.
    """

    payload = bytearray(size)
    view = memoryview(payload)
    offset = 0
    while offset < size:
        received = stream.readinto(view[offset:])
        if not received:
            raise ProtocolError("worker closed in the middle of a protocol frame")
        offset += received
    return payload


def queue_protocol_event(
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


def read_protocol(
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
                raise ProtocolError(str(error)) from error
            payload = _read_exact(stream, payload_bytes)
            if not queue_protocol_event(
                messages,
                stop,
                ("frame", (kind, payload)),
            ):
                return
    except (OSError, ValueError) as error:
        queue_protocol_event(messages, stop, ("error", str(error)))
    finally:
        queue_protocol_event(messages, stop, ("eof", None))


def process_tree_sample(worker_pid: int) -> TreeSample:
    """Return one race-safe RSS sample for the worker and descendants."""

    try:
        root = psutil.Process(worker_pid)
        candidates = (root, *root.children(recursive=True))
    except psutil.Error:
        return TreeSample(rss_bytes=0, process_count=0, processes=())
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
    return TreeSample(
        rss_bytes=rss_bytes,
        process_count=len(processes),
        processes=tuple(processes),
    )


def apply_message(
    frame_kind: ProtocolFrameKind,
    message: dict[str, Any],
    state: ProtocolState,
) -> str | None:
    """Apply one protocol message to the parent-owned terminal state.

    The function mutates ``state`` only in protocol order: phases precede the
    sole terminal envelope. It deliberately checks transport discriminators and
    privacy, not the recursively nested command report semantics.

    Raises:
        ProtocolError: If the message violates ordering, required terminal
            presence, recognized discriminators, or failure privacy.
    """

    if frame_kind is ProtocolFrameKind.PHASE:
        if state.terminal_received:
            raise ProtocolError("worker emitted a phase after completion")
        try:
            phase = ProfileWorkerPhase(message.get("phase"))
        except ValueError as error:
            raise ProtocolError("worker emitted an unknown phase") from error
        # Declaration order defines the protocol's monotonic phase order.
        phase_order = tuple(ProfileWorkerPhase)
        if state.phases and phase_order.index(phase) <= phase_order.index(
            state.phases[-1]
        ):
            raise ProtocolError("worker phases are out of order")
        state.phases.append(phase)
        return None
    if frame_kind is ProtocolFrameKind.TERMINAL:
        if state.terminal_received:
            raise ProtocolError("worker repeated its terminal result")
        state.terminal_received = True
        outcome = message.get("outcome")
        if outcome == "success":
            value = message.get("report")
            if not isinstance(value, str):
                raise ProtocolError("worker result report is not text")
            if tuple(state.phases) != tuple(ProfileWorkerPhase):
                raise ProtocolError(
                    "worker result omitted the complete unified phase sequence"
                )
            state.report = value
            state.timings = terminal_mapping(message, "timings")
            state.hsm_search_counters = terminal_mapping(
                message,
                "hsm_search_counters",
            )
            structured_result = message.get("structured_result", {})
            if not isinstance(structured_result, dict):
                raise ProtocolError("worker structured result is malformed")
            state.structured_result = structured_result
            return None
        if outcome == "failure":
            try:
                state.failure_kind = ProfileWorkerFailureKind(
                    message.get("failure_type")
                )
            except ValueError as error:
                raise ProtocolError("worker emitted an unknown failure type") from error
            value = message.get("report")
            if not isinstance(value, str):
                raise ProtocolError("worker failure report is not text")
            state.report = value
            state.timings = terminal_mapping(message, "timings")
            state.structured_result = _validated_failure_result(message)
            return None
        raise ProtocolError("worker terminal outcome is not recognized")
    raise ProtocolError("worker emitted an unknown message kind")
