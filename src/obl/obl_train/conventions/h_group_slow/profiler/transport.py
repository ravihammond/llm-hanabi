"""Read and validate the bounded private worker transport."""

from __future__ import annotations

import os
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Callable

from .protocol import (
    BOUNDARY_CATALOGUE_PHASES,
    FRAME_HEADER_BYTES,
    ProfilerWorkload,
    ProfileWorkerFailureKind,
    ProfileWorkerPhase,
    ProtocolFrameKind,
    SELECTED_ROLLOUT_TIMING_PHASES,
    decode_header,
    decode_payload,
)


class ProtocolError(ValueError):
    """A worker frame violated the private same-version protocol."""


@dataclass
class ProtocolState:
    """Failure-atomic reduction of one bounded worker message stream.

    Attributes:
        workload: Closed workload whose protocol vocabulary is accepted.
        phases: Validated lifecycle phases in receipt order.
        timed_turns: Completed ``(turn, duration_ns)`` pairs in receipt order.
        open_timed_turn: Started Timed Turn awaiting its matching completion.
        terminal_received: Whether the one terminal frame has been received.
        failure_kind: Validated worker failure category, if reported.
        host_result: Complete successful worker payload, if reported.
        host_failure: Complete failed worker payload, if reported.
    """

    workload: ProfilerWorkload
    phases: list[ProfileWorkerPhase] = field(default_factory=list)
    timed_turns: list[tuple[int, int]] = field(default_factory=list)
    open_timed_turn: int | None = None
    terminal_received: bool = False
    failure_kind: ProfileWorkerFailureKind | None = None
    host_result: dict[str, Any] | None = None
    host_failure: dict[str, Any] | None = None


def active_phase(state: ProtocolState) -> ProfileWorkerPhase:
    """Return the currently observed worker lifecycle phase."""

    return state.phases[-1] if state.phases else ProfileWorkerPhase.STARTUP


def close_descriptors(*descriptors: int) -> None:
    """Close owned descriptors while preserving the primary outcome."""

    for descriptor in descriptors:
        try:
            os.close(descriptor)
        except OSError:
            pass


def _read_exact(stream: BinaryIO, size: int) -> bytearray:
    payload = bytearray(size)
    view = memoryview(payload)
    offset = 0
    while offset < size:
        received = stream.readinto(view[offset:])
        if not received:
            raise ProtocolError("worker closed in the middle of a protocol frame")
        offset += received
    return payload


def _queue_event(
    messages: queue.Queue[tuple[str, Any]],
    stop: threading.Event,
    event: tuple[str, Any],
) -> bool:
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
    *,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Incrementally decode bounded frames outside the sampling loop.

    Args:
        stream: Worker protocol stream read through complete bounded frames.
        messages: Bounded supervisor queue receiving decoded frame envelopes.
        stop: Signal that abandons queue delivery during supervisor shutdown.
        clock: Monotonic supervisor clock sampled immediately after each complete
            frame read. Its receipt time is presentation-only and never replaces
            authoritative worker timing.
    """

    try:
        while True:
            first = stream.read(1)
            if not first:
                break
            header = first + bytes(_read_exact(stream, FRAME_HEADER_BYTES - 1))
            kind, payload_bytes = decode_header(header)
            payload = _read_exact(stream, payload_bytes)
            received_at = clock()
            if not _queue_event(
                messages,
                stop,
                ("frame", (kind, payload, received_at)),
            ):
                return
    except (OSError, ValueError) as error:
        _queue_event(messages, stop, ("error", str(error)))
    finally:
        _queue_event(messages, stop, ("eof", None))


def read_message(payload: bytes | bytearray) -> dict[str, Any]:
    """Decode one already-bounded JSON object."""

    try:
        return decode_payload(payload)
    except ValueError as error:
        raise ProtocolError(str(error)) from error


def _apply_phase(message: dict[str, Any], state: ProtocolState) -> None:
    if state.terminal_received:
        raise ProtocolError("worker emitted a phase after completion")
    try:
        phase = ProfileWorkerPhase(message.get("phase"))
    except (TypeError, ValueError) as error:
        raise ProtocolError("worker emitted an unknown phase") from error
    phase_order = (
        SELECTED_ROLLOUT_TIMING_PHASES
        if state.workload is ProfilerWorkload.SELECTED_ROLLOUT_TIMING
        else BOUNDARY_CATALOGUE_PHASES
    )
    if phase not in phase_order:
        raise ProtocolError("worker phase is not legal for this profiler workload")
    if state.phases and phase_order.index(phase) <= phase_order.index(state.phases[-1]):
        raise ProtocolError("worker phases are out of order")
    state.phases.append(phase)


def _timed_turn_value(message: dict[str, Any]) -> int:
    """Return one bounded non-Boolean Timed Turn coordinate."""

    turn = message.get("turn")
    if type(turn) is not int:
        raise ProtocolError("Timed Turn must be a non-Boolean integer")
    if not 0 <= turn <= 71:
        raise ProtocolError("Timed Turn must be in the range 0 through 71")
    return turn


def _apply_timed_turn(message: dict[str, Any], state: ProtocolState) -> None:
    """Validate one exact start or completion in the paired timing stream."""

    if state.terminal_received:
        raise ProtocolError("worker emitted a Timed Turn after completion")
    if state.workload is ProfilerWorkload.BOUNDARY_CATALOGUE_INSPECTION:
        raise ProtocolError("Boundary Catalogue Inspection emitted a Timed Turn")
    event = message.get("event")
    turn = _timed_turn_value(message)
    if event == "start":
        if set(message) != {"event", "turn"}:
            raise ProtocolError("Timed Turn start payload is malformed")
        if state.open_timed_turn is not None:
            raise ProtocolError("Timed Turn start overlaps an open Turn")
        if turn != len(state.timed_turns):
            raise ProtocolError("Timed Turn start is not zero-based and contiguous")
        state.open_timed_turn = turn
        return
    if event == "complete":
        if set(message) != {"event", "turn", "duration_ns"}:
            raise ProtocolError("Timed Turn completion payload is malformed")
        if state.open_timed_turn is None:
            raise ProtocolError("Timed Turn completion has no open Turn")
        if turn != state.open_timed_turn:
            raise ProtocolError("Timed Turn completion does not match the open Turn")
        duration_ns = message.get("duration_ns")
        if type(duration_ns) is not int:
            raise ProtocolError("Timed Turn duration must be a non-Boolean integer")
        if duration_ns < 0:
            raise ProtocolError("Timed Turn duration must be nonnegative")
        state.timed_turns.append((turn, duration_ns))
        state.open_timed_turn = None
        return
    raise ProtocolError("Timed Turn event is not recognized")


def _apply_terminal(message: dict[str, Any], state: ProtocolState) -> None:
    if state.terminal_received:
        raise ProtocolError("worker repeated its terminal result")
    if {"report", "structured_result"} & set(message):
        raise ProtocolError("worker terminal contains displaced presentations")
    outcome = message.get("outcome")
    if outcome == "success":
        host_result = message.get("host_result")
        if not isinstance(host_result, dict):
            raise ProtocolError("worker host result is malformed")
        if state.open_timed_turn is not None:
            raise ProtocolError("worker succeeded with an open Timed Turn")
        expected_phases = BOUNDARY_CATALOGUE_PHASES
        if state.workload is ProfilerWorkload.SELECTED_ROLLOUT_TIMING:
            expected_phases = SELECTED_ROLLOUT_TIMING_PHASES
        if tuple(state.phases) != expected_phases:
            raise ProtocolError("worker result omitted the complete phase sequence")
        state.host_result = host_result
    elif outcome == "failure":
        try:
            failure_kind = ProfileWorkerFailureKind(message.get("failure_type"))
        except (TypeError, ValueError) as error:
            raise ProtocolError("worker emitted an unknown failure type") from error
        host_failure = message.get("host_failure", {})
        if not isinstance(host_failure, dict):
            raise ProtocolError("worker failure facts are malformed")
        if "host_result" in message:
            raise ProtocolError("worker failure mixed a success result")
        state.failure_kind = failure_kind
        state.host_failure = host_failure
    else:
        raise ProtocolError("worker terminal outcome is not recognized")
    state.terminal_received = True


def apply_message(
    frame_kind: ProtocolFrameKind,
    message: dict[str, Any],
    state: ProtocolState,
) -> None:
    """Apply transport truth without interpreting semantic report facts."""

    if frame_kind is ProtocolFrameKind.PHASE:
        _apply_phase(message, state)
        return
    if frame_kind is ProtocolFrameKind.TIMED_TURN:
        _apply_timed_turn(message, state)
        return
    if frame_kind is ProtocolFrameKind.TERMINAL:
        _apply_terminal(message, state)
        return
    raise ProtocolError("worker emitted an unknown message kind")
