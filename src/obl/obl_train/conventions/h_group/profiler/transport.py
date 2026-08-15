"""Read and validate the bounded private worker transport."""

from __future__ import annotations

import os
import queue
import threading
from dataclasses import dataclass, field
from typing import Any, BinaryIO

from .protocol import (
    FRAME_HEADER_BYTES,
    ProfileWorkerFailureKind,
    ProfileWorkerPhase,
    ProtocolFrameKind,
    decode_header,
    decode_payload,
)


class ProtocolError(ValueError):
    """A worker frame violated the private same-version protocol."""


@dataclass
class ProtocolState:
    """Failure-atomic reduction of one bounded worker message stream."""

    phases: list[ProfileWorkerPhase] = field(default_factory=list)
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
) -> None:
    """Incrementally decode bounded frames outside the sampling loop."""

    try:
        while True:
            first = stream.read(1)
            if not first:
                break
            header = first + bytes(_read_exact(stream, FRAME_HEADER_BYTES - 1))
            kind, payload_bytes = decode_header(header)
            payload = _read_exact(stream, payload_bytes)
            if not _queue_event(messages, stop, ("frame", (kind, payload))):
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
    phase_order = tuple(ProfileWorkerPhase)
    if state.phases and phase_order.index(phase) <= phase_order.index(state.phases[-1]):
        raise ProtocolError("worker phases are out of order")
    state.phases.append(phase)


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
        if tuple(state.phases) != tuple(ProfileWorkerPhase):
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
    if frame_kind is ProtocolFrameKind.TERMINAL:
        _apply_terminal(message, state)
        return
    raise ProtocolError("worker emitted an unknown message kind")
