"""Own the private bounded wire contract for the profiler worker.

The same-version parent and worker exchange length-prefixed JSON frames through
one inherited binary pipe. This module owns the recognized frame and payload
types, bounded encoder/decoder, and flush-safe writer; it intentionally exposes
no public compatibility promise outside the installed profiler command.
"""

from __future__ import annotations

import json
import struct
import threading
from enum import Enum, IntEnum
from typing import Any, BinaryIO

PROTOCOL_VERSION = 6
PROTOCOL_FD_ENV = "HSM_PROFILER_PROTOCOL_FD"
FRAME_MAGIC = b"HSMW"
MAX_CONFIG_PAYLOAD_BYTES = 64 * 1024
MAX_DECODED_PAYLOAD_BYTES = 32 * 1024**2

_FRAME_HEADER = struct.Struct("!4sBBI")
FRAME_HEADER_BYTES = _FRAME_HEADER.size
MAX_FRAME_BYTES = FRAME_HEADER_BYTES + MAX_DECODED_PAYLOAD_BYTES


class ProtocolFrameKind(IntEnum):
    """Recognized same-version frame kinds."""

    PHASE = 1
    TERMINAL = 2
    TIMED_TURN = 3


class BoundaryCataloguePhase(Enum):
    """A machine-readable Boundary Catalogue Inspection progress phase."""

    STARTUP = "startup"
    PREPARATION = "preparation"
    LOWERING = "lowering"
    COMPILATION = "compilation"
    EXECUTION = "execution"
    BOUNDARY_ADVANCEMENT = "boundary_advancement"
    TARGET_DISPATCH = "target_dispatch"
    TARGET_SYNCHRONIZATION = "target_synchronization"
    REPORT_MATERIALIZATION = "report_materialization"


class ProfilerWorkload(Enum):
    """Closed workload discriminator for private protocol validation."""

    BOUNDARY_CATALOGUE_INSPECTION = "boundary_catalogue_inspection"
    SELECTED_ROLLOUT_TIMING = "selected_rollout_timing"


ProfileWorkerPhase = BoundaryCataloguePhase
BOUNDARY_CATALOGUE_PHASES = tuple(
    phase for phase in BoundaryCataloguePhase if phase is not BoundaryCataloguePhase.EXECUTION
)
SELECTED_ROLLOUT_TIMING_PHASES = tuple(BoundaryCataloguePhase)[:5]


class ProfileWorkerFailureKind(Enum):
    """A terminal failure category understood by the parent command."""

    HSM_EVALUATION = "hsm_evaluation"
    RUN_FAILURE = "run_failure"
    UNEXPECTED_EXCEPTION = "unexpected_exception"
    UNEXPECTED_EXIT = "unexpected_exit"
    MALFORMED_PROTOCOL = "malformed_protocol"
    RESOURCE_LIMIT = "resource_limit"


def encode_frame(kind: ProtocolFrameKind, payload: dict[str, Any]) -> bytes:
    """Encode one bounded protocol frame for the worker-owned pipe.

    Args:
        kind: Recognized frame kind for the payload.
        payload: JSON-compatible same-version message fields.

    Returns:
        A complete header and UTF-8 JSON payload ready for one pipe write.

    Raises:
        TypeError: If the payload is not JSON serializable.
        ValueError: If the encoded payload exceeds the protocol bound.
    """

    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if len(encoded) > MAX_DECODED_PAYLOAD_BYTES:
        raise ValueError("profiler protocol payload exceeds its size bound")
    return (
        _FRAME_HEADER.pack(
            FRAME_MAGIC,
            PROTOCOL_VERSION,
            int(kind),
            len(encoded),
        )
        + encoded
    )


def decode_header(header: bytes) -> tuple[ProtocolFrameKind, int]:
    """Recognize one fixed frame header without materializing its payload.

    Args:
        header: Exactly one fixed-width frame header.

    Returns:
        The recognized frame kind and bounded payload byte count.

    Raises:
        ValueError: If the header is incomplete, unknown, or oversized.
    """

    if len(header) != FRAME_HEADER_BYTES:
        raise ValueError("profiler protocol frame header is incomplete")
    magic, version, raw_kind, payload_bytes = _FRAME_HEADER.unpack(header)
    if magic != FRAME_MAGIC or version != PROTOCOL_VERSION:
        raise ValueError("profiler protocol framing is not recognized")
    try:
        kind = ProtocolFrameKind(raw_kind)
    except ValueError as error:
        raise ValueError("profiler protocol message kind is not recognized") from error
    if FRAME_HEADER_BYTES + payload_bytes > MAX_FRAME_BYTES:
        raise ValueError("profiler protocol frame exceeds its size bound")
    if payload_bytes > MAX_DECODED_PAYLOAD_BYTES:
        raise ValueError("profiler protocol payload exceeds its size bound")
    return kind, payload_bytes


def decode_payload(payload: bytes | bytearray) -> dict[str, Any]:
    """Decode one bounded JSON object without validating report semantics.

    Args:
        payload: Payload bytes whose size was already accepted by
            ``decode_header``.

    Returns:
        The top-level same-version protocol mapping.

    Raises:
        ValueError: If the bytes are not a structurally decodable JSON object.
    """

    try:
        message = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise ValueError("worker emitted malformed JSON") from error
    if not isinstance(message, dict):
        raise ValueError("worker emitted a malformed protocol payload")
    return message


class ProtocolWriter:
    """Write flush-safe frames to one caller-owned worker protocol pipe.

    The writer never closes the binary stream. Its caller owns stream lifetime
    and ensures that exactly one of ``success`` or ``failure`` terminates the
    phase sequence before the operating-system process exit.
    """

    def __init__(self, stream: BinaryIO) -> None:
        """Bind the writer to a caller-owned binary stream without closing it."""

        self._stream = stream
        self._lock = threading.Lock()

    def _write(
        self,
        kind: ProtocolFrameKind,
        payload: dict[str, Any],
    ) -> None:
        """Write and flush one complete bounded frame."""

        with self._lock:
            encoded = encode_frame(kind, payload)
            self._stream.write(encoded)
            self._stream.flush()

    def phase(self, phase: BoundaryCataloguePhase) -> None:
        """Publish one monotonic worker phase."""

        self._write(ProtocolFrameKind.PHASE, {"phase": phase.value})

    def timed_turn_start(self, turn: int) -> None:
        """Publish the bounded start of one zero-based Timed Turn."""

        self._write(
            ProtocolFrameKind.TIMED_TURN,
            {"event": "start", "turn": turn},
        )

    def timed_turn_complete(self, turn: int, duration_ns: int) -> None:
        """Publish the exact completion of one zero-based Timed Turn."""

        self._write(
            ProtocolFrameKind.TIMED_TURN,
            {"event": "complete", "turn": turn, "duration_ns": duration_ns},
        )

    def success(self, **payload: Any) -> None:
        """Publish the worker's sole successful terminal envelope."""

        self._write(
            ProtocolFrameKind.TERMINAL,
            {"outcome": "success", **payload},
        )

    def failure(self, **payload: Any) -> None:
        """Publish the worker's sole failed terminal envelope."""

        self._write(
            ProtocolFrameKind.TERMINAL,
            {"outcome": "failure", **payload},
        )
