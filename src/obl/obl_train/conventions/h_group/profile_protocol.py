"""Private bounded wire contract for the HSM profiler worker boundary."""

from __future__ import annotations

import json
import struct
from enum import IntEnum
from typing import Any

PROTOCOL_VERSION = 4
PROTOCOL_FD_ENV = "HSM_PROFILER_PROTOCOL_FD"
FRAME_MAGIC = b"HSMW"
MAX_DECODED_PAYLOAD_BYTES = 32 * 1024**2

_FRAME_HEADER = struct.Struct("!4sBBI")
FRAME_HEADER_BYTES = _FRAME_HEADER.size
MAX_FRAME_BYTES = FRAME_HEADER_BYTES + MAX_DECODED_PAYLOAD_BYTES


class ProtocolFrameKind(IntEnum):
    """Recognized same-version frame kinds."""

    PHASE = 1
    TERMINAL = 2


def encode_frame(kind: ProtocolFrameKind, payload: dict[str, Any]) -> bytes:
    """Encode one bounded protocol frame for the worker-owned pipe."""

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
    """Recognize one fixed frame header without materializing its payload."""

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
