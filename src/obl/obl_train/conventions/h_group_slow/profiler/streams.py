"""Drain worker output while retaining only fixed byte prefixes."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import BinaryIO

from .resources import DEFAULT_STREAM_CAPTURE_LIMIT_BYTES


@dataclass
class BoundedStreamCapture:
    """Count a complete stream while retaining at most one bounded prefix."""

    limit_bytes: int = DEFAULT_STREAM_CAPTURE_LIMIT_BYTES
    retained: bytearray = field(default_factory=bytearray)
    total_bytes: int = 0
    exceeded: threading.Event = field(default_factory=threading.Event)

    def append(self, chunk: bytes) -> None:
        self.total_bytes += len(chunk)
        remaining = self.limit_bytes - len(self.retained)
        if remaining > 0:
            self.retained.extend(chunk[:remaining])
        if self.total_bytes > self.limit_bytes:
            self.exceeded.set()

    def text(self) -> str:
        return self.retained.decode("utf-8", errors="replace")


def drain_worker_stream(stream: BinaryIO, capture: BoundedStreamCapture) -> None:
    """Continuously consume a pipe without retaining its unbounded suffix."""

    try:
        while chunk := stream.read(64 * 1024):
            capture.append(chunk)
    except OSError:
        pass
