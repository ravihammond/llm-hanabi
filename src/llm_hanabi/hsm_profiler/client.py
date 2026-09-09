"""Ordinary boundary requests over a session-owned local socket."""

import json
import socket
import sys
from dataclasses import asdict
from time import monotonic, sleep
from typing import Any

from .configuration import ProfilerConfig

SOCKET_ENVIRONMENT = "HSM_PROFILER_SOCKET"


def _connect(connection: socket.socket, address: str) -> None:
    """Allow initial shell scheduling before the worker creates its socket."""
    deadline = monotonic() + 10.0
    while True:
        try:
            connection.connect(address)
            return
        except FileNotFoundError:
            if monotonic() >= deadline:
                raise
            sleep(0.01)


def request_report(config: ProfilerConfig, address: str) -> dict[str, Any]:
    """Request a complete prefix without importing or starting computation."""
    print(
        f"Waiting for profiler boundary {config.turn}...", file=sys.stderr, flush=True
    )
    request = {**asdict(config), "json_output": None}
    with socket.socket(socket.AF_UNIX) as connection:
        _connect(connection, address)
        with connection.makefile("rwb") as stream:
            stream.write(json.dumps(request).encode() + b"\n")
            stream.flush()
            line = stream.readline()
    if not line:
        raise ConnectionError("profiler worker closed the connection without a report")
    result = json.loads(line)
    if "error" in result:
        raise RuntimeError(result["error"])
    return result
