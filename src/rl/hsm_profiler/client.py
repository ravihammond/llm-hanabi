"""Ordinary boundary and reset requests over a session-owned local socket."""

import json
import os
import socket
from dataclasses import asdict
from time import monotonic, sleep
from typing import Any

from .configuration import ProfilerConfig

SOCKET_ENVIRONMENT = "HSM_PROFILER_SOCKET"
ATTEMPT_ENVIRONMENT = "HSM_PROFILER_ATTEMPT"


def _connect(connection: socket.socket, address: str) -> None:
    """Allow initial shell scheduling before the worker creates its socket.

    Args:
        connection: Unconnected local stream socket.
        address: Worker socket published after it begins listening.
    """
    # Shell scheduling can briefly precede the worker's atomic socket publication.
    deadline = monotonic() + 10.0
    while True:
        try:
            connection.connect(address)
            return
        except FileNotFoundError:
            if monotonic() >= deadline:
                raise
            sleep(0.01)


def _request(
    address: str, payload: dict[str, Any], *, timeout: float | None = None
) -> dict[str, Any]:
    """Exchange one ordinary request without loading computation dependencies.

    Args:
        address: Session-owned local worker socket.
        payload: Boundary configuration or explicit reset request.
        timeout: Optional response deadline; ordinary reports remain unbounded.

    Returns:
        The worker's unchanged response envelope.

    Raises:
        ConnectionError: The worker closes without returning a response.
        RuntimeError: The worker reports an ordinary request failure.
        OSError: The socket cannot be connected or used.
    """
    # Both request kinds share framing and error propagation over one connection.
    with socket.socket(socket.AF_UNIX) as connection:
        connection.settimeout(timeout)
        _connect(connection, address)
        with connection.makefile("rwb") as stream:
            stream.write(json.dumps(payload).encode() + b"\n")
            stream.flush()
            line = stream.readline()
    if not line:
        raise ConnectionError(
            "profiler worker closed the connection without a response"
        )
    result = json.loads(line)
    if not isinstance(result, dict):
        raise RuntimeError("profiler worker returned an invalid response")
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


def request_report(
    config: ProfilerConfig, address: str, *, attempt_id: str | None = None
) -> dict[str, Any]:
    """Request a complete prefix for the current attempt without computation.

    Args:
        config: Ordinary requested boundary configuration.
        address: Session-owned local worker socket.
        attempt_id: Frozen attempt identity, defaulting to the shell environment.

    Returns:
        The existing report envelope without modifying its canonical document.
    """
    # Standalone callers retain their raw configuration protocol when unscoped.
    request = {**asdict(config), "json_output": None}
    attempt_id = (
        attempt_id if attempt_id is not None else os.environ.get(ATTEMPT_ENVIRONMENT)
    )
    if attempt_id is not None:
        request["attempt_id"] = attempt_id
    return _request(address, request)


def request_reset(
    address: str, *, attempt_id: str, game_seed: int, num_players: int
) -> dict[str, Any]:
    """Queue a new game on the retained worker and await only acknowledgement.

    Args:
        address: Existing session-owned worker socket.
        attempt_id: New game-attempt identity shared with boundary clients.
        game_seed: Public seed for the replacement game.
        num_players: Existing worker topology, which must remain unchanged.

    Returns:
        Immediate acknowledgement after the reset is accepted for calculation.

    Raises:
        RuntimeError: The response does not confirm this exact reset request.
    """
    # The calculation owner applies reset later; socket acknowledgement stays quick.
    result = _request(
        address,
        {
            "operation": "reset",
            "attempt_id": attempt_id,
            "game_seed": game_seed,
            "num_players": num_players,
        },
        timeout=5.0,
    )
    if (
        result.get("operation") != "reset"
        or result.get("attempt_id") != attempt_id
        or result.get("accepted") is not True
    ):
        raise RuntimeError("profiler worker did not acknowledge this reset attempt")
    return result
