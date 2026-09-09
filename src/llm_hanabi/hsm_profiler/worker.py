"""Independent socket worker with one forward calculation owner."""

import json
import os
from pathlib import Path
import socketserver
import tempfile
import threading
import traceback
from typing import Any

from .configuration import ProfilerConfig


class _History:
    """Coordinate compatible full-prefix requests and completed host reports."""

    def __init__(self, config: ProfilerConfig) -> None:
        """Create empty request coordination without importing computation code."""
        self.config = config
        self.condition = threading.Condition()
        self.target: tuple[int, ...] = ()
        self.reports: dict[int, dict[str, Any]] = {}
        self.error: Exception | None = None
        self.closed = False

    def request(self, config: ProfilerConfig) -> dict[str, Any]:
        """Await one matching report while the calculation owner advances."""
        identity = (config.num_players, config.seed, config.game_index)
        expected = (self.config.num_players, self.config.seed, self.config.game_index)
        if identity != expected:
            raise ValueError("requested game seed or topology differs from this worker")
        actions = tuple(config.preset_actions)
        if not config.inspect_boundary or config.turn != len(actions):
            raise ValueError(
                "boundary requests require --turn to equal the action count"
            )
        with self.condition:
            shared = min(len(actions), len(self.target))
            if actions[:shared] != self.target[:shared]:
                raise ValueError("requested actions diverge from this worker's history")
            if len(actions) > len(self.target):
                self.target = actions
                self.condition.notify_all()
            self.condition.wait_for(
                lambda: config.turn in self.reports or self.error or self.closed
            )
            if config.turn in self.reports:
                return self.reports[config.turn]
            if self.error is not None:
                raise self.error
            raise ConnectionError(
                "profiler worker stopped before completing the report"
            )

    def publish(self, result: dict[str, Any]) -> None:
        """Publish one immutable host snapshot and wake its waiting commands."""
        boundary = result["document"]["result"]["turn"]
        with self.condition:
            self.reports[boundary] = result
            self.condition.notify_all()
        print(f"Profiler boundary {boundary} ready.", flush=True)

    def calculate(self) -> None:
        """Warm once and inspect every requested boundary in one forward traversal."""
        from obl.obl_train.conventions.h_group.profiler.presentation import (
            boundary_result,
        )
        from obl.obl_train.conventions.h_group.profiler.runtime import BoundaryRuntime

        print("Initializing and compiling profiler operations...", flush=True)
        runtime = BoundaryRuntime(self.config)
        runtime.warmup()
        self.publish(boundary_result(runtime.inspect()))
        while True:
            with self.condition:
                self.condition.wait_for(
                    lambda: self.closed
                    or len(self.target) > len(runtime.played_actions)
                )
                if self.closed:
                    return
                action = self.target[len(runtime.played_actions)]
            runtime.advance(action)
            self.publish(boundary_result(runtime.inspect()))

    def close(self, error: Exception | None = None) -> None:
        """Release pending commands when the ordinary worker process stops."""
        with self.condition:
            self.error = error
            self.closed = True
            self.condition.notify_all()


class _RequestHandler(socketserver.StreamRequestHandler):
    """Serve one ordinary boundary command over its connected socket."""

    def handle(self) -> None:
        """Read a full prefix and return the report or ordinary exception text."""
        try:
            request = json.loads(self.rfile.readline())
            config = ProfilerConfig(**request)
            result = self.server.history.request(config)
        except Exception as error:
            traceback.print_exc()
            result = {"error": f"{type(error).__name__}: {error}"}
        try:
            self.wfile.write(json.dumps(result).encode() + b"\n")
        except (BrokenPipeError, ConnectionResetError):
            # A terminal command can exit without cancelling shared calculation.
            pass


class _WorkerServer(socketserver.ThreadingUnixStreamServer):
    """Accept independent clients while one thread advances the forward runtime."""

    daemon_threads = True
    request_queue_size = 128

    def __init__(self, config: ProfilerConfig) -> None:
        """Bind and listen before starting any JAX initialization."""
        self.history = _History(config)
        descriptor, staging = tempfile.mkstemp(
            prefix="", dir=Path(config.socket).parent
        )
        os.close(descriptor)
        Path(staging).unlink()
        super().__init__(staging, _RequestHandler, bind_and_activate=False)
        try:
            self.server_bind()
            self.server_activate()
            os.chmod(staging, 0o600)
            # A hard link publishes atomically without replacing an existing worker.
            os.link(staging, config.socket)
        except BaseException:
            self.server_close()
            raise
        finally:
            Path(staging).unlink(missing_ok=True)

    def calculate(self) -> None:
        """Let computation failures terminate the worker with ordinary output."""
        try:
            self.history.calculate()
        except Exception as error:
            traceback.print_exc()
            self.history.close(error)
            self.shutdown()


def serve(config: ProfilerConfig) -> int:
    """Run one independent worker until interrupted or computation fails."""
    with _WorkerServer(config) as server:
        print(f"Profiler worker listening on {config.socket}", flush=True)
        calculation = threading.Thread(target=server.calculate, daemon=True)
        calculation.start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            error = server.history.error
            server.history.close(error)
            Path(config.socket).unlink(missing_ok=True)
    return 1 if error is not None else 0
