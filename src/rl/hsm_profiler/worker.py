"""Independent socket worker with one forward calculation owner."""

from dataclasses import replace
import json
import os
from pathlib import Path
import socketserver
import tempfile
import threading
import traceback
from typing import Any

from rl.game_seed_contract import MAX_GAME_SEED, MIN_GAME_SEED

from .client import ATTEMPT_ENVIRONMENT
from .configuration import ProfilerConfig
from .startup import WorkerStartup


class _History:
    """Coordinate attempts while one calculation thread owns the retained runtime."""

    def __init__(self, config: ProfilerConfig) -> None:
        """Create coordination state without importing computation code.

        Args:
            config: Initial worker game and fixed player topology.
        """
        # An unscoped standalone worker keeps the original raw request protocol.
        self.config = config
        self.attempt_id = os.environ.get(ATTEMPT_ENVIRONMENT)
        self.generation = 0
        self.condition = threading.Condition()
        self.target: tuple[int, ...] = ()
        self.reports: dict[int, dict[str, Any]] = {}
        self.error: Exception | None = None
        self.closed = False
        self.startup = WorkerStartup()

    def reset(self, *, attempt_id: str, game_seed: int, num_players: int) -> dict:
        """Accept the latest replacement immediately without running computation.

        Args:
            attempt_id: Nonempty identity for the replacement game attempt.
            game_seed: Public unsigned 32-bit seed for its fresh game state.
            num_players: The unchanged worker topology.

        Returns:
            Acknowledgement that the calculation owner will apply this reset.

        Raises:
            ValueError: Identity, seed, topology, or repeated configuration differs.
            ConnectionError: This worker has already stopped.
        """
        # Validate everything before invalidating any current report or waiter.
        if not isinstance(attempt_id, str) or not attempt_id.strip():
            raise ValueError("reset requires a nonempty attempt identity")
        if (
            type(game_seed) is not int
            or not MIN_GAME_SEED <= game_seed <= MAX_GAME_SEED
        ):
            raise ValueError("Game Seed must be an unsigned 32-bit integer")
        with self.condition:
            if self.closed:
                raise ConnectionError("profiler worker has stopped")
            if type(num_players) is not int or num_players != self.config.num_players:
                raise ValueError("reset topology differs from this worker")
            if attempt_id == self.attempt_id:
                if game_seed != self.config.seed + self.config.game_index:
                    raise ValueError(
                        "reset attempt already belongs to another game seed"
                    )
            else:
                self.attempt_id = attempt_id
                self.generation += 1
                self.config = replace(
                    self.config, seed=game_seed, game_index=0, turn=0, preset_actions=()
                )
                self.target = ()
                self.reports.clear()
                self.condition.notify_all()
        return {"operation": "reset", "attempt_id": attempt_id, "accepted": True}

    def _validate_request(
        self, config: ProfilerConfig, attempt_id: str | None
    ) -> tuple:
        """Validate one request under the same lock that accepts replacements.

        Args:
            config: Requested original-game coordinates and complete action prefix.
            attempt_id: Optional legacy identity or exact active attempt.

        Returns:
            The validated immutable requested action prefix.

        Raises:
            ValueError: The attempt, game, boundary, or prefix does not match.
        """
        # Attempt validation precedes report lookup so old same-turn clients fail.
        if attempt_id != self.attempt_id:
            raise ValueError(
                "requested attempt differs from this worker's active attempt"
            )
        identity = (config.num_players, config.seed, config.game_index)
        expected = (self.config.num_players, self.config.seed, self.config.game_index)
        if identity != expected:
            raise ValueError("requested game seed or topology differs from this worker")
        actions = tuple(config.preset_actions)
        if not config.inspect_boundary or config.turn != len(actions):
            raise ValueError(
                "boundary requests require --turn to equal the action count"
            )
        shared = min(len(actions), len(self.target))
        if actions[:shared] != self.target[:shared]:
            raise ValueError("requested actions diverge from this worker's history")
        return actions

    def request(self, config: ProfilerConfig, *, attempt_id: str | None = None) -> dict:
        """Await one report while rejecting any reset that supersedes the request.

        Args:
            config: Compatible boundary coordinates and complete action prefix.
            attempt_id: Exact active identity, or None for an initial standalone game.

        Returns:
            The unchanged complete host report for this attempt and turn.

        Raises:
            ValueError: Validation fails or a newer reset supersedes this request.
            ConnectionError: The worker stops before completing the report.
        """
        # Capture generation as well as identity, so reusing an old ID cannot race.
        with self.condition:
            actions = self._validate_request(config, attempt_id)
            generation = self.generation
            if len(actions) > len(self.target):
                self.target = actions
                self.condition.notify_all()
            self.condition.wait_for(
                lambda: generation != self.generation
                or config.turn in self.reports
                or self.error
                or self.closed
            )
            if generation != self.generation:
                raise ValueError("requested attempt was superseded by a reset")
            if config.turn in self.reports:
                return self.reports[config.turn]
            if self.error is not None:
                raise self.error
            raise ConnectionError(
                "profiler worker stopped before completing the report"
            )

    def publish(self, result: dict, *, attempt_id: str | None, generation=None) -> None:
        """Publish only a result still belonging to the active attempt.

        Args:
            result: Immutable completed host snapshot.
            attempt_id: Identity captured before the calculation started.
            generation: Captured reset sequence, supplied by the calculation owner.
        """
        # Printing shares the reset lock, so old readiness cannot appear afterward.
        with self.condition:
            if self.closed or attempt_id != self.attempt_id:
                return
            if generation is not None and generation != self.generation:
                return
            boundary = result["document"]["result"]["turn"]
            self.reports[boundary] = result
            self.condition.notify_all()
            print(f"Profiler boundary {boundary} ready.", flush=True)

    def _next_operation(self, runtime, generation):
        """Wait for the latest reset or the next compatible forward action.

        Args:
            runtime: Retained runtime read only by its calculation owner.
            generation: Reset sequence currently installed in that runtime.

        Returns:
            Generation, attempt, seed, and action; None action denotes reset.
            Return None when the worker has closed.
        """
        # Resets take priority over every queued action from the previous game.
        with self.condition:
            self.condition.wait_for(
                lambda: self.closed
                or generation != self.generation
                or len(self.target) > len(runtime.played_actions)
            )
            if self.closed:
                return None
            action = (
                None
                if generation != self.generation
                else self.target[len(runtime.played_actions)]
            )
            return (
                self.generation,
                self.attempt_id,
                self.config.seed + self.config.game_index,
                action,
            )

    def calculate(self) -> None:
        """Warm once, then serialize reset, advancement, inspection, and publication.
        """
        # Capture startup ownership before a reset can replace the public config.
        with self.condition:
            config, attempt, generation = self.config, self.attempt_id, self.generation
        runtime, opening = self.startup.initialize(config)
        from rl.conventions.h_group.profiler.presentation import (
            boundary_result,
        )

        self.publish(opening, attempt_id=attempt, generation=generation)
        while True:
            operation = self._next_operation(runtime, generation)
            if operation is None:
                return
            generation, attempt, seed, action = operation
            try:
                if action is None:
                    runtime.reset(seed)
                else:
                    runtime.advance(action)
                result = boundary_result(runtime.inspect())
            except Exception:
                # A newer reset can recover partially advanced old game state.
                with self.condition:
                    if generation == self.generation:
                        raise
                continue
            self.publish(result, attempt_id=attempt, generation=generation)

    def close(self, error: Exception | None = None) -> None:
        """Release waiting requests and stop startup presentation.

        Args:
            error: Optional calculation failure reported to pending clients.
        """
        # No calculation waits after shutdown, including clients awaiting a reset.
        with self.condition:
            self.error = error
            self.closed = True
            self.condition.notify_all()
        self.startup.finish()


class _RequestHandler(socketserver.StreamRequestHandler):
    """Serve one ordinary boundary command over its connected socket."""

    def handle(self) -> None:
        """Read a full prefix and return the report or ordinary exception text.
        """
        # Both commands enter the same locked history before any runtime mutation.
        try:
            request = json.loads(self.rfile.readline())
            operation = request.pop("operation", "report")
            if operation == "reset":
                result = self.server.history.reset(**request)
            elif operation == "report":
                attempt = request.pop("attempt_id", None)
                config = ProfilerConfig(**request)
                result = self.server.history.request(config, attempt_id=attempt)
            else:
                raise ValueError(f"unknown profiler operation: {operation}")
        except Exception as error:
            # Rejected or superseded requests belong to their client terminal.
            # Calculation failures retain their traceback in the calculation owner.
            if not isinstance(error, ValueError):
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
        """Bind and listen before starting any JAX initialization.

        Args:
            config: Validated profiler configuration for this worker.
        """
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
        """Let computation failures terminate the worker with ordinary output.
        """

        # Keep calculation failure visible and close waiting worker requests on failure.
        try:
            self.history.calculate()
        except Exception as error:
            traceback.print_exc()
            self.history.close(error)
            self.shutdown()


def serve(config: ProfilerConfig) -> int:
    """Run one independent worker until interrupted or computation fails.

    Args:
        config: Validated profiler configuration for this worker.

    Returns:
        One when calculation failed; zero after shutdown without a calculation error.
    """

    # Bind the worker before starting calculation, then close it on every exit path.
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
