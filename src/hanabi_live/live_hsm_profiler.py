"""Launch installed HSM profiler processes for live Replay Boundaries."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, Protocol

from hanabi_live.config import ConfigError
from hanabi_live.action_codec import ActionCodec
from hanabi_live.profiler_report_bridge import ReportTarget, ProfilerReportBridge
from rl.hsm_profiler import client as profiler_client
from rl.hsm_profiler.configuration import parse_args

_LOGGER = logging.getLogger(__name__)


class ProfilerTerminal(Protocol):
    """Terminal operations needed by live profiler orchestration."""

    def reset_sessions(self, *, preserve_worker: bool = False) -> None:
        # The terminal owner implements replacement while preserving worker ownership when
        # requested.

        """Replace attempt terminals, optionally retaining the worker and socket.

        Args:
            preserve_worker: Whether the existing worker process remains alive.
        """

    @property
    def session_directory(self) -> Path:
        # The terminal owner supplies the directory used for its worker socket.

        """Return the private socket directory for the active Game Attempt.

        Returns:
            Private directory owned by the active terminal session.
        """

    def start_session(
        self,
        turn: int | Literal["worker"],
        command: tuple[str, ...],
        *,
        environment: dict[str, str] | None = None,
    ) -> None:
        # The terminal owner launches the supplied command with these session coordinates.

        """Start one persistent terminal session for a Replay Boundary.

        Args:
            turn: Replay Boundary number, or worker for the persistent calculation process.
            command: Ordered command arguments passed to the terminal process.
            environment: Optional environment overrides for this session.
        """

class LiveHsmProfiler:
    """Coordinate one installed HSM Profiler Run per live decision boundary."""

    def __init__(
        self,
        terminal: ProfilerTerminal,
        report_bridge: ProfilerReportBridge | None = None,
    ) -> None:
        """Attach profiler command orchestration to the terminal process owner.

        Args:
            terminal: Owner of boundary terminals and the persistent worker process.
            report_bridge: Optional consumer delivering completed reports into player notes.
        """

        # Start with no active worker or attempt, and retain the existing terminal and
        # delivery owners.
        self._terminal = terminal
        self._game_seed = 0
        self._num_players = 0
        self._deck_size = 50
        self._action_ids: list[int] = []
        self._started_turns: set[int] = set()
        self._socket_path: Path | None = None
        self._worker_num_players = 0
        self._attempt_id = ""
        self._report_bridge = report_bridge
        self._report_target: ReportTarget | None = None

    @property
    def report_delivery_enabled(self) -> bool:
        """Return whether completed reports are delivered to this session.

        Returns:
            Whether a report-delivery bridge was supplied.
        """

        # Presence of the existing bridge determines whether authority note delivery is
        # enabled.
        return self._report_bridge is not None

    def start_game(
        self,
        payload: dict[str, Any],
        *,
        game_seed: int | None = None,
        report_target: ReportTarget | None = None,
    ) -> None:
        """Reset terminal sessions and inspect the initial Replay Boundary.

        Args:
            payload: Authoritative game setup including the roster and optional seeded deck layout.
            game_seed: Explicit authoritative Game Seed, or None to read it from the payload.
            report_target: Optional authority destination for this attempt's delivered notes.
        """

        # Read the roster and deck layout before replacing attempt state and opening its
        # first boundary.

        num_players = len(payload["roster_players"])
        if game_seed is None:
            game_seed = int(payload["game"]["game_seed"])
        self._num_players = num_players
        self._report_target = report_target
        deck_order = (payload.get("seeded_initial_layout") or {}).get("deck_order")
        self._deck_size = len(deck_order) if isinstance(deck_order, list) else 50
        self._begin_attempt(game_seed=game_seed)

    def _begin_attempt(self, *, game_seed: int) -> None:
        """Replace attempt state while keeping a compatible worker's compilation.

        Args:
            game_seed: Authoritative seed of the replacement game.
        """
        # Even a same-seed replacement gets a distinct transport identity.
        self._game_seed = game_seed
        self._attempt_id = uuid.uuid4().hex
        self._action_ids = []
        self._started_turns = {0}
        if self._report_bridge is not None:
            self._report_bridge.activate(None)
        if not self._reuse_worker():
            self._start_worker()
        if self._report_bridge is not None:
            self._report_bridge.activate(self._socket_path, attempt_id=self._attempt_id)
        self._start_session(
            0,
            _profile_command(
                game_seed=game_seed,
                num_players=self._num_players,
                action_ids=(),
            ),
            hands=ActionCodec(self._num_players, self._deck_size).hands,
        )

    def _reuse_worker(self) -> bool:
        """Reset a compatible worker through its existing socket.

        Returns:
            True after the worker accepts this attempt, or False when a new
            topology or failed worker needs a fresh process.
        """
        # Stop old boundary terminals before requesting the replacement opening.
        if self._socket_path is None or self._worker_num_players != self._num_players:
            return False
        self._terminal.reset_sessions(preserve_worker=True)
        try:
            profiler_client.request_reset(
                str(self._socket_path),
                attempt_id=self._attempt_id,
                game_seed=self._game_seed,
                num_players=self._num_players,
            )
        except (OSError, RuntimeError, ValueError):
            _LOGGER.warning(
                "HSM profiler worker reset failed; replacing worker.", exc_info=True
            )
            return False
        return True

    def _start_worker(self) -> None:
        """Replace an incompatible or failed process and its private socket."""
        # A new process receives its initial identity through internal transport.
        self._terminal.reset_sessions()
        self._worker_num_players = 0
        self._socket_path = self._terminal.session_directory / "hsm.sock"
        self._terminal.start_session(
            "worker",
            (
                "uv",
                "run",
                "hsm-profiler",
                "--serve",
                "--socket",
                str(self._socket_path),
                "--num-players",
                str(self._num_players),
                "--seed",
                str(self._game_seed),
            ),
            environment={profiler_client.ATTEMPT_ENVIRONMENT: self._attempt_id},
        )
        self._worker_num_players = self._num_players

    def validate_game(self, payload: dict[str, Any]) -> None:
        """Reject topologies unsupported by the installed HSM profiler.

        Args:
            payload: Proposed game setup whose roster determines the number of players.

        Raises:
            ConfigError: The roster has fewer than two or more than five players.
        """

        # Validate the supported player count before any game or profiler process is
        # created.

        num_players = len(payload["roster_players"])
        if not 2 <= num_players <= 5:
            raise ConfigError("--hsm-profiler requires 2 through 5 players.")

    def restart_game(
        self, *, game_seed: int, status: dict[str, Any] | None = None
    ) -> None:
        """Reset the profiler for an accepted replacement Game Attempt.

        Args:
            game_seed: Authoritative Game Seed of the accepted replacement.
            status: Replacement authority status, required when note delivery has a target.
        """

        # Refresh the authority destination before giving the replacement attempt a new
        # transport identity.

        if self._report_target is not None:
            self._report_target = replace(
                self._report_target,
                table_id=int(status["table_id"]),
                attempt_id=int(status["attempt_id"]),
            )
        self._begin_attempt(game_seed=game_seed)

    def observe_status(self, status: dict[str, Any]) -> None:
        """Open profiler sessions for every newly accepted live action.

        Args:
            status: Current authority status with ordered actions and terminal information.
        """

        # Rebuild physical card order from accepted gameplay actions and open each unseen
        # nonterminal boundary.

        raw_actions = list(status.get("actions") or [])
        actions = [
            action
            for action in raw_actions
            if int(action.get("type", -1)) in {0, 1, 2, 3}
        ]
        self._action_ids = []
        terminal_reason = status.get("terminal_reason")
        internally_terminated = any(
            int(action.get("type", -1)) in {4, 5} for action in raw_actions
        )
        gameplay_ended_game = bool(status.get("game_finished")) and (
            terminal_reason in {"normal", "strikeout"}
            or (terminal_reason is None and not internally_terminated)
        )
        final_turn = len(actions) if gameplay_ended_game else None
        codec = ActionCodec(self._num_players, self._deck_size)
        for turn, action in enumerate(actions, start=1):
            actor = int(action["turn_index"]) % self._num_players
            self._action_ids.append(codec.encode(action, actor=actor))
            if turn != final_turn and turn not in self._started_turns:
                self._started_turns.add(turn)
                self._start_session(
                    turn,
                    _profile_command(
                        game_seed=self._game_seed,
                        num_players=self._num_players,
                        action_ids=tuple(self._action_ids),
                    ),
                    hands=codec.hands,
                )

    def _start_session(
        self, turn: int, command: tuple[str, ...], *, hands: list[list[int | None]]
    ) -> None:
        """Start one session without allowing profiler failure to stop play.

        Args:
            turn: Number of completed gameplay actions at this boundary.
            command: Installed profiler command for this boundary.
            hands: Physical card orders to freeze with a report-delivery request.
        """

        try:
            self._terminal.start_session(
                turn,
                command,
                environment={
                    profiler_client.SOCKET_ENVIRONMENT: str(self._socket_path),
                    profiler_client.ATTEMPT_ENVIRONMENT: self._attempt_id,
                },
            )
        except Exception:
            # A later boundary remains independently launchable after this failure.
            _LOGGER.exception("HSM profiler terminal session %s failed.", turn)
        if self._report_bridge is not None and self._report_target is not None:
            assert self._socket_path is not None
            self._report_bridge.submit(
                parse_args(command[3:]),
                self._socket_path,
                self._report_target,
                hands,
                attempt_id=self._attempt_id,
            )


class ProfilerControlClient:
    """Delegate control operations while observing live profiler boundaries."""

    def __init__(self, client: Any, profiler: LiveHsmProfiler) -> None:
        """Decorate the existing authority client with terminal observations.

        Args:
            client: Underlying authority control client.
            profiler: Profiler orchestration owner shared by this session.
        """

        # Keep the original control client and route observations through the shared
        # profiler owner.
        self._client = client
        self._profiler = profiler

    def create_single_game(self, payload: dict[str, Any]) -> Any:
        """Create the game, then open its initial profiler session.

        Args:
            payload: Requested Single Game setup passed to the authority.

        Returns:
            Authority creation result, unchanged by profiler orchestration.
        """

        # Validate the topology, create the authority game, then observe its accepted seed
        # and attempt.

        self._profiler.validate_game(payload)
        created = self._client.create_single_game(
            {**payload, "hsm_profiler_enabled": True}
        )
        game_seed = int(getattr(created, "game_seed", payload["game"]["game_seed"]))
        _run_profiler(
            "game-start",
            lambda: self._start_profiler(payload, created, game_seed),
        )
        return created

    def _start_profiler(self, payload: dict, created: Any, game_seed: int) -> None:
        """Attach the authoritative attempt whenever report delivery is enabled.

        Args:
            payload: Game setup used to initialize the profiler.
            created: Authority creation result containing session and attempt identifiers.
            game_seed: Accepted authoritative Game Seed.
        """

        # Require authority attempt coordinates only when completed reports will be
        # delivered as notes.
        target = None
        if self._profiler.report_delivery_enabled:
            if created.table_id is None or created.attempt_id is None:
                raise ConfigError(
                    "Card notes require the authority's table and attempt IDs."
                )
            target = ReportTarget(
                self._client, created.game_id, created.table_id, created.attempt_id
            )
        self._profiler.start_game(payload, game_seed=game_seed, report_target=target)

    def create_pregame_table(self, payload: dict[str, Any]) -> Any:
        """Reject the unsupported Pregame Table lifecycle before creation.

        Args:
            payload: Unused Pregame Table request.

        Raises:
            ConfigError: Always, because Pregame Table profiling is unsupported.
        """

        # Reject this lifecycle before calling the authority because profiling requires a
        # Single Game.

        del payload
        raise ConfigError("--hsm-profiler requires a Single Game session.")

    def get_session_status(self, game_id: str) -> dict[str, Any]:
        """Return authoritative status after opening its new boundaries.

        Args:
            game_id: Authority session identifier.

        Returns:
            Unchanged authority status mapping.
        """

        # Fetch authority status first, then let profiler observation fail without
        # changing that result.

        status = self._client.get_session_status(game_id)
        _run_profiler("status", lambda: self._profiler.observe_status(status))
        return status

    def restart_single_game(
        self,
        game_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Apply a restart, then replace the profiler's Game Attempt.

        Args:
            game_id: Authority session identifier.
            payload: Restart request containing the replacement Game Seed.

        Returns:
            Unchanged authority restart response.
        """

        # Apply the authority restart before replacing the profiler attempt with its
        # accepted coordinates.

        restarted = self._client.restart_single_game(game_id, payload)
        game_seed = int(payload["game_seed"])
        _run_profiler(
            "restart",
            lambda: self._profiler.restart_game(game_seed=game_seed, status=restarted),
        )
        return restarted

    def __getattr__(self, name: str) -> Any:
        """Delegate every unobserved control operation unchanged.

        Args:
            name: Attribute requested from the underlying control client.

        Returns:
            The original control client attribute.
        """

        # Forward attributes that do not need profiler observations directly to the
        # authority client.

        return getattr(self._client, name)


def profiler_control_client_factory(
    base_factory: Callable[..., Any],
    terminal: ProfilerTerminal,
    *,
    report_bridge: ProfilerReportBridge | None = None,
) -> Callable[..., ProfilerControlClient]:
    """Decorate a ResearchControlClient-compatible factory for profiling.

    Args:
        base_factory: Factory constructing the underlying authority control client.
        terminal: Shared owner of terminal sessions and the persistent profiler worker.
        report_bridge: Optional consumer delivering reports to player notes.

    Returns:
        Factory creating control clients that share this profiler owner.
    """

    # Create one profiler owner and share it across all clients built by the returned
    # factory.

    profiler = LiveHsmProfiler(terminal, report_bridge)

    def create_client(*args: Any, **kwargs: Any) -> ProfilerControlClient:
        """Create a control client using the configured terminal owner.

        Args:
            args: Positional arguments forwarded to the underlying client factory.
            kwargs: Keyword arguments forwarded to the underlying client factory.

        Returns:
            Decorated authority client using the shared profiler owner.
        """

        # Build the authority client with its original arguments before attaching profiler
        # observations.
        return ProfilerControlClient(base_factory(*args, **kwargs), profiler)

    return create_client


def _profile_command(
    *,
    game_seed: int,
    num_players: int,
    action_ids: tuple[int, ...],
) -> tuple[str, ...]:
    """Build one installed boundary-inspection command.

    Args:
        game_seed: Public Game Seed for this attempt.
        num_players: Player count defining the profiler topology.
        action_ids: Ordered Canonical Action IDs already completed at this boundary.

    Returns:
        Ordered command tuple inspecting exactly the supplied action prefix.
    """

    # Serialize the accepted action prefix and use its length as the inspected Replay
    # Boundary.

    preset_actions = ",".join(str(action_id) for action_id in action_ids)
    return (
        "uv",
        "run",
        "hsm-profiler",
        "--inspect-boundary",
        "--preset-actions",
        preset_actions,
        "--num-players",
        str(num_players),
        "--seed",
        str(game_seed),
        "--turn",
        str(len(action_ids)),
    )


def _run_profiler(operation: str, callback: Callable[[], None]) -> None:
    """Log profiler failure without changing the gameplay control result.

    Args:
        operation: Operation label included in any failure log.
        callback: Profiler operation to attempt after authority control has succeeded.
    """

    # Keep profiler exceptions in the log so authority control can retain its established
    # result.

    try:
        callback()
    except Exception:
        _LOGGER.exception("HSM profiler %s orchestration failed.", operation)
