"""Launch installed HSM profiler processes for live Replay Boundaries."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, Protocol

from hanabi_live.config import ConfigError
from hanabi_live.layout import jaxmarl_color_from_hanabi_live_suit

_LOGGER = logging.getLogger(__name__)


class ProfilerTerminal(Protocol):
    """Terminal operations needed by live profiler orchestration."""

    def reset_sessions(self) -> None:
        """Discard every terminal session from the previous Game Attempt."""

    def start_session(self, turn: int, command: tuple[str, ...]) -> None:
        """Start one persistent terminal session for a Replay Boundary."""


class LiveHsmProfiler:
    """Coordinate one installed HSM Profiler Run per live decision boundary."""

    def __init__(self, terminal: ProfilerTerminal) -> None:
        self._terminal = terminal
        self._game_seed = 0
        self._num_players = 0
        self._hand_size = 0
        self._deck_size = 50
        self._hands: list[list[int | None]] = []
        self._next_draw_order = 0
        self._action_ids: list[int] = []
        self._started_turns: set[int] = set()

    def start_game(
        self,
        payload: dict[str, Any],
        *,
        game_seed: int | None = None,
    ) -> None:
        """Reset terminal sessions and inspect the initial Replay Boundary."""

        num_players = len(payload["roster_players"])
        if game_seed is None:
            game_seed = int(payload["game"]["game_seed"])
        hand_size = 5 if num_players <= 3 else 4
        self._num_players = num_players
        self._hand_size = hand_size
        deck_order = (payload.get("seeded_initial_layout") or {}).get("deck_order")
        self._deck_size = len(deck_order) if isinstance(deck_order, list) else 50
        self._begin_attempt(game_seed=game_seed)

    def _begin_attempt(self, *, game_seed: int) -> None:
        """Reset terminal and action state for one authoritative Game Seed."""

        self._game_seed = game_seed
        self._reset_action_model()
        self._started_turns = {0}
        self._terminal.reset_sessions()
        self._start_session(
            0,
            _profile_command(
                game_seed=game_seed,
                num_players=self._num_players,
                action_ids=(),
            ),
        )

    def _reset_action_model(self) -> None:
        """Restore the initial hand geometry before replaying full history."""

        self._hands = [
            [seat * self._hand_size + slot for slot in range(self._hand_size)]
            for seat in range(self._num_players)
        ]
        self._next_draw_order = self._num_players * self._hand_size
        self._action_ids = []

    def validate_game(self, payload: dict[str, Any]) -> None:
        """Reject topologies unsupported by the installed HSM profiler."""

        num_players = len(payload["roster_players"])
        if not 2 <= num_players <= 5:
            raise ConfigError("--hsm-profiler requires 2 through 5 players.")

    def restart_game(self, *, game_seed: int) -> None:
        """Reset the profiler for an accepted replacement Game Attempt."""

        self._begin_attempt(game_seed=game_seed)

    def observe_status(self, status: dict[str, Any]) -> None:
        """Open profiler sessions for every newly accepted live action."""

        raw_actions = list(status.get("actions") or [])
        actions = [
            action
            for action in raw_actions
            if int(action.get("type", -1)) in {0, 1, 2, 3}
        ]
        self._reset_action_model()
        terminal_reason = status.get("terminal_reason")
        internally_terminated = any(
            int(action.get("type", -1)) in {4, 5} for action in raw_actions
        )
        gameplay_ended_game = bool(status.get("game_finished")) and (
            terminal_reason in {"normal", "strikeout"}
            or (terminal_reason is None and not internally_terminated)
        )
        final_turn = len(actions) if gameplay_ended_game else None
        for turn, action in enumerate(actions, start=1):
            self._action_ids.append(self._canonical_action_id(action))
            if turn != final_turn and turn not in self._started_turns:
                self._started_turns.add(turn)
                self._start_session(
                    turn,
                    _profile_command(
                        game_seed=self._game_seed,
                        num_players=self._num_players,
                        action_ids=tuple(self._action_ids),
                    ),
                )

    def _start_session(self, turn: int, command: tuple[str, ...]) -> None:
        """Start one session without allowing profiler failure to stop play."""

        try:
            self._terminal.start_session(turn, command)
        except Exception:
            # A later boundary remains independently launchable after this failure.
            _LOGGER.exception("HSM profiler terminal session %s failed.", turn)

    def _canonical_action_id(self, action: dict[str, Any]) -> int:
        """Translate one accepted Hanabi.live action into canonical geometry."""

        actor = int(action["turn_index"]) % self._num_players
        action_type = int(action["type"])
        if action_type in {0, 1}:
            hand = self._hands[actor]
            slot = hand.index(int(action["target"]))
            hand.pop(slot)
            if self._next_draw_order < self._deck_size:
                hand.append(self._next_draw_order)
                self._next_draw_order += 1
            else:
                hand.append(None)
            return self._hand_size + slot if action_type == 0 else slot
        if action_type == 2:
            relative_target = (int(action["target"]) - actor - 1) % self._num_players
            color = jaxmarl_color_from_hanabi_live_suit(int(action["value"]))
            return 2 * self._hand_size + relative_target * 5 + color
        if action_type == 3:
            relative_target = (int(action["target"]) - actor - 1) % self._num_players
            return (
                2 * self._hand_size
                + (self._num_players - 1) * 5
                + relative_target * 5
                + int(action["value"])
                - 1
            )
        raise ValueError(f"unsupported Hanabi.live action type {action_type}")


class ProfilerControlClient:
    """Delegate control operations while observing live profiler boundaries."""

    def __init__(self, client: Any, profiler: LiveHsmProfiler) -> None:
        self._client = client
        self._profiler = profiler

    def create_single_game(self, payload: dict[str, Any]) -> Any:
        """Create the game, then open its initial profiler session."""

        self._profiler.validate_game(payload)
        created = self._client.create_single_game(payload)
        game_seed = int(getattr(created, "game_seed", payload["game"]["game_seed"]))
        _run_profiler(
            "game-start",
            lambda: self._profiler.start_game(payload, game_seed=game_seed),
        )
        return created

    def create_pregame_table(self, payload: dict[str, Any]) -> Any:
        """Reject the unsupported Pregame Table lifecycle before creation."""

        del payload
        raise ConfigError("--hsm-profiler requires a Single Game session.")

    def get_session_status(self, game_id: str) -> dict[str, Any]:
        """Return authoritative status after opening its new boundaries."""

        status = self._client.get_session_status(game_id)
        _run_profiler("status", lambda: self._profiler.observe_status(status))
        return status

    def restart_single_game(
        self,
        game_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Apply a restart, then replace the profiler's Game Attempt."""

        restarted = self._client.restart_single_game(game_id, payload)
        game_seed = int(payload["game_seed"])
        _run_profiler(
            "restart",
            lambda: self._profiler.restart_game(game_seed=game_seed),
        )
        return restarted

    def __getattr__(self, name: str) -> Any:
        """Delegate every unobserved control operation unchanged."""

        return getattr(self._client, name)


def profiler_control_client_factory(
    base_factory: Callable[..., Any],
    terminal: ProfilerTerminal,
) -> Callable[..., ProfilerControlClient]:
    """Decorate a ResearchControlClient-compatible factory for profiling."""

    profiler = LiveHsmProfiler(terminal)

    def create_client(*args: Any, **kwargs: Any) -> ProfilerControlClient:
        return ProfilerControlClient(base_factory(*args, **kwargs), profiler)

    return create_client


def _profile_command(
    *,
    game_seed: int,
    num_players: int,
    action_ids: tuple[int, ...],
) -> tuple[str, ...]:
    """Build one installed boundary-inspection command."""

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
    """Log profiler failure without changing the gameplay control result."""

    try:
        callback()
    except Exception:
        _LOGGER.exception("HSM profiler %s orchestration failed.", operation)
