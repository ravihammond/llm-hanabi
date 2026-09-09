"""Advance Single Game attempts through one authoritative live polling loop."""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, NoReturn

from hanabi_live import timing
from hanabi_live.bot_protocol import BotFailureError, SubprocessBotBridge
from hanabi_live.control_api import CreatedSingleGame, ResearchControlClient
from hanabi_live.single_game_protocol import (
    BotFactory,
    _advance_trained_bot_policy_state_for_turn,
    _apply_persistent_restart,
    _bot_bridge_model_path,
    _bot_runtime_kind,
    _end_persistent_attempt_bots,
    _persistent_attempt_game,
    _replay_payload,
    _start_persistent_attempt_bots,
    _write_failure_artifact,
)


@dataclass
class SingleGameRuntime:
    """Own the live bridge processes and advance their authoritative attempts."""

    created_game: CreatedSingleGame
    payload: dict
    replay_dir: Path
    control_client: ResearchControlClient
    bot_factory: BotFactory
    poll_interval_seconds: float
    timeout_seconds: float | None
    bot_action_delay_seconds: float
    sleeper: Callable[[float], None]
    willflame_runtime: Any | None
    willflame_specs: list[Any] | None
    willflame_runtime_started: bool
    layout_resolver: Callable[..., Any] | None = None
    replay_written: Callable[[Path], None] | None = None
    bridges: dict[str, SubprocessBotBridge] = field(default_factory=dict, init=False)
    bot_players: list[dict] = field(default_factory=list, init=False)
    willflame_players: list[dict] = field(default_factory=list, init=False)
    active_context: tuple[CreatedSingleGame, dict, Path] | None = field(
        default=None, init=False
    )
    willflame_started_here: bool = field(default=False, init=False)

    def run_once(self) -> Path:
        """Complete one attempt and preserve the existing one-shot lifecycle."""
        replay_path = self.replay_dir / f"{self.created_game.game_id}.json"
        self.active_context = self.created_game, self.payload, replay_path
        try:
            self._prepare(persistent=False)
            bot_records = self._start_attempt_bots(self.created_game, self.payload)
            self._advance_attempt(bot_records, persistent=False)
            return replay_path
        except Exception as exc:
            self._raise_failure(exc)
        finally:
            self._shutdown(persistent=False)

    def run_persistent(self, *, stop_after_ready: bool) -> None:
        """Retain bridge processes while each restart creates a fresh attempt."""
        attempt_counts: dict[int, int] = {}
        current_payload = copy.deepcopy(self.payload)
        try:
            self._prepare(persistent=True)
            while True:
                game_index = int(current_payload["game"]["game_index"])
                attempt_counts[game_index] = attempt_counts.get(game_index, 0) + 1
                attempt_game = _persistent_attempt_game(
                    session=self.created_game,
                    payload=current_payload,
                    attempt_number=attempt_counts[game_index],
                )
                replay_path = self.replay_dir / f"{attempt_game.game_id}.json"
                self.active_context = attempt_game, current_payload, replay_path
                bot_records = self._start_attempt_bots(attempt_game, current_payload)
                if not self.willflame_players:
                    timing.mark("operational_ready")
                if stop_after_ready:
                    return
                current_payload = self._advance_attempt(bot_records, persistent=True)
                self.active_context = None
        except Exception as exc:
            self._raise_failure(exc)
        finally:
            self._shutdown(persistent=True)

    def _prepare(self, *, persistent: bool) -> None:
        """Validate runtime requirements and launch owned bot processes."""
        self.replay_dir.mkdir(parents=True, exist_ok=True)
        bots = [
            player
            for player in self.payload["roster_players"]
            if player.get("type") == "bot"
        ]
        self.willflame_players = [
            player for player in bots if _bot_runtime_kind(player) == "willflame"
        ]
        self.bot_players = [
            player for player in bots if _bot_runtime_kind(player) != "willflame"
        ]
        if self.willflame_players and self.willflame_runtime is None:
            message = "Willflame live runtime orchestration is required."
            raise BotFailureError(
                message,
                report={
                    "failure_type": "unsupported_bot_runtime",
                    "message": message,
                    "roster_player_ids": [
                        player["roster_player_id"] for player in self.willflame_players
                    ],
                },
            )
        if self.willflame_runtime is not None and not self.willflame_runtime_started:
            if persistent or self.willflame_players:
                self.willflame_runtime.start(self.willflame_specs or [])
                self.willflame_started_here = True
        if persistent:
            for player in self.bot_players:
                self._start_bridge(player)

    def _start_bridge(self, player: dict) -> None:
        """Retain every started process so partial startup can shut it down."""
        roster_player_id = player["roster_player_id"]
        self.bridges[roster_player_id] = self.bot_factory(
            roster_player_id=roster_player_id,
            model_path=_bot_bridge_model_path(player),
        )

    def _start_attempt_bots(
        self, created_game: CreatedSingleGame, payload: dict
    ) -> dict:
        """Reset each bot's game state without replacing its retained process."""
        records: dict[str, dict[str, Any]] = {}
        for player in self.bot_players:
            if player["roster_player_id"] not in self.bridges:
                self._start_bridge(player)
            records.update(
                _start_persistent_attempt_bots(
                    bot_players=[player],
                    bridges=self.bridges,
                    created_game=created_game,
                    payload=payload,
                )
            )
        return records

    def _advance_attempt(self, bot_records: dict, *, persistent: bool) -> dict:
        """Apply public events and bot actions until completion or replacement."""
        completed = False
        event_count = 0
        deadline = (
            None
            if self.timeout_seconds is None
            else time.monotonic() + self.timeout_seconds
        )
        while True:
            self._check_health(deadline, completed)
            status = self.control_client.get_session_status(self.created_game.game_id)
            event_count = self._deliver_events(status, bot_records, event_count)
            if status.get("game_finished") and not completed:
                self._save_completed_attempt(status, bot_records)
                completed = True
                if not persistent:
                    return {}
            restart_request = status.get("restart_request")
            if persistent and isinstance(restart_request, dict):
                return self._restart_attempt(status, bot_records, completed)
            if not completed and self._advance_bot_turn(
                status, bot_records, event_count
            ):
                continue
            if persistent:
                self.sleeper(self.poll_interval_seconds)
            else:
                time.sleep(self.poll_interval_seconds)

    def _check_health(self, deadline: float | None, completed: bool) -> None:
        """Enforce the current attempt timeout and existing runtime health checks."""
        if not completed and deadline is not None and time.monotonic() >= deadline:
            assert self.active_context is not None
            game, _, _ = self.active_context
            message = "Timed out waiting for live Single Game completion."
            raise BotFailureError(
                message,
                report={
                    "failure_type": "live_game_timeout",
                    "message": message,
                    "game_id": game.game_id,
                    "timeout_seconds": self.timeout_seconds,
                },
            )
        if self.willflame_runtime is not None:
            self.willflame_runtime.assert_healthy()

    def _deliver_events(self, status: dict, bot_records: dict, event_count: int) -> int:
        """Deliver each newly accepted public event once to every bot mirror."""
        events = list(status.get("canonical_public_events") or [])
        for event in events[event_count:]:
            for record in bot_records.values():
                record["mirror"].apply_public_event(event)
                record["bridge"].send_public_event(event)
        return len(events)

    def _save_completed_attempt(self, status: dict, bot_records: dict) -> None:
        """Persist one completed Saved Replay and notify retained bot processes."""
        assert self.active_context is not None
        game, payload, replay_path = self.active_context
        replay = _replay_payload(
            created_game=game,
            payload=payload,
            actions=list(status.get("actions") or []),
            replay_path=replay_path,
            final_score=int(status.get("final_score") or 0),
            terminal_reason=str(status.get("terminal_reason") or "completed"),
        )
        _end_persistent_attempt_bots(
            bot_records,
            final_score=replay["final_score"],
            terminal_reason=replay["terminal_reason"],
            replay_path=str(replay_path),
            num_actions=len(replay["actions"]),
        )
        replay_path.write_text(
            json.dumps(replay, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if self.replay_written is not None:
            self.replay_written(replay_path)

    def _restart_attempt(
        self, status: dict, bot_records: dict, completed: bool
    ) -> dict:
        """Apply the authority's captured restart request after ending this attempt."""
        if not completed:
            _end_persistent_attempt_bots(
                bot_records,
                final_score=0,
                terminal_reason="restarted",
                replay_path=None,
                num_actions=len(status.get("actions") or []),
            )
        assert self.active_context is not None
        assert self.layout_resolver is not None
        return _apply_persistent_restart(
            session_id=self.created_game.game_id,
            payload=self.active_context[1],
            restart_request=status["restart_request"],
            control_client=self.control_client,
            layout_resolver=self.layout_resolver,
        )

    def _advance_bot_turn(
        self, status: dict, bot_records: dict, event_count: int
    ) -> bool:
        """Tick model observations, then submit the current bot's ordinary action."""
        raw_player_id = status.get(
            "current_turn_controller_roster_player_id",
            status.get("current_turn_roster_player_id"),
        )
        player_id = None if raw_player_id is None else str(raw_player_id)
        _advance_trained_bot_policy_state_for_turn(
            bot_records,
            current_turn_roster_player_id=player_id,
            event_count=event_count,
        )
        if player_id not in bot_records:
            return False
        legal_actions = list(status.get("legal_actions") or [])
        if not legal_actions:
            raise BotFailureError(
                f"Bot {player_id} turn had no legal actions.",
                report={
                    "failure_type": "mirror_event_mismatch",
                    "message": "Bot turn had no legal actions.",
                    "status": status,
                },
            )
        record = bot_records[player_id]
        policy_inputs = self._policy_inputs(status, record)
        action = record["bridge"].request_action(legal_actions, **policy_inputs)
        if self.bot_action_delay_seconds > 0:
            self.sleeper(self.bot_action_delay_seconds)
        self.control_client.submit_bot_action(
            self.created_game.game_id,
            roster_player_id=player_id,
            action=action,
        )
        return True

    def _policy_inputs(self, status: dict, record: dict) -> dict:
        """Use authority-provided policy inputs or the trained bot's mirror."""
        if "observation" in status and "legal_action_mask" in status:
            return {
                "observation": status["observation"],
                "legal_action_mask": status["legal_action_mask"],
            }
        if record["requires_policy_inputs"]:
            return record["mirror"].policy_action_request_payload(
                roster_index=record["controlled_roster_index"],
            )
        return {}

    def _raise_failure(self, error: Exception) -> NoReturn:
        """Preserve diagnostic artifacts and the original bot failure category."""
        failure = (
            error.report
            if isinstance(error, BotFailureError)
            else {
                "failure_type": "bot_failure",
                "message": str(error),
            }
        )
        if self.active_context is not None:
            game, payload, path = self.active_context
            _write_failure_artifact(
                created_game=game,
                payload=payload,
                replay_path=path,
                actions=[],
                failure=failure,
            )
        if isinstance(error, BotFailureError):
            raise error
        raise BotFailureError(str(error), report=failure) from error

    def _shutdown(self, *, persistent: bool) -> None:
        """Close owned processes on completion, failure, or interruption."""
        for player_id, bridge in self.bridges.items():
            with timing.span(f"shutdown.bot.{player_id}"):
                bridge.shutdown()
        owns_willflame = (
            self.willflame_started_here
            if persistent
            else not self.willflame_runtime_started
        )
        if self.willflame_runtime is not None and owns_willflame:
            self.willflame_runtime.shutdown()
