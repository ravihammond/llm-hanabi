from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from hanabi_live.bot_protocol import BotFailureError, SubprocessBotBridge
from hanabi_live.control_api import CreatedSingleGame, ResearchControlClient

BotFactory = Callable[..., SubprocessBotBridge]
DEFAULT_BOT_ACTION_DELAY_SECONDS = 2.0


@dataclass
class BotGameMirror:
    """Policy-facing mirror initialized from the resolved game layout."""

    roster_player_id: str
    current_seat_id: str
    deck_order: list[dict]
    known_roster_player_ids: set[str] = field(default_factory=set)
    events: list[dict] = field(default_factory=list)

    @classmethod
    def from_start_game(cls, start_game: dict) -> "BotGameMirror":
        """Initialize a mirror from explicit start_game metadata."""

        assignment = start_game["roster_player_to_seat_id"]
        roster_index = str(start_game["roster_index"])
        current_seat_id = start_game["current_seat_id"]
        if assignment[roster_index] != current_seat_id:
            message = "Bot seat assignment does not match start_game payload."
            raise BotFailureError(
                message,
                report={
                    "failure_type": "mirror_layout_mismatch",
                    "message": message,
                    "start_game": start_game,
                },
            )
        if not start_game["deck_order"]:
            message = "Bot Game Mirror requires a non-empty Deck Order."
            raise BotFailureError(
                message,
                report={
                    "failure_type": "mirror_layout_mismatch",
                    "message": message,
                    "start_game": start_game,
                },
            )
        return cls(
            roster_player_id=start_game["roster_player_id"],
            current_seat_id=current_seat_id,
            deck_order=start_game["deck_order"],
            known_roster_player_ids=set(
                start_game.get("known_roster_player_ids", [])
            ),
        )

    def apply_public_event(self, event: dict) -> None:
        """Apply one Canonical Public Event to the mirror."""

        roster_player_id = event.get("roster_player_id")
        if (
            roster_player_id is not None
            and self.known_roster_player_ids
            and roster_player_id not in self.known_roster_player_ids
        ):
            message = (
                "Bot Game Mirror received event for an unknown Roster Player "
                f"{roster_player_id!r}."
            )
            raise BotFailureError(
                message,
                report={
                    "failure_type": "mirror_event_mismatch",
                    "message": message,
                    "event": event,
                    "known_roster_player_ids": sorted(self.known_roster_player_ids),
                },
            )
        self.events.append(event)


def _start_game_payload(
    created_game: CreatedSingleGame, payload: dict, player: dict
) -> dict:
    layout = payload["seeded_initial_layout"]
    roster_index = player["roster_index"]
    return {
        "game_id": created_game.game_id,
        "seed": payload["game"]["seed"],
        "game_index": payload["game"]["game_index"],
        "game_seed": payload["game"]["game_seed"],
        "deck_order": layout["deck_order"],
        "seat_order": layout["seat_order"],
        "roster_player_to_seat_id": layout["roster_player_to_seat_id"],
        "roster_player_id": player["roster_player_id"],
        "roster_index": roster_index,
        "current_seat_id": layout["roster_player_to_seat_id"][str(roster_index)],
        "known_roster_player_ids": [
            roster_player["roster_player_id"]
            for roster_player in payload["roster_players"]
        ],
    }


def _replay_payload(
    *,
    created_game: CreatedSingleGame,
    payload: dict,
    actions: list[dict],
    replay_path: Path,
    final_score: int = 0,
    terminal_reason: str = "completed",
) -> dict:
    game = payload["game"]
    return {
        "game_id": created_game.game_id,
        "seed": game["seed"],
        "game_index": game["game_index"],
        "game_seed": game["game_seed"],
        "seeded_initial_layout": payload["seeded_initial_layout"],
        "players_by_seat": _players_by_seat(payload),
        "actions": actions,
        "final_score": final_score,
        "terminal_reason": terminal_reason,
        "replay_path": str(replay_path),
    }


def _write_failure_artifact(
    *,
    created_game: CreatedSingleGame,
    payload: dict,
    actions: list[dict],
    replay_path: Path,
    failure: dict[str, Any],
) -> Path:
    failure_path = replay_path.with_suffix(".failure.json")
    partial_replay = _replay_payload(
        created_game=created_game,
        payload=payload,
        actions=actions,
        replay_path=replay_path,
    )
    failure_payload = {
        "status": "failed",
        "game_id": created_game.game_id,
        "failure": failure,
        "partial_replay": partial_replay,
    }
    failure_path.write_text(
        json.dumps(failure_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return failure_path


def _players_by_seat(payload: dict) -> list[dict]:
    layout = payload["seeded_initial_layout"]
    players = []
    for seat_index, roster_index in enumerate(layout["seat_order"]):
        roster_player = payload["roster_players"][roster_index]
        players.append(
            {
                "seat_id": f"seat_{seat_index}",
                "roster_player_id": roster_player["roster_player_id"],
                "type": roster_player["type"],
            }
        )
    return players


def run_single_game_live_slice(
    *,
    created_game: CreatedSingleGame,
    payload: dict,
    replay_dir: Path,
    control_client: ResearchControlClient,
    bot_factory: BotFactory = SubprocessBotBridge.from_model_path,
    poll_interval_seconds: float = 0.25,
    timeout_seconds: float = 300.0,
    bot_action_delay_seconds: float = DEFAULT_BOT_ACTION_DELAY_SECONDS,
    sleeper: Callable[[float], None] = time.sleep,
) -> Path:
    """Run one live Single Game through Hanabi.live and write its Saved Replay."""

    replay_dir.mkdir(parents=True, exist_ok=True)
    bot_players = [
        player for player in payload["roster_players"] if player.get("type") == "bot"
    ]
    bot_records: dict[str, dict[str, Any]] = {}
    bridges: list[SubprocessBotBridge] = []
    replay_path = replay_dir / f"{created_game.game_id}.json"
    last_event_count = 0
    deadline = time.monotonic() + timeout_seconds
    try:
        for player in bot_players:
            bridge = bot_factory(
                roster_player_id=player["roster_player_id"],
                model_path=player["model_path"],
            )
            start_game = _start_game_payload(created_game, payload, player)
            mirror = BotGameMirror.from_start_game(start_game)
            bridge.start_game(start_game)
            bridges.append(bridge)
            bot_records[player["roster_player_id"]] = {
                "player": player,
                "bridge": bridge,
                "mirror": mirror,
            }

        while time.monotonic() < deadline:
            status = control_client.get_session_status(created_game.game_id)
            events = list(status.get("canonical_public_events") or [])
            for event in events[last_event_count:]:
                for record in bot_records.values():
                    record["mirror"].apply_public_event(event)
                    record["bridge"].send_public_event(event)
            last_event_count = len(events)

            if status.get("game_finished"):
                replay = _replay_payload(
                    created_game=created_game,
                    payload=payload,
                    actions=list(status.get("actions") or []),
                    replay_path=replay_path,
                    final_score=int(status.get("final_score") or 0),
                    terminal_reason=str(
                        status.get("terminal_reason") or "completed"
                    ),
                )
                for record in bot_records.values():
                    record["bridge"].end_game(
                        {
                            "final_score": replay["final_score"],
                            "terminal_reason": replay["terminal_reason"],
                            "replay_path": str(replay_path),
                            "summary": {"num_actions": len(replay["actions"])},
                        }
                    )
                replay_path.write_text(
                    json.dumps(replay, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                return replay_path

            raw_roster_player_id = status.get("current_turn_roster_player_id")
            roster_player_id = (
                None if raw_roster_player_id is None else str(raw_roster_player_id)
            )
            if roster_player_id in bot_records:
                legal_actions = list(status.get("legal_actions") or [])
                if not legal_actions:
                    raise BotFailureError(
                        f"Bot {roster_player_id} turn had no legal actions.",
                        report={
                            "failure_type": "mirror_event_mismatch",
                            "message": "Bot turn had no legal actions.",
                            "status": status,
                        },
                    )
                bridge = bot_records[roster_player_id]["bridge"]
                action = bridge.request_action(legal_actions)
                if bot_action_delay_seconds > 0:
                    sleeper(bot_action_delay_seconds)
                control_client.submit_bot_action(
                    created_game.game_id,
                    roster_player_id=roster_player_id,
                    action=action,
                )
                continue

            time.sleep(poll_interval_seconds)

        raise BotFailureError(
            "Timed out waiting for live Single Game completion.",
            report={
                "failure_type": "live_game_timeout",
                "message": "Timed out waiting for live Single Game completion.",
                "game_id": created_game.game_id,
                "timeout_seconds": timeout_seconds,
            },
        )
    except BotFailureError as exc:
        _write_failure_artifact(
            created_game=created_game,
            payload=payload,
            actions=[],
            replay_path=replay_path,
            failure=exc.report,
        )
        raise
    except Exception as exc:
        failure = {
            "failure_type": "bot_failure",
            "message": str(exc),
        }
        _write_failure_artifact(
            created_game=created_game,
            payload=payload,
            actions=[],
            replay_path=replay_path,
            failure=failure,
        )
        raise BotFailureError(str(exc), report=failure) from exc
    finally:
        for bridge in bridges:
            bridge.shutdown()
