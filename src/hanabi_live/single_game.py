from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from hanabi_live.bot_protocol import BotFailureError, SubprocessBotBridge
from hanabi_live.control_api import CreatedSingleGame

BotFactory = Callable[..., SubprocessBotBridge]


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


def run_single_game_acceptance_slice(
    *,
    created_game: CreatedSingleGame,
    payload: dict,
    replay_dir: Path,
    bot_factory: BotFactory = SubprocessBotBridge.from_model_path,
) -> Path:
    """Run the local Single Game random-bot acceptance path and write a replay."""

    replay_dir.mkdir(parents=True, exist_ok=True)
    bot_players = [
        player for player in payload["roster_players"] if player.get("type") == "bot"
    ]
    bot_records = []
    bridges: list[SubprocessBotBridge] = []
    actions: list[dict] = []
    replay_path = replay_dir / f"{created_game.game_id}.json"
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
            bot_records.append({"player": player, "bridge": bridge, "mirror": mirror})

        actions = _drive_acceptance_smoke_game(bot_records, payload)
        replay = _replay_payload(
            created_game=created_game,
            payload=payload,
            actions=actions,
            replay_path=replay_path,
        )
        for record in bot_records:
            record["bridge"].end_game(
                {
                    "final_score": replay["final_score"],
                    "terminal_reason": replay["terminal_reason"],
                    "replay_path": str(replay_path),
                    "summary": {"num_actions": len(actions)},
                }
            )
        replay_path.write_text(
            json.dumps(replay, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return replay_path
    except BotFailureError as exc:
        _write_failure_artifact(
            created_game=created_game,
            payload=payload,
            actions=actions,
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
            actions=actions,
            replay_path=replay_path,
            failure=failure,
        )
        raise BotFailureError(str(exc), report=failure) from exc
    finally:
        for bridge in bridges:
            bridge.shutdown()


def _drive_acceptance_smoke_game(
    bot_records: list[dict], payload: dict
) -> list[dict]:
    actions = []
    for turn_index, roster_index in enumerate(
        payload["seeded_initial_layout"]["seat_order"]
    ):
        roster_player = payload["roster_players"][roster_index]
        event = {
            "type": "turn_started",
            "turn_index": turn_index,
            "roster_player_id": roster_player["roster_player_id"],
        }
        for record in bot_records:
            record["mirror"].apply_public_event(event)
            record["bridge"].send_public_event(event)

        legal_actions = _legal_actions_for_player(roster_player)
        if roster_player["type"] == "bot":
            bridge = _bridge_for_player(bot_records, roster_player["roster_player_id"])
            action = bridge.request_action(legal_actions)
        else:
            action = legal_actions[0]
        actions.append(
            {
                "turn_index": turn_index,
                "roster_player_id": roster_player["roster_player_id"],
                "seat_id": payload["seeded_initial_layout"][
                    "roster_player_to_seat_id"
                ][str(roster_index)],
                "legal_actions": legal_actions,
                "action": action,
            }
        )
    terminal_event = {
        "type": "game_finished",
        "terminal_reason": "acceptance_smoke_complete",
    }
    for record in bot_records:
        record["mirror"].apply_public_event(terminal_event)
        record["bridge"].send_public_event(terminal_event)
    return actions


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
        "final_score": 0,
        "terminal_reason": "acceptance_smoke_complete",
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


def _legal_actions_for_player(roster_player: dict) -> list[str]:
    if roster_player["type"] == "bot":
        return ["discard_slot_0", "discard_slot_1", "clue_color_0"]
    return ["human_completed_turn"]


def _bridge_for_player(
    bot_records: list[dict], roster_player_id: str
) -> SubprocessBotBridge:
    for record in bot_records:
        if record["player"]["roster_player_id"] == roster_player_id:
            return record["bridge"]
    raise ValueError(f"No bot bridge for {roster_player_id}.")
