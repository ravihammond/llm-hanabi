from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Callable

from llm_hanabi.game_seed_contract import MAX_GAME_SEED

from hanabi_live.bot_protocol import BotFailureError, SubprocessBotBridge
from hanabi_live.config import attach_layout
from hanabi_live.control_api import CreatedPregameTable, CreatedSingleGame
from hanabi_live.layout import SeededInitialLayout
from hanabi_live.single_game import (
    BotFactory,
    BotGameMirror,
    _bot_bridge_model_path,
    _bot_runtime_kind,
    _replay_payload,
    _start_game_payload,
    _write_failure_artifact,
)


def run_pregame_table_acceptance_slice(
    *,
    created_table: CreatedPregameTable,
    payload: dict,
    replay_dir: Path,
    games_to_complete: int,
    layout_resolver: Callable[..., SeededInitialLayout],
    bot_factory: BotFactory = SubprocessBotBridge.from_model_path,
    layout_publisher: Callable[[dict], None] | None = None,
    willflame_runtime: Any | None = None,
    willflame_specs: list[Any] | None = None,
    willflame_runtime_started: bool = False,
) -> Path:
    """Run a local Pregame Table repeated-game smoke path and write artifacts."""

    first_game_seed = int(payload["game"]["seed"])
    if games_to_complete < 0:
        raise ValueError("games_to_complete must be non-negative.")
    if games_to_complete and first_game_seed + games_to_complete - 1 > MAX_GAME_SEED:
        raise ValueError(
            "Pregame Table Game Seed range must stay within the unsigned "
            f"32-bit range ending at {MAX_GAME_SEED}."
        )

    replay_dir.mkdir(parents=True, exist_ok=True)
    bot_players = [
        player
        for player in payload["roster_players"]
        if player.get("type") == "bot" and _bot_runtime_kind(player) != "willflame"
    ]
    bridges = {
        player["roster_player_id"]: bot_factory(
            roster_player_id=player["roster_player_id"],
            model_path=_bot_bridge_model_path(player),
        )
        for player in bot_players
    }
    completed_games: list[dict] = []
    willflame_started = willflame_runtime_started
    active_failure_context: tuple[dict, CreatedSingleGame, Path] | None = None
    try:
        for game_index in range(games_to_complete):
            game_payload, created_game, replay_path = _resolve_table_game(
                created_table=created_table,
                payload=payload,
                replay_dir=replay_dir,
                game_index=game_index,
                layout_resolver=layout_resolver,
            )
            active_failure_context = (game_payload, created_game, replay_path)
            if layout_publisher is not None:
                layout_publisher(
                    {
                        "game_index": game_payload["game"]["game_index"],
                        "game_seed": game_payload["game"]["game_seed"],
                        "seeded_initial_layout": game_payload["seeded_initial_layout"],
                        "controller_seat_assignments": game_payload[
                            "controller_seat_assignments"
                        ],
                    }
                )
            if willflame_runtime is not None and not willflame_started:
                willflame_runtime.start(willflame_specs or [])
                willflame_started = True
            if willflame_runtime is not None:
                willflame_runtime.assert_healthy()
            bot_records = []
            for player in bot_players:
                bridge = bridges[player["roster_player_id"]]
                start_game = _start_game_payload(created_game, game_payload, player)
                mirror = BotGameMirror.from_start_game(start_game)
                bridge.start_game(start_game)
                bot_records.append(
                    {"player": player, "bridge": bridge, "mirror": mirror}
                )

            actions = _drive_pregame_smoke_game(bot_records, game_payload)
            replay = _replay_payload(
                created_game=created_game,
                payload=game_payload,
                actions=actions,
                replay_path=replay_path,
                terminal_reason="pregame_smoke_complete",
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
                json.dumps(replay, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            completed_games.append(
                {
                    "game_id": created_game.game_id,
                    "game_index": game_index,
                    "game_seed": created_game.game_seed,
                    "score": replay["final_score"],
                    "replay_path": str(replay_path),
                }
            )
            active_failure_context = None
        return _write_manifest(
            created_table=created_table,
            replay_dir=replay_dir,
            current_game_index=created_table.current_game_index + games_to_complete,
            completed_games=completed_games,
        )
    except BotFailureError as exc:
        if active_failure_context is not None:
            game_payload, created_game, replay_path = active_failure_context
            _write_failure_artifact(
                created_game=created_game,
                payload=game_payload,
                actions=[],
                replay_path=replay_path,
                failure=exc.report,
            )
        raise
    finally:
        for bridge in bridges.values():
            bridge.shutdown()
        if willflame_runtime is not None and not willflame_runtime_started:
            willflame_runtime.shutdown()


def _resolve_table_game(
    *,
    created_table: CreatedPregameTable,
    payload: dict,
    replay_dir: Path,
    game_index: int,
    layout_resolver: Callable[..., SeededInitialLayout],
) -> tuple[dict, CreatedSingleGame, Path]:
    game_seed = int(payload["game"]["seed"]) + game_index
    layout = layout_resolver(
        game_seed,
        num_players=len(payload["roster_players"]),
    )
    game_payload = copy.deepcopy(payload)
    game_payload["game"] = {
        **game_payload["game"],
        "game_index": game_index,
        "game_seed": game_seed,
    }
    game_payload = attach_layout(game_payload, layout)
    game_id = f"{created_table.table_id}_game_{game_index}"
    created_game = CreatedSingleGame(
        game_id=game_id,
        mode="pregame_table",
        game_seed=game_seed,
        layout_source="payload",
        seat_order=list(layout.seat_order),
        join_links=created_table.join_links,
    )
    return game_payload, created_game, replay_dir / f"{game_id}.json"


def _drive_pregame_smoke_game(bot_records: list[dict], payload: dict) -> list[dict]:
    actions = []
    players_by_id = {
        player["roster_player_id"]: player for player in payload["roster_players"]
    }
    controller_by_seat = {
        seat_id: players_by_id[controller_id]
        for controller_id, seat_id in payload["controller_seat_assignments"].items()
    }
    for turn_index, roster_index in enumerate(
        payload["seeded_initial_layout"]["seat_order"]
    ):
        roster_player = payload["roster_players"][roster_index]
        seat_id = f"seat_{turn_index}"
        controller = controller_by_seat[seat_id]
        event = {
            "type": "turn_started",
            "turn_index": turn_index,
            "roster_player_id": roster_player["roster_player_id"],
        }
        for record in bot_records:
            record["mirror"].apply_public_event(event)
            record["bridge"].send_public_event(event)

        legal_actions = _pregame_legal_actions_for_player(controller)
        if controller["type"] == "bot" and _bot_runtime_kind(controller) != "willflame":
            bridge = _pregame_bridge_for_player(
                bot_records, controller["roster_player_id"]
            )
            action = bridge.request_action(legal_actions)
        else:
            action = legal_actions[0]
        actions.append(
            {
                "turn_index": turn_index,
                "roster_player_id": roster_player["roster_player_id"],
                "controller_roster_player_id": controller["roster_player_id"],
                "seat_id": seat_id,
                "legal_actions": legal_actions,
                "action": action,
            }
        )
    terminal_event = {
        "type": "game_finished",
        "terminal_reason": "pregame_smoke_complete",
    }
    for record in bot_records:
        record["mirror"].apply_public_event(terminal_event)
        record["bridge"].send_public_event(terminal_event)
    return actions


def _pregame_legal_actions_for_player(roster_player: dict) -> list[str]:
    if roster_player["type"] == "bot":
        return ["discard_slot_0", "discard_slot_1", "clue_color_0"]
    return ["human_completed_turn"]


def _pregame_bridge_for_player(
    bot_records: list[dict], roster_player_id: str
) -> SubprocessBotBridge:
    for record in bot_records:
        if record["player"]["roster_player_id"] == roster_player_id:
            return record["bridge"]
    raise ValueError(f"No bot bridge for {roster_player_id}.")


def _write_manifest(
    *,
    created_table: CreatedPregameTable,
    replay_dir: Path,
    current_game_index: int,
    completed_games: list[dict],
) -> Path:
    manifest = {
        "table_id": created_table.table_id,
        "mode": created_table.mode,
        "seed": created_table.seed,
        "current_game_index": current_game_index,
        "uses_public_lobby": created_table.uses_public_lobby,
        "completed_games": completed_games,
    }
    manifest_path = replay_dir / f"{created_table.table_id}_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest_path
