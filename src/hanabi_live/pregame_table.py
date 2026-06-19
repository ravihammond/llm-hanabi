from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Callable

from hanabi_live.bot_protocol import SubprocessBotBridge
from hanabi_live.control_api import CreatedPregameTable, CreatedSingleGame
from hanabi_live.layout import SeededInitialLayout
from hanabi_live.single_game import (
    BotFactory,
    BotGameMirror,
    _drive_acceptance_smoke_game,
    _replay_payload,
    _start_game_payload,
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
) -> Path:
    """Run a local Pregame Table repeated-game smoke path and write artifacts."""

    replay_dir.mkdir(parents=True, exist_ok=True)
    bot_players = [
        player for player in payload["roster_players"] if player.get("type") == "bot"
    ]
    bridges = {
        player["roster_player_id"]: bot_factory(
            roster_player_id=player["roster_player_id"],
            model_path=player["model_path"],
        )
        for player in bot_players
    }
    completed_games: list[dict] = []
    try:
        for game_index in range(games_to_complete):
            game_payload, created_game, replay_path = _resolve_table_game(
                created_table=created_table,
                payload=payload,
                replay_dir=replay_dir,
                game_index=game_index,
                layout_resolver=layout_resolver,
            )
            if layout_publisher is not None:
                layout_publisher(
                    {
                        "game_index": game_payload["game"]["game_index"],
                        "game_seed": game_payload["game"]["game_seed"],
                        "seeded_initial_layout": game_payload["seeded_initial_layout"],
                    }
                )
            bot_records = []
            for player in bot_players:
                bridge = bridges[player["roster_player_id"]]
                start_game = _start_game_payload(created_game, game_payload, player)
                mirror = BotGameMirror.from_start_game(start_game)
                bridge.start_game(start_game)
                bot_records.append(
                    {"player": player, "bridge": bridge, "mirror": mirror}
                )

            actions = _drive_acceptance_smoke_game(bot_records, game_payload)
            replay = _replay_payload(
                created_game=created_game,
                payload=game_payload,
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
        return _write_manifest(
            created_table=created_table,
            replay_dir=replay_dir,
            current_game_index=created_table.current_game_index + games_to_complete,
            completed_games=completed_games,
        )
    finally:
        for bridge in bridges.values():
            bridge.shutdown()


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
    game_payload["seeded_initial_layout"] = layout.to_dict()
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
