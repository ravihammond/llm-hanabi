"""Share authoritative Single Game payloads, bot messages, and Saved Replays."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from rl.game.game_seed_contract import GAME_SEED_CONTRACT_VERSION
from hanabi_live import timing
from hanabi_live.action_codec import decode_action_prefix
from hanabi_live.bot_game_mirror import BotGameMirror
from hanabi_live.bot_protocol import BotFailureError, SubprocessBotBridge
from hanabi_live.config import attach_layout
from hanabi_live.control_api import CreatedSingleGame, ResearchControlClient

BotFactory = Callable[..., SubprocessBotBridge]
DEFAULT_BOT_ACTION_DELAY_SECONDS = 2.0


def _print_replay_written(path: Path) -> None:
    """Announce the Saved Replay produced by a completed Game Attempt.

    Args:
        path: Path of the saved replay artifact.
    """

    # Keep the replay destination visible in the ordinary host output.
    print(f"replay written: {path}")


def _player_name_for_seat(payload: dict, *, player: dict, seat: int) -> str:
    """Return the configured presentation name for one physical seat.

    Args:
        payload: Game configuration and authoritative layout payload.
        player: Resolved player metadata.
        seat: Zero-based physical seat index.

    Returns:
        Configured physical-seat name or the existing player-name fallback.
    """

    # Explicit seat names take precedence over configured player identities.
    game = payload["game"]
    if game.get("identity_display") == "seat_names":
        return str(game["seat_display_names"][seat])
    return str(player.get("display_name") or f"Player {seat + 1}")


def _start_game_payload(
    created_game: CreatedSingleGame, payload: dict, player: dict
) -> dict:
    """Describe one physical seat and its seeded layout to a bot.

    Args:
        created_game: Created game metadata and session links.
        payload: Game configuration and authoritative layout payload.
        player: Resolved player metadata.

    Returns:
        Bot start message describing its controller, seat, and seeded layout.
    """

    # Translate controller assignments back into the physical seat in this layout.
    layout = payload["seeded_initial_layout"]
    roster_index = player["roster_index"]
    current_seat_id = payload.get("controller_seat_assignments", {}).get(
        player["roster_player_id"],
        layout["roster_player_to_seat_id"][str(roster_index)],
    )
    seat_index = int(str(current_seat_id).removeprefix("seat_"))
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
        "controlled_roster_index": int(layout["seat_order"][seat_index]),
        "current_seat_id": current_seat_id,
        "runtime": copy.deepcopy(player.get("runtime")),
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
    """Describe a completed Game Attempt as a reproducible Saved Replay.

    Args:
        created_game: Created game metadata and session links.
        payload: Game configuration and authoritative layout payload.
        actions: Ordered actions recorded during the game.
        replay_path: Destination path of the game replay.
        final_score: Final score reported by the game authority.
        terminal_reason: Reason the game attempt ended.

    Returns:
        Saved replay payload with seed, physical seats, actions, and outcome.
    """

    # Record the shared seed-contract version alongside the authoritative layout.
    game = payload["game"]
    return {
        "game_id": created_game.game_id,
        "seed": game["seed"],
        "game_index": game["game_index"],
        "game_seed": game["game_seed"],
        "game_seed_contract_version": GAME_SEED_CONTRACT_VERSION,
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
    """Save the partial replay and the original runtime failure details.

    Args:
        created_game: Created game metadata and session links.
        payload: Game configuration and authoritative layout payload.
        actions: Ordered actions recorded during the game.
        replay_path: Destination path of the game replay.
        failure: Original structured bot failure report.

    Returns:
        Path of the written partial replay and failure report.
    """

    # Keep the original failure report together with the partial replay.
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
    """Resolve presentation metadata in physical seat order.

    Args:
        payload: Game configuration and authoritative layout payload.

    Returns:
        Roster and controller presentation metadata in physical seat order.
    """

    # Describe physical seats separately from any reassigned controllers.
    layout = payload["seeded_initial_layout"]
    controller_by_seat = {
        seat_id: controller_id
        for controller_id, seat_id in payload.get(
            "controller_seat_assignments", {}
        ).items()
    }
    players = []
    for seat_index, roster_index in enumerate(layout["seat_order"]):
        roster_player = payload["roster_players"][roster_index]
        player = {
            "seat_id": f"seat_{seat_index}",
            "roster_player_id": roster_player["roster_player_id"],
            "type": roster_player["type"],
        }
        controller_id = controller_by_seat.get(f"seat_{seat_index}")
        if controller_id is not None:
            player["controller_roster_player_id"] = controller_id
        if "runtime" in roster_player:
            player["runtime"] = copy.deepcopy(roster_player["runtime"])
        if payload["game"].get("identity_display") == "seat_names":
            player["display_name"] = _player_name_for_seat(
                payload,
                player=roster_player,
                seat=seat_index,
            )
        players.append(player)
    return players


def _bot_runtime_kind(player: dict) -> str:
    """Resolve the bot runtime from current or legacy roster metadata.

    Args:
        player: Resolved player metadata.

    Returns:
        Configured runtime kind or the existing legacy metadata fallback.
    """

    # Prefer current runtime metadata before interpreting legacy model paths.
    runtime = player.get("runtime")
    if isinstance(runtime, dict) and isinstance(runtime.get("kind"), str):
        return str(runtime["kind"])
    model_path = player.get("model_path")
    if model_path == "builtin://random":
        return "random"
    if isinstance(model_path, str):
        return "model"
    return "unknown"


def _bot_bridge_model_path(player: dict) -> str:
    """Resolve the bridge entrypoint for supported repository bots.

    Args:
        player: Resolved player metadata.

    Returns:
        Supported model path or built-in random bot bridge identifier.
    """

    # Unsupported runtimes retain their structured bridge failure reports.
    runtime = player.get("runtime")
    if isinstance(runtime, dict):
        kind = runtime.get("kind")
        if kind == "random":
            return "builtin://random"
        if kind == "model":
            path = runtime.get("path")
            if isinstance(path, str) and path:
                return path
        if kind == "willflame":
            raise BotFailureError(
                "Willflame live runtime orchestration is not implemented in this slice.",
                report={
                    "failure_type": "unsupported_bot_runtime",
                    "roster_player_id": player.get("roster_player_id"),
                    "runtime": copy.deepcopy(runtime),
                    "message": "Willflame live runtime orchestration is not implemented in this slice.",
                },
            )
    model_path = player.get("model_path")
    if isinstance(model_path, str) and model_path:
        return model_path
    raise BotFailureError(
        "Bot player has no supported runtime metadata.",
        report={
            "failure_type": "unsupported_bot_runtime",
            "roster_player_id": player.get("roster_player_id"),
            "player": player,
        },
    )


def _persistent_attempt_game(
    *,
    session: CreatedSingleGame,
    payload: dict,
    attempt_number: int,
) -> CreatedSingleGame:
    """Retain session links while naming the replacement Game Attempt.

    Args:
        session: Persistent single-game session metadata.
        payload: Game configuration and authoritative layout payload.
        attempt_number: Number identifying the replacement game attempt.

    Returns:
        Replacement game metadata retaining the persistent session links.
    """

    # Replace attempt-specific fields while retaining persistent session links.
    game = payload["game"]
    game_id = (
        f"{session.game_id}_game_{int(game['game_index']):04d}"
        f"_attempt_{attempt_number:04d}"
    )
    return replace(
        session,
        game_id=game_id,
        mode="single_game",
        game_seed=int(game["game_seed"]),
        layout_source="payload",
        seat_order=list(payload["seeded_initial_layout"]["seat_order"]),
    )


def _start_persistent_attempt_bots(
    *,
    bot_players: list[dict],
    bridges: dict[str, SubprocessBotBridge],
    created_game: CreatedSingleGame,
    payload: dict,
) -> dict[str, dict[str, Any]]:
    """Start each retained bot bridge against the new Game Attempt.

    Args:
        bot_players: Configured bot players requiring subprocess bridges.
        bridges: Retained bot bridges keyed by roster player ID.
        created_game: Created game metadata and session links.
        payload: Game configuration and authoritative layout payload.

    Returns:
        Started bridge and mirror records keyed by roster player ID.
    """

    # Trained bots require policy inputs while other mirrors retain public state.
    bot_records: dict[str, dict[str, Any]] = {}
    for player in bot_players:
        bridge = bridges[player["roster_player_id"]]
        start_game = _start_game_payload(created_game, payload, player)
        requires_policy_inputs = _bot_runtime_kind(player) == "model"
        mirror = BotGameMirror.from_start_game(
            start_game,
            enable_policy_inputs=requires_policy_inputs,
        )
        with timing.span(f"bot.{player['roster_player_id']}.start_game"):
            bridge.start_game(start_game)
        bot_records[player["roster_player_id"]] = {
            "player": player,
            "bridge": bridge,
            "mirror": mirror,
            "controlled_roster_index": start_game["controlled_roster_index"],
            "requires_policy_inputs": requires_policy_inputs,
            "last_policy_tick_key": None,
        }
    return bot_records


def _end_persistent_attempt_bots(
    bot_records: dict[str, dict[str, Any]],
    *,
    final_score: int,
    terminal_reason: str,
    replay_path: str | None,
    num_actions: int,
) -> None:
    """Deliver the final attempt summary to every retained bot bridge.

    Args:
        bot_records: Bridge and mirror records for the active game.
        final_score: Final score reported by the game authority.
        terminal_reason: Reason the game attempt ended.
        replay_path: Destination path of the game replay.
        num_actions: Number of actions in the completed attempt.
    """

    # Deliver the same terminal summary to every retained bot bridge.
    for record in bot_records.values():
        record["bridge"].end_game(
            {
                "final_score": final_score,
                "terminal_reason": terminal_reason,
                "replay_path": replay_path,
                "summary": {"num_actions": num_actions},
            }
        )


def _restart_game_payload(
    payload: dict,
    restart_request: dict,
    layout_resolver: Callable[..., Any],
) -> dict:
    """Resolve replacement run coordinates while retaining the session settings.

    Args:
        payload: Current game configuration and authoritative layout.
        restart_request: Target captured by the authority's restart controller.
        layout_resolver: Callable resolving the seeded initial layout.

    Returns:
        Independent replacement configuration without the old startup prefix.

    Raises:
        BotFailureError: The authority supplied an unsupported restart kind.
    """
    # Resolve all restart choices in one place so subsequent restarts share a base.
    restart_kind = restart_request.get("kind")
    if restart_kind not in {"same_seed", "next_game", "exact_game"}:
        raise BotFailureError(
            f"Unknown Single Game restart kind {restart_kind!r}.",
            report={
                "failure_type": "invalid_restart_request",
                "restart_request": restart_request,
            },
        )

    next_payload = copy.deepcopy(payload)
    next_payload.pop("initial_actions", None)
    game = next_payload["game"]
    if restart_kind == "exact_game":
        game.update(seed=int(restart_request["game_seed"]), game_index=0)
    elif restart_kind == "next_game":
        game["game_index"] = int(game["game_index"]) + 1
    game["game_seed"] = int(game["seed"]) + int(game["game_index"])

    # Same-seed retries retain the exact layout; other targets resolve a new one.
    if restart_kind != "same_seed":
        layout = layout_resolver(
            game["game_seed"],
            num_players=len(payload["roster_players"]),
        )
        next_payload = attach_layout(next_payload, layout)
    return next_payload


def _apply_persistent_restart(
    *,
    session_id: str,
    payload: dict,
    restart_request: dict,
    control_client: ResearchControlClient,
    layout_resolver: Callable[..., Any],
) -> dict:
    """Apply a captured restart through the existing authority replacement API.

    Args:
        session_id: Persistent live session identifier.
        payload: Current game configuration and authoritative layout.
        restart_request: Same-seed, next-game, or exact-game target.
        control_client: Client applying the authoritative restart.
        layout_resolver: Callable resolving the seeded initial layout.

    Returns:
        Resolved replacement configuration for the next session attempt.
    """
    # Resolve the target without changing the active attempt's configuration.
    next_payload = _restart_game_payload(payload, restart_request, layout_resolver)
    layout = next_payload["seeded_initial_layout"]

    restart_payload = {
        "request_id": int(restart_request["request_id"]),
        "game_index": next_payload["game"]["game_index"],
        "game_seed": next_payload["game"]["game_seed"],
        "seeded_initial_layout": copy.deepcopy(layout),
    }
    if "controller_seat_assignments" in next_payload:
        restart_payload["controller_seat_assignments"] = copy.deepcopy(
            next_payload["controller_seat_assignments"]
        )
    # Imported IDs use the same hand-order translation as command-line presets.
    if restart_request["kind"] == "exact_game":
        restart_payload["initial_actions"] = decode_action_prefix(
            restart_request.get("preset_actions", ()),
            num_players=len(next_payload["roster_players"]),
            deck_size=len(layout["deck_order"]),
        )
    control_client.restart_single_game(session_id, restart_payload)
    return next_payload


def _advance_trained_bot_policy_state_for_turn(
    bot_records: dict[str, dict[str, Any]],
    *,
    current_turn_roster_player_id: str | None,
    event_count: int,
) -> None:
    """Advance trained bot policy state once for the current public turn.

    Args:
        bot_records: Bridge and mirror records for the active game.
        current_turn_roster_player_id: Configured player whose public turn is active.
        event_count: Public event count identifying this policy tick.
    """

    # The event-count/player key prevents duplicate recurrent updates.
    if current_turn_roster_player_id is None:
        return
    tick_key = (event_count, current_turn_roster_player_id)
    for record in bot_records.values():
        if not record["requires_policy_inputs"]:
            continue
        if record.get("last_policy_tick_key") == tick_key:
            continue
        bridge = record["bridge"]
        send_policy_observation = getattr(bridge, "send_policy_observation", None)
        if send_policy_observation is None:
            continue
        policy_payload = record["mirror"].policy_action_request_payload(
            roster_index=record["controlled_roster_index"],
        )
        send_policy_observation(**policy_payload)
        record["last_policy_tick_key"] = tick_key
