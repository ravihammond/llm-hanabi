from __future__ import annotations

import copy
import json
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from llm_hanabi.game_seed_contract import GAME_SEED_CONTRACT_VERSION

from hanabi_live import timing
from hanabi_live.bot_protocol import BotFailureError, SubprocessBotBridge
from hanabi_live.config import attach_layout
from hanabi_live.control_api import CreatedSingleGame, ResearchControlClient
from hanabi_live.hsm_diagnostics import (
    LiveHSMRunDiagnostics,
    debug_capabilities_from_config,
    debug_physical_truth_grants_from_config,
)
from hanabi_live.hsm_inspector import (
    service_hsm_physical_truth_requests,
    service_hsm_snapshot_requests,
)
from hanabi_live.layout import jaxmarl_color_from_hanabi_live_suit
from obl.obl_train.conventions.h_group.config import semantic_profile_from_config

BotFactory = Callable[..., SubprocessBotBridge]
DEFAULT_BOT_ACTION_DELAY_SECONDS = 2.0


def _print_replay_written(path: Path) -> None:
    print(f"replay written: {path}")


def _create_hsm_diagnostics(
    *, created_game: CreatedSingleGame, payload: dict[str, Any]
) -> LiveHSMRunDiagnostics | None:
    capabilities = debug_capabilities_from_config(payload)
    if not capabilities:
        return None
    temporary_root = Path(tempfile.gettempdir()) / "llm-hanabi-hsm-diagnostics"
    temporary_root.mkdir(parents=True, exist_ok=True)
    # A grace period avoids racing another process between directory creation
    # and acquisition of its active-run lease.
    LiveHSMRunDiagnostics.scavenge_abandoned(
        temporary_root,
        older_than_seconds=3600,
    )
    retention = payload.get("hsm_diagnostics") or {}
    retention_root = (
        Path(str(retention["retention_dir"]))
        if retention.get("retain") and retention.get("retention_dir")
        else None
    )
    semantic_profile_id = int(payload["hsm_semantic_profile_id"])
    semantic_profile = semantic_profile_from_config(
        {"HSM_ENABLE_MCVP": semantic_profile_id == 2}
    )
    if int(semantic_profile.profile_id) != semantic_profile_id:
        raise ValueError("resolved HSM semantic profile identity is unsupported")
    return LiveHSMRunDiagnostics(
        run_id=created_game.game_id,
        participant_capabilities=capabilities,
        physical_truth_grants=debug_physical_truth_grants_from_config(payload),
        semantic_profile=semantic_profile,
        temporary_root=temporary_root,
        retention_root=retention_root,
    )


def _start_hsm_attempt(
    diagnostics: LiveHSMRunDiagnostics,
    *,
    generation_id: int,
    created_game: CreatedSingleGame,
    payload: dict[str, Any],
) -> None:
    deck_order = [
        (
            (int(card["color"]), int(card["rank"]))
            if isinstance(card, dict)
            else (int(card[0]), int(card[1]))
        )
        for card in payload["seeded_initial_layout"]["deck_order"]
    ]
    seat_by_roster_index = payload["seeded_initial_layout"]["roster_player_to_seat_id"]
    roster_player_to_seat = {
        str(player["roster_player_id"]): int(
            str(seat_by_roster_index[str(player["roster_index"])]).removeprefix("seat_")
        )
        for player in payload["roster_players"]
    }
    diagnostics.start_game(
        generation_id=generation_id,
        source_id=created_game.game_id,
        deck_order=deck_order,
        roster_player_to_seat=roster_player_to_seat,
    )


def _hsm_player_names_by_seat(payload: dict[str, Any]) -> list[str]:
    players = {
        int(player["roster_index"]): player for player in payload["roster_players"]
    }
    names = []
    for seat, roster_index in enumerate(payload["seeded_initial_layout"]["seat_order"]):
        player = players[int(roster_index)]
        names.append(_player_name_for_seat(payload, player=player, seat=seat))
    return names


def _player_name_for_seat(payload: dict, *, player: dict, seat: int) -> str:
    """Return the configured presentation name for one physical seat."""

    game = payload["game"]
    if game.get("identity_display") == "seat_names":
        return str(game["seat_display_names"][seat])
    return str(player.get("display_name") or f"Player {seat + 1}")


@dataclass
class BotGameMirror:
    """Policy-facing mirror initialized from the resolved game layout."""

    roster_player_id: str
    current_seat_id: str
    deck_order: list[dict]
    known_roster_player_ids: set[str] = field(default_factory=set)
    events: list[dict] = field(default_factory=list)
    policy_env: Any | None = None
    policy_state: Any | None = None
    policy_observation: dict[str, Any] | None = None
    hand_order_by_seat: list[list[int | None]] | None = None
    next_draw_order: int = 0
    rng_counter: int = 0

    @classmethod
    def from_start_game(
        cls, start_game: dict, *, enable_policy_inputs: bool = False
    ) -> "BotGameMirror":
        """Initialize a mirror from explicit start_game metadata."""

        assignment = start_game["roster_player_to_seat_id"]
        controlled_roster_index = str(
            start_game.get("controlled_roster_index", start_game["roster_index"])
        )
        current_seat_id = start_game["current_seat_id"]
        if assignment[controlled_roster_index] != current_seat_id:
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
        mirror = cls(
            roster_player_id=start_game["roster_player_id"],
            current_seat_id=current_seat_id,
            deck_order=start_game["deck_order"],
            known_roster_player_ids=set(start_game.get("known_roster_player_ids", [])),
        )
        if enable_policy_inputs:
            mirror._initialize_policy_inputs(start_game)
        return mirror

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
        if event.get("type") == "action_applied":
            self._apply_policy_action(event)
        self.events.append(event)

    def policy_action_request_payload(self, *, roster_index: int) -> dict[str, Any]:
        """Return the current eval observation and legal-action mask."""

        if (
            self.policy_env is None
            or self.policy_state is None
            or self.policy_observation is None
        ):
            raise BotFailureError(
                "Bot Game Mirror policy inputs are not initialized.",
                report={
                    "failure_type": "mirror_layout_mismatch",
                    "message": "Bot Game Mirror policy inputs are not initialized.",
                },
            )
        agent_id = self.policy_env.agents[roster_index]
        legal_moves = self.policy_env.get_legal_moves(self.policy_state)[agent_id]
        return {
            "observation": _json_array(self.policy_observation[agent_id]),
            "legal_action_mask": _json_array(legal_moves),
        }

    def _initialize_policy_inputs(self, start_game: dict) -> None:
        import contextlib
        import io

        import jax.numpy as jnp

        with contextlib.redirect_stdout(io.StringIO()):
            from jaxmarl.environments.hanabi import Hanabi

        deck_pairs = _deck_pairs(start_game["deck_order"])
        seat_order = [int(roster_index) for roster_index in start_game["seat_order"]]
        self.policy_env = Hanabi(
            num_agents=len(seat_order),
            shuffle_player_order=True,
        )
        deck = self.policy_env._one_hot_encode_deck(
            jnp.asarray(deck_pairs, dtype=jnp.int32)
        )
        self.policy_state = self.policy_env.get_first_state(
            deck,
            jnp.asarray(seat_order, dtype=jnp.int32),
        )
        self.policy_observation = self.policy_env.get_obs(
            self.policy_state,
            self.policy_state,
            self.policy_env.num_moves - 1,
        )
        hand_size = int(self.policy_env.hand_size)
        self.hand_order_by_seat = [
            [seat_index * hand_size + slot_index for slot_index in range(hand_size)]
            for seat_index in range(len(seat_order))
        ]
        self.next_draw_order = len(seat_order) * hand_size

    def _apply_policy_action(self, event: dict) -> None:
        if self.policy_env is None or self.policy_state is None:
            return
        action = event.get("action")
        if not isinstance(action, dict):
            raise BotFailureError(
                "Canonical Public Event action_applied must include an action object.",
                report={
                    "failure_type": "mirror_event_mismatch",
                    "message": "Canonical Public Event action_applied must include an action object.",
                    "event": event,
                },
            )

        import jax
        import numpy as np

        seat_index = int(np.nonzero(np.asarray(self.policy_state.cur_player_idx))[0][0])
        action_index = self._policy_action_index(action, seat_index=seat_index)
        roster_index = int(np.asarray(self.policy_state.seat_order)[seat_index])
        actions = {
            agent_id: self.policy_env.num_moves - 1
            for agent_id in self.policy_env.agents
        }
        actions[self.policy_env.agents[roster_index]] = action_index
        self.rng_counter += 1
        (
            self.policy_observation,
            self.policy_state,
            _rewards,
            _dones,
            _info,
        ) = self.policy_env.step(
            jax.random.PRNGKey(self.rng_counter),
            self.policy_state,
            actions,
        )
        self._update_hand_order(action, seat_index=seat_index)

    def _policy_action_index(self, action: dict, *, seat_index: int) -> int:
        action_type = int(action["type"])
        if action_type in {0, 1}:
            slot = self._slot_for_card_order(seat_index, int(action["target"]))
            return int(self.policy_env.hand_size) + slot if action_type == 0 else slot
        if action_type == 2:
            relative_target = self._relative_target_index(
                seat_index, int(action["target"])
            )
            jaxmarl_color = jaxmarl_color_from_hanabi_live_suit(int(action["value"]))
            return (
                2 * int(self.policy_env.hand_size)
                + relative_target * int(self.policy_env.num_colors)
                + jaxmarl_color
            )
        if action_type == 3:
            relative_target = self._relative_target_index(
                seat_index, int(action["target"])
            )
            rank_index = int(action["value"]) - 1
            return (
                2 * int(self.policy_env.hand_size)
                + (int(self.policy_env.num_agents) - 1)
                * int(self.policy_env.num_colors)
                + relative_target * int(self.policy_env.num_ranks)
                + rank_index
            )
        raise BotFailureError(
            f"Unsupported Canonical Public Event action type {action_type}.",
            report={
                "failure_type": "mirror_event_mismatch",
                "message": f"Unsupported Canonical Public Event action type {action_type}.",
                "action": action,
            },
        )

    def _slot_for_card_order(self, seat_index: int, card_order: int) -> int:
        if self.hand_order_by_seat is None:
            raise BotFailureError("Bot Game Mirror hand order is not initialized.")
        hand = self.hand_order_by_seat[seat_index]
        if card_order not in hand:
            raise BotFailureError(
                "Bot Game Mirror received play/discard for an unknown card order.",
                report={
                    "failure_type": "mirror_event_mismatch",
                    "message": "Bot Game Mirror received play/discard for an unknown card order.",
                    "seat_index": seat_index,
                    "card_order": card_order,
                    "hand_order": hand,
                },
            )
        return hand.index(card_order)

    def _relative_target_index(self, seat_index: int, target_seat_index: int) -> int:
        if self.hand_order_by_seat is None:
            raise BotFailureError("Bot Game Mirror hand order is not initialized.")
        return (target_seat_index - seat_index - 1) % len(self.hand_order_by_seat)

    def _update_hand_order(self, action: dict, *, seat_index: int) -> None:
        action_type = int(action["type"])
        if action_type not in {0, 1}:
            return
        if self.hand_order_by_seat is None:
            raise BotFailureError("Bot Game Mirror hand order is not initialized.")
        hand = self.hand_order_by_seat[seat_index]
        slot = self._slot_for_card_order(seat_index, int(action["target"]))
        hand.pop(slot)
        if self.next_draw_order < len(self.deck_order):
            hand.append(self.next_draw_order)
            self.next_draw_order += 1
        else:
            hand.append(None)


def _deck_pairs(deck_order: list) -> list[tuple[int, int]]:
    pairs = []
    for card in deck_order:
        if isinstance(card, dict):
            pairs.append((int(card["color"]), int(card["rank"])))
        else:
            pairs.append((int(card[0]), int(card[1])))
    return pairs


def _json_array(value: Any) -> list:
    import numpy as np

    return np.asarray(value).tolist()


def _start_game_payload(
    created_game: CreatedSingleGame, payload: dict, player: dict
) -> dict:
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


def run_single_game_live_slice(
    *,
    created_game: CreatedSingleGame,
    payload: dict,
    replay_dir: Path,
    control_client: ResearchControlClient,
    bot_factory: BotFactory = SubprocessBotBridge.from_model_path,
    poll_interval_seconds: float = 0.25,
    timeout_seconds: float | None = None,
    bot_action_delay_seconds: float = DEFAULT_BOT_ACTION_DELAY_SECONDS,
    sleeper: Callable[[float], None] = time.sleep,
    willflame_runtime: Any | None = None,
    willflame_specs: list[Any] | None = None,
    willflame_runtime_started: bool = False,
) -> Path:
    """Run one live Single Game through Hanabi.live and write its Saved Replay."""

    replay_dir.mkdir(parents=True, exist_ok=True)
    all_bot_players = [
        player for player in payload["roster_players"] if player.get("type") == "bot"
    ]
    willflame_players = [
        player for player in all_bot_players if _bot_runtime_kind(player) == "willflame"
    ]
    bot_players = [
        player for player in all_bot_players if _bot_runtime_kind(player) != "willflame"
    ]
    bot_records: dict[str, dict[str, Any]] = {}
    bridges: list[SubprocessBotBridge] = []
    replay_path = replay_dir / f"{created_game.game_id}.json"
    last_event_count = 0
    try:
        if willflame_players:
            if willflame_runtime is None:
                raise BotFailureError(
                    "Willflame live runtime orchestration is required.",
                    report={
                        "failure_type": "unsupported_bot_runtime",
                        "roster_player_ids": [
                            player["roster_player_id"] for player in willflame_players
                        ],
                        "message": "Willflame live runtime orchestration is required.",
                    },
                )
            if not willflame_runtime_started:
                willflame_runtime.start(willflame_specs or [])

        for player in bot_players:
            model_path = _bot_bridge_model_path(player)
            requires_policy_inputs = _bot_runtime_kind(player) == "model"
            bridge = bot_factory(
                roster_player_id=player["roster_player_id"],
                model_path=model_path,
            )
            bridges.append(bridge)
            start_game = _start_game_payload(created_game, payload, player)
            mirror = BotGameMirror.from_start_game(
                start_game,
                enable_policy_inputs=requires_policy_inputs,
            )
            bridge.start_game(start_game)
            bot_records[player["roster_player_id"]] = {
                "player": player,
                "bridge": bridge,
                "mirror": mirror,
                "controlled_roster_index": start_game["controlled_roster_index"],
                "requires_policy_inputs": requires_policy_inputs,
                "last_policy_tick_key": None,
            }

        deadline = (
            None if timeout_seconds is None else time.monotonic() + timeout_seconds
        )
        while deadline is None or time.monotonic() < deadline:
            if willflame_runtime is not None:
                willflame_runtime.assert_healthy()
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
                    terminal_reason=str(status.get("terminal_reason") or "completed"),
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

            raw_roster_player_id = status.get(
                "current_turn_controller_roster_player_id",
                status.get("current_turn_roster_player_id"),
            )
            roster_player_id = (
                None if raw_roster_player_id is None else str(raw_roster_player_id)
            )
            _advance_trained_bot_policy_state_for_turn(
                bot_records,
                current_turn_roster_player_id=roster_player_id,
                event_count=last_event_count,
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
                record = bot_records[roster_player_id]
                bridge = record["bridge"]
                action_request_payload: dict[str, Any] = {}
                if "observation" in status and "legal_action_mask" in status:
                    action_request_payload["observation"] = status["observation"]
                    action_request_payload["legal_action_mask"] = status[
                        "legal_action_mask"
                    ]
                elif record["requires_policy_inputs"]:
                    action_request_payload.update(
                        record["mirror"].policy_action_request_payload(
                            roster_index=record["controlled_roster_index"],
                        )
                    )
                action = bridge.request_action(legal_actions, **action_request_payload)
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
        if willflame_runtime is not None and not willflame_runtime_started:
            willflame_runtime.shutdown()


def run_persistent_single_game(
    *,
    created_game: CreatedSingleGame,
    payload: dict,
    replay_dir: Path,
    control_client: ResearchControlClient,
    layout_resolver: Callable[..., Any] | None = None,
    bot_factory: BotFactory = SubprocessBotBridge.from_model_path,
    poll_interval_seconds: float = 0.25,
    timeout_seconds: float | None = None,
    bot_action_delay_seconds: float = DEFAULT_BOT_ACTION_DELAY_SECONDS,
    sleeper: Callable[[float], None] = time.sleep,
    replay_written: Callable[[Path], None] | None = None,
    willflame_runtime: Any | None = None,
    willflame_specs: list[Any] | None = None,
    willflame_runtime_started: bool = False,
    stop_after_ready: bool = False,
) -> None:
    """Run a persistent Single Game session until interruption or readiness."""

    if layout_resolver is None:
        from hanabi_live.adapters.jaxmarl_layout import resolve_seeded_initial_layout

        layout_resolver = resolve_seeded_initial_layout
    if replay_written is None:
        replay_written = _print_replay_written

    replay_dir.mkdir(parents=True, exist_ok=True)
    all_bot_players = [
        player for player in payload["roster_players"] if player.get("type") == "bot"
    ]
    willflame_players = [
        player for player in all_bot_players if _bot_runtime_kind(player) == "willflame"
    ]
    bot_players = [
        player for player in all_bot_players if _bot_runtime_kind(player) != "willflame"
    ]
    bridges: dict[str, SubprocessBotBridge] = {}
    attempt_counts: dict[int, int] = {}
    current_payload = copy.deepcopy(payload)
    session_id = created_game.game_id
    willflame_started_here = False
    active_context: tuple[CreatedSingleGame, dict, Path] | None = None
    diagnostics = _create_hsm_diagnostics(
        created_game=created_game,
        payload=payload,
    )
    hsm_generation_id = int(created_game.hsm_archive_generation_id)
    if diagnostics is not None and hsm_generation_id < 1:
        # HSM inspection is optional game telemetry. An older Hanabi.live
        # server cannot provide a safely correlated archive, but it must not
        # prevent the authoritative game and bot runtimes from starting.
        diagnostics.disable_after_internal_defect(
            ValueError("Hanabi.live omitted the initial HSM Archive Generation ID")
        )
        diagnostics.close()
        diagnostics = None

    try:
        if willflame_players and willflame_runtime is None:
            raise BotFailureError(
                "Willflame live runtime orchestration is required.",
                report={
                    "failure_type": "unsupported_bot_runtime",
                    "roster_player_ids": [
                        player["roster_player_id"] for player in willflame_players
                    ],
                    "message": "Willflame live runtime orchestration is required.",
                },
            )
        if willflame_runtime is not None and not willflame_runtime_started:
            willflame_runtime.start(willflame_specs or [])
            willflame_started_here = True
        for player in bot_players:
            roster_player_id = player["roster_player_id"]
            bridges[roster_player_id] = bot_factory(
                roster_player_id=roster_player_id,
                model_path=_bot_bridge_model_path(player),
            )

        while True:
            game_index = int(current_payload["game"]["game_index"])
            attempt_counts[game_index] = attempt_counts.get(game_index, 0) + 1
            attempt_number = attempt_counts[game_index]
            attempt_game = _persistent_attempt_game(
                session=created_game,
                payload=current_payload,
                attempt_number=attempt_number,
            )
            replay_path = replay_dir / f"{attempt_game.game_id}.json"
            active_context = (attempt_game, current_payload, replay_path)
            if diagnostics is not None:
                _start_hsm_attempt(
                    diagnostics,
                    generation_id=hsm_generation_id,
                    created_game=attempt_game,
                    payload=current_payload,
                )
            bot_records = _start_persistent_attempt_bots(
                bot_players=bot_players,
                bridges=bridges,
                created_game=attempt_game,
                payload=current_payload,
            )
            if not willflame_players:
                timing.mark("operational_ready")
            if stop_after_ready:
                return
            next_payload = _run_persistent_attempt(
                session_id=session_id,
                created_game=attempt_game,
                payload=current_payload,
                replay_path=replay_path,
                control_client=control_client,
                layout_resolver=layout_resolver,
                bot_records=bot_records,
                poll_interval_seconds=poll_interval_seconds,
                timeout_seconds=timeout_seconds,
                bot_action_delay_seconds=bot_action_delay_seconds,
                sleeper=sleeper,
                replay_written=replay_written,
                willflame_runtime=willflame_runtime,
                hsm_diagnostics=diagnostics,
            )
            current_payload = next_payload
            if diagnostics is not None:
                hsm_generation_id = int(next_payload["_hsm_archive_generation_id"])
            active_context = None
    except BotFailureError as exc:
        if active_context is not None:
            attempt_game, attempt_payload, replay_path = active_context
            _write_failure_artifact(
                created_game=attempt_game,
                payload=attempt_payload,
                actions=[],
                replay_path=replay_path,
                failure=exc.report,
            )
        raise
    except Exception as exc:
        failure = {"failure_type": "bot_failure", "message": str(exc)}
        if active_context is not None:
            attempt_game, attempt_payload, replay_path = active_context
            _write_failure_artifact(
                created_game=attempt_game,
                payload=attempt_payload,
                actions=[],
                replay_path=replay_path,
                failure=failure,
            )
        raise BotFailureError(str(exc), report=failure) from exc
    finally:
        for roster_player_id, bridge in bridges.items():
            with timing.span(f"shutdown.bot.{roster_player_id}"):
                bridge.shutdown()
        if willflame_runtime is not None and willflame_started_here:
            willflame_runtime.shutdown()
        if diagnostics is not None:
            diagnostics.close()


def _persistent_attempt_game(
    *,
    session: CreatedSingleGame,
    payload: dict,
    attempt_number: int,
) -> CreatedSingleGame:
    game = payload["game"]
    game_id = (
        f"{session.game_id}_game_{int(game['game_index']):04d}"
        f"_attempt_{attempt_number:04d}"
    )
    return CreatedSingleGame(
        game_id=game_id,
        mode="single_game",
        game_seed=int(game["game_seed"]),
        layout_source="payload",
        seat_order=list(payload["seeded_initial_layout"]["seat_order"]),
        join_links=session.join_links,
        table_id=session.table_id,
    )


def _start_persistent_attempt_bots(
    *,
    bot_players: list[dict],
    bridges: dict[str, SubprocessBotBridge],
    created_game: CreatedSingleGame,
    payload: dict,
) -> dict[str, dict[str, Any]]:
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


def _run_persistent_attempt(
    *,
    session_id: str,
    created_game: CreatedSingleGame,
    payload: dict,
    replay_path: Path,
    control_client: ResearchControlClient,
    layout_resolver: Callable[..., Any],
    bot_records: dict[str, dict[str, Any]],
    poll_interval_seconds: float,
    timeout_seconds: float | None,
    bot_action_delay_seconds: float,
    sleeper: Callable[[float], None],
    replay_written: Callable[[Path], None] | None,
    willflame_runtime: Any | None,
    hsm_diagnostics: LiveHSMRunDiagnostics | None = None,
) -> dict:
    last_event_count = 0
    completed = False
    deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds

    while True:
        if not completed and deadline is not None and time.monotonic() >= deadline:
            raise BotFailureError(
                "Timed out waiting for live Single Game completion.",
                report={
                    "failure_type": "live_game_timeout",
                    "message": "Timed out waiting for live Single Game completion.",
                    "game_id": created_game.game_id,
                    "timeout_seconds": timeout_seconds,
                },
            )
        if willflame_runtime is not None:
            willflame_runtime.assert_healthy()
        status = control_client.get_session_status(session_id)
        if hsm_diagnostics is not None:
            server_generation = status.get("hsm_archive_generation_id")
            if (
                isinstance(server_generation, bool)
                or not isinstance(server_generation, int)
                or server_generation != hsm_diagnostics.active_generation_id
            ):
                hsm_diagnostics.disable_after_internal_defect(
                    ValueError(
                        "Hanabi.live HSM Archive Generation does not match the "
                        "active diagnostic archive"
                    )
                )
        events = list(status.get("canonical_public_events") or [])
        legal_by_boundary = status.get("hsm_legal_actions_by_boundary") or {}
        for event in events[last_event_count:]:
            if hsm_diagnostics is not None and event.get("type") == "action_applied":
                boundary = int(event["turn_index"])
                legal_actions = legal_by_boundary.get(str(boundary))
                if legal_actions is None:
                    legal_actions = legal_by_boundary.get(boundary)
                if legal_actions is None:
                    hsm_diagnostics.disable_after_internal_defect(
                        ValueError(
                            "Hanabi.live omitted the authority legal-action projection "
                            f"for Replay Boundary {boundary}"
                        )
                    )
                else:
                    hsm_diagnostics.accept_action(
                        event=event,
                        legal_actions=list(legal_actions),
                    )
            for record in bot_records.values():
                record["mirror"].apply_public_event(event)
                record["bridge"].send_public_event(event)
        last_event_count = len(events)
        if hsm_diagnostics is not None:
            try:
                if status.get("active_game_started") and not status.get(
                    "game_finished"
                ):
                    hsm_diagnostics.publish_current_legal_actions(
                        list(status.get("legal_actions") or [])
                    )
                service_hsm_snapshot_requests(
                    list(status.get("hsm_snapshot_requests") or []),
                    diagnostics=hsm_diagnostics,
                    control_client=control_client,
                    session_id=session_id,
                    player_names=_hsm_player_names_by_seat(payload),
                )
                service_hsm_physical_truth_requests(
                    list(status.get("hsm_physical_truth_requests") or []),
                    diagnostics=hsm_diagnostics,
                    control_client=control_client,
                    session_id=session_id,
                )
            except Exception as exc:
                hsm_diagnostics.disable_after_internal_defect(exc)

        if status.get("game_finished") and not completed:
            replay = _replay_payload(
                created_game=created_game,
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
                json.dumps(replay, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            completed = True
            if replay_written is not None:
                replay_written(replay_path)

        restart_request = status.get("restart_request")
        if isinstance(restart_request, dict):
            if not completed:
                _end_persistent_attempt_bots(
                    bot_records,
                    final_score=0,
                    terminal_reason="restarted",
                    replay_path=None,
                    num_actions=len(status.get("actions") or []),
                )
            return _apply_persistent_restart(
                session_id=session_id,
                payload=payload,
                restart_request=restart_request,
                control_client=control_client,
                layout_resolver=layout_resolver,
                require_hsm_generation=hsm_diagnostics is not None,
            )

        if completed:
            sleeper(poll_interval_seconds)
            continue

        raw_roster_player_id = status.get(
            "current_turn_controller_roster_player_id",
            status.get("current_turn_roster_player_id"),
        )
        roster_player_id = (
            None if raw_roster_player_id is None else str(raw_roster_player_id)
        )
        _advance_trained_bot_policy_state_for_turn(
            bot_records,
            current_turn_roster_player_id=roster_player_id,
            event_count=last_event_count,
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
            record = bot_records[roster_player_id]
            action_request_payload: dict[str, Any] = {}
            if "observation" in status and "legal_action_mask" in status:
                action_request_payload["observation"] = status["observation"]
                action_request_payload["legal_action_mask"] = status[
                    "legal_action_mask"
                ]
            elif record["requires_policy_inputs"]:
                action_request_payload.update(
                    record["mirror"].policy_action_request_payload(
                        roster_index=record["controlled_roster_index"],
                    )
                )
            action = record["bridge"].request_action(
                legal_actions,
                **action_request_payload,
            )
            if bot_action_delay_seconds > 0:
                sleeper(bot_action_delay_seconds)
            control_client.submit_bot_action(
                session_id,
                roster_player_id=roster_player_id,
                action=action,
            )
            continue

        sleeper(poll_interval_seconds)


def _end_persistent_attempt_bots(
    bot_records: dict[str, dict[str, Any]],
    *,
    final_score: int,
    terminal_reason: str,
    replay_path: str | None,
    num_actions: int,
) -> None:
    for record in bot_records.values():
        record["bridge"].end_game(
            {
                "final_score": final_score,
                "terminal_reason": terminal_reason,
                "replay_path": replay_path,
                "summary": {"num_actions": num_actions},
            }
        )


def _apply_persistent_restart(
    *,
    session_id: str,
    payload: dict,
    restart_request: dict,
    control_client: ResearchControlClient,
    layout_resolver: Callable[..., Any],
    require_hsm_generation: bool = False,
) -> dict:
    restart_kind = restart_request.get("kind")
    if restart_kind not in {"same_seed", "next_game"}:
        raise BotFailureError(
            f"Unknown Single Game restart kind {restart_kind!r}.",
            report={
                "failure_type": "invalid_restart_request",
                "restart_request": restart_request,
            },
        )

    next_payload = copy.deepcopy(payload)
    game_index = int(payload["game"]["game_index"])
    if restart_kind == "next_game":
        game_index += 1
    game_seed = int(payload["game"]["seed"]) + game_index
    next_payload["game"] = {
        **next_payload["game"],
        "game_index": game_index,
        "game_seed": game_seed,
    }
    if restart_kind == "next_game":
        layout = layout_resolver(
            game_seed,
            num_players=len(payload["roster_players"]),
        )
        next_payload = attach_layout(next_payload, layout)

    restart_payload = {
        "request_id": int(restart_request["request_id"]),
        "game_index": game_index,
        "game_seed": game_seed,
        "seeded_initial_layout": copy.deepcopy(next_payload["seeded_initial_layout"]),
    }
    if "controller_seat_assignments" in next_payload:
        restart_payload["controller_seat_assignments"] = copy.deepcopy(
            next_payload["controller_seat_assignments"]
        )
    restart_status = control_client.restart_single_game(session_id, restart_payload)
    archive_generation_id = restart_status.get("hsm_archive_generation_id")
    if require_hsm_generation and (
        isinstance(archive_generation_id, bool)
        or not isinstance(archive_generation_id, int)
        or archive_generation_id < 1
    ):
        raise BotFailureError(
            "Hanabi.live restart omitted the HSM Archive Generation ID.",
            report={
                "failure_type": "hsm_archive_generation_mismatch",
                "message": (
                    "Hanabi.live restart omitted the HSM Archive Generation ID."
                ),
            },
        )
    if isinstance(archive_generation_id, int) and not isinstance(
        archive_generation_id,
        bool,
    ):
        next_payload["_hsm_archive_generation_id"] = archive_generation_id
    return next_payload


def _advance_trained_bot_policy_state_for_turn(
    bot_records: dict[str, dict[str, Any]],
    *,
    current_turn_roster_player_id: str | None,
    event_count: int,
) -> None:
    """Advance trained bot policy state once for the current public turn."""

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
