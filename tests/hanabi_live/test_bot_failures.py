from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from hanabi_live import timing
from hanabi_live.bot_protocol import BotProtocolError, SubprocessBotBridge
from hanabi_live.control_api import CreatedSingleGame
from hanabi_live.layout import CARD_COUNTS_BY_RANK, NUM_COLORS
from hanabi_live.single_game import (
    DEFAULT_BOT_ACTION_DELAY_SECONDS,
    BotFailureError,
    BotGameMirror,
    run_single_game_live_slice,
)


def _valid_deck_order() -> list[dict[str, int]]:
    deck = []
    for color in range(NUM_COLORS):
        for rank, count in enumerate(CARD_COUNTS_BY_RANK):
            deck.extend({"color": color, "rank": rank} for _ in range(count))
    return deck


def _payload() -> dict[str, Any]:
    return {
        "mode": "single_game",
        "game": {
            "seed": 400,
            "game_index": 7,
            "game_seed": 407,
            "identity_display": "anonymous",
            "chat_enabled": False,
        },
        "roster_players": [
            {
                "roster_index": 0,
                "roster_player_id": "roster_player_0",
                "type": "human",
                "location": "local",
            },
            {
                "roster_index": 1,
                "roster_player_id": "roster_player_1",
                "type": "bot",
                "model_path": "builtin://random",
            },
        ],
        "seeded_initial_layout": {
            "deck_order": [{"color": 0, "rank": 0}],
            "seat_order": [1, 0],
            "roster_player_to_seat_id": {"0": "seat_1", "1": "seat_0"},
        },
    }


def _created_game() -> CreatedSingleGame:
    return CreatedSingleGame(
        game_id="single_game_407",
        mode="single_game",
        game_seed=407,
        layout_source="payload",
        seat_order=[1, 0],
        join_links={"roster_player_0": "http://127.0.0.1:8081/join/local-human"},
    )


class IllegalActionBridge:
    def __init__(self, *, roster_player_id: str, model_path: str) -> None:
        self.roster_player_id = roster_player_id
        self.model_path = model_path

    def start_game(self, payload: dict[str, Any]) -> None:
        return None

    def send_public_event(self, event: dict[str, Any]) -> None:
        return None

    def request_action(self, legal_actions: list[str]) -> str:
        raise BotFailureError(
            "Bot roster_player_1 selected illegal action 'play_slot_9'.",
            report={
                "failure_type": "invalid_action",
                "roster_player_id": self.roster_player_id,
                "action_request": {"legal_actions": legal_actions},
                "action_response": {
                    "type": "action_response",
                    "action": "play_slot_9",
                },
            },
        )

    def shutdown(self) -> None:
        return None


class BotTurnControlClient:
    def get_session_status(self, game_id: str) -> dict[str, Any]:
        assert game_id == "single_game_407"
        return {
            "game_id": game_id,
            "active_game_started": True,
            "game_finished": False,
            "current_turn_roster_player_id": "roster_player_1",
            "legal_actions": ['{"type":0,"target":0,"value":0}'],
            "canonical_public_events": [],
            "actions": [],
        }

    def submit_bot_action(
        self, game_id: str, *, roster_player_id: str, action: str
    ) -> dict[str, Any]:
        raise AssertionError("invalid bot action should fail before submission")


def test_bot_action_uses_two_second_default_delay_before_submission(
    tmp_path: Path,
) -> None:
    events: list[object] = []

    class DelayedActionBridge:
        def __init__(self, *, roster_player_id: str, model_path: str) -> None:
            self.roster_player_id = roster_player_id
            self.model_path = model_path

        def start_game(self, payload: dict[str, Any]) -> None:
            events.append("start_game")

        def send_public_event(self, event: dict[str, Any]) -> None:
            events.append(("public_event", event["type"]))

        def request_action(self, legal_actions: list[str]) -> str:
            events.append("request_action")
            return legal_actions[0]

        def end_game(self, payload: dict[str, Any]) -> None:
            events.append("end_game")

        def shutdown(self) -> None:
            events.append("shutdown")

    class CompletingControlClient:
        submitted = False

        def get_session_status(self, game_id: str) -> dict[str, Any]:
            if not self.submitted:
                return {
                    "game_id": game_id,
                    "active_game_started": True,
                    "game_finished": False,
                    "current_turn_roster_player_id": "roster_player_1",
                    "legal_actions": ['{"type":0,"target":0,"value":0}'],
                    "canonical_public_events": [],
                    "actions": [],
                }
            return {
                "game_id": game_id,
                "active_game_started": True,
                "game_finished": True,
                "current_turn_roster_player_id": None,
                "legal_actions": [],
                "canonical_public_events": [],
                "actions": [{"turn_index": 0, "type": 0, "target": 0, "value": 0}],
                "final_score": 1,
                "terminal_reason": "normal",
            }

        def submit_bot_action(
            self, game_id: str, *, roster_player_id: str, action: str
        ) -> dict[str, Any]:
            events.append(("submit", roster_player_id, action))
            self.submitted = True
            return {"ok": True}

    replay_path = run_single_game_live_slice(
        created_game=_created_game(),
        payload=_payload(),
        replay_dir=tmp_path,
        control_client=CompletingControlClient(),  # type: ignore[arg-type]
        bot_factory=DelayedActionBridge,
        poll_interval_seconds=0,
        timeout_seconds=1,
        sleeper=lambda seconds: events.append(("sleep", seconds)),
    )

    assert replay_path.exists()
    assert ("sleep", DEFAULT_BOT_ACTION_DELAY_SECONDS) in events
    assert events.index("request_action") < events.index(
        ("sleep", DEFAULT_BOT_ACTION_DELAY_SECONDS)
    )
    assert events.index(("sleep", DEFAULT_BOT_ACTION_DELAY_SECONDS)) < events.index(
        ("submit", "roster_player_1", '{"type":0,"target":0,"value":0}')
    )


def test_live_slice_without_timeout_waits_through_human_turns(
    tmp_path: Path,
) -> None:
    events: list[object] = []

    class RecordingBridge:
        def __init__(self, *, roster_player_id: str, model_path: str) -> None:
            self.roster_player_id = roster_player_id
            self.model_path = model_path

        def start_game(self, payload: dict[str, Any]) -> None:
            events.append("start_game")

        def send_public_event(self, event: dict[str, Any]) -> None:
            events.append(("public_event", event["type"]))

        def request_action(self, legal_actions: list[str]) -> str:
            raise AssertionError("human turn should not request a bot action")

        def end_game(self, payload: dict[str, Any]) -> None:
            events.append(("end_game", payload["final_score"]))

        def shutdown(self) -> None:
            events.append("shutdown")

    class SlowHumanControlClient:
        def __init__(self) -> None:
            self.polls = 0

        def get_session_status(self, game_id: str) -> dict[str, Any]:
            self.polls += 1
            if self.polls < 5:
                return {
                    "game_id": game_id,
                    "active_game_started": True,
                    "game_finished": False,
                    "current_turn_roster_player_id": "roster_player_0",
                    "legal_actions": [],
                    "canonical_public_events": [],
                    "actions": [],
                }
            return {
                "game_id": game_id,
                "active_game_started": True,
                "game_finished": True,
                "current_turn_roster_player_id": None,
                "legal_actions": [],
                "canonical_public_events": [],
                "actions": [],
                "final_score": 0,
                "terminal_reason": "normal",
            }

        def submit_bot_action(
            self, game_id: str, *, roster_player_id: str, action: str
        ) -> dict[str, Any]:
            raise AssertionError("human turn should not submit a bot action")

    control_client = SlowHumanControlClient()

    replay_path = run_single_game_live_slice(
        created_game=_created_game(),
        payload=_payload(),
        replay_dir=tmp_path,
        control_client=control_client,  # type: ignore[arg-type]
        bot_factory=RecordingBridge,
        poll_interval_seconds=0,
        timeout_seconds=None,
    )

    assert control_client.polls == 5
    assert replay_path.exists()
    assert ("end_game", 0) in events


def test_live_slice_forwards_inference_payload_to_bot_bridge(
    tmp_path: Path,
) -> None:
    action_requests: list[dict[str, Any]] = []

    class InferencePayloadBridge:
        def __init__(self, *, roster_player_id: str, model_path: str) -> None:
            self.roster_player_id = roster_player_id
            self.model_path = model_path

        def start_game(self, payload: dict[str, Any]) -> None:
            return None

        def send_public_event(self, event: dict[str, Any]) -> None:
            return None

        def request_action(
            self,
            legal_actions: list[str],
            *,
            observation=None,
            legal_action_mask=None,
        ) -> str:
            action_requests.append(
                {
                    "legal_actions": legal_actions,
                    "observation": observation,
                    "legal_action_mask": legal_action_mask,
                }
            )
            return legal_actions[0]

        def end_game(self, payload: dict[str, Any]) -> None:
            return None

        def shutdown(self) -> None:
            return None

    class InferencePayloadControlClient:
        submitted = False

        def get_session_status(self, game_id: str) -> dict[str, Any]:
            if not self.submitted:
                return {
                    "game_id": game_id,
                    "active_game_started": True,
                    "game_finished": False,
                    "current_turn_roster_player_id": "roster_player_1",
                    "legal_actions": ["discard_slot_0", "play_slot_0"],
                    "observation": [0.1, 0.2, 0.3],
                    "legal_action_mask": [1, 1, 0],
                    "canonical_public_events": [],
                    "actions": [],
                }
            return {
                "game_id": game_id,
                "active_game_started": True,
                "game_finished": True,
                "current_turn_roster_player_id": None,
                "legal_actions": [],
                "canonical_public_events": [],
                "actions": [{"turn_index": 0, "type": 0, "target": 0, "value": 0}],
                "final_score": 1,
                "terminal_reason": "normal",
            }

        def submit_bot_action(
            self, game_id: str, *, roster_player_id: str, action: str
        ) -> dict[str, Any]:
            self.submitted = True
            return {"ok": True}

    run_single_game_live_slice(
        created_game=_created_game(),
        payload=_payload(),
        replay_dir=tmp_path,
        control_client=InferencePayloadControlClient(),  # type: ignore[arg-type]
        bot_factory=InferencePayloadBridge,
        poll_interval_seconds=0,
        timeout_seconds=1,
        bot_action_delay_seconds=0,
    )

    assert action_requests == [
        {
            "legal_actions": ["discard_slot_0", "play_slot_0"],
            "observation": [0.1, 0.2, 0.3],
            "legal_action_mask": [1, 1, 0],
        }
    ]


def test_trained_live_slice_uses_mirror_policy_payload_for_live_actions(
    tmp_path: Path,
) -> None:
    payload = _payload()
    payload["roster_players"][1]["model_path"] = "/models/rcpo"
    payload["seeded_initial_layout"]["deck_order"] = _valid_deck_order()
    action_requests: list[dict[str, Any]] = []

    class TrainedBridge:
        def __init__(self, *, roster_player_id: str, model_path: str) -> None:
            self.roster_player_id = roster_player_id
            self.model_path = model_path

        def start_game(self, payload: dict[str, Any]) -> None:
            return None

        def send_public_event(self, event: dict[str, Any]) -> None:
            return None

        def request_action(
            self,
            legal_actions: list[str],
            *,
            observation=None,
            legal_action_mask=None,
        ) -> str:
            action_requests.append(
                {
                    "legal_actions": legal_actions,
                    "observation": observation,
                    "legal_action_mask": legal_action_mask,
                }
            )
            return legal_actions[0]

        def end_game(self, payload: dict[str, Any]) -> None:
            return None

        def shutdown(self) -> None:
            return None

    class LiveActionOnlyControlClient:
        submitted = False

        def get_session_status(self, game_id: str) -> dict[str, Any]:
            if not self.submitted:
                return {
                    "game_id": game_id,
                    "active_game_started": True,
                    "game_finished": False,
                    "current_turn_roster_player_id": "roster_player_1",
                    "legal_actions": ['{"type":0,"target":0,"value":0}'],
                    "canonical_public_events": [],
                    "actions": [],
                }
            return {
                "game_id": game_id,
                "active_game_started": True,
                "game_finished": True,
                "current_turn_roster_player_id": None,
                "legal_actions": [],
                "canonical_public_events": [
                    {
                        "type": "action_applied",
                        "turn_index": 0,
                        "action": {"type": 0, "target": 0, "value": 0},
                    }
                ],
                "actions": [{"turn_index": 0, "type": 0, "target": 0, "value": 0}],
                "final_score": 1,
                "terminal_reason": "normal",
            }

        def submit_bot_action(
            self, game_id: str, *, roster_player_id: str, action: str
        ) -> dict[str, Any]:
            self.submitted = True
            return {"ok": True}

    run_single_game_live_slice(
        created_game=_created_game(),
        payload=payload,
        replay_dir=tmp_path,
        control_client=LiveActionOnlyControlClient(),  # type: ignore[arg-type]
        bot_factory=TrainedBridge,
        poll_interval_seconds=0,
        timeout_seconds=1,
        bot_action_delay_seconds=0,
    )

    assert action_requests[0]["legal_actions"] == ['{"type":0,"target":0,"value":0}']
    assert len(action_requests[0]["observation"]) > 0
    assert len(action_requests[0]["legal_action_mask"]) == 21


def test_trained_live_slice_advances_policy_state_on_human_turn_once(
    tmp_path: Path,
) -> None:
    payload = _payload()
    payload["roster_players"][1]["model_path"] = "/models/rcpo"
    payload["seeded_initial_layout"]["deck_order"] = _valid_deck_order()
    policy_observations: list[dict[str, Any]] = []
    action_requests: list[dict[str, Any]] = []

    class TrainedBridge:
        def __init__(self, *, roster_player_id: str, model_path: str) -> None:
            self.roster_player_id = roster_player_id
            self.model_path = model_path

        def start_game(self, payload: dict[str, Any]) -> None:
            return None

        def send_public_event(self, event: dict[str, Any]) -> None:
            return None

        def send_policy_observation(
            self,
            *,
            observation,
            legal_action_mask,
        ) -> None:
            policy_observations.append(
                {
                    "observation": observation,
                    "legal_action_mask": legal_action_mask,
                }
            )

        def request_action(
            self,
            legal_actions: list[str],
            *,
            observation=None,
            legal_action_mask=None,
        ) -> str:
            action_requests.append(
                {
                    "legal_actions": legal_actions,
                    "observation": observation,
                    "legal_action_mask": legal_action_mask,
                }
            )
            return legal_actions[0]

        def end_game(self, payload: dict[str, Any]) -> None:
            return None

        def shutdown(self) -> None:
            return None

    class HumanTurnAfterBotActionControlClient:
        submitted = False
        status_calls = 0

        def get_session_status(self, game_id: str) -> dict[str, Any]:
            self.status_calls += 1
            if not self.submitted:
                return {
                    "game_id": game_id,
                    "active_game_started": True,
                    "game_finished": False,
                    "current_turn_roster_player_id": "roster_player_1",
                    "legal_actions": ['{"type":0,"target":0,"value":0}'],
                    "canonical_public_events": [],
                    "actions": [],
                }
            if self.status_calls <= 3:
                return {
                    "game_id": game_id,
                    "active_game_started": True,
                    "game_finished": False,
                    "current_turn_roster_player_id": "roster_player_0",
                    "legal_actions": ['{"type":1,"target":5,"value":0}'],
                    "canonical_public_events": [
                        {
                            "type": "action_applied",
                            "turn_index": 0,
                            "roster_player_id": "roster_player_1",
                            "action": {"type": 0, "target": 0, "value": 0},
                        }
                    ],
                    "actions": [
                        {"turn_index": 0, "type": 0, "target": 0, "value": 0}
                    ],
                }
            return {
                "game_id": game_id,
                "active_game_started": True,
                "game_finished": True,
                "current_turn_roster_player_id": None,
                "legal_actions": [],
                "canonical_public_events": [
                    {
                        "type": "action_applied",
                        "turn_index": 0,
                        "roster_player_id": "roster_player_1",
                        "action": {"type": 0, "target": 0, "value": 0},
                    }
                ],
                "actions": [{"turn_index": 0, "type": 0, "target": 0, "value": 0}],
                "final_score": 1,
                "terminal_reason": "normal",
            }

        def submit_bot_action(
            self, game_id: str, *, roster_player_id: str, action: str
        ) -> dict[str, Any]:
            self.submitted = True
            return {"ok": True}

    run_single_game_live_slice(
        created_game=_created_game(),
        payload=payload,
        replay_dir=tmp_path,
        control_client=HumanTurnAfterBotActionControlClient(),  # type: ignore[arg-type]
        bot_factory=TrainedBridge,
        poll_interval_seconds=0,
        timeout_seconds=10,
        bot_action_delay_seconds=0,
    )

    assert len(policy_observations) == 2
    assert all(len(update["observation"]) > 0 for update in policy_observations)
    assert all(len(update["legal_action_mask"]) == 21 for update in policy_observations)
    assert len(action_requests) == 1


@pytest.mark.jax
def test_bot_game_mirror_translates_live_color_clues_to_jaxmarl_policy_indices() -> None:
    payload = _payload()
    payload["seeded_initial_layout"]["deck_order"] = _valid_deck_order()
    layout = payload["seeded_initial_layout"]
    start_game = {
        "game_id": "single_game_407",
        "seed": payload["game"]["seed"],
        "game_index": payload["game"]["game_index"],
        "game_seed": payload["game"]["game_seed"],
        "deck_order": layout["deck_order"],
        "seat_order": layout["seat_order"],
        "roster_player_to_seat_id": layout["roster_player_to_seat_id"],
        "roster_player_id": "roster_player_1",
        "roster_index": 1,
        "current_seat_id": "seat_0",
        "known_roster_player_ids": [
            player["roster_player_id"] for player in payload["roster_players"]
        ],
    }
    mirror = BotGameMirror.from_start_game(start_game, enable_policy_inputs=True)
    assert mirror.policy_env is not None

    hand_size = int(mirror.policy_env.hand_size)
    num_colors = int(mirror.policy_env.num_colors)
    first_relative_target = 0

    assert mirror._policy_action_index(
        {"type": 2, "target": 1, "value": 3},
        seat_index=0,
    ) == 2 * hand_size + first_relative_target * num_colors + 4
    assert mirror._policy_action_index(
        {"type": 2, "target": 1, "value": 4},
        seat_index=0,
    ) == 2 * hand_size + first_relative_target * num_colors + 3


def test_invalid_bot_action_fails_loudly_and_preserves_failure_artifact(
    tmp_path: Path,
) -> None:
    with pytest.raises(BotFailureError, match="illegal action"):
        run_single_game_live_slice(
            created_game=_created_game(),
            payload=_payload(),
            replay_dir=tmp_path,
            control_client=BotTurnControlClient(),  # type: ignore[arg-type]
            bot_factory=IllegalActionBridge,
            poll_interval_seconds=0,
            timeout_seconds=1,
        )

    artifacts = list(tmp_path.glob("*.failure.json"))
    assert len(artifacts) == 1
    failure = json.loads(artifacts[0].read_text())
    assert failure["status"] == "failed"
    assert failure["game_id"] == "single_game_407"
    assert failure["failure"]["failure_type"] == "invalid_action"
    assert failure["failure"]["action_request"] == {
        "legal_actions": ['{"type":0,"target":0,"value":0}']
    }
    assert failure["failure"]["action_response"] == {
        "type": "action_response",
        "action": "play_slot_9",
    }
    assert failure["partial_replay"]["actions"] == []


def test_willflame_startup_failure_preserves_failure_artifact(
    tmp_path: Path,
) -> None:
    payload = _payload()
    payload["roster_players"][1].pop("model_path")
    payload["roster_players"][1]["runtime"] = {
        "kind": "willflame",
        "convention": "h-group",
        "level": 1,
    }
    shutdowns = []

    class FailingWillflameRuntime:
        def start(self, specs: list[object]) -> None:
            assert specs == ["willflame-spec"]
            raise BotFailureError(
                "Willflame roster_player_1 startup failed.",
                report={
                    "failure_type": "willflame_startup_failure",
                    "roster_player_id": "roster_player_1",
                    "stderr_excerpt": "compose service crashed",
                },
            )

        def assert_healthy(self) -> None:
            return None

        def shutdown(self) -> None:
            shutdowns.append("shutdown")

    with pytest.raises(BotFailureError, match="Willflame"):
        run_single_game_live_slice(
            created_game=_created_game(),
            payload=payload,
            replay_dir=tmp_path,
            control_client=BotTurnControlClient(),  # type: ignore[arg-type]
            poll_interval_seconds=0,
            timeout_seconds=1,
            willflame_runtime=FailingWillflameRuntime(),
            willflame_specs=["willflame-spec"],
        )

    failure = json.loads(next(tmp_path.glob("*.failure.json")).read_text())
    assert failure["status"] == "failed"
    assert failure["game_id"] == "single_game_407"
    assert failure["failure"]["failure_type"] == "willflame_startup_failure"
    assert failure["failure"]["stderr_excerpt"] == "compose service crashed"
    assert failure["partial_replay"]["players_by_seat"][0]["runtime"] == {
        "kind": "willflame",
        "convention": "h-group",
        "level": 1,
    }
    assert shutdowns == ["shutdown"]


class _LineReader:
    def __init__(self, lines: list[str]) -> None:
        self._lines = lines

    def fileno(self) -> int:
        return 0

    def readline(self) -> str:
        return self._lines.pop(0)

    def read(self) -> str:
        text = "".join(self._lines)
        self._lines.clear()
        return text


class _LineWriter:
    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []

    def write(self, text: str) -> None:
        self.messages.append(json.loads(text))

    def flush(self) -> None:
        return None


class _Process:
    def __init__(self, stdout_lines: list[str]) -> None:
        self.stdin = _LineWriter()
        self.stdout = _LineReader(stdout_lines)
        self.stderr = _LineReader([])

    def poll(self) -> int | None:
        return None


def test_subprocess_bridge_invalid_action_error_includes_request_and_response(
    monkeypatch,
) -> None:
    process = _Process(
        ['{"type": "action_response", "action": "play_slot_9"}\n']
    )
    monkeypatch.setattr(
        "hanabi_live.bot_protocol._readline_with_timeout",
        lambda stream, timeout: stream.readline(),
    )
    bridge = SubprocessBotBridge(
        roster_player_id="roster_player_1",
        process=process,  # type: ignore[arg-type]
    )

    with pytest.raises(BotFailureError) as error:
        bridge.request_action(["discard_slot_0"])

    assert error.value.report["failure_type"] == "invalid_action"
    assert error.value.report["action_request"] == {
        "type": "action_request",
        "request_id": "roster_player_1-action-1",
        "timeout": {"seconds": 5.0},
        "legal_actions": ["discard_slot_0"],
    }
    assert error.value.report["action_response"] == {
        "type": "action_response",
        "action": "play_slot_9",
    }


def test_subprocess_bridge_action_request_includes_id_and_timeout(
    monkeypatch,
) -> None:
    process = _Process(
        [
            '{"type": "action_response", '
            '"request_id": "roster_player_1-action-1", '
            '"action": "discard_slot_0"}\n'
        ]
    )
    monkeypatch.setattr(
        "hanabi_live.bot_protocol._readline_with_timeout",
        lambda stream, timeout: stream.readline(),
    )
    bridge = SubprocessBotBridge(
        roster_player_id="roster_player_1",
        process=process,  # type: ignore[arg-type]
        timeout_seconds=2.5,
    )

    action = bridge.request_action(["discard_slot_0", "clue_color_0"])

    assert action == "discard_slot_0"
    assert process.stdin.messages == [
        {
            "type": "action_request",
            "request_id": "roster_player_1-action-1",
            "timeout": {"seconds": 2.5},
            "legal_actions": ["discard_slot_0", "clue_color_0"],
        }
    ]


def test_subprocess_bridge_action_request_can_include_inference_payload(
    monkeypatch,
) -> None:
    process = _Process(
        [
            '{"type": "action_response", '
            '"request_id": "roster_player_1-action-1", '
            '"action": "discard_slot_0"}\n'
        ]
    )
    monkeypatch.setattr(
        "hanabi_live.bot_protocol._readline_with_timeout",
        lambda stream, timeout: stream.readline(),
    )
    bridge = SubprocessBotBridge(
        roster_player_id="roster_player_1",
        process=process,  # type: ignore[arg-type]
        timeout_seconds=2.5,
    )

    action = bridge.request_action(
        ["discard_slot_0", "clue_color_0"],
        observation=[0.0, 1.0],
        legal_action_mask=[1, 0],
    )

    assert action == "discard_slot_0"
    assert process.stdin.messages == [
        {
            "type": "action_request",
            "request_id": "roster_player_1-action-1",
            "timeout": {"seconds": 2.5},
            "legal_actions": ["discard_slot_0", "clue_color_0"],
            "observation": [0.0, 1.0],
            "legal_action_mask": [1, 0],
        }
    ]


def test_subprocess_bridge_can_send_policy_observation_without_action_request(
    monkeypatch,
) -> None:
    process = _Process(['{"type": "policy_observed"}\n'])
    monkeypatch.setattr(
        "hanabi_live.bot_protocol._readline_with_timeout",
        lambda stream, timeout: stream.readline(),
    )
    bridge = SubprocessBotBridge(
        roster_player_id="roster_player_1",
        process=process,  # type: ignore[arg-type]
    )

    bridge.send_policy_observation(
        observation=[0.0, 1.0],
        legal_action_mask=[1, 0],
    )

    assert process.stdin.messages == [
        {
            "type": "policy_observation",
            "observation": [0.0, 1.0],
            "legal_action_mask": [1, 0],
        }
    ]


def test_subprocess_bridge_rejects_mismatched_action_response_request_id(
    monkeypatch,
) -> None:
    process = _Process(
        [
            '{"type": "action_response", '
            '"request_id": "other-request", '
            '"action": "discard_slot_0"}\n'
        ]
    )
    monkeypatch.setattr(
        "hanabi_live.bot_protocol._readline_with_timeout",
        lambda stream, timeout: stream.readline(),
    )
    bridge = SubprocessBotBridge(
        roster_player_id="roster_player_1",
        process=process,  # type: ignore[arg-type]
    )

    with pytest.raises(BotFailureError, match="request ID"):
        bridge.request_action(["discard_slot_0"])


def test_subprocess_startup_failure_reports_command_cwd_exit_and_stderr(
    monkeypatch,
) -> None:
    class FailedProcess:
        def __init__(self, command: list[str], **kwargs: Any) -> None:
            self.command = command
            self.stdin = _LineWriter()
            self.stdout = _LineReader([""])
            self.stderr = _LineReader(["model import failed\nstack line\n"])

        def poll(self) -> int:
            return 7

    monkeypatch.setattr("hanabi_live.bot_protocol.subprocess.Popen", FailedProcess)
    monkeypatch.setattr(
        "hanabi_live.bot_protocol._readline_with_timeout",
        lambda stream, timeout: stream.readline(),
    )

    with pytest.raises(BotFailureError, match="startup failed") as error:
        SubprocessBotBridge.from_model_path(
            roster_player_id="roster_player_1",
            model_path="builtin://random",
        )

    report = error.value.report
    assert report["failure_type"] == "startup_failure"
    assert report["roster_player_id"] == "roster_player_1"
    assert report["command"][-2:] == ["-m", "hanabi_live.random_bot"]
    assert report["cwd"] == str(Path.cwd())
    assert report["exit_code"] == 7
    assert report["stderr_excerpt"] == "model import failed\nstack line\n"


def test_subprocess_bridge_launches_trained_runner_for_model_path(
    monkeypatch, tmp_path: Path
) -> None:
    model_path = tmp_path / "trained-model"
    model_path.mkdir()
    launched_commands: list[list[str]] = []

    class ReadyProcess:
        def __init__(self, command: list[str], **kwargs: Any) -> None:
            launched_commands.append(command)
            self.stdin = _LineWriter()
            self.stdout = _LineReader(['{"type": "ready"}\n'])
            self.stderr = _LineReader([])

        def poll(self) -> None:
            return None

    monkeypatch.setattr("hanabi_live.bot_protocol.subprocess.Popen", ReadyProcess)
    monkeypatch.setattr(
        "hanabi_live.bot_protocol._readline_with_timeout",
        lambda stream, timeout: stream.readline(),
    )

    bridge = SubprocessBotBridge.from_model_path(
        roster_player_id="roster_player_1",
        model_path=str(model_path),
    )

    assert bridge.roster_player_id == "roster_player_1"
    assert launched_commands == [
        [
            sys.executable,
            "-m",
            "hanabi_live.trained_bot",
            "--model-path",
            str(model_path),
        ]
    ]


def test_subprocess_bridge_reports_process_launch_separately_from_readiness(
    monkeypatch,
) -> None:
    class ReadyProcess:
        def __init__(self, command: list[str], **kwargs: Any) -> None:
            self.stdin = _LineWriter()
            self.stdout = _LineReader(['{"type": "ready"}\n'])
            self.stderr = _LineReader([])

        def poll(self) -> None:
            return None

    monkeypatch.setattr("hanabi_live.bot_protocol.subprocess.Popen", ReadyProcess)
    monkeypatch.setattr(
        "hanabi_live.bot_protocol._readline_with_timeout",
        lambda stream, timeout: stream.readline(),
    )

    timing.enable()
    try:
        SubprocessBotBridge.from_model_path(
            roster_player_id="roster_player_1",
            model_path="builtin://random",
        )
        timing.mark("operational_ready")
        timing.mark("process.exit")
        report = timing.render()
    finally:
        timing.disable()

    launch_offset = report.index("bot.roster_player_1.start_process")
    readiness_offset = report.index("bot.roster_player_1.wait_ready")
    assert launch_offset < readiness_offset


def test_subprocess_bridge_allows_slow_trained_model_readiness(
    monkeypatch, tmp_path: Path
) -> None:
    model_path = tmp_path / "trained-model"
    model_path.mkdir()
    readiness_timeouts: list[float] = []

    class ReadyProcess:
        def __init__(self, command: list[str], **kwargs: Any) -> None:
            self.stdin = _LineWriter()
            self.stdout = _LineReader(['{"type": "ready"}\n'])
            self.stderr = _LineReader([])

        def poll(self) -> None:
            return None

    def read_ready_line(stream: Any, timeout: float) -> str:
        readiness_timeouts.append(timeout)
        return stream.readline()

    monkeypatch.setattr("hanabi_live.bot_protocol.subprocess.Popen", ReadyProcess)
    monkeypatch.setattr(
        "hanabi_live.bot_protocol._readline_with_timeout",
        read_ready_line,
    )

    bridge = SubprocessBotBridge.from_model_path(
        roster_player_id="roster_player_1",
        model_path=str(model_path),
    )

    assert bridge.timeout_seconds == 5.0
    assert readiness_timeouts == [60.0]


def test_trained_model_adapter_startup_failure_reports_stderr(
    tmp_path: Path,
) -> None:
    missing_model_path = tmp_path / "missing-model"

    with pytest.raises(BotFailureError, match="startup failed") as error:
        SubprocessBotBridge.from_model_path(
            roster_player_id="roster_player_1",
            model_path=str(missing_model_path),
        )

    report = error.value.report
    assert report["failure_type"] == "startup_failure"
    assert report["command"][-3:] == [
        "hanabi_live.trained_bot",
        "--model-path",
        str(missing_model_path),
    ]
    assert "Bot Model Path does not exist" in report["stderr_excerpt"]


def test_subprocess_readiness_timeout_reports_timeout_without_fallback(
    monkeypatch,
) -> None:
    processes: list[Any] = []

    class HangingProcess:
        def __init__(self, command: list[str], **kwargs: Any) -> None:
            self.stdin = _LineWriter()
            self.stdout = _LineReader([])
            self.stderr = _LineReader([])
            self.terminated = False
            self.killed = False
            processes.append(self)

        def poll(self) -> None:
            return None

        def terminate(self) -> None:
            self.terminated = True

        def kill(self) -> None:
            self.killed = True

        def wait(self, timeout: float | None = None) -> int:
            return 143

    def raise_timeout(stream: Any, timeout: float) -> str:
        raise BotProtocolError("Timed out waiting for bot response.")

    monkeypatch.setattr("hanabi_live.bot_protocol.subprocess.Popen", HangingProcess)
    monkeypatch.setattr(
        "hanabi_live.bot_protocol._readline_with_timeout",
        raise_timeout,
    )

    with pytest.raises(BotFailureError, match="startup failed") as error:
        SubprocessBotBridge.from_model_path(
            roster_player_id="roster_player_1",
            model_path="builtin://random",
        )

    report = error.value.report
    assert report["failure_type"] == "readiness_timeout"
    assert report["exit_code"] is None
    assert report["stderr_excerpt"] == ""
    assert "Timed out waiting for bot response" in report["message"]
    assert processes[0].terminated is True
    assert processes[0].killed is False


def test_subprocess_bridge_action_timeout_includes_action_request(
    monkeypatch,
) -> None:
    process = _Process([])

    def raise_timeout(stream: Any, timeout: float) -> str:
        raise BotProtocolError("Timed out waiting for bot response.")

    monkeypatch.setattr(
        "hanabi_live.bot_protocol._readline_with_timeout",
        raise_timeout,
    )
    bridge = SubprocessBotBridge(
        roster_player_id="roster_player_1",
        process=process,  # type: ignore[arg-type]
    )

    with pytest.raises(BotFailureError) as error:
        bridge.request_action(["discard_slot_0", "clue_color_0"])

    report = error.value.report
    assert report["failure_type"] == "action_timeout"
    assert report["action_request"] == {
        "type": "action_request",
        "request_id": "roster_player_1-action-1",
        "timeout": {"seconds": 5.0},
        "legal_actions": ["discard_slot_0", "clue_color_0"],
    }
    assert report["action_response"] is None


def test_subprocess_bridge_action_failure_includes_stderr_excerpt(
    monkeypatch,
) -> None:
    process = _Process([""])
    process.stderr = _LineReader(["trained bot failed: policy crashed\ntrace\n"])
    monkeypatch.setattr(
        "hanabi_live.bot_protocol._readline_with_timeout",
        lambda stream, timeout: stream.readline(),
    )
    bridge = SubprocessBotBridge(
        roster_player_id="roster_player_1",
        process=process,  # type: ignore[arg-type]
    )

    with pytest.raises(BotFailureError) as error:
        bridge.request_action(["discard_slot_0", "clue_color_0"])

    report = error.value.report
    assert report["failure_type"] == "invalid_action"
    assert report["action_request"]["request_id"] == "roster_player_1-action-1"
    assert report["action_response"] is None
    assert report["stderr_excerpt"] == "trained bot failed: policy crashed\ntrace\n"


class NoopBridge:
    def __init__(self, *, roster_player_id: str, model_path: str) -> None:
        self.roster_player_id = roster_player_id
        self.model_path = model_path

    def start_game(self, payload: dict[str, Any]) -> None:
        return None

    def send_public_event(self, event: dict[str, Any]) -> None:
        return None

    def request_action(self, legal_actions: list[str]) -> str:
        return legal_actions[0]

    def shutdown(self) -> None:
        return None


def test_bot_game_mirror_layout_mismatch_fails_loudly_and_preserves_artifact(
    tmp_path: Path,
) -> None:
    payload = _payload()
    payload["seeded_initial_layout"]["deck_order"] = []

    with pytest.raises(BotFailureError, match="Bot Game Mirror"):
        run_single_game_live_slice(
            created_game=_created_game(),
            payload=payload,
            replay_dir=tmp_path,
            control_client=BotTurnControlClient(),  # type: ignore[arg-type]
            bot_factory=NoopBridge,
            poll_interval_seconds=0,
            timeout_seconds=1,
        )

    failure = json.loads(next(tmp_path.glob("*.failure.json")).read_text())
    assert failure["failure"]["failure_type"] == "mirror_layout_mismatch"
    assert "Deck Order" in failure["failure"]["message"]
    assert failure["partial_replay"]["seeded_initial_layout"]["deck_order"] == []


def test_started_model_bridge_shuts_down_when_mirror_initialization_fails(
    tmp_path: Path,
) -> None:
    payload = _payload()
    payload["roster_players"][1]["model_path"] = "/models/rcpo"
    payload["seeded_initial_layout"]["deck_order"] = []
    shutdowns: list[str] = []

    class TrackedBridge:
        def __init__(self, *, roster_player_id: str, model_path: str) -> None:
            self.roster_player_id = roster_player_id
            self.model_path = model_path

        def start_game(self, payload: dict[str, Any]) -> None:
            return None

        def send_public_event(self, event: dict[str, Any]) -> None:
            return None

        def request_action(self, legal_actions: list[str]) -> str:
            return legal_actions[0]

        def shutdown(self) -> None:
            shutdowns.append(self.roster_player_id)

    with pytest.raises(BotFailureError, match="Bot Game Mirror"):
        run_single_game_live_slice(
            created_game=_created_game(),
            payload=payload,
            replay_dir=tmp_path,
            control_client=BotTurnControlClient(),  # type: ignore[arg-type]
            bot_factory=TrackedBridge,
            poll_interval_seconds=0,
            timeout_seconds=1,
        )

    assert shutdowns == ["roster_player_1"]


def test_single_game_does_not_silently_shutdown_caller_owned_willflame_on_interrupt(
    tmp_path: Path,
) -> None:
    payload = _payload()
    payload["roster_players"][1].pop("model_path")
    payload["roster_players"][1]["runtime"] = {
        "kind": "willflame",
        "convention": "h-group",
        "level": 1,
    }
    lifecycle: list[str] = []

    class InterruptingControlClient:
        def get_session_status(self, game_id: str) -> dict[str, Any]:
            assert game_id == "single_game_407"
            lifecycle.append("status")
            raise KeyboardInterrupt

    class RecordingWillflameRuntime:
        def start(self, specs: list[object]) -> None:
            lifecycle.append("start")

        def assert_healthy(self) -> None:
            lifecycle.append("healthy")

        def shutdown(self) -> None:
            lifecycle.append("shutdown")

    with pytest.raises(KeyboardInterrupt):
        run_single_game_live_slice(
            created_game=_created_game(),
            payload=payload,
            replay_dir=tmp_path,
            control_client=InterruptingControlClient(),  # type: ignore[arg-type]
            willflame_runtime=RecordingWillflameRuntime(),
            willflame_specs=["willflame-spec"],
            willflame_runtime_started=True,
        )

    assert lifecycle == ["healthy", "status"]


def test_bot_game_mirror_event_mismatch_fails_loudly() -> None:
    start_game = {
        "roster_player_id": "roster_player_1",
        "roster_index": 1,
        "current_seat_id": "seat_0",
        "deck_order": [{"color": 0, "rank": 0}],
        "seat_order": [1, 0],
        "roster_player_to_seat_id": {"0": "seat_1", "1": "seat_0"},
        "known_roster_player_ids": ["roster_player_0", "roster_player_1"],
    }
    mirror = BotGameMirror.from_start_game(start_game)

    with pytest.raises(BotFailureError) as error:
        mirror.apply_public_event(
            {
                "type": "turn_started",
                "turn_index": 0,
                "roster_player_id": "roster_player_99",
            }
        )

    assert error.value.report["failure_type"] == "mirror_event_mismatch"
    assert error.value.report["event"]["roster_player_id"] == "roster_player_99"


def test_bot_game_mirror_treats_live_rank_clues_as_one_based() -> None:
    class FakePolicyEnv:
        hand_size = 5
        num_agents = 2
        num_colors = 5
        num_ranks = 5

    mirror = BotGameMirror(
        roster_player_id="roster_player_1",
        current_seat_id="seat_0",
        deck_order=_valid_deck_order(),
        policy_env=FakePolicyEnv(),
        hand_order_by_seat=[[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]],
    )

    assert mirror._policy_action_index(
        {"type": 3, "target": 1, "value": 5},
        seat_index=0,
    ) == 19
