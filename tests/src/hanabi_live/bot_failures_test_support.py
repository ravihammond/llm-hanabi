"""Shared scenario builders for the preserved bot failures checks."""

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
    """Exercise valid deck order at the test boundary.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the valid deck order behavior used by this scenario.
    deck = []
    for color in range(NUM_COLORS):
        for rank, count in enumerate(CARD_COUNTS_BY_RANK):
            deck.extend({"color": color, "rank": rank} for _ in range(count))
    return deck


def _payload() -> dict[str, Any]:
    """Exercise payload at the test boundary.

    Returns:
        The value expected by this scenario's caller.
    """
    # Supply the deterministic response expected at this test boundary.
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
    """Exercise created game at the test boundary.

    Returns:
        The value expected by this scenario's caller.
    """
    # Supply the deterministic response expected at this test boundary.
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
        """Exercise init at the test boundary.

        Args:
            roster_player_id: Scenario value for roster player id.
            model_path: Scenario value for model path.
        """
        # Keep the scenario state on this double for later observations.
        self.roster_player_id = roster_player_id
        self.model_path = model_path

    def start_game(self, payload: dict[str, Any]) -> None:
        """Exercise start game at the test boundary.

        Args:
            payload: Scenario payload supplied to the boundary.
        """
        # Supply the deterministic response expected at this test boundary.
        return None

    def send_public_event(self, event: dict[str, Any]) -> None:
        """Exercise send public event at the test boundary.

        Args:
            event: Public event supplied to the scenario double.
        """
        # Supply the deterministic response expected at this test boundary.
        return None

    def request_action(self, legal_actions: list[str]) -> str:
        """Exercise request action at the test boundary.

        Args:
            legal_actions: Scenario value for legal actions.
        """
        # Reproduce the boundary failure that the caller must handle.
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
        """Exercise shutdown at the test boundary.
        """
        # Supply the deterministic response expected at this test boundary.
        return None


class BotTurnControlClient:
    def get_session_status(self, game_id: str) -> dict[str, Any]:
        """Exercise get session status at the test boundary.

        Args:
            game_id: Identifier of the game under test.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the get session status behavior used by this scenario.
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
        """Exercise submit bot action at the test boundary.

        Args:
            game_id: Identifier of the game under test.
            roster_player_id: Scenario value for roster player id.
            action: Scenario value for action.
        """
        # Reproduce the boundary failure that the caller must handle.
        raise AssertionError("invalid bot action should fail before submission")


class _LineReader:
    def __init__(self, lines: list[str]) -> None:
        """Exercise init at the test boundary.

        Args:
            lines: Scenario value for lines.
        """
        # Keep the scenario state on this double for later observations.
        self._lines = lines

    def fileno(self) -> int:
        """Exercise fileno at the test boundary.


        Returns:
            The fixed response expected by this scenario's caller.
        """
        # Supply the deterministic response expected at this test boundary.
        return 0

    def readline(self) -> str:
        """Exercise readline at the test boundary.

        Returns:
            The value expected by this scenario's caller.
        """
        # Supply the deterministic response expected at this test boundary.
        return self._lines.pop(0)

    def read(self) -> str:
        """Exercise read at the test boundary.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the read behavior used by this scenario.
        text = "".join(self._lines)
        self._lines.clear()
        return text


class _LineWriter:
    def __init__(self) -> None:
        """Exercise init at the test boundary.
        """
        # Keep the scenario state on this double for later observations.
        self.messages: list[dict[str, Any]] = []

    def write(self, text: str) -> None:
        """Exercise write at the test boundary.

        Args:
            text: Scenario value for text.
        """
        # Preserve the write behavior used by this scenario.
        self.messages.append(json.loads(text))

    def flush(self) -> None:
        """Exercise flush at the test boundary.
        """
        # Supply the deterministic response expected at this test boundary.
        return None


class _Process:
    def __init__(self, stdout_lines: list[str]) -> None:
        """Exercise init at the test boundary.

        Args:
            stdout_lines: Scenario value for stdout lines.
        """
        # Keep the scenario state on this double for later observations.
        self.stdin = _LineWriter()
        self.stdout = _LineReader(stdout_lines)
        self.stderr = _LineReader([])

    def poll(self) -> int | None:
        """Exercise poll at the test boundary.
        """
        # Supply the deterministic response expected at this test boundary.
        return None


class NoopBridge:
    def __init__(self, *, roster_player_id: str, model_path: str) -> None:
        """Exercise init at the test boundary.

        Args:
            roster_player_id: Scenario value for roster player id.
            model_path: Scenario value for model path.
        """
        # Keep the scenario state on this double for later observations.
        self.roster_player_id = roster_player_id
        self.model_path = model_path

    def start_game(self, payload: dict[str, Any]) -> None:
        """Exercise start game at the test boundary.

        Args:
            payload: Scenario payload supplied to the boundary.
        """
        # Supply the deterministic response expected at this test boundary.
        return None

    def send_public_event(self, event: dict[str, Any]) -> None:
        """Exercise send public event at the test boundary.

        Args:
            event: Public event supplied to the scenario double.
        """
        # Supply the deterministic response expected at this test boundary.
        return None

    def request_action(self, legal_actions: list[str]) -> str:
        """Exercise request action at the test boundary.

        Args:
            legal_actions: Scenario value for legal actions.

        Returns:
            The value expected by this scenario's caller.
        """
        # Supply the deterministic response expected at this test boundary.
        return legal_actions[0]

    def shutdown(self) -> None:
        """Exercise shutdown at the test boundary.
        """
        # Supply the deterministic response expected at this test boundary.
        return None


def _live_slice_without_timeout_waits_through_human_turns_replay_path(RecordingBridge, control_client, tmp_path):
    """Build the replay path scenario value.

    Args:
        RecordingBridge: Existing value from the test scenario.
        control_client: Existing value from the test scenario.
        tmp_path: Existing value from the test scenario.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return run_single_game_live_slice(created_game=_created_game(), payload=_payload(), replay_dir=tmp_path, control_client=control_client, bot_factory=RecordingBridge, poll_interval_seconds=0, timeout_seconds=None)


def _live_slice_forwards_inference_payload_to_bot_bridge_expected_outcome(InferencePayloadBridge, InferencePayloadControlClient, tmp_path):
    """Check the scenario outcome without changing its assertions.

    Args:
        InferencePayloadBridge: Existing value from the test scenario.
        InferencePayloadControlClient: Existing value from the test scenario.
        tmp_path: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    run_single_game_live_slice(created_game=_created_game(), payload=_payload(), replay_dir=tmp_path, control_client=InferencePayloadControlClient(), bot_factory=InferencePayloadBridge, poll_interval_seconds=0, timeout_seconds=1, bot_action_delay_seconds=0)


def _live_slice_forwards_inference_payload_to_bot_bridge_expected_outcome_2(action_requests):
    """Check the scenario outcome without changing its assertions.

    Args:
        action_requests: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert action_requests == [{'legal_actions': ['discard_slot_0', 'play_slot_0'], 'observation': [0.1, 0.2, 0.3], 'legal_action_mask': [1, 1, 0]}]


def _trained_live_slice_uses_mirror_policy_payload_for_live_actions_expected_outcome(LiveActionOnlyControlClient, TrainedBridge, payload, tmp_path):
    """Check the scenario outcome without changing its assertions.

    Args:
        LiveActionOnlyControlClient: Existing value from the test scenario.
        TrainedBridge: Existing value from the test scenario.
        payload: Existing value from the test scenario.
        tmp_path: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    run_single_game_live_slice(created_game=_created_game(), payload=payload, replay_dir=tmp_path, control_client=LiveActionOnlyControlClient(), bot_factory=TrainedBridge, poll_interval_seconds=0, timeout_seconds=1, bot_action_delay_seconds=0)


def _trained_live_slice_advances_policy_state_on_human_turn_once_expected_outcome(HumanTurnAfterBotActionControlClient, TrainedBridge, payload, tmp_path):
    """Check the scenario outcome without changing its assertions.

    Args:
        HumanTurnAfterBotActionControlClient: Existing value from the test scenario.
        TrainedBridge: Existing value from the test scenario.
        payload: Existing value from the test scenario.
        tmp_path: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    run_single_game_live_slice(created_game=_created_game(), payload=payload, replay_dir=tmp_path, control_client=HumanTurnAfterBotActionControlClient(), bot_factory=TrainedBridge, poll_interval_seconds=0, timeout_seconds=10, bot_action_delay_seconds=0)


def _make_bot_action_uses_two_second_default_delay_before_submission_DelayedActionBridge(events):
    """Build the scenario double while preserving its captured values.

    Args:
        events: Existing value captured by the scenario double.

    Returns:
        The original scenario double.
    """
    # Bind this test double to the same mutable scenario state.
    class DelayedActionBridge:
        def __init__(self, *, roster_player_id: str, model_path: str) -> None:
            """Exercise init at the test boundary.

            Args:
                roster_player_id: Scenario value for roster player id.
                model_path: Scenario value for model path.
            """
            # Keep the scenario state on this double for later observations.
            self.roster_player_id = roster_player_id
            self.model_path = model_path

        def start_game(self, payload: dict[str, Any]) -> None:
            """Exercise start game at the test boundary.

            Args:
                payload: Scenario payload supplied to the boundary.
            """
            # Preserve the start game behavior used by this scenario.
            events.append("start_game")

        def send_public_event(self, event: dict[str, Any]) -> None:
            """Exercise send public event at the test boundary.

            Args:
                event: Public event supplied to the scenario double.
            """
            # Preserve the send public event behavior used by this scenario.
            events.append(("public_event", event["type"]))

        def request_action(self, legal_actions: list[str]) -> str:
            """Exercise request action at the test boundary.

            Args:
                legal_actions: Scenario value for legal actions.

            Returns:
                The value expected by this scenario's caller.
            """
            # Preserve the request action behavior used by this scenario.
            events.append("request_action")
            return legal_actions[0]

        def end_game(self, payload: dict[str, Any]) -> None:
            """Exercise end game at the test boundary.

            Args:
                payload: Scenario payload supplied to the boundary.
            """
            # Preserve the end game behavior used by this scenario.
            events.append("end_game")

        def shutdown(self) -> None:
            """Exercise shutdown at the test boundary.
            """
            # Preserve the shutdown behavior used by this scenario.
            events.append("shutdown")

    return DelayedActionBridge


def _make_bot_action_uses_two_second_default_delay_before_submission_CompletingControlClient(events):
    """Build the scenario double while preserving its captured values.

    Args:
        events: Existing value captured by the scenario double.

    Returns:
        The original scenario double.
    """
    # Bind this test double to the same mutable scenario state.
    class CompletingControlClient:
        submitted = False

        def get_session_status(self, game_id: str) -> dict[str, Any]:
            """Exercise get session status at the test boundary.

            Args:
                game_id: Identifier of the game under test.

            Returns:
                The value expected by this scenario's caller.
            """
            # Preserve the get session status behavior used by this scenario.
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
            """Exercise submit bot action at the test boundary.

            Args:
                game_id: Identifier of the game under test.
                roster_player_id: Scenario value for roster player id.
                action: Scenario value for action.

            Returns:
                The value expected by this scenario's caller.
            """
            # Preserve the submit bot action behavior used by this scenario.
            events.append(("submit", roster_player_id, action))
            self.submitted = True
            return {"ok": True}

    return CompletingControlClient


def _make_live_slice_without_timeout_waits_through_human_turns_RecordingBridge(events):
    """Build the scenario double while preserving its captured values.

    Args:
        events: Existing value captured by the scenario double.

    Returns:
        The original scenario double.
    """
    # Bind this test double to the same mutable scenario state.
    class RecordingBridge:
        def __init__(self, *, roster_player_id: str, model_path: str) -> None:
            """Exercise init at the test boundary.

            Args:
                roster_player_id: Scenario value for roster player id.
                model_path: Scenario value for model path.
            """
            # Keep the scenario state on this double for later observations.
            self.roster_player_id = roster_player_id
            self.model_path = model_path

        def start_game(self, payload: dict[str, Any]) -> None:
            """Exercise start game at the test boundary.

            Args:
                payload: Scenario payload supplied to the boundary.
            """
            # Preserve the start game behavior used by this scenario.
            events.append("start_game")

        def send_public_event(self, event: dict[str, Any]) -> None:
            """Exercise send public event at the test boundary.

            Args:
                event: Public event supplied to the scenario double.
            """
            # Preserve the send public event behavior used by this scenario.
            events.append(("public_event", event["type"]))

        def request_action(self, legal_actions: list[str]) -> str:
            """Exercise request action at the test boundary.

            Args:
                legal_actions: Scenario value for legal actions.
            """
            # Reproduce the boundary failure that the caller must handle.
            raise AssertionError("human turn should not request a bot action")

        def end_game(self, payload: dict[str, Any]) -> None:
            """Exercise end game at the test boundary.

            Args:
                payload: Scenario payload supplied to the boundary.
            """
            # Preserve the end game behavior used by this scenario.
            events.append(("end_game", payload["final_score"]))

        def shutdown(self) -> None:
            """Exercise shutdown at the test boundary.
            """
            # Preserve the shutdown behavior used by this scenario.
            events.append("shutdown")

    return RecordingBridge


def _make_live_slice_forwards_inference_payload_to_bot_bridge_InferencePayloadBridge(action_requests):
    """Build the scenario double while preserving its captured values.

    Args:
        action_requests: Existing value captured by the scenario double.

    Returns:
        The original scenario double.
    """
    # Bind this test double to the same mutable scenario state.
    class InferencePayloadBridge:
        def __init__(self, *, roster_player_id: str, model_path: str) -> None:
            """Exercise init at the test boundary.

            Args:
                roster_player_id: Scenario value for roster player id.
                model_path: Scenario value for model path.
            """
            # Keep the scenario state on this double for later observations.
            self.roster_player_id = roster_player_id
            self.model_path = model_path

        def start_game(self, payload: dict[str, Any]) -> None:
            """Exercise start game at the test boundary.

            Args:
                payload: Scenario payload supplied to the boundary.
            """
            # Supply the deterministic response expected at this test boundary.
            return None

        def send_public_event(self, event: dict[str, Any]) -> None:
            """Exercise send public event at the test boundary.

            Args:
                event: Public event supplied to the scenario double.
            """
            # Supply the deterministic response expected at this test boundary.
            return None

        def request_action(
            self,
            legal_actions: list[str],
            *,
            observation=None,
            legal_action_mask=None,
        ) -> str:
            """Exercise request action at the test boundary.

            Args:
                legal_actions: Scenario value for legal actions.
                observation: Scenario value for observation.
                legal_action_mask: Scenario value for legal action mask.

            Returns:
                The value expected by this scenario's caller.
            """
            # Preserve the request action behavior used by this scenario.
            action_requests.append(
                {
                    "legal_actions": legal_actions,
                    "observation": observation,
                    "legal_action_mask": legal_action_mask,
                }
            )
            return legal_actions[0]

        def end_game(self, payload: dict[str, Any]) -> None:
            """Exercise end game at the test boundary.

            Args:
                payload: Scenario payload supplied to the boundary.
            """
            # Supply the deterministic response expected at this test boundary.
            return None

        def shutdown(self) -> None:
            """Exercise shutdown at the test boundary.
            """
            # Supply the deterministic response expected at this test boundary.
            return None

    return InferencePayloadBridge


def _make_trained_live_slice_uses_mirror_policy_payload_for_live_actions_TrainedBridge(action_requests):
    """Build the scenario double while preserving its captured values.

    Args:
        action_requests: Existing value captured by the scenario double.

    Returns:
        The original scenario double.
    """
    # Bind this test double to the same mutable scenario state.
    class TrainedBridge:
        def __init__(self, *, roster_player_id: str, model_path: str) -> None:
            """Exercise init at the test boundary.

            Args:
                roster_player_id: Scenario value for roster player id.
                model_path: Scenario value for model path.
            """
            # Keep the scenario state on this double for later observations.
            self.roster_player_id = roster_player_id
            self.model_path = model_path

        def start_game(self, payload: dict[str, Any]) -> None:
            """Exercise start game at the test boundary.

            Args:
                payload: Scenario payload supplied to the boundary.
            """
            # Supply the deterministic response expected at this test boundary.
            return None

        def send_public_event(self, event: dict[str, Any]) -> None:
            """Exercise send public event at the test boundary.

            Args:
                event: Public event supplied to the scenario double.
            """
            # Supply the deterministic response expected at this test boundary.
            return None

        def request_action(
            self,
            legal_actions: list[str],
            *,
            observation=None,
            legal_action_mask=None,
        ) -> str:
            """Exercise request action at the test boundary.

            Args:
                legal_actions: Scenario value for legal actions.
                observation: Scenario value for observation.
                legal_action_mask: Scenario value for legal action mask.

            Returns:
                The value expected by this scenario's caller.
            """
            # Preserve the request action behavior used by this scenario.
            action_requests.append(
                {
                    "legal_actions": legal_actions,
                    "observation": observation,
                    "legal_action_mask": legal_action_mask,
                }
            )
            return legal_actions[0]

        def end_game(self, payload: dict[str, Any]) -> None:
            """Exercise end game at the test boundary.

            Args:
                payload: Scenario payload supplied to the boundary.
            """
            # Supply the deterministic response expected at this test boundary.
            return None

        def shutdown(self) -> None:
            """Exercise shutdown at the test boundary.
            """
            # Supply the deterministic response expected at this test boundary.
            return None

    return TrainedBridge


def _make_trained_live_slice_advances_policy_state_on_human_turn_once_TrainedBridge(action_requests, policy_observations):
    """Build the scenario double while preserving its captured values.

    Args:
        action_requests: Existing value captured by the scenario double.
        policy_observations: Existing value captured by the scenario double.

    Returns:
        The original scenario double.
    """
    # Bind this test double to the same mutable scenario state.
    class TrainedBridge:
        def __init__(self, *, roster_player_id: str, model_path: str) -> None:
            """Exercise init at the test boundary.

            Args:
                roster_player_id: Scenario value for roster player id.
                model_path: Scenario value for model path.
            """
            # Keep the scenario state on this double for later observations.
            self.roster_player_id = roster_player_id
            self.model_path = model_path

        def start_game(self, payload: dict[str, Any]) -> None:
            """Exercise start game at the test boundary.

            Args:
                payload: Scenario payload supplied to the boundary.
            """
            # Supply the deterministic response expected at this test boundary.
            return None

        def send_public_event(self, event: dict[str, Any]) -> None:
            """Exercise send public event at the test boundary.

            Args:
                event: Public event supplied to the scenario double.
            """
            # Supply the deterministic response expected at this test boundary.
            return None

        def send_policy_observation(
            self,
            *,
            observation,
            legal_action_mask,
        ) -> None:
            """Exercise send policy observation at the test boundary.

            Args:
                observation: Scenario value for observation.
                legal_action_mask: Scenario value for legal action mask.
            """
            # Preserve the send policy observation behavior used by this scenario.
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
            """Exercise request action at the test boundary.

            Args:
                legal_actions: Scenario value for legal actions.
                observation: Scenario value for observation.
                legal_action_mask: Scenario value for legal action mask.

            Returns:
                The value expected by this scenario's caller.
            """
            # Preserve the request action behavior used by this scenario.
            action_requests.append(
                {
                    "legal_actions": legal_actions,
                    "observation": observation,
                    "legal_action_mask": legal_action_mask,
                }
            )
            return legal_actions[0]

        def end_game(self, payload: dict[str, Any]) -> None:
            """Exercise end game at the test boundary.

            Args:
                payload: Scenario payload supplied to the boundary.
            """
            # Supply the deterministic response expected at this test boundary.
            return None

        def shutdown(self) -> None:
            """Exercise shutdown at the test boundary.
            """
            # Supply the deterministic response expected at this test boundary.
            return None

    return TrainedBridge
