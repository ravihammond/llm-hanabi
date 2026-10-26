"""Preserved bot live slice scenarios."""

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


from tests.src.hanabi_live.bot_failures_test_support import (
    _valid_deck_order,
    _payload,
    _created_game,
    IllegalActionBridge,
    BotTurnControlClient,
    _LineReader,
    _LineWriter,
    _Process,
    NoopBridge,
    _live_slice_without_timeout_waits_through_human_turns_replay_path,
    _live_slice_forwards_inference_payload_to_bot_bridge_expected_outcome,
    _live_slice_forwards_inference_payload_to_bot_bridge_expected_outcome_2,
    _trained_live_slice_uses_mirror_policy_payload_for_live_actions_expected_outcome,
    _trained_live_slice_advances_policy_state_on_human_turn_once_expected_outcome,
    _make_bot_action_uses_two_second_default_delay_before_submission_DelayedActionBridge,
    _make_bot_action_uses_two_second_default_delay_before_submission_CompletingControlClient,
    _make_live_slice_without_timeout_waits_through_human_turns_RecordingBridge,
    _make_live_slice_forwards_inference_payload_to_bot_bridge_InferencePayloadBridge,
    _make_trained_live_slice_uses_mirror_policy_payload_for_live_actions_TrainedBridge,
    _make_trained_live_slice_advances_policy_state_on_human_turn_once_TrainedBridge,
)

def test_live_slice_without_timeout_waits_through_human_turns(
    tmp_path: Path,
) -> None:
    """Verify live slice without timeout waits through human turns using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the live slice without timeout waits through human turns scenario and check
    # its observable outcome.
    events: list[object] = []

    RecordingBridge = _make_live_slice_without_timeout_waits_through_human_turns_RecordingBridge(events)

    class SlowHumanControlClient:
        def __init__(self) -> None:
            """Exercise init at the test boundary.
            """
            # Keep the scenario state on this double for later observations.
            self.polls = 0

        def get_session_status(self, game_id: str) -> dict[str, Any]:
            """Exercise get session status at the test boundary.

            Args:
                game_id: Identifier of the game under test.

            Returns:
                The value expected by this scenario's caller.
            """
            # Preserve the get session status behavior used by this scenario.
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
            """Exercise submit bot action at the test boundary.

            Args:
                game_id: Identifier of the game under test.
                roster_player_id: Scenario value for roster player id.
                action: Scenario value for action.
            """
            # Reproduce the boundary failure that the caller must handle.
            raise AssertionError("human turn should not submit a bot action")

    control_client = SlowHumanControlClient()

    replay_path = _live_slice_without_timeout_waits_through_human_turns_replay_path(RecordingBridge, control_client, tmp_path)

    assert control_client.polls == 5
    assert replay_path.exists()
    assert ("end_game", 0) in events


def test_live_slice_forwards_inference_payload_to_bot_bridge(
    tmp_path: Path,
) -> None:
    """Verify live slice forwards inference payload to bot bridge using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the live slice forwards inference payload to bot bridge scenario and check
    # its observable outcome.
    action_requests: list[dict[str, Any]] = []

    InferencePayloadBridge = _make_live_slice_forwards_inference_payload_to_bot_bridge_InferencePayloadBridge(action_requests)

    class InferencePayloadControlClient:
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
            """Exercise submit bot action at the test boundary.

            Args:
                game_id: Identifier of the game under test.
                roster_player_id: Scenario value for roster player id.
                action: Scenario value for action.

            Returns:
                The value expected by this scenario's caller.
            """
            # Preserve the submit bot action behavior used by this scenario.
            self.submitted = True
            return {"ok": True}

    _live_slice_forwards_inference_payload_to_bot_bridge_expected_outcome(InferencePayloadBridge, InferencePayloadControlClient, tmp_path)

    _live_slice_forwards_inference_payload_to_bot_bridge_expected_outcome_2(action_requests)


def test_trained_live_slice_uses_mirror_policy_payload_for_live_actions(
    tmp_path: Path,
) -> None:
    """Verify trained live slice uses mirror policy payload for live actions using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the trained live slice uses mirror policy payload for live actions scenario
    # and check its observable outcome.
    payload = _payload()
    payload["roster_players"][1]["model_path"] = "/models/rcpo"
    payload["seeded_initial_layout"]["deck_order"] = _valid_deck_order()
    action_requests: list[dict[str, Any]] = []

    TrainedBridge = _make_trained_live_slice_uses_mirror_policy_payload_for_live_actions_TrainedBridge(action_requests)

    class LiveActionOnlyControlClient:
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
            """Exercise submit bot action at the test boundary.

            Args:
                game_id: Identifier of the game under test.
                roster_player_id: Scenario value for roster player id.
                action: Scenario value for action.

            Returns:
                The value expected by this scenario's caller.
            """
            # Preserve the submit bot action behavior used by this scenario.
            self.submitted = True
            return {"ok": True}

    _trained_live_slice_uses_mirror_policy_payload_for_live_actions_expected_outcome(LiveActionOnlyControlClient, TrainedBridge, payload, tmp_path)

    assert action_requests[0]["legal_actions"] == ['{"type":0,"target":0,"value":0}']
    assert len(action_requests[0]["observation"]) > 0
    assert len(action_requests[0]["legal_action_mask"]) == 21


def test_trained_live_slice_advances_policy_state_on_human_turn_once(
    tmp_path: Path,
) -> None:
    """Verify trained live slice advances policy state on human turn once using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the trained live slice advances policy state on human turn once scenario and
    # check its observable outcome.
    payload = _payload()
    payload["roster_players"][1]["model_path"] = "/models/rcpo"
    payload["seeded_initial_layout"]["deck_order"] = _valid_deck_order()
    policy_observations: list[dict[str, Any]] = []
    action_requests: list[dict[str, Any]] = []

    TrainedBridge = _make_trained_live_slice_advances_policy_state_on_human_turn_once_TrainedBridge(action_requests, policy_observations)

    class HumanTurnAfterBotActionControlClient:
        submitted = False
        status_calls = 0

        def get_session_status(self, game_id: str) -> dict[str, Any]:
            """Exercise get session status at the test boundary.

            Args:
                game_id: Identifier of the game under test.

            Returns:
                The value expected by this scenario's caller.
            """
            # Preserve the get session status behavior used by this scenario.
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
                return {'game_id': game_id, 'active_game_started': True, 'game_finished': False, 'current_turn_roster_player_id': 'roster_player_0', 'legal_actions': ['{"type":1,"target":5,"value":0}'], 'canonical_public_events': [{'type': 'action_applied', 'turn_index': 0, 'roster_player_id': 'roster_player_1', 'action': {'type': 0, 'target': 0, 'value': 0}}], 'actions': [{'turn_index': 0, 'type': 0, 'target': 0, 'value': 0}]}
            return {'game_id': game_id, 'active_game_started': True, 'game_finished': True, 'current_turn_roster_player_id': None, 'legal_actions': [], 'canonical_public_events': [{'type': 'action_applied', 'turn_index': 0, 'roster_player_id': 'roster_player_1', 'action': {'type': 0, 'target': 0, 'value': 0}}], 'actions': [{'turn_index': 0, 'type': 0, 'target': 0, 'value': 0}], 'final_score': 1, 'terminal_reason': 'normal'}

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
            self.submitted = True
            return {"ok": True}

    _trained_live_slice_advances_policy_state_on_human_turn_once_expected_outcome(HumanTurnAfterBotActionControlClient, TrainedBridge, payload, tmp_path)

    assert len(policy_observations) == 2
    assert all(len(update["observation"]) > 0 for update in policy_observations)
    assert all(len(update["legal_action_mask"]) == 21 for update in policy_observations)
    assert len(action_requests) == 1
