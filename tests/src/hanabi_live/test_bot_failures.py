"""Preserved bot failures scenarios."""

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

def test_bot_action_uses_two_second_default_delay_before_submission(
    tmp_path: Path,
) -> None:
    """Verify bot action uses two second default delay before submission using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    events: list[object] = []

    DelayedActionBridge = _make_bot_action_uses_two_second_default_delay_before_submission_DelayedActionBridge(events)

    CompletingControlClient = _make_bot_action_uses_two_second_default_delay_before_submission_CompletingControlClient(events)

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


@pytest.mark.jax
def test_bot_game_mirror_translates_live_color_clues_to_jaxmarl_policy_indices() -> None:
    """Verify bot game mirror translates live color clues to jaxmarl policy indices using the scenario doubles.
    """
    # Exercise the bot game mirror translates live color clues to jaxmarl policy indices
    # scenario and check its observable outcome.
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
    """Verify invalid bot action fails loudly and preserves failure artifact using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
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
    """Verify willflame startup failure preserves failure artifact using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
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
            """Exercise start at the test boundary.

            Args:
                specs: Scenario value for specs.
            """
            # Preserve the start behavior used by this scenario.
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
            """Exercise assert healthy at the test boundary.
            """
            # Supply the deterministic response expected at this test boundary.
            return None

        def shutdown(self) -> None:
            """Exercise shutdown at the test boundary.
            """
            # Preserve the shutdown behavior used by this scenario.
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


def test_subprocess_bridge_invalid_action_error_includes_request_and_response(
    monkeypatch,
) -> None:
    """Verify subprocess bridge invalid action error includes request and response using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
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
    """Verify subprocess bridge action request includes id and timeout using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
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
    """Verify subprocess bridge action request can include inference payload using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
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
    """Verify subprocess bridge can send policy observation without action request using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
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
    """Verify subprocess bridge rejects mismatched action response request id using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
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
    """Verify subprocess startup failure reports command cwd exit and stderr using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the subprocess startup failure reports command cwd exit and stderr scenario
    # and check its observable outcome.
    class FailedProcess:
        def __init__(self, command: list[str], **kwargs: Any) -> None:
            """Exercise init at the test boundary.

            Args:
                command: Command supplied by the production runner.
                kwargs: Keyword values forwarded by the caller.
            """
            # Keep the scenario state on this double for later observations.
            self.command = command
            self.stdin = _LineWriter()
            self.stdout = _LineReader([""])
            self.stderr = _LineReader(["model import failed\nstack line\n"])

        def poll(self) -> int:
            """Exercise poll at the test boundary.


            Returns:
                The fixed response expected by this scenario's caller.
            """
            # Supply the deterministic response expected at this test boundary.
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
    """Verify subprocess bridge launches trained runner for model path using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the subprocess bridge launches trained runner for model path scenario and
    # check its observable outcome.
    model_path = tmp_path / "trained-model"
    model_path.mkdir()
    launched_commands: list[list[str]] = []

    class ReadyProcess:
        def __init__(self, command: list[str], **kwargs: Any) -> None:
            """Exercise init at the test boundary.

            Args:
                command: Command supplied by the production runner.
                kwargs: Keyword values forwarded by the caller.
            """
            # Keep the scenario state on this double for later observations.
            launched_commands.append(command)
            self.stdin = _LineWriter()
            self.stdout = _LineReader(['{"type": "ready"}\n'])
            self.stderr = _LineReader([])

        def poll(self) -> None:
            """Exercise poll at the test boundary.
            """
            # Supply the deterministic response expected at this test boundary.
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
    """Verify subprocess bridge reports process launch separately from readiness using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the subprocess bridge reports process launch separately from readiness
    # scenario and check its observable outcome.
    class ReadyProcess:
        def __init__(self, command: list[str], **kwargs: Any) -> None:
            """Exercise init at the test boundary.

            Args:
                command: Command supplied by the production runner.
                kwargs: Keyword values forwarded by the caller.
            """
            # Keep the scenario state on this double for later observations.
            self.stdin = _LineWriter()
            self.stdout = _LineReader(['{"type": "ready"}\n'])
            self.stderr = _LineReader([])

        def poll(self) -> None:
            """Exercise poll at the test boundary.
            """
            # Supply the deterministic response expected at this test boundary.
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
    """Verify subprocess bridge allows slow trained model readiness using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the subprocess bridge allows slow trained model readiness scenario and check
    # its observable outcome.
    model_path = tmp_path / "trained-model"
    model_path.mkdir()
    readiness_timeouts: list[float] = []

    class ReadyProcess:
        def __init__(self, command: list[str], **kwargs: Any) -> None:
            """Exercise init at the test boundary.

            Args:
                command: Command supplied by the production runner.
                kwargs: Keyword values forwarded by the caller.
            """
            # Keep the scenario state on this double for later observations.
            self.stdin = _LineWriter()
            self.stdout = _LineReader(['{"type": "ready"}\n'])
            self.stderr = _LineReader([])

        def poll(self) -> None:
            """Exercise poll at the test boundary.
            """
            # Supply the deterministic response expected at this test boundary.
            return None

    def read_ready_line(stream: Any, timeout: float) -> str:
        """Exercise read ready line at the test boundary.

        Args:
            stream: Scenario value for stream.
            timeout: Scenario value for timeout.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the read ready line behavior used by this scenario.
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
    """Verify trained model adapter startup failure reports stderr using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the trained model adapter startup failure reports stderr scenario and check
    # its observable outcome.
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
    """Verify subprocess readiness timeout reports timeout without fallback using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the subprocess readiness timeout reports timeout without fallback scenario
    # and check its observable outcome.
    processes: list[Any] = []

    class HangingProcess:
        def __init__(self, command: list[str], **kwargs: Any) -> None:
            """Exercise init at the test boundary.

            Args:
                command: Command supplied by the production runner.
                kwargs: Keyword values forwarded by the caller.
            """
            # Keep the scenario state on this double for later observations.
            self.stdin = _LineWriter()
            self.stdout = _LineReader([])
            self.stderr = _LineReader([])
            self.terminated = False
            self.killed = False
            processes.append(self)

        def poll(self) -> None:
            """Exercise poll at the test boundary.
            """
            # Supply the deterministic response expected at this test boundary.
            return None

        def terminate(self) -> None:
            """Exercise terminate at the test boundary.
            """
            # Preserve the terminate behavior used by this scenario.
            self.terminated = True

        def kill(self) -> None:
            """Exercise kill at the test boundary.
            """
            # Preserve the kill behavior used by this scenario.
            self.killed = True

        def wait(self, timeout: float | None = None) -> int:
            """Exercise wait at the test boundary.

            Args:
                timeout: Scenario value for timeout.

            Returns:
                The fixed response expected by this scenario's caller.
            """
            # Supply the deterministic response expected at this test boundary.
            return 143

    def raise_timeout(stream: Any, timeout: float) -> str:
        """Exercise raise timeout at the test boundary.

        Args:
            stream: Scenario value for stream.
            timeout: Scenario value for timeout.
        """
        # Reproduce the boundary failure that the caller must handle.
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
    """Verify subprocess bridge action timeout includes action request using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    process = _Process([])

    def raise_timeout(stream: Any, timeout: float) -> str:
        """Exercise raise timeout at the test boundary.

        Args:
            stream: Scenario value for stream.
            timeout: Scenario value for timeout.
        """
        # Reproduce the boundary failure that the caller must handle.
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
    """Verify subprocess bridge action failure includes stderr excerpt using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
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


def test_bot_game_mirror_layout_mismatch_fails_loudly_and_preserves_artifact(
    tmp_path: Path,
) -> None:
    """Verify bot game mirror layout mismatch fails loudly and preserves artifact using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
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
    """Verify started model bridge shuts down when mirror initialization fails using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    payload = _payload()
    payload["roster_players"][1]["model_path"] = "/models/rcpo"
    payload["seeded_initial_layout"]["deck_order"] = []
    shutdowns: list[str] = []

    class TrackedBridge:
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
            # Preserve the shutdown behavior used by this scenario.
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
    """Verify single game does not silently shutdown caller owned willflame on interrupt using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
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
            """Exercise get session status at the test boundary.

            Args:
                game_id: Identifier of the game under test.
            """
            # Preserve the get session status behavior used by this scenario.
            assert game_id == "single_game_407"
            lifecycle.append("status")
            raise KeyboardInterrupt

    class RecordingWillflameRuntime:
        def start(self, specs: list[object]) -> None:
            """Exercise start at the test boundary.

            Args:
                specs: Scenario value for specs.
            """
            # Preserve the start behavior used by this scenario.
            lifecycle.append("start")

        def assert_healthy(self) -> None:
            """Exercise assert healthy at the test boundary.
            """
            # Preserve the assert healthy behavior used by this scenario.
            lifecycle.append("healthy")

        def shutdown(self) -> None:
            """Exercise shutdown at the test boundary.
            """
            # Preserve the shutdown behavior used by this scenario.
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
    """Verify bot game mirror event mismatch fails loudly using the scenario doubles.
    """
    # Exercise the bot game mirror event mismatch fails loudly scenario and check its
    # observable outcome.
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
    """Verify bot game mirror treats live rank clues as one based using the scenario doubles.
    """
    # Exercise the bot game mirror treats live rank clues as one based scenario and check
    # its observable outcome.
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
