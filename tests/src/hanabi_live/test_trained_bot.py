from __future__ import annotations

import io
import json
from typing import Any

from hanabi_live import trained_bot
from hanabi_live.trained_bot import run_json_protocol


class FakeAdapter:
    def __init__(self) -> None:
        """Exercise init at the test boundary.
        """
        # Keep the scenario state on this double for later observations.
        self.start_games: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.policy_observations: list[dict[str, Any]] = []
        self.action_requests: list[dict[str, Any]] = []
        self.end_games: list[dict[str, Any]] = []

    def start_game(self, payload: dict[str, Any]) -> None:
        """Exercise start game at the test boundary.

        Args:
            payload: Scenario payload supplied to the boundary.
        """
        # Preserve the start game behavior used by this scenario.
        self.start_games.append(payload)

    def observe_public_event(self, event: dict[str, Any]) -> None:
        """Exercise observe public event at the test boundary.

        Args:
            event: Public event supplied to the scenario double.
        """
        # Preserve the observe public event behavior used by this scenario.
        self.events.append(event)

    def observe_policy_state(self, request: dict[str, Any]) -> None:
        """Exercise observe policy state at the test boundary.

        Args:
            request: Scenario value for request.
        """
        # Preserve the observe policy state behavior used by this scenario.
        self.policy_observations.append(request)

    def choose_action(self, request: dict[str, Any]) -> str:
        """Exercise choose action at the test boundary.

        Args:
            request: Scenario value for request.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the choose action behavior used by this scenario.
        self.action_requests.append(request)
        return request["legal_actions"][1]

    def end_game(self, payload: dict[str, Any]) -> None:
        """Exercise end game at the test boundary.

        Args:
            payload: Scenario payload supplied to the boundary.
        """
        # Preserve the end game behavior used by this scenario.
        self.end_games.append(payload)


def test_trained_bot_runner_lifecycle_uses_adapter_boundary() -> None:
    """Verify trained bot runner lifecycle uses adapter boundary using the scenario doubles.
    """
    # Exercise the trained bot runner lifecycle uses adapter boundary scenario and check its
    # observable outcome.
    adapter = FakeAdapter()
    stdin = _trained_bot_runner_lifecycle_uses_adapter_boundary_stdin()
    stdout = io.StringIO()

    run_json_protocol(adapter=adapter, stdin=stdin, stdout=stdout)

    responses = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert responses == [
        {"type": "ready"},
        {"type": "started"},
        {"type": "event_received"},
        {
            "type": "action_response",
            "request_id": "roster_player_1-action-1",
            "action": "discard_slot_1",
        },
        {"type": "ended"},
    ]
    assert [payload["game_seed"] for payload in adapter.start_games] == [407]
    assert adapter.events == [
        {"type": "turn_started", "roster_player_id": "roster_player_1"}
    ]
    assert adapter.action_requests == [
        {
            "request_id": "roster_player_1-action-1",
            "timeout": {"seconds": 5.0},
            "legal_actions": ["discard_slot_0", "discard_slot_1"],
        }
    ]
    assert adapter.end_games == [
        {
            "final_score": 0,
            "terminal_reason": "acceptance_smoke_complete",
            "replay_path": "/tmp/replay.json",
            "summary": {"num_actions": 1},
        }
    ]


def test_trained_bot_runner_preserves_optional_inference_payload() -> None:
    """Verify trained bot runner preserves optional inference payload using the scenario doubles.
    """
    # Exercise the trained bot runner preserves optional inference payload scenario and
    # check its observable outcome.
    adapter = FakeAdapter()
    stdin = io.StringIO(
        json.dumps(
            {
                "type": "action_request",
                "request_id": "req-1",
                "timeout": {"seconds": 5.0},
                "legal_actions": ["discard_slot_0", "discard_slot_1"],
                "observation": [0.0, 1.0],
                "legal_action_mask": [1, 0],
            }
        )
        + "\n"
        + json.dumps({"type": "shutdown"})
        + "\n"
    )
    stdout = io.StringIO()

    run_json_protocol(adapter=adapter, stdin=stdin, stdout=stdout)

    assert adapter.action_requests == [
        {
            "request_id": "req-1",
            "timeout": {"seconds": 5.0},
            "legal_actions": ["discard_slot_0", "discard_slot_1"],
            "observation": [0.0, 1.0],
            "legal_action_mask": [1, 0],
        }
    ]


def test_trained_bot_main_keeps_adapter_startup_logs_off_stdout(
    monkeypatch,
) -> None:
    """Verify trained bot main keeps adapter startup logs off stdout using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the trained bot main keeps adapter startup logs off stdout scenario and check
    # its observable outcome.
    def load_noisy_adapter(model_path: str) -> FakeAdapter:
        """Exercise load noisy adapter at the test boundary.

        Args:
            model_path: Scenario value for model path.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the load noisy adapter behavior used by this scenario.
        print(f"loading {model_path}")
        return FakeAdapter()

    stdin = io.StringIO(json.dumps({"type": "shutdown"}) + "\n")
    stdout = io.StringIO()
    stderr = io.StringIO()
    monkeypatch.setattr(trained_bot, "load_model_adapter", load_noisy_adapter)
    monkeypatch.setattr("sys.stdin", stdin)
    monkeypatch.setattr("sys.stdout", stdout)
    monkeypatch.setattr("sys.stderr", stderr)

    assert trained_bot.main(["--model-path", "/models/rcpo"]) == 0

    assert [json.loads(line) for line in stdout.getvalue().splitlines()] == [
        {"type": "ready"}
    ]
    assert "loading /models/rcpo" in stderr.getvalue()


def test_trained_bot_runner_advances_policy_state_without_action_response() -> None:
    """Verify trained bot runner advances policy state without action response using the scenario doubles.
    """
    # Exercise the trained bot runner advances policy state without action response scenario
    # and check its observable outcome.
    adapter = FakeAdapter()
    stdin = io.StringIO(
        json.dumps(
            {
                "type": "policy_observation",
                "observation": [0.0, 1.0],
                "legal_action_mask": [1, 0],
            }
        )
        + "\n"
        + json.dumps({"type": "shutdown"})
        + "\n"
    )
    stdout = io.StringIO()

    run_json_protocol(adapter=adapter, stdin=stdin, stdout=stdout)

    responses = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert responses == [{"type": "ready"}, {"type": "policy_observed"}]
    assert adapter.policy_observations == [
        {"observation": [0.0, 1.0], "legal_action_mask": [1, 0]}
    ]
    assert adapter.action_requests == []


def _trained_bot_runner_lifecycle_uses_adapter_boundary_stdin():
    """Build the stdin scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return io.StringIO(
        "\n".join(
            (
                json.dumps(message)
                for message in [
                    {
                        "type": "start_game",
                        "game_seed": 407,
                        "game_index": 7,
                        "deck_order": [{"color": 0, "rank": 0}],
                        "seat_order": [1, 0],
                        "roster_player_to_seat_id": {"0": "seat_1", "1": "seat_0"},
                        "roster_player_id": "roster_player_1",
                        "roster_index": 1,
                        "current_seat_id": "seat_0",
                    },
                    {
                        "type": "public_event",
                        "event": {"type": "turn_started", "roster_player_id": "roster_player_1"},
                    },
                    {
                        "type": "action_request",
                        "request_id": "roster_player_1-action-1",
                        "timeout": {"seconds": 5.0},
                        "legal_actions": ["discard_slot_0", "discard_slot_1"],
                    },
                    {
                        "type": "end_game",
                        "final_score": 0,
                        "terminal_reason": "acceptance_smoke_complete",
                        "replay_path": "/tmp/replay.json",
                        "summary": {"num_actions": 1},
                    },
                    {"type": "shutdown"},
                ]
            )
        )
        + "\n"
    )
