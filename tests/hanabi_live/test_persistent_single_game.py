from __future__ import annotations

import json
from pathlib import Path

import pytest

from hanabi_live import cli
from hanabi_live import single_game as single_game_module
from hanabi_live import timing
from hanabi_live.bot_protocol import BotFailureError
from hanabi_live.control_api import CreatedSingleGame
from hanabi_live.layout import SeededInitialLayout
from hanabi_live.single_game import run_persistent_single_game


def _human_payload() -> dict:
    return {
        "mode": "single_game",
        "game": {
            "seed": 100,
            "game_index": 2,
            "game_seed": 102,
            "identity_display": "show_display_names",
            "anonymous": False,
            "chat_enabled": False,
        },
        "roster_players": [
            {
                "roster_index": 0,
                "roster_player_id": "roster_player_0",
                "type": "human",
                "location": "local",
                "display_name": "Ada",
            },
            {
                "roster_index": 1,
                "roster_player_id": "roster_player_1",
                "type": "human",
                "location": "remote",
                "display_name": "Grace",
            },
        ],
        "seeded_initial_layout": {
            "deck_order": [[0, 0], [1, 1], [2, 2]],
            "seat_order": [1, 0],
            "roster_player_to_seat_id": {"0": "seat_1", "1": "seat_0"},
        },
    }


def test_profile_boundary_waits_for_bot_start_game_and_then_shuts_it_down(
    tmp_path: Path,
) -> None:
    payload = _human_payload()
    payload["roster_players"][1] = {
        "roster_index": 1,
        "roster_player_id": "roster_player_1",
        "type": "bot",
        "runtime": {"kind": "random"},
    }
    events: list[str] = []

    class ReadyBridge:
        def start_game(self, start_payload: dict) -> None:
            assert start_payload["roster_player_id"] == "roster_player_1"
            events.append("start_game_acknowledged")

        def shutdown(self) -> None:
            events.append("shutdown")

    def bot_factory(*, roster_player_id: str, model_path: str) -> ReadyBridge:
        assert (roster_player_id, model_path) == (
            "roster_player_1",
            "builtin://random",
        )
        events.append("process_ready")
        return ReadyBridge()

    class UnusedControlClient:
        def get_session_status(self, _game_id: str) -> dict:
            raise AssertionError("profile must stop before gameplay polling")

    timing.enable()
    try:
        run_persistent_single_game(
            created_game=CreatedSingleGame(
                game_id="single_game_102",
                mode="single_game",
                game_seed=102,
                layout_source="payload",
                seat_order=[1, 0],
                join_links={"roster_player_0": "http://localhost/join/controller"},
                table_id=1,
            ),
            payload=payload,
            replay_dir=tmp_path,
            control_client=UnusedControlClient(),  # type: ignore[arg-type]
            layout_resolver=lambda *_args, **_kwargs: pytest.fail(
                "layout resolution is not part of the readiness boundary"
            ),
            bot_factory=bot_factory,
            stop_after_ready=True,
        )
        timing.mark("process.exit")
        report = timing.render()
    finally:
        timing.disable()

    assert events == ["process_ready", "start_game_acknowledged", "shutdown"]
    assert "OPERATIONALLY READY" in report
    assert "NOT REACHED" not in report
    assert "bot.roster_player_1.start_game" in report
    assert "shutdown.bot.roster_player_1" in report


def test_partial_repository_bot_startup_shuts_down_bridges_already_started(
    tmp_path: Path,
) -> None:
    payload = _human_payload()
    payload["roster_players"][1] = {
        "roster_index": 1,
        "roster_player_id": "roster_player_1",
        "type": "bot",
        "runtime": {"kind": "random"},
    }
    payload["roster_players"].append(
        {
            "roster_index": 2,
            "roster_player_id": "roster_player_2",
            "type": "bot",
            "runtime": {"kind": "random"},
        }
    )
    payload["seeded_initial_layout"]["seat_order"] = [0, 1, 2]
    payload["seeded_initial_layout"]["roster_player_to_seat_id"] = {
        "0": "seat_0",
        "1": "seat_1",
        "2": "seat_2",
    }
    shutdowns: list[str] = []

    class StartedBridge:
        def shutdown(self) -> None:
            shutdowns.append("roster_player_1")

    def bot_factory(*, roster_player_id: str, model_path: str):
        assert model_path == "builtin://random"
        if roster_player_id == "roster_player_1":
            return StartedBridge()
        raise BotFailureError("roster_player_2 failed during startup")

    with pytest.raises(BotFailureError, match="roster_player_2"):
        run_persistent_single_game(
            created_game=CreatedSingleGame(
                game_id="single_game_102",
                mode="single_game",
                game_seed=102,
                layout_source="payload",
                seat_order=[0, 1, 2],
                join_links={"roster_player_0": "http://localhost/join/controller"},
                table_id=1,
            ),
            payload=payload,
            replay_dir=tmp_path,
            control_client=object(),  # type: ignore[arg-type]
            layout_resolver=lambda *_args, **_kwargs: None,
            bot_factory=bot_factory,
            stop_after_ready=True,
        )

    assert shutdowns == ["roster_player_1"]


def test_hsm_boundary_legal_projection_waits_until_single_game_starts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _human_payload()
    payload["game"]["identity_display"] = "seat_names"
    payload["game"]["seat_display_names"] = ["Alice", "Bob"]
    payload["roster_players"][0]["required_seat"] = 0
    payload["controller_seat_assignments"] = {
        "roster_player_0": "seat_0",
        "roster_player_1": "seat_1",
    }
    legal_actions = ['{"type":0,"target":0,"value":0}']
    statuses = [
        {
            "hsm_archive_generation_id": 1,
            "active_game_started": False,
            "game_finished": False,
            "canonical_public_events": [],
            "legal_actions": [],
            "hsm_snapshot_requests": [],
            "hsm_physical_truth_requests": [],
            "restart_request": None,
        },
        {
            "hsm_archive_generation_id": 1,
            "active_game_started": True,
            "game_finished": False,
            "canonical_public_events": [],
            "current_turn_roster_player_id": "roster_player_1",
            "legal_actions": legal_actions,
            "hsm_snapshot_requests": [],
            "hsm_physical_truth_requests": [],
            "restart_request": None,
        },
    ]

    class FakeDiagnostics:
        active_generation_id: int | None = None

        def __init__(self) -> None:
            self.published_legal_actions: list[list[str]] = []

        def start_game(self, *, generation_id: int, **_kwargs: object) -> None:
            self.active_generation_id = generation_id

        def publish_current_legal_actions(self, actions: list[str]) -> None:
            self.published_legal_actions.append(actions)

        def close(self) -> None:
            return None

    class FakeControlClient:
        def get_session_status(self, game_id: str) -> dict:
            assert game_id == "single_game_102"
            if statuses:
                return statuses.pop(0)
            raise KeyboardInterrupt

    diagnostics = FakeDiagnostics()
    diagnostic_player_names: list[list[str]] = []
    monkeypatch.setattr(
        single_game_module,
        "_create_hsm_diagnostics",
        lambda **_kwargs: diagnostics,
    )
    monkeypatch.setattr(
        single_game_module,
        "service_hsm_snapshot_requests",
        lambda _requests, **kwargs: diagnostic_player_names.append(
            list(kwargs["player_names"])
        ),
    )

    with pytest.raises(KeyboardInterrupt):
        run_persistent_single_game(
            created_game=CreatedSingleGame(
                game_id="single_game_102",
                mode="single_game",
                game_seed=102,
                layout_source="payload",
                seat_order=[1, 0],
                join_links={"roster_player_0": "http://localhost/join/controller"},
                table_id=1,
                hsm_archive_generation_id=1,
            ),
            payload=payload,
            replay_dir=tmp_path,
            control_client=FakeControlClient(),  # type: ignore[arg-type]
            poll_interval_seconds=0,
        )

    assert diagnostics.published_legal_actions == [legal_actions]
    assert diagnostic_player_names == [["Alice", "Bob"], ["Alice", "Bob"]]


def test_missing_initial_hsm_generation_disables_only_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _human_payload()

    class FakeDiagnostics:
        def __init__(self) -> None:
            self.disabled_errors: list[Exception] = []
            self.close_count = 0

        def disable_after_internal_defect(self, error: Exception) -> None:
            self.disabled_errors.append(error)

        def close(self) -> None:
            self.close_count += 1

    diagnostics = FakeDiagnostics()
    monkeypatch.setattr(
        single_game_module,
        "_create_hsm_diagnostics",
        lambda **_kwargs: diagnostics,
    )

    run_persistent_single_game(
        created_game=CreatedSingleGame(
            game_id="single_game_102",
            mode="single_game",
            game_seed=102,
            layout_source="payload",
            seat_order=[1, 0],
            join_links={"roster_player_0": "http://localhost/join/controller"},
            table_id=1,
        ),
        payload=payload,
        replay_dir=tmp_path,
        control_client=object(),  # type: ignore[arg-type]
        stop_after_ready=True,
    )

    assert [str(error) for error in diagnostics.disabled_errors] == [
        "Hanabi.live omitted the initial HSM Archive Generation ID"
    ]
    assert diagnostics.close_count == 1


def test_human_run_saves_unique_same_seed_replays_and_waits_for_interrupt(
    tmp_path: Path,
) -> None:
    payload = _human_payload()
    payload["game"]["identity_display"] = "seat_names"
    payload["game"]["seat_display_names"] = ["Alice", "Bob"]
    payload["roster_players"][0]["required_seat"] = 0
    payload["controller_seat_assignments"] = {
        "roster_player_0": "seat_0",
        "roster_player_1": "seat_1",
    }
    statuses: list[dict] = [
        {
            "game_finished": True,
            "final_score": 10,
            "terminal_reason": "completed",
            "actions": [{"turn_index": 0, "type": 1, "target": 0, "value": 0}],
            "canonical_public_events": [],
            "restart_request": None,
        },
        {
            "game_finished": True,
            "final_score": 10,
            "terminal_reason": "completed",
            "actions": [],
            "canonical_public_events": [],
            "restart_request": {"request_id": 1, "kind": "same_seed"},
        },
        {
            "game_finished": True,
            "final_score": 11,
            "terminal_reason": "completed",
            "actions": [{"turn_index": 0, "type": 2, "target": 0, "value": 1}],
            "canonical_public_events": [],
            "restart_request": None,
        },
    ]

    class FakeControlClient:
        def __init__(self) -> None:
            self.restarts: list[tuple[str, dict]] = []

        def get_session_status(self, game_id: str) -> dict:
            assert game_id == "single_game_102"
            if statuses:
                return statuses.pop(0)
            raise KeyboardInterrupt

        def restart_single_game(self, game_id: str, restart_payload: dict) -> dict:
            self.restarts.append((game_id, restart_payload))
            return {"current_game_index": restart_payload["game_index"]}

    client = FakeControlClient()
    resolved_seeds: list[int] = []

    def layout_resolver(seed: int, *, num_players: int):
        resolved_seeds.append(seed)
        raise AssertionError("same-seed restart must reuse the exact resolved layout")

    with pytest.raises(KeyboardInterrupt):
        run_persistent_single_game(
            created_game=CreatedSingleGame(
                game_id="single_game_102",
                mode="single_game",
                game_seed=102,
                layout_source="payload",
                seat_order=[1, 0],
                join_links={
                    "roster_player_0": "http://127.0.0.1:8081/join/controller",
                    "roster_player_1": "http://127.0.0.1:8081/join/remote",
                },
                table_id=1,
            ),
            payload=payload,
            replay_dir=tmp_path,
            control_client=client,
            layout_resolver=layout_resolver,
            poll_interval_seconds=0,
        )

    assert resolved_seeds == []
    assert client.restarts == [
        (
            "single_game_102",
            {
                "request_id": 1,
                "game_index": 2,
                "game_seed": 102,
                "seeded_initial_layout": payload["seeded_initial_layout"],
                "controller_seat_assignments": payload["controller_seat_assignments"],
            },
        )
    ]
    replay_paths = sorted(tmp_path.glob("*.json"))
    assert [path.name for path in replay_paths] == [
        "single_game_102_game_0002_attempt_0001.json",
        "single_game_102_game_0002_attempt_0002.json",
    ]
    replays = [json.loads(path.read_text()) for path in replay_paths]
    assert [replay["final_score"] for replay in replays] == [10, 11]
    assert [replay["game_index"] for replay in replays] == [2, 2]
    assert [replay["game_seed_contract_version"] for replay in replays] == [1, 1]
    assert all(
        replay["seeded_initial_layout"] == payload["seeded_initial_layout"]
        for replay in replays
    )
    assert all(
        [player["display_name"] for player in replay["players_by_seat"]]
        == ["Alice", "Bob"]
        for replay in replays
    )
    assert all(
        [
            (player["roster_player_id"], player["controller_roster_player_id"])
            for player in replay["players_by_seat"]
        ]
        == [
            ("roster_player_1", "roster_player_0"),
            ("roster_player_0", "roster_player_1"),
        ]
        for replay in replays
    )


def test_active_next_game_discards_partial_attempt_and_reuses_reset_bot(
    tmp_path: Path,
) -> None:
    payload = _human_payload()
    payload["roster_players"][0]["required_seat"] = 0
    payload["roster_players"][1] = {
        "roster_index": 1,
        "roster_player_id": "roster_player_1",
        "type": "bot",
        "runtime": {"kind": "random"},
    }
    payload["controller_seat_assignments"] = {
        "roster_player_0": "seat_0",
        "roster_player_1": "seat_1",
    }
    statuses: list[dict] = [
        {
            "game_finished": False,
            "actions": [{"turn_index": 0, "type": 1, "target": 0, "value": 0}],
            "canonical_public_events": [],
            "restart_request": {"request_id": 4, "kind": "next_game"},
        },
        {
            "game_finished": False,
            "actions": [],
            "canonical_public_events": [],
            "restart_request": None,
            "current_turn_roster_player_id": "roster_player_0",
            "current_turn_controller_roster_player_id": "roster_player_1",
            "legal_actions": ["discard_slot_0"],
        },
        {
            "game_finished": True,
            "final_score": 12,
            "terminal_reason": "completed",
            "actions": [{"turn_index": 0, "type": 2, "target": 0, "value": 0}],
            "canonical_public_events": [],
            "restart_request": None,
        },
    ]

    class FakeControlClient:
        def __init__(self) -> None:
            self.restarts: list[dict] = []
            self.bot_actions: list[tuple[str, str, str]] = []

        def get_session_status(self, game_id: str) -> dict:
            assert game_id == "single_game_102"
            if statuses:
                return statuses.pop(0)
            raise KeyboardInterrupt

        def restart_single_game(self, game_id: str, restart_payload: dict) -> dict:
            assert game_id == "single_game_102"
            self.restarts.append(restart_payload)
            return {"current_game_index": restart_payload["game_index"]}

        def submit_bot_action(
            self, game_id: str, *, roster_player_id: str, action: str
        ) -> dict:
            self.bot_actions.append((game_id, roster_player_id, action))
            return {}

    class FakeBridge:
        def __init__(self) -> None:
            self.starts: list[dict] = []
            self.ends: list[dict] = []
            self.shutdown_count = 0

        def start_game(self, start_payload: dict) -> None:
            self.starts.append(start_payload)

        def send_public_event(self, _event: dict) -> None:
            return None

        def request_action(self, legal_actions: list[str], **_kwargs) -> str:
            return legal_actions[0]

        def end_game(self, end_payload: dict) -> None:
            self.ends.append(end_payload)

        def shutdown(self) -> None:
            self.shutdown_count += 1

    bridge = FakeBridge()
    factory_calls: list[tuple[str, str]] = []

    def bot_factory(*, roster_player_id: str, model_path: str):
        factory_calls.append((roster_player_id, model_path))
        return bridge

    resolved_seeds: list[int] = []

    def layout_resolver(seed: int, *, num_players: int) -> SeededInitialLayout:
        resolved_seeds.append(seed)
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=[(4, 4), (3, 3), (2, 2)],
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    client = FakeControlClient()
    with pytest.raises(KeyboardInterrupt):
        run_persistent_single_game(
            created_game=CreatedSingleGame(
                game_id="single_game_102",
                mode="single_game",
                game_seed=102,
                layout_source="payload",
                seat_order=[1, 0],
                join_links={"roster_player_0": "http://localhost/join/controller"},
                table_id=1,
            ),
            payload=payload,
            replay_dir=tmp_path,
            control_client=client,
            layout_resolver=layout_resolver,
            bot_factory=bot_factory,
            poll_interval_seconds=0,
            bot_action_delay_seconds=0,
        )

    assert factory_calls == [("roster_player_1", "builtin://random")]
    assert resolved_seeds == [103]
    assert [start["game_seed"] for start in bridge.starts] == [102, 103]
    assert [start["current_seat_id"] for start in bridge.starts] == [
        "seat_1",
        "seat_1",
    ]
    assert [start["controlled_roster_index"] for start in bridge.starts] == [0, 0]
    assert [end["terminal_reason"] for end in bridge.ends] == [
        "restarted",
        "completed",
    ]
    assert bridge.ends[0]["replay_path"] is None
    assert bridge.shutdown_count == 1
    assert client.bot_actions == [
        ("single_game_102", "roster_player_1", "discard_slot_0")
    ]
    assert client.restarts[0]["game_index"] == 3
    assert client.restarts[0]["game_seed"] == 103
    assert client.restarts[0]["controller_seat_assignments"] == {
        "roster_player_0": "seat_0",
        "roster_player_1": "seat_1",
    }
    replay_paths = sorted(tmp_path.glob("*.json"))
    assert [path.name for path in replay_paths] == [
        "single_game_102_game_0003_attempt_0001.json"
    ]
    replay = json.loads(replay_paths[0].read_text())
    assert replay["game_index"] == 3
    assert replay["game_seed"] == 103
    assert replay["final_score"] == 12


def test_cli_human_only_single_game_stays_persistent_until_ctrl_c(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "play.yaml"
    config_path.write_text("""
mode: single_game
game:
  seed: 500
players:
  - human: local
  - human: local
""".strip())
    lifecycle: list[str] = []

    class FakeStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, compose_file, control_port):
            assert control_port == 8081

        def is_control_api_running(self) -> bool:
            return False

        def start(self) -> None:
            lifecycle.append("stack_started")

        def stop(self, **_kwargs) -> None:
            lifecycle.append("stack_stopped")

    class FakeClient:
        def __init__(self, *, base_url: str, admin_token: str):
            assert base_url == "http://127.0.0.1:8081"
            assert admin_token

        def create_single_game(self, payload: dict) -> CreatedSingleGame:
            lifecycle.append("game_created")
            return CreatedSingleGame(
                game_id="single_game_500",
                mode="single_game",
                game_seed=500,
                layout_source="payload",
                seat_order=[0, 1],
                join_links={
                    "roster_player_0": "http://localhost/join/controller",
                    "roster_player_1": "http://localhost/join/second-human",
                },
                table_id=1,
            )

    layout = SeededInitialLayout(
        deck_order=[(0, 0), (1, 1), (2, 2)],
        seat_order=[0, 1],
        roster_player_to_seat_id={0: "seat_0", 1: "seat_1"},
    )

    def fake_persistent_runner(
        *,
        created_game,
        payload,
        replay_dir,
        control_client,
        timeout_seconds,
        bot_action_delay_seconds,
    ) -> None:
        assert created_game.game_id == "single_game_500"
        assert payload["game"]["game_index"] == 0
        assert replay_dir == tmp_path / "replays"
        assert timeout_seconds is None
        assert bot_action_delay_seconds == 0
        lifecycle.append("persistent_runner")
        print(f"replay written: {tmp_path / 'replays' / 'attempt.json'}")
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "DockerComposeStack", FakeStack)
    monkeypatch.setattr(cli, "ResearchControlClient", FakeClient)
    monkeypatch.setattr(
        cli, "resolve_seeded_initial_layout", lambda *_args, **_kwargs: layout
    )
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")
    monkeypatch.setattr(cli, "run_persistent_single_game", fake_persistent_runner)
    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--replay-dir",
            str(tmp_path / "replays"),
            "--no-browser",
            "--bot-action-delay",
            "0",
        ]
    )

    assert exit_code == 130
    assert lifecycle == [
        "stack_started",
        "game_created",
        "persistent_runner",
        "stack_stopped",
    ]
    assert "replay written:" in capsys.readouterr().out
