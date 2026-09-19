from __future__ import annotations

import json
from pathlib import Path

import pytest

from hanabi_live import cli
from hanabi_live import timing
from hanabi_live.bot_protocol import BotFailureError
from hanabi_live.control_api import CreatedSingleGame
from hanabi_live.layout import SeededInitialLayout
from hanabi_live.single_game import run_persistent_single_game


def _human_payload() -> dict:
    """Exercise human payload at the test boundary.

    Returns:
        The value expected by this scenario's caller.
    """
    # Supply the deterministic response expected at this test boundary.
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
    """Verify profile boundary waits for bot start game and then shuts it down using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    payload = _human_payload()
    payload['roster_players'][1] = _profile_boundary_waits_for_bot_start_game_and_then_shuts_it_down_payload__roster_players___1_()
    events: list[str] = []

    class ReadyBridge:
        def start_game(self, start_payload: dict) -> None:
            """Exercise start game at the test boundary.

            Args:
                start_payload: Scenario value for start payload.
            """
            # Preserve the start game behavior used by this scenario.
            assert start_payload["roster_player_id"] == "roster_player_1"
            events.append("start_game_acknowledged")

        def shutdown(self) -> None:
            """Exercise shutdown at the test boundary.
            """
            # Preserve the shutdown behavior used by this scenario.
            events.append("shutdown")

    bot_factory = _make_profile_boundary_waits_for_bot_start_game_and_then_shuts_it_down_bot_factory(ReadyBridge, events)

    class UnusedControlClient:
        def get_session_status(self, _game_id: str) -> dict:
            """Exercise get session status at the test boundary.

            Args:
                _game_id: Scenario value for game id.
            """
            # Reproduce the boundary failure that the caller must handle.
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
    """Verify partial repository bot startup shuts down bridges already started using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    payload = _human_payload()
    payload["roster_players"][1] = {
        "roster_index": 1,
        "roster_player_id": "roster_player_1",
        "type": "bot",
        "runtime": {"kind": "random"},
    }
    _partial_repository_bot_startup_shuts_down_bridges_already_started_expected_outcome(payload)
    payload["seeded_initial_layout"]["seat_order"] = [0, 1, 2]
    payload["seeded_initial_layout"]["roster_player_to_seat_id"] = {
        "0": "seat_0",
        "1": "seat_1",
        "2": "seat_2",
    }
    shutdowns: list[str] = []

    class StartedBridge:
        def shutdown(self) -> None:
            """Exercise shutdown at the test boundary.
            """
            # Preserve the shutdown behavior used by this scenario.
            shutdowns.append("roster_player_1")

    def bot_factory(*, roster_player_id: str, model_path: str):
        """Exercise bot factory at the test boundary.

        Args:
            roster_player_id: Scenario value for roster player id.
            model_path: Scenario value for model path.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the bot factory behavior used by this scenario.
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


def test_human_run_saves_unique_same_seed_replays_and_waits_for_interrupt(
    tmp_path: Path,
) -> None:
    """Verify human run saves unique same seed replays and waits for interrupt using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the human run saves unique same seed replays and waits for interrupt scenario
    # and check its observable outcome.
    payload = _human_payload()
    payload["game"]["identity_display"] = "seat_names"
    payload["game"]["seat_display_names"] = ["Alice", "Bob"]
    payload["roster_players"][0]["required_seat"] = 0
    payload['controller_seat_assignments'] = _human_run_saves_unique_same_seed_replays_and_waits_for_interrupt_payload__controller_seat_assignments__()
    statuses: list[dict] = _human_run_saves_unique_same_seed_replays_and_waits_for_interrupt_statuses()

    FakeControlClient = _make_human_run_saves_unique_same_seed_replays_and_waits_for_interrupt_FakeControlClient(statuses)

    client = FakeControlClient()
    resolved_seeds: list[int] = []

    def layout_resolver(seed: int, *, num_players: int):
        """Exercise layout resolver at the test boundary.

        Args:
            seed: Scenario value for seed.
            num_players: Scenario value for num players.
        """
        # Preserve the layout resolver behavior used by this scenario.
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
    _human_run_saves_unique_same_seed_replays_and_waits_for_interrupt_expected_outcome(client, payload)
    replay_paths = sorted(tmp_path.glob("*.json"))
    _human_run_saves_unique_same_seed_replays_and_waits_for_interrupt_expected_outcome_7(replay_paths)
    replays = [json.loads(path.read_text()) for path in replay_paths]
    assert [replay["final_score"] for replay in replays] == [10, 11]
    assert [replay["game_index"] for replay in replays] == [2, 2]
    assert [replay["game_seed_contract_version"] for replay in replays] == [1, 1]
    _human_run_saves_unique_same_seed_replays_and_waits_for_interrupt_expected_outcome_8(payload, replays)
    _human_run_saves_unique_same_seed_replays_and_waits_for_interrupt_expected_outcome_5(replays)
    _human_run_saves_unique_same_seed_replays_and_waits_for_interrupt_expected_outcome_4(replays)


def test_active_next_game_discards_partial_attempt_and_reuses_reset_bot(
    tmp_path: Path,
) -> None:
    """Verify active next game discards partial attempt and reuses reset bot using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the active next game discards partial attempt and reuses reset bot scenario
    # and check its observable outcome.
    payload = _human_payload()
    payload["roster_players"][0]["required_seat"] = 0
    payload['roster_players'][1] = _active_next_game_discards_partial_attempt_and_reuses_reset_bot_payload__roster_players___1_()
    payload['controller_seat_assignments'] = _active_next_game_discards_partial_attempt_and_reuses_reset_bot_payload__controller_seat_assignments__()
    statuses: list[dict] = _active_next_game_discards_partial_attempt_and_reuses_reset_bot_statuses()

    FakeControlClient = _make_active_next_game_discards_partial_attempt_and_reuses_reset_bot_FakeControlClient(statuses)

    FakeBridge = _make_active_next_game_discards_partial_attempt_and_reuses_reset_bot_FakeBridge()

    bridge = FakeBridge()
    factory_calls: list[tuple[str, str]] = []

    def bot_factory(*, roster_player_id: str, model_path: str):
        """Exercise bot factory at the test boundary.

        Args:
            roster_player_id: Scenario value for roster player id.
            model_path: Scenario value for model path.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the bot factory behavior used by this scenario.
        factory_calls.append((roster_player_id, model_path))
        return bridge

    resolved_seeds: list[int] = []

    layout_resolver = _make_active_next_game_discards_partial_attempt_and_reuses_reset_bot_layout_resolver(resolved_seeds)

    client = FakeControlClient()
    with pytest.raises(KeyboardInterrupt):
        run_persistent_single_game(created_game=CreatedSingleGame(game_id='single_game_102', mode='single_game', game_seed=102, layout_source='payload', seat_order=[1, 0], join_links={'roster_player_0': 'http://localhost/join/controller'}, table_id=1), payload=payload, replay_dir=tmp_path, control_client=client, layout_resolver=layout_resolver, bot_factory=bot_factory, poll_interval_seconds=0, bot_action_delay_seconds=0)

    assert factory_calls == [("roster_player_1", "builtin://random")]
    assert resolved_seeds == [103]
    assert [start["game_seed"] for start in bridge.starts] == [102, 103]
    _active_next_game_discards_partial_attempt_and_reuses_reset_bot_expected_outcome(bridge)
    assert [start["controlled_roster_index"] for start in bridge.starts] == [0, 0]
    _active_next_game_discards_partial_attempt_and_reuses_reset_bot_expected_outcome_13(bridge)
    assert bridge.ends[0]["replay_path"] is None
    assert bridge.shutdown_count == 1
    assert client.bot_actions == [
        ("single_game_102", "roster_player_1", "discard_slot_0")
    ]
    assert client.restarts[0]["game_index"] == 3
    assert client.restarts[0]["game_seed"] == 103
    _active_next_game_discards_partial_attempt_and_reuses_reset_bot_expected_outcome_14(client)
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
    """Verify cli human only single game stays persistent until ctrl c using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the cli human only single game stays persistent until ctrl c scenario and
    # check its observable outcome.
    config_path = tmp_path / "play.yaml"
    _cli_human_only_single_game_stays_persistent_until_ctrl_c_expected_outcome(config_path)
    lifecycle: list[str] = []

    FakeStack = _make_cli_human_only_single_game_stays_persistent_until_ctrl_c_FakeStack(lifecycle)

    FakeClient = _make_cli_human_only_single_game_stays_persistent_until_ctrl_c_FakeClient(lifecycle)

    layout = _cli_human_only_single_game_stays_persistent_until_ctrl_c_layout()

    def fake_persistent_runner(
        *,
        created_game,
        payload,
        replay_dir,
        control_client,
        timeout_seconds,
        bot_action_delay_seconds,
    ) -> None:
        """Exercise fake persistent runner at the test boundary.

        Args:
            created_game: Scenario value for created game.
            payload: Scenario payload supplied to the boundary.
            replay_dir: Scenario value for replay dir.
            control_client: Scenario value for control client.
            timeout_seconds: Scenario value for timeout seconds.
            bot_action_delay_seconds: Scenario value for bot action delay seconds.
        """
        # Preserve the fake persistent runner behavior used by this scenario.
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
    exit_code = _cli_human_only_single_game_stays_persistent_until_ctrl_c_exit_code(config_path, tmp_path)

    assert exit_code == 130
    _cli_human_only_single_game_stays_persistent_until_ctrl_c_expected_outcome_17(lifecycle)
    assert "replay written:" in capsys.readouterr().out


def _profile_boundary_waits_for_bot_start_game_and_then_shuts_it_down_payload__roster_players___1_():
    """Build the payload  roster players   1  scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return {
        'roster_index': 1,
        'roster_player_id': 'roster_player_1',
        'type': 'bot',
        'runtime': {'kind': 'random'},
    }


def _partial_repository_bot_startup_shuts_down_bridges_already_started_expected_outcome(payload):
    """Check the scenario outcome without changing its assertions.

    Args:
        payload: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    payload['roster_players'].append({'roster_index': 2, 'roster_player_id': 'roster_player_2', 'type': 'bot', 'runtime': {'kind': 'random'}})


def _human_run_saves_unique_same_seed_replays_and_waits_for_interrupt_statuses():
    """Build the statuses scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return [
        {'game_finished': True, 'final_score': 10, 'terminal_reason': 'completed', 'actions': [{'turn_index': 0, 'type': 1, 'target': 0, 'value': 0}], 'canonical_public_events': [], 'restart_request': None},
        {'game_finished': True, 'final_score': 10, 'terminal_reason': 'completed', 'actions': [], 'canonical_public_events': [], 'restart_request': {'request_id': 1, 'kind': 'same_seed'}},
        {'game_finished': True, 'final_score': 11, 'terminal_reason': 'completed', 'actions': [{'turn_index': 0, 'type': 2, 'target': 0, 'value': 1}], 'canonical_public_events': [], 'restart_request': None},
    ]


def _human_run_saves_unique_same_seed_replays_and_waits_for_interrupt_expected_outcome(client, payload):
    """Check the scenario outcome without changing its assertions.

    Args:
        client: Existing value from the test scenario.
        payload: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert client.restarts == [('single_game_102', {'request_id': 1, 'game_index': 2, 'game_seed': 102, 'seeded_initial_layout': payload['seeded_initial_layout'], 'controller_seat_assignments': payload['controller_seat_assignments']})]


def _human_run_saves_unique_same_seed_replays_and_waits_for_interrupt_expected_outcome_4(replays):
    """Check the scenario outcome without changing its assertions.

    Args:
        replays: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert all(([(player['roster_player_id'], player['controller_roster_player_id']) for player in replay['players_by_seat']] == [('roster_player_1', 'roster_player_0'), ('roster_player_0', 'roster_player_1')] for replay in replays))


def _human_run_saves_unique_same_seed_replays_and_waits_for_interrupt_expected_outcome_5(replays):
    """Check the scenario outcome without changing its assertions.

    Args:
        replays: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert all(([player['display_name'] for player in replay['players_by_seat']] == ['Alice', 'Bob'] for replay in replays))


def _human_run_saves_unique_same_seed_replays_and_waits_for_interrupt_payload__controller_seat_assignments__():
    """Build the payload  controller seat assignments   scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return {
        'roster_player_0': 'seat_0',
        'roster_player_1': 'seat_1',
    }


def _human_run_saves_unique_same_seed_replays_and_waits_for_interrupt_expected_outcome_7(replay_paths):
    """Check the scenario outcome without changing its assertions.

    Args:
        replay_paths: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert [path.name for path in replay_paths] == ['single_game_102_game_0002_attempt_0001.json', 'single_game_102_game_0002_attempt_0002.json']


def _human_run_saves_unique_same_seed_replays_and_waits_for_interrupt_expected_outcome_8(payload, replays):
    """Check the scenario outcome without changing its assertions.

    Args:
        payload: Existing value from the test scenario.
        replays: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert all((replay['seeded_initial_layout'] == payload['seeded_initial_layout'] for replay in replays))


def _active_next_game_discards_partial_attempt_and_reuses_reset_bot_statuses():
    """Build the statuses scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return [
        {'game_finished': False, 'actions': [{'turn_index': 0, 'type': 1, 'target': 0, 'value': 0}], 'canonical_public_events': [], 'restart_request': {'request_id': 4, 'kind': 'next_game'}},
        {'game_finished': False, 'actions': [], 'canonical_public_events': [], 'restart_request': None, 'current_turn_roster_player_id': 'roster_player_0', 'current_turn_controller_roster_player_id': 'roster_player_1', 'legal_actions': ['discard_slot_0']},
        {'game_finished': True, 'final_score': 12, 'terminal_reason': 'completed', 'actions': [{'turn_index': 0, 'type': 2, 'target': 0, 'value': 0}], 'canonical_public_events': [], 'restart_request': None},
    ]


def _active_next_game_discards_partial_attempt_and_reuses_reset_bot_payload__roster_players___1_():
    """Build the payload  roster players   1  scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return {
        'roster_index': 1,
        'roster_player_id': 'roster_player_1',
        'type': 'bot',
        'runtime': {'kind': 'random'},
    }


def _active_next_game_discards_partial_attempt_and_reuses_reset_bot_payload__controller_seat_assignments__():
    """Build the payload  controller seat assignments   scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return {
        'roster_player_0': 'seat_0',
        'roster_player_1': 'seat_1',
    }


def _active_next_game_discards_partial_attempt_and_reuses_reset_bot_expected_outcome(bridge):
    """Check the scenario outcome without changing its assertions.

    Args:
        bridge: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert [start['current_seat_id'] for start in bridge.starts] == ['seat_1', 'seat_1']


def _active_next_game_discards_partial_attempt_and_reuses_reset_bot_expected_outcome_13(bridge):
    """Check the scenario outcome without changing its assertions.

    Args:
        bridge: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert [end['terminal_reason'] for end in bridge.ends] == ['restarted', 'completed']


def _active_next_game_discards_partial_attempt_and_reuses_reset_bot_expected_outcome_14(client):
    """Check the scenario outcome without changing its assertions.

    Args:
        client: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert client.restarts[0]['controller_seat_assignments'] == {'roster_player_0': 'seat_0', 'roster_player_1': 'seat_1'}


def _cli_human_only_single_game_stays_persistent_until_ctrl_c_exit_code(config_path, tmp_path):
    """Build the exit code scenario value.

    Args:
        config_path: Existing value from the test scenario.
        tmp_path: Existing value from the test scenario.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return cli.main(['play', '--config', str(config_path), '--replay-dir', str(tmp_path / 'replays'), '--no-browser', '--bot-action-delay', '0'])


def _cli_human_only_single_game_stays_persistent_until_ctrl_c_expected_outcome(config_path):
    """Check the scenario outcome without changing its assertions.

    Args:
        config_path: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    config_path.write_text('\nmode: single_game\ngame:\n  seed: 500\nplayers:\n  - human: local\n  - human: local\n'.strip())


def _cli_human_only_single_game_stays_persistent_until_ctrl_c_expected_outcome_17(lifecycle):
    """Check the scenario outcome without changing its assertions.

    Args:
        lifecycle: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert lifecycle == ['stack_started', 'game_created', 'persistent_runner', 'stack_stopped']


def _cli_human_only_single_game_stays_persistent_until_ctrl_c_layout():
    """Build the layout scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return SeededInitialLayout(deck_order=[(0, 0), (1, 1), (2, 2)], seat_order=[0, 1], roster_player_to_seat_id={0: 'seat_0', 1: 'seat_1'})


def _make_profile_boundary_waits_for_bot_start_game_and_then_shuts_it_down_bot_factory(ReadyBridge, events):
    """Build the scenario double while preserving its captured values.

    Args:
        ReadyBridge: Existing value captured by the scenario double.
        events: Existing value captured by the scenario double.

    Returns:
        The original scenario double.
    """
    # Bind this test double to the same mutable scenario state.
    def bot_factory(*, roster_player_id: str, model_path: str) -> ReadyBridge:
        """Exercise bot factory at the test boundary.

        Args:
            roster_player_id: Scenario value for roster player id.
            model_path: Scenario value for model path.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the bot factory behavior used by this scenario.
        assert (roster_player_id, model_path) == (
            "roster_player_1",
            "builtin://random",
        )
        events.append("process_ready")
        return ReadyBridge()

    return bot_factory


def _make_human_run_saves_unique_same_seed_replays_and_waits_for_interrupt_FakeControlClient(statuses):
    """Build the scenario double while preserving its captured values.

    Args:
        statuses: Existing value captured by the scenario double.

    Returns:
        The original scenario double.
    """
    # Bind this test double to the same mutable scenario state.
    class FakeControlClient:
        def __init__(self) -> None:
            """Exercise init at the test boundary.
            """
            # Keep the scenario state on this double for later observations.
            self.restarts: list[tuple[str, dict]] = []

        def get_session_status(self, game_id: str) -> dict:
            """Exercise get session status at the test boundary.

            Args:
                game_id: Identifier of the game under test.

            Returns:
                The value expected by this scenario's caller.
            """
            # Preserve the get session status behavior used by this scenario.
            assert game_id == "single_game_102"
            if statuses:
                return statuses.pop(0)
            raise KeyboardInterrupt

        def restart_single_game(self, game_id: str, restart_payload: dict) -> dict:
            """Exercise restart single game at the test boundary.

            Args:
                game_id: Identifier of the game under test.
                restart_payload: Scenario value for restart payload.

            Returns:
                The value expected by this scenario's caller.
            """
            # Preserve the restart single game behavior used by this scenario.
            self.restarts.append((game_id, restart_payload))
            return {"current_game_index": restart_payload["game_index"]}

    return FakeControlClient


def _make_active_next_game_discards_partial_attempt_and_reuses_reset_bot_FakeControlClient(statuses):
    """Build the scenario double while preserving its captured values.

    Args:
        statuses: Existing value captured by the scenario double.

    Returns:
        The original scenario double.
    """
    # Bind this test double to the same mutable scenario state.
    class FakeControlClient:
        def __init__(self) -> None:
            """Exercise init at the test boundary.
            """
            # Keep the scenario state on this double for later observations.
            self.restarts: list[dict] = []
            self.bot_actions: list[tuple[str, str, str]] = []

        def get_session_status(self, game_id: str) -> dict:
            """Exercise get session status at the test boundary.

            Args:
                game_id: Identifier of the game under test.

            Returns:
                The value expected by this scenario's caller.
            """
            # Preserve the get session status behavior used by this scenario.
            assert game_id == "single_game_102"
            if statuses:
                return statuses.pop(0)
            raise KeyboardInterrupt

        def restart_single_game(self, game_id: str, restart_payload: dict) -> dict:
            """Exercise restart single game at the test boundary.

            Args:
                game_id: Identifier of the game under test.
                restart_payload: Scenario value for restart payload.

            Returns:
                The value expected by this scenario's caller.
            """
            # Preserve the restart single game behavior used by this scenario.
            assert game_id == "single_game_102"
            self.restarts.append(restart_payload)
            return {"current_game_index": restart_payload["game_index"]}

        def submit_bot_action(
            self, game_id: str, *, roster_player_id: str, action: str
        ) -> dict:
            """Exercise submit bot action at the test boundary.

            Args:
                game_id: Identifier of the game under test.
                roster_player_id: Scenario value for roster player id.
                action: Scenario value for action.

            Returns:
                The value expected by this scenario's caller.
            """
            # Preserve the submit bot action behavior used by this scenario.
            self.bot_actions.append((game_id, roster_player_id, action))
            return {}

    return FakeControlClient


def _make_active_next_game_discards_partial_attempt_and_reuses_reset_bot_FakeBridge():
    """Build the scenario double while preserving its captured values.

    Returns:
        The original scenario double.
    """
    # Bind this test double to the same mutable scenario state.
    class FakeBridge:
        def __init__(self) -> None:
            """Exercise init at the test boundary.
            """
            # Keep the scenario state on this double for later observations.
            self.starts: list[dict] = []
            self.ends: list[dict] = []
            self.shutdown_count = 0

        def start_game(self, start_payload: dict) -> None:
            """Exercise start game at the test boundary.

            Args:
                start_payload: Scenario value for start payload.
            """
            # Preserve the start game behavior used by this scenario.
            self.starts.append(start_payload)

        def send_public_event(self, _event: dict) -> None:
            """Exercise send public event at the test boundary.

            Args:
                _event: Scenario value for event.
            """
            # Supply the deterministic response expected at this test boundary.
            return None

        def request_action(self, legal_actions: list[str], **_kwargs) -> str:
            """Exercise request action at the test boundary.

            Args:
                legal_actions: Scenario value for legal actions.
                _kwargs: Scenario value for kwargs.

            Returns:
                The value expected by this scenario's caller.
            """
            # Supply the deterministic response expected at this test boundary.
            return legal_actions[0]

        def end_game(self, end_payload: dict) -> None:
            """Exercise end game at the test boundary.

            Args:
                end_payload: Scenario value for end payload.
            """
            # Preserve the end game behavior used by this scenario.
            self.ends.append(end_payload)

        def shutdown(self) -> None:
            """Exercise shutdown at the test boundary.
            """
            # Preserve the shutdown behavior used by this scenario.
            self.shutdown_count += 1

    return FakeBridge


def _make_active_next_game_discards_partial_attempt_and_reuses_reset_bot_layout_resolver(resolved_seeds):
    """Build the scenario double while preserving its captured values.

    Args:
        resolved_seeds: Existing value captured by the scenario double.

    Returns:
        The original scenario double.
    """
    # Bind this test double to the same mutable scenario state.
    def layout_resolver(seed: int, *, num_players: int) -> SeededInitialLayout:
        """Exercise layout resolver at the test boundary.

        Args:
            seed: Scenario value for seed.
            num_players: Scenario value for num players.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the layout resolver behavior used by this scenario.
        resolved_seeds.append(seed)
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=[(4, 4), (3, 3), (2, 2)],
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    return layout_resolver


def _make_cli_human_only_single_game_stays_persistent_until_ctrl_c_FakeStack(lifecycle):
    """Build the scenario double while preserving its captured values.

    Args:
        lifecycle: Existing value captured by the scenario double.

    Returns:
        The original scenario double.
    """
    # Bind this test double to the same mutable scenario state.
    class FakeStack:
        control_base_url = "http://127.0.0.1:8081"

        def __init__(self, *, compose_file, control_port):
            """Exercise init at the test boundary.

            Args:
                compose_file: Scenario value for compose file.
                control_port: Scenario value for control port.
            """
            # Keep the scenario state on this double for later observations.
            assert control_port == 8081

        def is_control_api_running(self) -> bool:
            """Exercise is control api running at the test boundary.


            Returns:
                The fixed response expected by this scenario's caller.
            """
            # Supply the deterministic response expected at this test boundary.
            return False

        def start(self) -> None:
            """Exercise start at the test boundary.
            """
            # Preserve the start behavior used by this scenario.
            lifecycle.append("stack_started")

        def stop(self, **_kwargs) -> None:
            """Exercise stop at the test boundary.

            Args:
                _kwargs: Scenario value for kwargs.
            """
            # Preserve the stop behavior used by this scenario.
            lifecycle.append("stack_stopped")

    return FakeStack


def _make_cli_human_only_single_game_stays_persistent_until_ctrl_c_FakeClient(lifecycle):
    """Build the scenario double while preserving its captured values.

    Args:
        lifecycle: Existing value captured by the scenario double.

    Returns:
        The original scenario double.
    """
    # Bind this test double to the same mutable scenario state.
    class FakeClient:
        def __init__(self, *, base_url: str, admin_token: str):
            """Exercise init at the test boundary.

            Args:
                base_url: Scenario value for base url.
                admin_token: Scenario value for admin token.
            """
            # Keep the scenario state on this double for later observations.
            assert base_url == "http://127.0.0.1:8081"
            assert admin_token

        def create_single_game(self, payload: dict) -> CreatedSingleGame:
            """Exercise create single game at the test boundary.

            Args:
                payload: Scenario payload supplied to the boundary.

            Returns:
                The value expected by this scenario's caller.
            """
            # Preserve the create single game behavior used by this scenario.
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

    return FakeClient
