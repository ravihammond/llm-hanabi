from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hanabi_live.bot_protocol import BotFailureError
from hanabi_live.control_api import CreatedPregameTable
from hanabi_live.layout import CARD_COUNTS_BY_RANK, NUM_COLORS, SeededInitialLayout
from hanabi_live.pregame_table import run_pregame_table_acceptance_slice


def _valid_deck() -> list[tuple[int, int]]:
    """Exercise valid deck at the test boundary.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the valid deck behavior used by this scenario.
    deck = []
    for color in range(NUM_COLORS):
        for rank, count in enumerate(CARD_COUNTS_BY_RANK):
            deck.extend((color, rank) for _ in range(count))
    return deck


def _payload() -> dict[str, Any]:
    """Exercise payload at the test boundary.

    Returns:
        The value expected by this scenario's caller.
    """
    # Supply the deterministic response expected at this test boundary.
    return {
        "mode": "pregame_table",
        "game": {
            "seed": 700,
            "game_index": 0,
            "game_seed": 700,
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
    }


class RecordingBridge:
    instances: list["RecordingBridge"] = []

    def __init__(self, *, roster_player_id: str, model_path: str) -> None:
        """Exercise init at the test boundary.

        Args:
            roster_player_id: Scenario value for roster player id.
            model_path: Scenario value for model path.
        """
        # Keep the scenario state on this double for later observations.
        self.roster_player_id = roster_player_id
        self.model_path = model_path
        self.start_games: list[dict[str, Any]] = []
        self.end_games: list[dict[str, Any]] = []
        self.shutdown_count = 0
        RecordingBridge.instances.append(self)

    def start_game(self, payload: dict[str, Any]) -> None:
        """Exercise start game at the test boundary.

        Args:
            payload: Scenario payload supplied to the boundary.
        """
        # Preserve the start game behavior used by this scenario.
        self.start_games.append(payload)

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

    def end_game(self, payload: dict[str, Any]) -> None:
        """Exercise end game at the test boundary.

        Args:
            payload: Scenario payload supplied to the boundary.
        """
        # Preserve the end game behavior used by this scenario.
        self.end_games.append(payload)

    def shutdown(self) -> None:
        """Exercise shutdown at the test boundary.
        """
        # Preserve the shutdown behavior used by this scenario.
        self.shutdown_count += 1


def test_pregame_table_rejects_a_game_seed_range_that_would_alias(
    tmp_path: Path,
) -> None:
    """Verify pregame table rejects a game seed range that would alias using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the pregame table rejects a game seed range that would alias scenario and
    # check its observable outcome.
    payload = _payload()
    payload["game"]["seed"] = 4_294_967_295
    created_table = CreatedPregameTable(
        table_id="pregame_table_max_seed",
        mode="pregame_table",
        seed=4_294_967_295,
        current_game_index=0,
        join_links={},
        ready_status={},
        uses_public_lobby=False,
    )

    with pytest.raises(ValueError, match="unsigned 32-bit"):
        run_pregame_table_acceptance_slice(
            created_table=created_table,
            payload=payload,
            replay_dir=tmp_path,
            games_to_complete=2,
            layout_resolver=lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("invalid range must fail before layout resolution")
            ),
            bot_factory=RecordingBridge,
        )


def test_pregame_table_repeats_games_with_stable_bot_and_manifest(
    tmp_path: Path,
) -> None:
    """Verify pregame table repeats games with stable bot and manifest using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the pregame table repeats games with stable bot and manifest scenario and
    # check its observable outcome.
    RecordingBridge.instances = []
    created_table = _pregame_table_repeats_games_with_stable_bot_and_manifest_created_table()

    def fake_layout(seed: int, *, num_players: int) -> SeededInitialLayout:
        """Exercise fake layout at the test boundary.

        Args:
            seed: Scenario value for seed.
            num_players: Scenario value for num players.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fake layout behavior used by this scenario.
        assert num_players == 2
        seat_order = [1, 0] if seed == 700 else [0, 1]
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=seat_order,
            roster_player_to_seat_id={
                roster_index: f"seat_{seat_index}"
                for seat_index, roster_index in enumerate(seat_order)
            },
        )

    published_layouts: list[dict[str, Any]] = []
    payload = _payload()
    payload["roster_players"][0]["required_seat"] = 0
    payload["game"]["identity_display"] = "seat_names"
    payload["game"]["seat_display_names"] = ["Alice", "Bob"]

    manifest_path = _pregame_table_repeats_games_with_stable_bot_and_manifest_manifest_path(created_table, fake_layout, payload, published_layouts, tmp_path)

    manifest = json.loads(manifest_path.read_text())
    assert manifest["table_id"] == "pregame_table_700"
    assert manifest["seed"] == 700
    assert manifest["current_game_index"] == 2
    _pregame_table_repeats_games_with_stable_bot_and_manifest_expected_outcome_1(manifest, tmp_path)

    replay_paths = sorted(tmp_path.glob("pregame_table_700_game_*.json"))
    assert len(replay_paths) == 2
    first_replay = json.loads(replay_paths[0].read_text())
    second_replay = json.loads(replay_paths[1].read_text())
    assert first_replay["seeded_initial_layout"]["seat_order"] == [1, 0]
    assert second_replay["seeded_initial_layout"]["seat_order"] == [0, 1]
    _pregame_table_repeats_games_with_stable_bot_and_manifest_expected_outcome_5(first_replay)
    assert [player["display_name"] for player in second_replay["players_by_seat"]] == [
        "Alice",
        "Bob",
    ]

    assert len(RecordingBridge.instances) == 1
    bridge = RecordingBridge.instances[0]
    assert [payload["game_index"] for payload in bridge.start_games] == [0, 1]
    assert [payload["game_seed"] for payload in bridge.start_games] == [700, 701]
    assert bridge.start_games[0]["current_seat_id"] == "seat_1"
    assert bridge.start_games[1]["current_seat_id"] == "seat_1"
    assert len(bridge.end_games) == 2
    assert bridge.shutdown_count == 1
    _pregame_table_repeats_games_with_stable_bot_and_manifest_expected_outcome(published_layouts)
    _pregame_table_repeats_games_with_stable_bot_and_manifest_expected_outcome_4(published_layouts)


def test_pregame_table_keeps_willflame_runtime_alive_for_session(
    tmp_path: Path,
) -> None:
    """Verify pregame table keeps willflame runtime alive for session using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the pregame table keeps willflame runtime alive for session scenario and
    # check its observable outcome.
    payload = _payload()
    payload["roster_players"][1].pop("model_path")
    payload["roster_players"][1]["runtime"] = {
        "kind": "willflame",
        "convention": "h-group",
        "level": 1,
    }
    created_table = CreatedPregameTable(
        table_id="pregame_table_700",
        mode="pregame_table",
        seed=700,
        current_game_index=0,
        join_links={"roster_player_0": "http://127.0.0.1:8081/join/local-human"},
        ready_status={"roster_player_0": False, "roster_player_1": True},
        uses_public_lobby=False,
    )

    def fake_layout(seed: int, *, num_players: int) -> SeededInitialLayout:
        """Exercise fake layout at the test boundary.

        Args:
            seed: Scenario value for seed.
            num_players: Scenario value for num players.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fake layout behavior used by this scenario.
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    lifecycle: list[object] = []

    class RecordingWillflameRuntime:
        def start(self, specs: list[object]) -> None:
            """Exercise start at the test boundary.

            Args:
                specs: Scenario value for specs.
            """
            # Preserve the start behavior used by this scenario.
            lifecycle.append(("start", specs))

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

    def fail_if_json_bot_bridge_starts(**_kwargs):
        """Exercise fail if json bot bridge starts at the test boundary.

        Args:
            _kwargs: Scenario value for kwargs.
        """
        # Reproduce the boundary failure that the caller must handle.
        raise AssertionError("Willflame should not use the JSON bot bridge")

    _pregame_table_keeps_willflame_runtime_alive_for_session_expected_outcome(RecordingWillflameRuntime, created_table, fail_if_json_bot_bridge_starts, fake_layout, payload, tmp_path)

    assert lifecycle == [
        ("start", ["willflame-spec"]),
        "healthy",
        "healthy",
        "shutdown",
    ]


def test_pregame_table_does_not_shutdown_caller_owned_willflame_runtime(
    tmp_path: Path,
) -> None:
    """Verify pregame table does not shutdown caller owned willflame runtime using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the pregame table does not shutdown caller owned willflame runtime scenario
    # and check its observable outcome.
    payload = _payload()
    payload["roster_players"][1].pop("model_path")
    payload["roster_players"][1]["runtime"] = {
        "kind": "willflame",
        "convention": "h-group",
        "level": 1,
    }
    created_table = CreatedPregameTable(
        table_id="pregame_table_700",
        mode="pregame_table",
        seed=700,
        current_game_index=0,
        join_links={"roster_player_0": "http://127.0.0.1:8081/join/local-human"},
        ready_status={"roster_player_0": False, "roster_player_1": True},
        uses_public_lobby=False,
    )

    def fake_layout(seed: int, *, num_players: int) -> SeededInitialLayout:
        """Exercise fake layout at the test boundary.

        Args:
            seed: Scenario value for seed.
            num_players: Scenario value for num players.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fake layout behavior used by this scenario.
        assert seed == 700
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    lifecycle: list[str] = []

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

    run_pregame_table_acceptance_slice(
        created_table=created_table,
        payload=payload,
        replay_dir=tmp_path,
        games_to_complete=1,
        layout_resolver=fake_layout,
        bot_factory=lambda **_kwargs: object(),
        willflame_runtime=RecordingWillflameRuntime(),
        willflame_specs=["willflame-spec"],
        willflame_runtime_started=True,
    )

    assert lifecycle == ["healthy"]


def test_pregame_table_writes_willflame_failure_artifact(tmp_path: Path) -> None:
    """Verify pregame table writes willflame failure artifact using the scenario doubles.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the pregame table writes willflame failure artifact scenario and check its
    # observable outcome.
    payload = _payload()
    payload["roster_players"][1].pop("model_path")
    payload['roster_players'][1]['runtime'] = _pregame_table_writes_willflame_failure_artifact_payload__roster_players___1___runtime__()
    created_table = _pregame_table_writes_willflame_failure_artifact_created_table()

    def fake_layout(seed: int, *, num_players: int) -> SeededInitialLayout:
        """Exercise fake layout at the test boundary.

        Args:
            seed: Scenario value for seed.
            num_players: Scenario value for num players.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fake layout behavior used by this scenario.
        assert seed == 700
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    shutdowns: list[str] = []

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
        run_pregame_table_acceptance_slice(
            created_table=created_table,
            payload=payload,
            replay_dir=tmp_path,
            games_to_complete=2,
            layout_resolver=fake_layout,
            bot_factory=lambda **_kwargs: object(),
            willflame_runtime=FailingWillflameRuntime(),
            willflame_specs=["willflame-spec"],
        )

    failure = json.loads(
        (tmp_path / "pregame_table_700_game_0.failure.json").read_text()
    )
    assert failure["status"] == "failed"
    assert failure["game_id"] == "pregame_table_700_game_0"
    assert failure["failure"]["failure_type"] == "willflame_startup_failure"
    assert failure["failure"]["stderr_excerpt"] == "compose service crashed"
    _pregame_table_writes_willflame_failure_artifact_expected_outcome(failure)
    assert shutdowns == ["shutdown"]


def _pregame_table_repeats_games_with_stable_bot_and_manifest_expected_outcome(published_layouts):
    """Check the scenario outcome without changing its assertions.

    Args:
        published_layouts: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert [
        {
            "game_index": payload["game_index"],
            "game_seed": payload["game_seed"],
            "seat_order": payload["seeded_initial_layout"]["seat_order"],
            "roster_player_to_seat_id": payload["seeded_initial_layout"]["roster_player_to_seat_id"],
        }
        for payload in published_layouts
    ] == [
        {
            "game_index": 0,
            "game_seed": 700,
            "seat_order": [1, 0],
            "roster_player_to_seat_id": {"0": "seat_1", "1": "seat_0"},
        },
        {
            "game_index": 1,
            "game_seed": 701,
            "seat_order": [0, 1],
            "roster_player_to_seat_id": {"0": "seat_0", "1": "seat_1"},
        },
    ]


def _pregame_table_repeats_games_with_stable_bot_and_manifest_expected_outcome_1(manifest, tmp_path):
    """Check the scenario outcome without changing its assertions.

    Args:
        manifest: Existing value from the test scenario.
        tmp_path: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert manifest['completed_games'] == [{'game_id': 'pregame_table_700_game_0', 'game_index': 0, 'game_seed': 700, 'score': 0, 'replay_path': str(tmp_path / 'pregame_table_700_game_0.json')}, {'game_id': 'pregame_table_700_game_1', 'game_index': 1, 'game_seed': 701, 'score': 0, 'replay_path': str(tmp_path / 'pregame_table_700_game_1.json')}]


def _pregame_table_repeats_games_with_stable_bot_and_manifest_created_table():
    """Build the created table scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return CreatedPregameTable(table_id='pregame_table_700', mode='pregame_table', seed=700, current_game_index=0, join_links={'roster_player_0': 'http://127.0.0.1:8081/join/local-human'}, ready_status={'roster_player_0': False, 'roster_player_1': True}, uses_public_lobby=False)


def _pregame_table_repeats_games_with_stable_bot_and_manifest_manifest_path(created_table, fake_layout, payload, published_layouts, tmp_path):
    """Build the manifest path scenario value.

    Args:
        created_table: Existing value from the test scenario.
        fake_layout: Existing value from the test scenario.
        payload: Existing value from the test scenario.
        published_layouts: Existing value from the test scenario.
        tmp_path: Existing value from the test scenario.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return run_pregame_table_acceptance_slice(created_table=created_table, payload=payload, replay_dir=tmp_path, games_to_complete=2, layout_resolver=fake_layout, bot_factory=RecordingBridge, layout_publisher=published_layouts.append)


def _pregame_table_repeats_games_with_stable_bot_and_manifest_expected_outcome_4(published_layouts):
    """Check the scenario outcome without changing its assertions.

    Args:
        published_layouts: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert [published['controller_seat_assignments'] for published in published_layouts] == [{'roster_player_0': 'seat_0', 'roster_player_1': 'seat_1'}, {'roster_player_0': 'seat_0', 'roster_player_1': 'seat_1'}]


def _pregame_table_repeats_games_with_stable_bot_and_manifest_expected_outcome_5(first_replay):
    """Check the scenario outcome without changing its assertions.

    Args:
        first_replay: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert [player['display_name'] for player in first_replay['players_by_seat']] == ['Alice', 'Bob']


def _pregame_table_keeps_willflame_runtime_alive_for_session_expected_outcome(RecordingWillflameRuntime, created_table, fail_if_json_bot_bridge_starts, fake_layout, payload, tmp_path):
    """Check the scenario outcome without changing its assertions.

    Args:
        RecordingWillflameRuntime: Existing value from the test scenario.
        created_table: Existing value from the test scenario.
        fail_if_json_bot_bridge_starts: Existing value from the test scenario.
        fake_layout: Existing value from the test scenario.
        payload: Existing value from the test scenario.
        tmp_path: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    run_pregame_table_acceptance_slice(created_table=created_table, payload=payload, replay_dir=tmp_path, games_to_complete=2, layout_resolver=fake_layout, bot_factory=fail_if_json_bot_bridge_starts, willflame_runtime=RecordingWillflameRuntime(), willflame_specs=['willflame-spec'])


def _pregame_table_writes_willflame_failure_artifact_created_table():
    """Build the created table scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return CreatedPregameTable(table_id='pregame_table_700', mode='pregame_table', seed=700, current_game_index=0, join_links={'roster_player_0': 'http://127.0.0.1:8081/join/local-human'}, ready_status={'roster_player_0': False, 'roster_player_1': True}, uses_public_lobby=False)


def _pregame_table_writes_willflame_failure_artifact_payload__roster_players___1___runtime__():
    """Build the payload  roster players   1   runtime   scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return {
        'kind': 'willflame',
        'convention': 'h-group',
        'level': 1,
    }


def _pregame_table_writes_willflame_failure_artifact_expected_outcome(failure):
    """Check the scenario outcome without changing its assertions.

    Args:
        failure: Existing value from the test scenario.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    assert failure['partial_replay']['players_by_seat'][0]['runtime'] == {'kind': 'willflame', 'convention': 'h-group', 'level': 1}
