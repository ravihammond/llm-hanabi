from __future__ import annotations

import sys
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from hanabi_live.config import ConfigError


@dataclass
class RecordingTerminal:
    """Record profiler terminal operations through its production seam."""

    operations: list[tuple] = field(default_factory=list)

    def reset_sessions(self) -> None:
        self.operations.append(("reset",))

    def start_session(self, turn: int, command: tuple[str, ...]) -> None:
        self.operations.append(("start", turn, command))


def test_created_game_opens_turn_zero_profiler_session() -> None:
    from hanabi_live.live_hsm_profiler import profiler_control_client_factory

    created = object()

    class ControlClient:
        def create_single_game(self, payload: dict) -> object:
            assert payload["game"]["game_seed"] == 0
            return created

    terminal = RecordingTerminal()
    wrapped_factory = profiler_control_client_factory(ControlClient, terminal)
    client = wrapped_factory()

    result = client.create_single_game(
        {
            "mode": "single_game",
            "game": {"game_seed": 0},
            "roster_players": [{}, {}, {}, {}, {}],
        }
    )

    assert result is created
    assert terminal.operations == [
        ("reset",),
        (
            "start",
            0,
            (
                "uv",
                "run",
                "hsm-profiler",
                "--inspect-boundary",
                "--preset-actions",
                "",
                "--num-players",
                "5",
                "--seed",
                "0",
                "--turn",
                "0",
            ),
        ),
    ]


def test_created_game_uses_the_control_planes_authoritative_seed() -> None:
    from hanabi_live.live_hsm_profiler import profiler_control_client_factory

    class ControlClient:
        def create_single_game(self, _payload: dict) -> object:
            return SimpleNamespace(game_seed=41)

    terminal = RecordingTerminal()
    client = profiler_control_client_factory(ControlClient, terminal)()

    client.create_single_game(
        {
            "mode": "single_game",
            "game": {"game_seed": 40},
            "roster_players": [{}, {}],
        }
    )

    command = terminal.operations[-1][2]
    assert command[command.index("--seed") + 1] == "41"


def test_status_opens_every_new_decision_with_the_complete_action_prefix() -> None:
    from hanabi_live.live_hsm_profiler import profiler_control_client_factory

    status = {
        "actions": [
            {"turn_index": 0, "type": 3, "target": 1, "value": 1},
            {"turn_index": 1, "type": 0, "target": 6, "value": 0},
        ],
        "game_finished": False,
    }

    class ControlClient:
        def create_single_game(self, _payload: dict) -> object:
            return object()

        def get_session_status(self, game_id: str) -> dict:
            assert game_id == "game-0"
            return status

    terminal = RecordingTerminal()
    client = profiler_control_client_factory(ControlClient, terminal)()
    client.create_single_game(
        {
            "mode": "single_game",
            "game": {"game_seed": 0},
            "roster_players": [{}, {}, {}, {}, {}],
        }
    )

    result = client.get_session_status("game-0")

    assert result is status
    assert terminal.operations[-2:] == [
        (
            "start",
            1,
            (
                "uv",
                "run",
                "hsm-profiler",
                "--inspect-boundary",
                "--preset-actions",
                "28",
                "--num-players",
                "5",
                "--seed",
                "0",
                "--turn",
                "1",
            ),
        ),
        (
            "start",
            2,
            (
                "uv",
                "run",
                "hsm-profiler",
                "--inspect-boundary",
                "--preset-actions",
                "28,6",
                "--num-players",
                "5",
                "--seed",
                "0",
                "--turn",
                "2",
            ),
        ),
    ]


def test_each_status_recomputes_the_complete_authoritative_action_prefix() -> None:
    from hanabi_live.live_hsm_profiler import profiler_control_client_factory

    statuses = [
        {
            "actions": [
                {"turn_index": 0, "type": 3, "target": 1, "value": 1},
                {"turn_index": 1, "type": 0, "target": 4, "value": 0},
            ],
            "game_finished": False,
        },
        {
            "actions": [
                {"turn_index": 0, "type": 3, "target": 1, "value": 1},
                {"turn_index": 1, "type": 1, "target": 5, "value": 0},
                {"turn_index": 2, "type": 3, "target": 3, "value": 1},
            ],
            "game_finished": False,
        },
    ]

    class ControlClient:
        def create_single_game(self, _payload: dict) -> object:
            return object()

        def get_session_status(self, _game_id: str) -> dict:
            return statuses.pop(0)

    terminal = RecordingTerminal()
    client = profiler_control_client_factory(ControlClient, terminal)()
    client.create_single_game(
        {
            "mode": "single_game",
            "game": {"game_seed": 0},
            "roster_players": [{}, {}, {}, {}, {}],
        }
    )

    client.get_session_status("game-0")
    client.get_session_status("game-0")

    command = terminal.operations[-1][2]
    assert command[command.index("--preset-actions") + 1] == "28,1,28"


@pytest.mark.parametrize("terminal_reason", ("normal", "strikeout"))
def test_repeated_and_terminal_statuses_do_not_open_duplicate_or_final_sessions(
    terminal_reason: str,
) -> None:
    from hanabi_live.live_hsm_profiler import profiler_control_client_factory

    statuses = [
        {
            "actions": [
                {"turn_index": 0, "type": 3, "target": 1, "value": 1},
            ],
            "game_finished": False,
        },
        {
            "actions": [
                {"turn_index": 0, "type": 3, "target": 1, "value": 1},
            ],
            "game_finished": False,
        },
        {
            "actions": [
                {"turn_index": 0, "type": 3, "target": 1, "value": 1},
                {"turn_index": 1, "type": 3, "target": 2, "value": 1},
            ],
            "game_finished": True,
            "terminal_reason": terminal_reason,
        },
    ]

    class ControlClient:
        def create_single_game(self, _payload: dict) -> object:
            return object()

        def get_session_status(self, _game_id: str) -> dict:
            return statuses.pop(0)

    terminal = RecordingTerminal()
    client = profiler_control_client_factory(ControlClient, terminal)()
    client.create_single_game(
        {
            "mode": "single_game",
            "game": {"game_seed": 0},
            "roster_players": [{}, {}, {}, {}, {}],
        }
    )

    client.get_session_status("game-0")
    client.get_session_status("game-0")
    client.get_session_status("game-0")

    assert [operation[:2] for operation in terminal.operations] == [
        ("reset",),
        ("start", 0),
        ("start", 1),
    ]


@pytest.mark.parametrize(
    ("internal_type", "terminal_reason"),
    ((4, "timeout"), (5, "terminated_by_vote")),
)
def test_internal_termination_keeps_the_last_real_decision_boundary(
    internal_type: int,
    terminal_reason: str,
) -> None:
    from hanabi_live.live_hsm_profiler import profiler_control_client_factory

    status = {
        "actions": [
            {"turn_index": 0, "type": 3, "target": 1, "value": 1},
            {"turn_index": 1, "type": 0, "target": 6, "value": 0},
            {"turn_index": 2, "type": 3, "target": 3, "value": 1},
            {"turn_index": 3, "type": internal_type, "target": -1, "value": 3},
        ],
        "game_finished": True,
        "terminal_reason": terminal_reason,
    }

    class ControlClient:
        def create_single_game(self, _payload: dict) -> object:
            return object()

        def get_session_status(self, _game_id: str) -> dict:
            return status

    terminal = RecordingTerminal()
    client = profiler_control_client_factory(ControlClient, terminal)()
    client.create_single_game(
        {
            "mode": "single_game",
            "game": {"game_seed": 0},
            "roster_players": [{}, {}, {}, {}, {}],
        }
    )

    result = client.get_session_status("game-0")

    assert result is status
    assert [operation[:2] for operation in terminal.operations] == [
        ("reset",),
        ("start", 0),
        ("start", 1),
        ("start", 2),
        ("start", 3),
    ]
    command = terminal.operations[-1][2]
    assert command[command.index("--preset-actions") + 1] == "28,6,28"


def test_live_actions_use_canonical_clue_geometry_and_compacted_hand_slots() -> None:
    from hanabi_live.live_hsm_profiler import profiler_control_client_factory

    status = {
        "actions": [
            {"turn_index": 0, "type": 1, "target": 2, "value": 0},
            {"turn_index": 1, "type": 2, "target": 3, "value": 3},
            {"turn_index": 2, "type": 3, "target": 0, "value": 5},
            {"turn_index": 3, "type": 0, "target": 14, "value": 0},
            {"turn_index": 4, "type": 0, "target": 16, "value": 0},
        ],
        "game_finished": False,
    }

    class ControlClient:
        def create_single_game(self, _payload: dict) -> object:
            return object()

        def get_session_status(self, _game_id: str) -> dict:
            return status

    terminal = RecordingTerminal()
    client = profiler_control_client_factory(ControlClient, terminal)()
    client.create_single_game(
        {
            "mode": "single_game",
            "game": {"game_seed": 7},
            "roster_players": [{}, {}, {}, {}],
        }
    )

    client.get_session_status("game-7")

    assert terminal.operations[-1] == (
        "start",
        5,
        (
            "uv",
            "run",
            "hsm-profiler",
            "--inspect-boundary",
            "--preset-actions",
            "2,17,32,6,7",
            "--num-players",
            "4",
            "--seed",
            "7",
            "--turn",
            "5",
        ),
    )


def test_actor_seat_uses_the_authoritative_turn_index() -> None:
    from hanabi_live.live_hsm_profiler import LiveHsmProfiler

    terminal = RecordingTerminal()
    profiler = LiveHsmProfiler(terminal)
    profiler.start_game(
        {
            "game": {"game_seed": 0},
            "roster_players": [{}, {}],
        }
    )

    profiler.observe_status(
        {
            "actions": [
                {"turn_index": 1, "type": 3, "target": 0, "value": 1},
            ],
            "game_finished": False,
        }
    )

    command = terminal.operations[-1][2]
    assert command[command.index("--preset-actions") + 1] == "15"


def test_six_player_game_is_rejected_before_control_plane_mutation() -> None:
    from hanabi_live.live_hsm_profiler import profiler_control_client_factory

    create_calls = 0

    class ControlClient:
        def create_single_game(self, _payload: dict) -> object:
            nonlocal create_calls
            create_calls += 1
            return object()

    terminal = RecordingTerminal()
    client = profiler_control_client_factory(ControlClient, terminal)()

    with pytest.raises(ConfigError, match="2 through 5 players"):
        client.create_single_game(
            {
                "mode": "single_game",
                "game": {"game_seed": 0},
                "roster_players": [{}, {}, {}, {}, {}, {}],
            }
        )

    assert create_calls == 0
    assert terminal.operations == []


def test_pregame_table_is_rejected_before_control_plane_mutation() -> None:
    from hanabi_live.live_hsm_profiler import profiler_control_client_factory

    create_calls = 0

    class ControlClient:
        def create_pregame_table(self, _payload: dict) -> object:
            nonlocal create_calls
            create_calls += 1
            return object()

    terminal = RecordingTerminal()
    client = profiler_control_client_factory(ControlClient, terminal)()

    with pytest.raises(ConfigError, match="Single Game"):
        client.create_pregame_table(
            {
                "mode": "pregame_table",
                "game": {"game_seed": 0},
                "roster_players": [{}, {}],
            }
        )

    assert create_calls == 0
    assert terminal.operations == []


@pytest.mark.parametrize("restart_seed", (7, 8))
def test_successful_restart_discards_old_sessions_and_opens_new_turn_zero(
    restart_seed: int,
) -> None:
    from hanabi_live.live_hsm_profiler import profiler_control_client_factory

    restarted = {"current_game_index": 1, "game_seed": 9}

    class ControlClient:
        def create_single_game(self, _payload: dict) -> object:
            return object()

        def get_session_status(self, _game_id: str) -> dict:
            return {
                "actions": [
                    {"turn_index": 0, "type": 3, "target": 1, "value": 1},
                ],
                "game_finished": False,
            }

        def restart_single_game(self, game_id: str, payload: dict) -> dict:
            assert game_id == "game-7"
            assert payload["game_seed"] == restart_seed
            return restarted

    terminal = RecordingTerminal()
    client = profiler_control_client_factory(ControlClient, terminal)()
    client.create_single_game(
        {
            "mode": "single_game",
            "game": {"game_seed": 7},
            "roster_players": [{}, {}, {}, {}, {}],
        }
    )
    client.get_session_status("game-7")

    result = client.restart_single_game(
        "game-7",
        {"game_index": 1, "game_seed": restart_seed},
    )

    assert result is restarted
    assert terminal.operations[-2:] == [
        ("reset",),
        (
            "start",
            0,
            (
                "uv",
                "run",
                "hsm-profiler",
                "--inspect-boundary",
                "--preset-actions",
                "",
                "--num-players",
                "5",
                "--seed",
                str(restart_seed),
                "--turn",
                "0",
            ),
        ),
    ]


def test_one_session_start_failure_does_not_interrupt_gameplay_or_later_turns() -> None:
    from hanabi_live.live_hsm_profiler import profiler_control_client_factory

    statuses = [
        {
            "actions": [
                {"turn_index": 0, "type": 3, "target": 1, "value": 1},
            ],
            "game_finished": False,
        },
        {
            "actions": [
                {"turn_index": 0, "type": 3, "target": 1, "value": 1},
                {"turn_index": 1, "type": 0, "target": 6, "value": 0},
            ],
            "game_finished": False,
        },
    ]

    class FailingTerminal(RecordingTerminal):
        def start_session(self, turn: int, command: tuple[str, ...]) -> None:
            super().start_session(turn, command)
            if turn == 1:
                raise OSError("turn one terminal failed")

    class ControlClient:
        def create_single_game(self, _payload: dict) -> object:
            return object()

        def get_session_status(self, _game_id: str) -> dict:
            return statuses.pop(0)

    terminal = FailingTerminal()
    client = profiler_control_client_factory(ControlClient, terminal)()
    client.create_single_game(
        {
            "mode": "single_game",
            "game": {"game_seed": 0},
            "roster_players": [{}, {}, {}, {}, {}],
        }
    )

    first = client.get_session_status("game-0")
    second = client.get_session_status("game-0")

    assert len(first["actions"]) == 1
    assert len(second["actions"]) == 2
    assert [operation[:2] for operation in terminal.operations] == [
        ("reset",),
        ("start", 0),
        ("start", 1),
        ("start", 2),
    ]


def test_status_mapping_failure_is_logged_without_interrupting_gameplay(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from hanabi_live.live_hsm_profiler import profiler_control_client_factory

    status = {
        "actions": [
            {"turn_index": 0, "type": 0, "target": 999, "value": 0},
        ],
        "game_finished": False,
    }

    class ControlClient:
        def create_single_game(self, _payload: dict) -> object:
            return object()

        def get_session_status(self, _game_id: str) -> dict:
            return status

    terminal = RecordingTerminal()
    client = profiler_control_client_factory(ControlClient, terminal)()
    client.create_single_game(
        {
            "mode": "single_game",
            "game": {"game_seed": 0},
            "roster_players": [{}, {}],
        }
    )

    result = client.get_session_status("game-0")

    assert result is status
    assert "HSM profiler status orchestration failed" in caplog.text


def test_deck_exhaustion_does_not_invent_card_orders(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from hanabi_live.live_hsm_profiler import profiler_control_client_factory

    actions = [
        {"turn_index": 0, "type": 0, "target": 0, "value": 0},
        {"turn_index": 1, "type": 0, "target": 5, "value": 0},
        {"turn_index": 2, "type": 0, "target": 10, "value": 0},
    ]
    status = {"actions": actions, "game_finished": False}

    class ControlClient:
        def create_single_game(self, _payload: dict) -> object:
            return object()

        def get_session_status(self, _game_id: str) -> dict:
            return status

    terminal = RecordingTerminal()
    client = profiler_control_client_factory(ControlClient, terminal)()
    client.create_single_game(
        {
            "mode": "single_game",
            "game": {"game_seed": 0},
            "roster_players": [{}, {}],
            "seeded_initial_layout": {"deck_order": [None] * 10},
        }
    )

    result = client.get_session_status("game-0")

    assert result is status
    started_turns = [
        operation[1] for operation in terminal.operations if operation[0] == "start"
    ]
    assert started_turns[-1] == 2
    assert "HSM profiler status orchestration failed" in caplog.text


@pytest.mark.parametrize(
    ("num_players", "card_order", "expected_action_id"),
    ((2, 4, 4), (3, 4, 4), (4, 3, 3), (5, 3, 3)),
)
def test_every_supported_topology_uses_its_standard_hand_size(
    num_players: int,
    card_order: int,
    expected_action_id: int,
) -> None:
    from hanabi_live.live_hsm_profiler import profiler_control_client_factory

    class ControlClient:
        def create_single_game(self, _payload: dict) -> object:
            return object()

        def get_session_status(self, _game_id: str) -> dict:
            return {
                "actions": [
                    {
                        "turn_index": 0,
                        "type": 1,
                        "target": card_order,
                        "value": 0,
                    },
                ],
                "game_finished": False,
            }

    terminal = RecordingTerminal()
    client = profiler_control_client_factory(ControlClient, terminal)()
    client.create_single_game(
        {
            "mode": "single_game",
            "game": {"game_seed": 0},
            "roster_players": [{} for _ in range(num_players)],
        }
    )

    client.get_session_status("game-0")

    command = terminal.operations[-1][2]
    assert command[command.index("--preset-actions") + 1] == str(expected_action_id)
    assert command[command.index("--num-players") + 1] == str(num_players)


def test_live_orchestration_invokes_the_installed_process_without_hsm_imports() -> None:
    from hanabi_live.live_hsm_profiler import profiler_control_client_factory

    before = set(sys.modules)

    class ControlClient:
        def create_single_game(self, _payload: dict) -> object:
            return object()

    terminal = RecordingTerminal()
    client = profiler_control_client_factory(ControlClient, terminal)()
    client.create_single_game(
        {
            "mode": "single_game",
            "game": {"game_seed": 0},
            "roster_players": [{}, {}],
        }
    )

    newly_imported = set(sys.modules) - before
    assert not {
        name
        for name in newly_imported
        if name == "obl.obl_train.conventions.h_group"
        or name.startswith("obl.obl_train.conventions.h_group.")
    }
