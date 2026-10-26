"""Default player flags and generated-seed Single Game configuration."""

from __future__ import annotations

from functools import partial
import json
from pathlib import Path

import pytest

from hanabi_live import cli
from hanabi_live.layout import SeededInitialLayout

from tests.src.hanabi_live.cli_test_support import _valid_deck
from tests.src.hanabi_live.cli_willflame_test_support import (
    WillflameAuthority,
    WillflameHarness,
)


class _GeneratedSeedAuthority(WillflameAuthority):
    """Retain the generated-seed command's full resolved payload assertions."""

    def create_single_game(self, payload: dict) -> object:
        """Check the default game and roster before recording authority creation.

        Args:
            payload: Scenario payload supplied to the boundary.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the create single game behavior used by this scenario.
        assert payload["mode"] == "single_game"
        assert payload["game"]["seed"] == 4242
        assert payload["game"]["game_index"] == 0
        assert payload["game"]["game_seed"] == 4242
        assert payload["roster_players"][0]["runtime"] == {
            "kind": "human",
            "location": "local",
        }
        assert payload["roster_players"][1]["runtime"] == {
            "kind": "willflame",
            "convention": "h-group",
            "level": 1,
        }
        return super().create_single_game(payload)


def _run_generated_game(harness, *, replay_dir: Path, **kwargs) -> Path:
    """Retain the replay-directory check at the existing live-runner boundary.

    Args:
        harness: Scenario value for harness.
        replay_dir: Scenario value for replay dir.
        kwargs: Keyword values forwarded by the caller.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the run generated game behavior used by this scenario.
    assert replay_dir == harness.directory
    return harness.run_game(**kwargs)


def test_top_level_player_flags_default_to_single_game_with_generated_seed(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Generate a seed and start the default Single Game from player flags.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the top level player flags default to single game with generated seed
    # scenario and check its observable outcome.
    harness = WillflameHarness(
        directory=tmp_path,
        seed=4242,
        compose_path=Path("docker-compose.hanabi-live.yml"),
        runtime={"kind": "willflame", "convention": "h-group", "level": 1},
    )
    harness.install(monkeypatch)
    monkeypatch.setattr(
        cli, "ResearchControlClient", partial(_GeneratedSeedAuthority, harness)
    )
    monkeypatch.setattr(
        cli, "run_persistent_single_game", partial(_run_generated_game, harness)
    )
    monkeypatch.setattr("hanabi_live.config.secrets.randbelow", lambda _n: 4242)

    exit_code = cli.main(
        [
            "--player1",
            "human",
            "--player2",
            "willflame",
            "--replay-dir",
            str(tmp_path),
            "--no-browser",
        ]
    )

    assert exit_code == 0
    assert harness.sequence == [
        "stack_start",
        "create_game",
        "mint_roster_player_1",
        "runtime_built",
        "willflame_services_start",
        "willflame_healthy",
        "live_slice",
        "willflame_shutdown",
        "stack_stop",
    ]
    assert "generated seed: 4242" in capsys.readouterr().out


def test_explicit_play_player_flags_work_without_config(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Resolve explicit player flags without requiring a configuration file.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the explicit play player flags work without config scenario and check its
    # observable outcome.
    artifact_path = tmp_path / "resolved.json"

    def fake_layout(seed: int, *, num_players: int):
        """Return the expected physical layout for the resolved player roster.

        Args:
            seed: Scenario value for seed.
            num_players: Scenario value for num players.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fake layout behavior used by this scenario.
        assert seed == 5150
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr("hanabi_live.config.secrets.randbelow", lambda _n: 5150)

    exit_code = cli.main(
        [
            "play",
            "--player1",
            "human",
            "--player2",
            "willflame",
            "--write-artifact",
            str(artifact_path),
            "--no-start-stack",
        ]
    )

    assert exit_code == 0
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert payload["mode"] == "single_game"
    assert payload["game"]["seed"] == 5150
    assert payload["game"]["game_index"] == 0
    assert payload["game"]["game_seed"] == 5150
    assert payload["roster_players"][0]["runtime"] == {
        "kind": "human",
        "location": "local",
    }
    assert payload["roster_players"][1]["runtime"] == {
        "kind": "willflame",
        "convention": "h-group",
        "level": 1,
    }
    assert "generated seed: 5150" in capsys.readouterr().out


def test_no_config_player_flags_fill_omitted_lower_slots_with_local_humans(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Fill earlier unspecified roster slots with local human players.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the no config player flags fill omitted lower slots with local humans
    # scenario and check its observable outcome.
    artifact_path = tmp_path / "resolved.json"

    def fake_layout(seed: int, *, num_players: int):
        """Return the expected physical layout for the resolved player roster.

        Args:
            seed: Scenario value for seed.
            num_players: Scenario value for num players.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fake layout behavior used by this scenario.
        assert seed == 6160
        assert num_players == 3
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[2, 1, 0],
            roster_player_to_seat_id={
                0: "seat_2",
                1: "seat_1",
                2: "seat_0",
            },
        )

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)
    monkeypatch.setattr("hanabi_live.config.secrets.randbelow", lambda _n: 6160)

    exit_code = cli.main(
        [
            "--player2",
            "human.remote",
            "--player3",
            "willflame",
            "--write-artifact",
            str(artifact_path),
            "--no-start-stack",
        ]
    )

    assert exit_code == 0
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert payload["mode"] == "single_game"
    assert payload["game"]["seed"] == 6160
    assert [player["runtime"] for player in payload["roster_players"]] == [
        {"kind": "human", "location": "local"},
        {"kind": "human", "location": "remote"},
        {"kind": "willflame", "convention": "h-group", "level": 1},
    ]
    output = capsys.readouterr().out
    assert "Hanabi Live" in output
    assert "Configuration" in output
    assert "generated seed: 6160" in output
    assert "players: human.local, human.remote, willflame.h-group.level1" in output


def test_pregame_lobby_flag_is_not_supported(monkeypatch, capsys) -> None:
    """Reject the unsupported pregame flag through ordinary argument validation.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the pregame lobby flag is not supported scenario and check its observable
    # outcome.

    def fake_layout(seed: int, *, num_players: int):
        """Return the expected physical layout for the resolved player roster.

        Args:
            seed: Scenario value for seed.
            num_players: Scenario value for num players.

        Returns:
            The value expected by this scenario's caller.
        """
        # Supply the deterministic response expected at this test boundary.
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)

    with pytest.raises(SystemExit) as excinfo:
        cli.main(
            [
                "--pregame-lobby",
                "--player1",
                "human",
                "--player2",
                "random",
                "--no-start-stack",
            ]
        )

    assert excinfo.value.code == 2
    assert "unrecognized arguments: --pregame-lobby" in capsys.readouterr().err
