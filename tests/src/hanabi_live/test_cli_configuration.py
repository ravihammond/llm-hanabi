"""CLI configuration overrides and persisted game artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from hanabi_live import cli
from hanabi_live.layout import SeededInitialLayout

from tests.src.hanabi_live.cli_test_support import _valid_deck


def _write_artifact(config_path: Path, artifact_path: Path, *overrides: str) -> int:
    """Resolve configuration overrides through the normal artifact-writing CLI.

    Args:
        config_path: Scenario value for config path.
        artifact_path: Scenario value for artifact path.
        overrides: Scenario value for overrides.

    Returns:
        The value expected by this scenario's caller.
    """
    # Supply the deterministic response expected at this test boundary.
    return cli.main(
        [
            "play",
            "--config",
            str(config_path),
            *overrides,
            "--write-artifact",
            str(artifact_path),
            "--no-start-stack",
        ]
    )


def _assert_overridden_roster(payload: dict) -> None:
    """Retain the resolved human and overridden model identities in the artifact.

    Args:
        payload: Scenario payload supplied to the boundary.
    """
    # Preserve the assert overridden roster behavior used by this scenario.
    assert payload["roster_players"] == [
        {
            "roster_index": 0,
            "roster_player_id": "roster_player_0",
            "type": "human",
            "location": "local",
            "runtime": {"kind": "human", "location": "local"},
            "display_name": "Local Human",
        },
        {
            "roster_index": 1,
            "roster_player_id": "roster_player_1",
            "type": "bot",
            "runtime": {"kind": "model", "path": "/models/override"},
            "display_name": "override",
        },
    ]


def _overridden_layout(seed: int, *, num_players: int) -> SeededInitialLayout:
    """Return the layout for the overridden seed and player count.

    Args:
        seed: Scenario value for seed.
        num_players: Scenario value for num players.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the overridden layout behavior used by this scenario.
    assert seed == 205
    assert num_players == 2
    return SeededInitialLayout(
        deck_order=[(0, 0)] * 3 + [(0, 1)] * 2,
        seat_order=[1, 0],
        roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
    )


def test_play_resolves_overrides_and_writes_artifact(
    tmp_path, monkeypatch, capsys
) -> None:
    """Persist the fully resolved game, identity, layout, and player overrides.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the play resolves overrides and writes artifact scenario and check its
    # observable outcome.
    config_path = tmp_path / "play.yaml"
    artifact_path = tmp_path / "resolved.json"
    config_path.write_text("""
mode: single_game
game:
  seed: 100
  game_index: 1
players:
  - human
  - model: /models/original
""".strip())

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", _overridden_layout)

    exit_code = _write_artifact(
        config_path,
        artifact_path,
        "--seed",
        "200",
        "--game-index",
        "5",
        "--no-anonymous",
        "--set",
        "game.chat_enabled=true",
        "--player2",
        "model.path=/models/override",
    )

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "resolved Game Seed: 205" in output

    payload = json.loads(artifact_path.read_text())
    assert payload["mode"] == "single_game"
    assert payload["game"]["seed"] == 200
    assert payload["game"]["game_index"] == 5
    assert payload["game"]["game_seed"] == 205
    assert payload["game"]["chat_enabled"] is True
    assert payload["game"]["identity_display"] == "show_display_names"
    assert payload["game"]["anonymous"] is False
    _assert_overridden_roster(payload)
    assert payload["seeded_initial_layout"]["seat_order"] == [1, 0]
    assert payload["seeded_initial_layout"]["roster_player_to_seat_id"] == {
        "0": "seat_1",
        "1": "seat_0",
    }


def test_play_prints_physical_seat_names_and_writes_controller_binding(
    tmp_path, monkeypatch, capsys
) -> None:
    """Keep physical display names consistent with persisted controller seats.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the play prints physical seat names and writes controller binding scenario
    # and check its observable outcome.
    config_path = tmp_path / "seat-names.yaml"
    artifact_path = tmp_path / "resolved.json"
    config_path.write_text(
        """
mode: single_game
game:
  seed: 100
  identity_display: seat_names
  seat_display_names: [Alice, Bob]
players:
  - human:
      location: local
      required_seat: 0
  - random
""".strip(),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        cli,
        "resolve_seeded_initial_layout",
        lambda seed, *, num_players: SeededInitialLayout(
            deck_order=[(0, 0)],
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        ),
    )

    exit_code = _write_artifact(
        config_path, artifact_path, "--identity-display", "seat_names"
    )

    assert exit_code == 0
    assert "physical seats: 0 Alice, 1 Bob" in capsys.readouterr().out
    payload = json.loads(artifact_path.read_text())
    assert payload["controller_seat_assignments"] == {
        "roster_player_0": "seat_0",
        "roster_player_1": "seat_1",
    }


def test_play_uses_configured_seeded_initial_layout_without_recomputing(
    tmp_path: Path, monkeypatch
) -> None:
    """Preserve a complete configured layout without deriving another from seed.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the play uses configured seeded initial layout without recomputing scenario
    # and check its observable outcome.
    config_path = tmp_path / "play.yaml"
    artifact_path = tmp_path / "resolved.json"
    configured_layout = {
        "deck_order": [{"color": color, "rank": rank} for color, rank in _valid_deck()],
        "seat_order": [1, 0],
        "roster_player_to_seat_id": {"0": "seat_1", "1": "seat_0"},
    }
    config_path.write_text(
        json.dumps(
            {
                "mode": "single_game",
                "game": {"seed": 300},
                "players": ["human", "willflame"],
                "seeded_initial_layout": configured_layout,
            }
        ),
        encoding="utf-8",
    )

    def fail_if_recomputed(seed: int, *, num_players: int):
        """Reject an attempt to recompute the configured layout.

        Args:
            seed: Scenario value for seed.
            num_players: Scenario value for num players.
        """
        # Reproduce the boundary failure that the caller must handle.
        raise AssertionError("layout should come from config")

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fail_if_recomputed)

    exit_code = _write_artifact(config_path, artifact_path)

    assert exit_code == 0
    payload = json.loads(artifact_path.read_text())
    assert payload["seeded_initial_layout"] == configured_layout


def test_play_write_artifact_preserves_player_name_aliases(
    tmp_path: Path, monkeypatch
) -> None:
    """Keep configured name aliases alongside their resolved player runtimes.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the play write artifact preserves player name aliases scenario and check its
    # observable outcome.
    config_path = tmp_path / "play.yaml"
    artifact_path = tmp_path / "resolved.json"
    config_path.write_text("""
mode: single_game
game:
  seed: 120
players:
  - human:
      name: Ravi
  - human:
      location: remote
      name: Alicia
  - human:
      location: remote
      name: Zach
  - willflame:
      name: Willflame
""".strip())

    def fake_layout(seed: int, *, num_players: int):
        """Validate the configured four-player seed and provide its seat layout.

        Args:
            seed: Scenario value for seed.
            num_players: Scenario value for num players.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fake layout behavior used by this scenario.
        assert seed == 120
        assert num_players == 4
        return SeededInitialLayout(
            deck_order=[],
            seat_order=[0, 1, 2, 3],
            roster_player_to_seat_id={
                0: "seat_0",
                1: "seat_1",
                2: "seat_2",
                3: "seat_3",
            },
        )

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)

    exit_code = _write_artifact(config_path, artifact_path)

    assert exit_code == 0
    payload = json.loads(artifact_path.read_text())
    assert [player["display_name"] for player in payload["roster_players"]] == [
        "Ravi",
        "Alicia",
        "Zach",
        "Willflame",
    ]
    assert [player["runtime"] for player in payload["roster_players"]] == [
        {"kind": "human", "location": "local"},
        {"kind": "human", "location": "remote"},
        {"kind": "human", "location": "remote"},
        {"kind": "willflame", "convention": "h-group", "level": 1},
    ]


def test_play_player_flags_extend_contiguously_and_reject_gaps(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Allow the next configured player slot while rejecting a skipped slot.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the play player flags extend contiguously and reject gaps scenario and check
    # its observable outcome.
    config_path = tmp_path / "play.yaml"
    artifact_path = tmp_path / "resolved.json"
    config_path.write_text("""
mode: single_game
game:
  seed: 100
players:
  - human
  - random
""".strip())

    def fake_layout(seed: int, *, num_players: int):
        """Validate the three-player extension and return its physical layout.

        Args:
            seed: Scenario value for seed.
            num_players: Scenario value for num players.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fake layout behavior used by this scenario.
        assert seed == 100
        assert num_players == 3
        return SeededInitialLayout(
            deck_order=[],
            seat_order=[0, 1, 2],
            roster_player_to_seat_id={0: "seat_0", 1: "seat_1", 2: "seat_2"},
        )

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)

    exit_code = _write_artifact(
        config_path, artifact_path, "--player3", "model=/models/extra"
    )

    assert exit_code == 0
    payload = json.loads(artifact_path.read_text())
    assert [player["runtime"] for player in payload["roster_players"]] == [
        {"kind": "human", "location": "local"},
        {"kind": "random"},
        {"kind": "model", "path": "/models/extra"},
    ]

    gap_exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--player5",
            "random",
            "--no-start-stack",
        ]
    )

    assert gap_exit_code == 2
    assert "cannot skip missing slots" in capsys.readouterr().err


def test_play_anonymous_flag_overrides_yaml_identity_setting(
    tmp_path: Path, monkeypatch
) -> None:
    """An explicit anonymous flag removes configured display identities.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the play anonymous flag overrides yaml identity setting scenario and check
    # its observable outcome.
    config_path = tmp_path / "play.yaml"
    artifact_path = tmp_path / "resolved.json"
    config_path.write_text("""
mode: single_game
anonymous: false
game:
  seed: 100
players:
  - human
  - random
""".strip())

    def fake_layout(seed: int, *, num_players: int):
        """Validate the configured seed and provide its unchanged seat layout.

        Args:
            seed: Scenario value for seed.
            num_players: Scenario value for num players.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fake layout behavior used by this scenario.
        assert seed == 100
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=[],
            seat_order=[0, 1],
            roster_player_to_seat_id={0: "seat_0", 1: "seat_1"},
        )

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)

    exit_code = _write_artifact(config_path, artifact_path, "--anonymous")

    assert exit_code == 0
    payload = json.loads(artifact_path.read_text())
    assert payload["game"]["identity_display"] == "anonymous"
    assert payload["game"]["anonymous"] is True
    assert "display_name" not in payload["roster_players"][0]
    assert "display_name" not in payload["roster_players"][1]


def test_play_does_not_report_cli_seed_override_as_generated(
    tmp_path, monkeypatch, capsys
) -> None:
    """Report an explicit seed override without claiming it was generated.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the play does not report cli seed override as generated scenario and check
    # its observable outcome.
    config_path = tmp_path / "play.yaml"
    config_path.write_text("""
mode: single_game
game: {}
players:
  - human
  - model: /models/original
""".strip())

    def fake_layout(seed: int, *, num_players: int):
        """Require the explicit seed when resolving the two-player layout.

        Args:
            seed: Scenario value for seed.
            num_players: Scenario value for num players.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fake layout behavior used by this scenario.
        assert seed == 200
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=[],
            seat_order=[0, 1],
            roster_player_to_seat_id={0: "seat_0", 1: "seat_1"},
        )

    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)

    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--no-start-stack",
            "--seed",
            "200",
        ]
    )

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "generated seed" not in output
    assert "resolved Game Seed: 200" in output
