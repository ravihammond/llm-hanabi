from __future__ import annotations

from pathlib import Path


from hanabi_live import cli

from tests.src.hanabi_live.cli_willflame_test_support import WillflameHarness


_DEFAULT_WILLFLAME_CONFIG = """
mode: single_game
game:
  seed: 310
players:
  - human
  - willflame
"""

_CUSTOM_COMPOSE_WILLFLAME_CONFIG = """
mode: single_game
game:
  seed: 311
players:
  - human:
      name: Ravi
  - willflame: ref-sieve
"""


def test_play_mints_willflame_join_sessions_after_game_creation(
    tmp_path: Path, monkeypatch
) -> None:
    """Play mints willflame join sessions after game creation.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the play mints willflame join sessions after game creation scenario and check
    # its observable outcome.
    config_path = tmp_path / "play.yaml"
    config_path.write_text(_DEFAULT_WILLFLAME_CONFIG.strip())

    harness = WillflameHarness(
        tmp_path,
        310,
        Path("docker-compose.hanabi-live.yml"),
        {"kind": "willflame", "convention": "h-group", "level": 1},
    )
    harness.install(monkeypatch)

    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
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


def test_play_compose_starts_willflame_after_join_sessions_are_minted(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Play compose starts willflame after join sessions are minted.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the play compose starts willflame after join sessions are minted scenario and
    # check its observable outcome.
    config_path = tmp_path / "play.yaml"
    compose_path = tmp_path / "compose.yml"
    config_path.write_text(_CUSTOM_COMPOSE_WILLFLAME_CONFIG.strip())
    compose_path.write_text("services: {}\n", encoding="utf-8")

    harness = WillflameHarness(
        tmp_path,
        311,
        compose_path,
        {"kind": "willflame", "convention": "ref-sieve"},
        stack_label="base_stack",
    )
    harness.install(monkeypatch)

    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--compose-file",
            str(compose_path),
            "--replay-dir",
            str(tmp_path),
            "--no-browser",
        ]
    )

    assert exit_code == 0
    assert harness.sequence == [
        "base_stack_start",
        "create_game",
        "mint_roster_player_1",
        "runtime_built",
        "willflame_services_start",
        "willflame_healthy",
        "live_slice",
        "willflame_shutdown",
        "base_stack_stop",
    ]
    output = capsys.readouterr().out
    assert 0 <= output.find("Start Willflame bots") < output.find("Ready")
    assert "  join Ravi: http://127.0.0.1:8081/join/local-human" in output
    assert "join Local Human:" not in output
    assert "Keep this terminal open while the session is active." in output
    assert "Press Ctrl-C when finished to shut down the game." in output
