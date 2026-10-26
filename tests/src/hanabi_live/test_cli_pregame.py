from __future__ import annotations

from pathlib import Path


from hanabi_live import cli

from tests.src.hanabi_live.cli_pregame_test_support import PregameHarness


_LOCAL_PREGAME_CONFIG = """
mode: pregame_table
game:
  seed: 800
players:
  - human
  - random
"""

_REMOTE_PREGAME_CONFIG = """
mode: pregame_table
game:
  seed: 900
players:
  - human: remote
  - random
"""


def test_play_creates_pregame_table_and_runs_repeated_slice(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Play creates pregame table and runs repeated slice.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the play creates pregame table and runs repeated slice scenario and check its
    # observable outcome.
    config_path = tmp_path / "pregame_table.yaml"
    replay_dir = tmp_path / "replays"
    config_path.write_text(_LOCAL_PREGAME_CONFIG.strip())

    harness = PregameHarness(tmp_path, 800, remote=False)
    harness.install(monkeypatch)

    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--replay-dir",
            str(replay_dir),
            "--pregame-games",
            "2",
        ]
    )

    assert exit_code == 0
    assert harness.stack_stops == ["stop"]
    assert harness.created_payloads[0]["mode"] == "pregame_table"
    assert harness.created_payloads[0]["game"]["game_index"] == 0
    assert harness.repeated_runs[0]["created_table"].table_id == "pregame_table_800"
    assert harness.repeated_runs[0]["games_to_complete"] == 2
    assert harness.repeated_runs[0]["replay_dir"] == replay_dir
    assert harness.published_layouts == [
        (
            "pregame_table_800",
            {
                "game_index": 0,
                "game_seed": 800,
                "seeded_initial_layout": {
                    "deck_order": [],
                    "seat_order": [1, 0],
                    "roster_player_to_seat_id": {"0": "seat_1", "1": "seat_0"},
                },
            },
        )
    ]
    output = capsys.readouterr().out
    assert "Create pregame table" in output
    assert "pregame_table_800" in output
    assert "current game index: 0" in output
    assert "  join Local Human: http://127.0.0.1:8081/join/local-human" in output
    assert "Keep this terminal open while the session is active." in output
    assert "Press Ctrl-C when finished to shut down the game." in output
    assert f"manifest written: {tmp_path / 'pregame_table_800_manifest.json'}" in output


def test_play_keeps_verified_tunnel_alive_for_remote_pregame_table(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Play keeps verified tunnel alive for remote pregame table.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the play keeps verified tunnel alive for remote pregame table scenario and
    # check its observable outcome.
    config_path = tmp_path / "remote_pregame_table.yaml"
    replay_dir = tmp_path / "replays"
    config_path.write_text(_REMOTE_PREGAME_CONFIG.strip())

    harness = PregameHarness(tmp_path, 900, remote=True)
    harness.install(monkeypatch)

    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--replay-dir",
            str(replay_dir),
            "--pregame-games",
            "2",
        ]
    )

    assert exit_code == 0
    assert "stack_started" in harness.lifecycle
    assert harness.lifecycle.index("tunnel_started") < harness.lifecycle.index(
        "tunnel_verified"
    )
    assert harness.lifecycle.index("tunnel_verified") < harness.lifecycle.index(
        "pregame_slice_started"
    )
    assert harness.lifecycle.index("pregame_slice_started") < harness.lifecycle.index(
        "tunnel_shutdown"
    )
    assert harness.lifecycle.index("tunnel_shutdown") < harness.lifecycle.index(
        "stack_stopped"
    )
    assert [
        payload["game_seed"] for _table_id, payload in harness.published_layouts
    ] == [900, 901]
    output = capsys.readouterr().out
    assert "Remote human link" in output
    assert "Remote human links" not in output
    assert (
        f"{'Remote Human':<16} "
        "https://quiet-river-123.trycloudflare.com/join/remote-human"
    ) in output
    assert "Remote Human URL:" not in output
    assert "Press Ctrl-C when finished to shut down the game." in output
