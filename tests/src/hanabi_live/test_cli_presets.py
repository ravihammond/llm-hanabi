"""Exercise preset startup through ordinary resolved CLI configuration."""

import json
from pathlib import Path

from hanabi_live.cli import main


def test_preset_flag_rejects_the_resolved_bot_roster(capsys) -> None:
    """Reject even an empty explicit prefix when any resolved player is a bot.

    Args:
        capsys: Fixture capturing the command output.
    """
    # Exercise the preset flag rejects the resolved bot roster scenario and check its
    # observable outcome.
    result = main(
        [
            "--player1",
            "human",
            "--player2",
            "random",
            "--preset-actions",
            "",
            "--no-start-stack",
        ]
    )
    assert result == 2
    assert "all-human" in capsys.readouterr().err


def write_human_config(directory: Path) -> Path:
    """Write a complete literal-layout configuration without invoking JAX.

    Args:
        directory: Scenario value for directory.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the write human config behavior used by this scenario.
    config = {
        "mode": "single_game",
        "game": {"seed": 0},
        "players": ["human"] * 5,
        "seeded_initial_layout": {
            "deck_order": [
                {"color": color, "rank": rank}
                for color in range(5)
                for rank in (0, 0, 0, 1, 1, 2, 2, 3, 3, 4)
            ],
            "seat_order": [0, 1, 2, 3, 4],
            "roster_player_to_seat_id": {
                str(index): f"seat_{index}" for index in range(5)
            },
        },
    }
    path = directory / "humans.json"
    path.write_text(json.dumps(config))
    return path


def test_human_preset_is_part_of_ordinary_startup_payload(tmp_path: Path) -> None:
    """Decode the given canonical prefix independently of profiling and unified mode.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the human preset is part of ordinary startup payload scenario and check its
    # observable outcome.
    config_path = write_human_config(tmp_path)
    artifact = tmp_path / "resolved.json"
    result = main(
        [
            "--config",
            str(config_path),
            "--preset-actions",
            "28,7,9",
            "--write-artifact",
            str(artifact),
            "--no-start-stack",
        ]
    )
    assert result == 0
    assert json.loads(artifact.read_text())["initial_actions"] == [
        {"type": 3, "target": 1, "value": 1},
        {"type": 0, "target": 7, "value": 0},
        {"type": 2, "target": 3, "value": 1},
    ]
