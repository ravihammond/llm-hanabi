"""External profiler-corpus validation tests."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from scripts.validate_hsm_profiler_corpora import validate_game


_REPOSITORY_ROOT = Path(__file__).resolve().parents[5]


@pytest.mark.jax
def test_external_validator_reports_every_committed_game_seed() -> None:
    """The public validator replays every topology and seed successfully."""

    result = subprocess.run(
        [sys.executable, "scripts/validate_hsm_profiler_corpora.py"],
        cwd=_REPOSITORY_ROOT,
        capture_output=True,
        check=False,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    for num_players in range(2, 6):
        for game_seed in range(10):
            row = next(
                line
                for line in result.stdout.splitlines()
                if line.startswith(f"{num_players}p seed={game_seed} ")
            )
            for field in ("deck=", "initial_hands=", "seats=", "actions=", "score="):
                assert field in row
    assert "Validated 40 corpus games." in result.stdout


@pytest.mark.jax
def test_validator_rejects_non_natural_action_with_game_coordinates() -> None:
    """A corrupt history identifies its topology, seed, and failing turn."""

    with pytest.raises(
        ValueError,
        match=r"2p seed 0 turn 0: action 20 is outside the natural action range",
    ):
        validate_game(2, 0, [20])
