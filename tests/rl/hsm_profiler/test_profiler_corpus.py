# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check the committed profiler games with the external validator.

Run the validator as a subprocess and check its per-game output for all standard
player counts and saved seeds. Also verify that an invalid action reports the
exact game coordinates.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

import pytest

from scripts import validate_hsm_profiler_corpora

_REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[3]


@pytest.mark.jax
def test_external_validator_reports_every_committed_game_seed() -> None:
    """Check that the validator reports all forty committed games.

    Run the validation script from the repository root and require a successful
    exit. Check every two- through five-player seed from zero to nine for deck,
    hand, seat, action, and score fields, followed by the forty-game total.
    """

    # Validate the committed corpora and inspect the reported identities of all forty
    # games.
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
            for field in (
                "deck=",
                "initial_hands=",
                "seats=",
                "actions=",
                "score=",
            ):
                assert field in row
    assert "Validated 40 corpus games." in result.stdout


@pytest.mark.jax
def test_validator_rejects_non_natural_action_with_game_coordinates() -> None:
    """Check that an invalid action includes its game and turn in the error.

    Validate a two-player seed-zero prefix containing action 20. Require the
    ValueError to identify that player count, seed, turn zero, and action as
    outside the natural action range.
    """

    # Supply the invalid action and require its game and turn coordinates in the error.
    with pytest.raises(
        ValueError,
        match=(
            r"2p seed 0 turn 0: action 20 "
            r"is outside the natural action range"
        ),
    ):
        validate_hsm_profiler_corpora.validate_game(2, 0, [20])
