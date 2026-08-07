"""First boundary-zero behavior through both retained H-Group workflows."""

from __future__ import annotations

import subprocess

import jax.numpy as jnp
import pytest

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group.config import semantic_profile_from_config
from obl.obl_train.conventions.h_group.contract import MAX_ACTIONS


def _standard_deck() -> list[tuple[int, int]]:
    """Return a complete standard Deck Order for Boundary 0."""

    return [
        (color, rank)
        for color in range(5)
        for rank, copies in enumerate((3, 2, 2, 2, 1))
        for _ in range(copies)
    ]


@pytest.mark.jax
def test_boundary_zero_blind_play_violates_in_selected_action_training() -> None:
    """An authority-legal blind play has the worked training classification."""

    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=2)
    )
    history = adapter.initialize_history(
        generation_id=195,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="shared-core-tracer",
    )
    legal = jnp.arange(MAX_ACTIONS, dtype=jnp.int16) < 20

    outcome = adapter.evaluate_selected_action(
        history,
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
        legal_action_mask=legal,
        semantic_profile=semantic_profile_from_config({}),
        selected_action_id=5,
    )

    assert bool(outcome.success_valid)
    assert not bool(outcome.success.final_follow)
    assert bool(outcome.success.final_violation)


@pytest.mark.jax
def test_boundary_zero_blind_play_violates_in_installed_profiler() -> None:
    """The installed profiler gives the same worked classification for action 5."""

    completed = subprocess.run(
        (
            "uv",
            "run",
            "hsm-profiler",
            "--seed",
            "0",
            "--turn",
            "0",
            "--preset-actions",
            "",
            "--num-players",
            "2",
            "--timeout-seconds",
            "300",
        ),
        check=False,
        capture_output=True,
        text=True,
        timeout=310,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Play card 0 (5)  ✗ VIOLATES" in completed.stdout.splitlines()
