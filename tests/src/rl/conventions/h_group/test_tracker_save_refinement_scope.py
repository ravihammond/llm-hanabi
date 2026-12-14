# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep recipient refinement from changing unrelated Prompt and Save meanings."""

import pytest

from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    assert_runtime_complete,
    runtime_for,
)


def _snapshot_after_history(seed, actions):
    """Replay public moves and return their canonical current-boundary facts.

    Args:
        seed: Reproducible five-player game seed.
        actions: Real public action IDs preceding the reviewed boundary.

    Returns:
        The canonical snapshot from the genuine returned runtime.
    """
    # Reset clears every old record; each actual move supplies the next state.
    runtime = runtime_for(5)
    runtime.reset(seed)
    runtime.warmup()
    assert_runtime_complete(runtime)
    for action in actions:
        runtime.advance(action)
        assert_runtime_complete(runtime)
    return runtime.snapshot()


@pytest.mark.jax
def test_unrelated_yellow_clue_preserves_the_existing_prompt():
    """Keep the reviewed Yellow4 Prompt outside recipient Save refinement."""
    # These six actual moves establish the old Yellow response. The incoming
    # clue must retain that response instead of relabeling it an ordinary Play.
    snapshot = _snapshot_after_history(0, (28, 7, 9, 4, 14, 46))
    assert snapshot["boundary"] == 6
    assert snapshot["observer_seat"] == 1
    clue = snapshot["actions"][19]
    assert clue["meaning_identities"] == {"delayed_play": ["Y4"]}
    assert clue["legal"] is True
    assert clue["follows"] is True
    assert clue["violations"] is False
    assert clue["play_meaning"] is True
    assert clue["direct_route"] is False
    assert clue["prompt_route"] is True
    assert clue["finesse_route"] is False


@pytest.mark.jax
def test_five_save_does_not_promote_an_unrelated_future_supplier():
    """Keep Y5 saved while the same rank clue permits immediate G5 and B5."""
    # The reviewed Five clue does not refine a recipient-owned predecessor.
    # Its Y5 Save must suppress the fresh response, while other colours play.
    actions = (
        39, 20, 7, 7, 9, 12, 8, 11, 6, 29, 7, 7, 7, 39, 5, 6,
        7, 0, 47, 0, 26, 7, 5, 0, 4, 0, 26, 1, 35, 46, 4, 0,
        34, 4, 7, 6, 5, 1, 19, 2,
    )
    snapshot = _snapshot_after_history(4, actions)
    assert snapshot["boundary"] == 40
    assert snapshot["observer_seat"] == 0
    clue = snapshot["actions"][37]
    assert clue["meaning_identities"] == {
        "immediate_play": ["G5", "B5"], "five_save": ["Y5"],
    }
    assert clue["legal"] is True
    assert clue["follows"] is True
    assert clue["violations"] is False
    assert clue["play_meaning"] is True
    assert clue["five_save_meaning"] is True
    assert clue["direct_route"] is True
    assert clue["prompt_route"] is False
    assert clue["finesse_route"] is False
