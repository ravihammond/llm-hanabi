# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Resolve stable focus identifiers into current snapshot hand positions."""

from types import SimpleNamespace
import jax
import jax.numpy as jnp
import pytest
from rl.conventions.h_group import profiler_evidence
from rl.hsm_profiler import snapshot
from tests.src.rl.conventions.h_group import (
    semantic_test_fixtures as semantic_cases,
)
from tests.src.rl.conventions.h_group.focus_test_support import _completed_focus_work


@pytest.mark.jax
def test_snapshot_resolves_all_focus_alternatives_after_hand_movement() -> (
    None
):
    """Resolve each original focus ID against its new current hand position."""
    # Keep the completed observer calculation and move its cards before display.
    work = _completed_focus_work()
    evidence = profiler_evidence.profile_evidence(work)
    profiled = profiler_evidence.ProfiledClassification(work.result, evidence)
    authority = semantic_cases.authority_boundary(
        2,
        {0: (0, 1, 2, 3, 4), 1: (5, 6, 7, 8, 9)},
        fireworks=(0, 0, 0, 0, 0),
    )
    authority = jax.tree.map(lambda value: value[0], authority)
    moved = SimpleNamespace(
        hand_card_ids=jnp.array([[[2, 0, 1, 3, 9], [4, 5, 6, 7, 8]]], jnp.int8)
    )

    # The public snapshot keeps complete records for both possibilities.
    actual = snapshot.project_snapshot(
        authority, moved, profiled, jnp.array([True]), boundary=3
    )
    assert actual["actions"][0]["focus"] == [
        {"card_id": 2, "seat": 0, "hand_slot": 0},
        {"card_id": 9, "seat": 0, "hand_slot": 4},
    ]
