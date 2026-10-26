# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Project genuine original evidence on coherently arranged current card slots."""

import pytest

from rl.hsm_profiler import boundary_inspection
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    advance_following,
    catalogue_for,
    inspect_boundary,
    reorder_boundary_cards,
    runtime_for,
)


@pytest.mark.jax
def test_observation_projection_follows_the_same_original_card() -> None:
    """Resolve genuinely observed G2 through a consistent slot3-to-slot2 input."""
    # Approved P10 supplies a real observed original G2 instead of the obsolete
    # observed-W1 premise. Its actual history carries accepted complete updates.
    runtime = runtime_for(5)
    runtime.reset(1)
    advance_following(runtime, (28, 4, 21, 45, 7, 6, 5, 33, 40, 6))
    authority = boundary_inspection.batch(runtime.authority)
    state = runtime.state
    catalogue = catalogue_for(5)
    genuine = inspect_boundary(state, authority, catalogue, 10)
    original = genuine["hands"][4]["cards"][2]["card_id"]
    vacancy = genuine["hands"][4]["cards"][3]["card_id"]
    assert genuine["hands"][4]["cards"][2]["observed_finesse"] == ["G2"]

    # These are coordinate-input components, never chronological game moves.
    # All physical, literal and cached card arrays move with the original IDs.
    arranged, moved = reorder_boundary_cards(authority, state, 4, (0, 1, 3, 2))
    before = inspect_boundary(moved, arranged, catalogue, 10)
    assert before["hands"][4]["cards"][3]["card_id"] == original
    assert before["hands"][4]["cards"][3]["observed_finesse"] == ["G2"]
    arranged, moved = reorder_boundary_cards(arranged, moved, 4, (0, 1, 3, 2))
    after = inspect_boundary(moved, arranged, catalogue, 10)
    supplier = after["hands"][4]["cards"][2]
    assert supplier["card_id"] == original
    assert supplier["observed_finesse"] == ["G2"]
    assert after["hands"][4]["cards"][3]["card_id"] == vacancy
    assert "observed_finesse" not in after["hands"][4]["cards"][3]
