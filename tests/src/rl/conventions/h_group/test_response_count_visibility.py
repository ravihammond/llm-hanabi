"""Keep response deductions consistent with the observer's own clue knowledge."""

import pytest

from rl.hsm_profiler import boundary_inspection
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    assert_runtime_complete,
    catalogue_for,
    inspect_boundary,
    runtime_for,
)


@pytest.mark.jax
@pytest.mark.parametrize("boundary", (26, 31))
def test_bob_keeps_blue_two_excluded_from_donalds_side_card(boundary):
    """Preserve the earlier Blue clue's distinction between focus and side card.

    Args:
        boundary: Public move count before Bob considers another Blue clue.
    """
    # Replay the real game so every retained clue comes from its original turn.
    runtime = runtime_for(5)
    runtime.reset(0)
    prefix = (
        28, 7, 9, 4, 14, 46, 4, 12, 5, 26, 16, 5, 0, 7, 4, 23,
        31, 6, 2, 7, 29, 7, 5, 2, 13, 0, 20, 7, 2, 32, 1,
    )[:boundary]
    for action in prefix:
        runtime.advance(action)
        assert_runtime_complete(runtime)
    snapshot = inspect_boundary(
        runtime.state, boundary_inspection.batch(runtime.authority),
        catalogue_for(5), boundary,
    )

    # The older Blue focus accounts for B2. Its side card must keep only the
    # higher Blue identities, both in retained notes and a prospective clue.
    assert snapshot["observer_seat"] == 1
    card = snapshot["hands"][3]["cards"][1]
    assert card["meanings"]["good_touch"] == ["B3", "B4", "B5"]
    assert card["note_identities"] == ["B3", "B4", "B5"]
    clue = next(row for row in snapshot["actions"] if row["action_id"] == 17)
    assert "B2" not in clue["meaning_identities"].get("immediate_play", [])


@pytest.mark.jax
@pytest.mark.parametrize("boundary", (34, 35, 36, 37, 39))
def test_emily_keeps_both_live_threes_after_an_optional_response(boundary):
    """Preserve the explicitly accepted Green3/Blue3 uncertainty in seed two.

    Args:
        boundary: Public move count at one of the accepted changed boundaries.
    """
    # Donald's Green1 play need not resolve Emily's older rank-three clue.
    # Both useful identities remain possible through the following turns.
    runtime = runtime_for(5)
    runtime.reset(2)
    prefix = (
        9, 4, 13, 14, 7, 26, 7, 37, 26, 5, 4, 26, 6, 9, 1, 5, 6,
        41, 0, 6, 44, 5, 8, 1, 6, 20, 0, 27, 4, 1, 45, 7, 0, 6,
        8, 5, 5, 0, 4,
    )[:boundary]
    for action in prefix:
        runtime.advance(action)
        assert_runtime_complete(runtime)
    snapshot = inspect_boundary(
        runtime.state, boundary_inspection.batch(runtime.authority),
        catalogue_for(5), boundary,
    )
    emily = snapshot["hands"][4]["cards"]
    for slot in (1, 2):
        assert emily[slot]["meanings"]["good_touch"] == ["G3", "B3"]
        assert emily[slot]["note_identities"] == ["G3", "B3"]
    assert emily[1]["meanings"]["play"] == ["G3", "B3"]

    # The unresolved Blue route keeps its original Prompt and later readiness.
    if boundary == 34:
        bob = snapshot["hands"][1]["cards"][1]
        assert bob["meanings"]["prompt"] == ["B2"]
        assert bob["ready"]["prompt"] == ["B2"]
    if boundary in (37, 39):
        expected = ["B3"] if boundary == 37 else ["G3", "B3"]
        assert emily[1]["ready"]["play"] == expected
