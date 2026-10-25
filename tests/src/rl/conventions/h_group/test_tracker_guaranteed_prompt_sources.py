"""Retain hidden connections backed by independent useful-card promises."""

import pytest

from tests.src.rl.hsm_profiler.profiler_generation_test_support import runtime_for


PREFIX = (
    9, 4, 13, 14, 7, 26, 7, 37, 26, 5, 4, 26, 6, 9, 1, 5, 6, 41, 0, 6,
    44, 5, 8, 1, 6, 20, 0, 27, 4, 1, 45,
)


@pytest.mark.jax
def test_original_useful_promise_preserves_a_hidden_blue_connection():
    """Keep Emily's Blue3 alternative using Bob's independently useful Blue card."""
    # Bob's earlier blue touch promises a useful B2/B3. Its role in Emily's
    # later three clue reuses that original promise instead of inventing one.
    runtime = runtime_for(5)
    runtime.reset(2)
    for action in PREFIX:
        runtime.advance(action)
    snapshot = runtime.snapshot()
    assert snapshot["observer_seat"] == 1
    emily = next(hand["cards"] for hand in snapshot["hands"] if hand["seat"] == 4)
    assert emily[1]["meanings"]["play"] == ["G3", "B3"]
    for card in emily[1:3]:
        assert card["meanings"]["good_touch"] == ["G3", "B3"]
        assert card["note_identities"] == ["G3", "B3"]


@pytest.mark.jax
def test_two_original_promises_preserve_distinct_yellow_prerequisites():
    """Keep Yellow5 when two independently useful originals can supply Y3/Y4."""
    # The two earlier yellow sides are separately promised useful. Reading
    # them as successive prerequisites consumes two original cards, not one.
    runtime = runtime_for(5)
    runtime.reset(2)
    for action in PREFIX[:11]:
        runtime.advance(action)
    snapshot = runtime.snapshot()
    assert snapshot["observer_seat"] == 1
    emily = next(hand["cards"] for hand in snapshot["hands"] if hand["seat"] == 4)
    assert emily[0]["meanings"]["play"] == ["Y5"]
