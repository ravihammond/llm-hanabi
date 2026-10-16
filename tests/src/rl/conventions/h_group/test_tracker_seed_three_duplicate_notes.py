"""Keep the original seed-three duplicate categories in each observer scope."""

import jax
import pytest

from hanabi_live.profiler_notes import format_card_note
from rl.hsm_profiler import boundary_inspection
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    assert_runtime_complete, catalogue_for, inspect_boundary, runtime_for,
)


@pytest.fixture(scope="module")
def original_rank_three_boundary():
    """Generate the original rank-three clue through actual selected updates.

    Returns:
        The returned immutable tracker and its actual unbatched authority.
    """
    # This is an additional historical scenario, not a fourth protected gate.
    # Its public actions generate all notes; no approved answer enters the code.
    runtime = runtime_for(5)
    runtime.reset(3)
    prefix = (43, 29, 12, 5, 4, 47, 0, 2, 29, 4, 0, 0, 2, 17, 21, 13, 7, 7)
    for action in prefix:
        runtime.advance(action)
        assert_runtime_complete(runtime)
    assert int(runtime.state.ready.good_touch_masks[0, 4, 4, 1]) == (1 << 16) | (1 << 21)
    assert runtime.advance(40) == {"follows": True, "violations": False}
    assert_runtime_complete(runtime)
    return runtime.state, runtime.authority


def _original_snapshot(boundary, observer):
    """Inspect one permitted observer without editing the running game.

    Args:
        boundary: Genuine returned tracker and corresponding physical authority.
        observer: Requested observer whose own facts must retain their scope.

    Returns:
        Canonical snapshot from current production inspection and projection.
    """
    # Only the inspection perspective changes. All public cards, literal facts,
    # original clues and retained knowledge remain the same immutable inputs.
    state, authority = boundary
    perspective = authority.replace(cur_player_idx=jax.nn.one_hot(
        observer, 5, dtype=authority.cur_player_idx.dtype))
    return inspect_boundary(state, boundary_inspection.batch(perspective),
                            catalogue_for(5), 19)


@pytest.mark.jax
def test_original_rank_three_keeps_duplicate_red_apart_from_public_trash(
        original_rank_three_boundary):
    """Keep source seed_three_duplicate41's original compact and ready notes.

    Args:
        original_rank_three_boundary: Facts earned by the genuine original clue.
    """
    # Emily sees both independent R3 copies. Duplication retires usefulness,
    # while the existing R3 Play and its ready permission remain established.
    snapshot = _original_snapshot(original_rank_three_boundary, 4)
    assert snapshot["board"]["fireworks"] == {"R": 2, "Y": 0, "G": 1, "W": 1, "B": 1}
    bob = snapshot["hands"][1]["cards"]
    assert [bob[slot]["physical_identity"] for slot in (0, 1, 3)] == ["W3", "B3", "R3"]
    for slot in (1, 3):
        assert bob[slot]["grounded"] == ["R3", "G3", "W3", "B3"]
        assert bob[slot]["meanings"]["good_touch"] == ["G3", "W3", "B3"]
        assert bob[slot]["meanings"]["duplicated"] == ["R3"]
    cathy = snapshot["hands"][2]["cards"][2]
    assert cathy["physical_identity"] == "R3"
    assert cathy["grounded"] == ["R2", "R3", "R4", "R5"]
    assert {name: cathy["meanings"][name] for name in (
        "good_touch", "play", "duplicated", "trash")} == {
            "good_touch": [], "play": ["R3"], "duplicated": ["R3"], "trash": ["R2"]}
    assert cathy["ready"]["play"] == ["R3"]
    assert cathy["known_trash"]
    assert cathy["note_identities"] == ["R3"]
    assert format_card_note(cathy) == "[trash][r3]"


@pytest.mark.jax
@pytest.mark.parametrize("observer", (1, 2), ids=("bob", "cathy"))
def test_original_card_owners_keep_their_distinct_red_three_duplicate_knowledge(
        original_rank_three_boundary, observer):
    """Preserve source profiler_finesse98's own-versus-visible donor boundary.

    Args:
        original_rank_three_boundary: Facts earned by the genuine original clue.
        observer: Bob cannot see his own copies; Cathy can see those other cards.
    """
    # Bob's uncertain copies do not certify an independent R3 back onto Cathy.
    # Cathy can legitimately see their identities and retain a different answer.
    snapshot = _original_snapshot(original_rank_three_boundary, observer)
    assert snapshot["observer_seat"] == observer
    bob = snapshot["hands"][1]["cards"]
    if observer == 1:
        assert bob[0]["meanings"]["good_touch"] == ["W3", "B3"]
    for slot in (1, 3):
        card = bob[slot]
        assert "R3" not in card["meanings"]["good_touch"]
        assert "R3" in card["meanings"]["duplicated"]
        assert "B3" in card["meanings"]["good_touch"]
        assert "B3" not in card["meanings"]["duplicated"]
        assert card["known_trash"] is False
    cathy = snapshot["hands"][2]["cards"][2]
    assert ("R3" in cathy["meanings"]["good_touch"]) == (observer == 1)
    assert "R3" in cathy["meanings"]["play"]
    assert ("R3" in cathy["meanings"]["duplicated"]) == (observer == 2)
    assert cathy["known_trash"] == (observer == 2)
