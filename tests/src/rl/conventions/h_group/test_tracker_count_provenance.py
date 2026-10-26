"""Retain relevant count readers without importing unrelated card dependencies."""

import pytest

from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    advance_following,
    runtime_for,
)


@pytest.mark.jax
def test_accepted_useful_source_retains_the_protected_g4_certificate():
    """Preserve approved useful-source notes in Bob's original reader scope."""
    # The protected seed-one boundary determines this bounded useful-source
    # policy. Ordinary unqualified count circles have a separate negative test;
    # this positive does not assert exact physical counterfactual independence.
    runtime = runtime_for(5)
    runtime.reset(1)
    history = (
        28, 4, 21, 45, 7, 6, 5, 33, 40, 6, 41, 5,
        6, 19, 6, 19, 7, 0, 7, 23, 7, 6, 0,
    )
    for boundary, action in enumerate(history, 1):
        advance_following(runtime, (action,))
        if boundary == 7:
            # The outside W1 completion cannot identify unplayed Bob7.
            # Read Bob's actual SELF scope without replacing the acting seat.
            assert int(runtime.state.hand_card_ids[0, 1, 1]) == 7
            assert int(runtime.state.ready.support_masks[0, 1, 1, 1]) & (1 << 5)
        if boundary in (15, 16):
            # Sources115/134 retain Donald13 through real W3 completion and
            # the next clue, with Alice's G4/W4 distinct from Bob's G4 reading.
            observer, word = (0, 270336) if boundary == 15 else (1, 8192)
            assert int(runtime.authority.cur_player_idx.argmax()) == observer
            assert int(runtime.authority.fireworks[3].sum()) == 3
            assert int(runtime.state.hand_card_ids[0, 3, 1]) == 13
            assert int(runtime.state.ready.good_touch_masks[0, observer, 3, 1]) == word
            assert int(runtime.state.ready.role_masks[0, observer, 3, 1, 0]) == word
    snapshot = runtime.inspect().snapshot
    assert snapshot["boundary"] == 23
    assert snapshot["observer_seat"] == 3
    bob = snapshot["hands"][1]["cards"]
    assert [card["meanings"]["duplicated"] for card in bob] == [
        ["G4"], ["G4"], ["R3", "G4"], ["R3", "G4"],
    ]

    # The compact facts and canonical requested inspection agree. No observer
    # is substituted into another acting turn and no known card is injected.
    assert runtime.state.ready.duplicated_masks[0, 3, 1].tolist() == [
        8192, 8192, 8196, 8196,
    ]
    assert runtime.state.capacity_overflow.tolist() == [False]
    assert runtime.state.unresolved.tolist() == [False]
