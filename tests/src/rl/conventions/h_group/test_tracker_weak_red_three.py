"""Keep a useful B3 possibility beside independently duplicated R3."""

import pytest

from rl.conventions.h_group import discard_rules
from rl.conventions.h_group.hsm_types import CardNoteKind
from tests.src.rl.conventions.h_group.weak_red_three_test_support import (
    original_weak_red_three_boundary,
)


@pytest.mark.jax
@pytest.mark.parametrize("ambiguous", (False, True), ids=("exact-r3", "r3-or-b3"))
def test_original_weak_red_three_keeps_its_supported_live_blue_alternative(ambiguous):
    """Retain source weak_positive_discard71's exact original factual controls.

    Args:
        ambiguous: Keep B3 possible on the actual R3 card in the second control.
    """
    # The actual face is R3 in both worlds. It cannot erase the owner's B3
    # possibility, or turn independently redundant R3 into public Trash.
    game = original_weak_red_three_boundary(ambiguous)
    word = 4 | ((1 << 22) if ambiguous else 0)
    facts = game.state.ready
    assert int(game.state.literal_masks[0, 2]) == word
    assert bool(game.state.literal_positive[0, 2])
    assert int(game.authority.player_hands[0, 0, 1].argmax()) == 2
    assert int(facts.grounded_masks[0, 0, 0, 1]) == word
    assert int(facts.support_masks[0, 0, 0, 1]) == word
    assert int(facts.good_touch_masks[0, 0, 0, 1]) == word & ~4
    assert int(facts.duplicated_masks[0, 0, 0, 1]) == 4
    report = game.inspect_cards()
    notes = report.card_note_masks[0, 0, 1]
    assert int(notes[CardNoteKind.GROUNDED]) == word
    assert int(notes[CardNoteKind.GOOD_TOUCH]) == word & ~4
    assert int(notes[CardNoteKind.DUPLICATED]) == 4
    assert int(notes[CardNoteKind.TRASH]) == 0
    assert game.state.capacity_overflow.tolist() == game.state.unresolved.tolist() == [False]

    # The off-Chop request needs every supported identity to be
    # expendable. The real hidden R3 cannot authorize discarding its possible B3.
    discards = discard_rules.actor_facts(game.state, game.authority)
    assert not bool(discards.chop[0, 1])
    assert bool(report.complete.known_trash[0, 0, 1])
    assert bool(report.known_trash_by_card[0, 0, 1]) is (not ambiguous)
    result = game.evaluate((1,))
    assert result.follows.tolist() == [[not ambiguous]]
    assert result.violations.tolist() == [[ambiguous]]
    assert result.capacity_overflow.tolist() == result.unresolved.tolist() == [[False]]
