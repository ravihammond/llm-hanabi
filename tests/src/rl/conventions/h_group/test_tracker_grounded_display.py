"""Keep literal physical possibilities separate from learned connection roles."""

import numpy as np
import pytest

from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import assertion_support, scenario_support


@pytest.mark.jax
def test_real_finesse_keeps_both_unclued_hands_grounded_broadly():
    """Display ordinary possibilities after a real clue establishes a supplier."""
    # Replace its injected guard with
    # a genuine Red2 clue. Bob holds the original newest R1 before Cathy's turn.
    # Alice's visible cards exhaust no identity, so physical reasoning stays broad.
    game = scenario_support.Scenario(3, {
        0: (2, 7, 12, 17, 22),
        1: (8, 13, 18, 23, 0),
        2: (1, 6, 11, 16, 21),
    })
    full = (1 << 25) - 1
    original = game.state
    selected = game.advance(15)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    assert selected.capacity_overflow.tolist() == [False]
    assert game.state.clues.accepted[0, :, 0].tolist() == [True] * 3

    # The identity and role come from the clue, while public Grounded comes
    # solely from literal clues and physical copies. All observers keep that
    # separation for the same original supplier, independent of actual truth.
    for observer in (0, 1):
        assertion_support.assert_card_facts(
            game.state, observer, 9, literal=full, positive=False,
            grounded=full, support=1, finesse=1)
    # The recipient cannot see whether her own Red focus needs a connector.
    # Her supplier view stays uncertain without narrowing its Grounded either.
    assertion_support.assert_card_facts(
        game.state, 2, 9, literal=full, positive=False,
        grounded=full, support=full, finesse=0)
    assert original.literal_masks[0, 9].item() == full
    assert original.ready.support_masks[0, :, 1, 4].tolist() == [full] * 3

    # The actual next actor's inspection must tell the same story for both
    # unclued hands. A display must never substitute semantic singleton masks.
    boundary = game.inspect_cards()
    notes = np.asarray(boundary.card_note_masks[0])
    grounded = hsm_types.CardNoteKind.GROUNDED
    assert notes[0, :, grounded].tolist() == [full] * 5
    assert notes[1, :, grounded].tolist() == [full] * 5
    assert int(notes[1, 4, hsm_types.CardNoteKind.FINESSE]) == 1
    assert np.asarray(boundary.complete.card_notes).all()
