"""Keep uncertain clue interpretations separate from mandatory useful copies."""

import pytest

from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import scenario_support


@pytest.mark.jax
def test_ambiguous_saved_five_does_not_claim_another_hands_last_copy():
    """Keep G5 possible for Cathy when Bob hides it from his modeled hands."""
    game = scenario_support.Scenario(
        3,
        {
            0: (19, 0, 6, 11, 16),
            1: (14, 5, 1, 12, 17),
            2: (4, 10, 2, 7, 22),
        },
    )
    # Bob saves Alice's W5. Her other possible Five colors remain uncertain
    # in Bob's model because his own G5 is concealed from every modeled hand.
    for action in (20, 29, 20):
        update = game.advance(action)
        assert update.unresolved.tolist() == [False]
        assert update.capacity_overflow.tolist() == [False]

    # Alice then saves Cathy's R5. Bob cannot remove G5 from Cathy's new Save
    # merely because Alice's protected Five might be G5 instead of W5.
    update = game.advance(29)
    assert update.follows.tolist() == [True]
    assert update.unresolved.tolist() == [False]
    notes = game.inspect_cards().card_note_masks[0, 2, 0]
    green_five = 1 << 14
    assert int(notes[hsm_types.CardNoteKind.GROUNDED]) & green_five
    assert int(notes[hsm_types.CardNoteKind.FIVE_SAVE]) & green_five
    assert int(notes[hsm_types.CardNoteKind.GOOD_TOUCH]) & green_five


@pytest.mark.jax
def test_conditional_green_side_keeps_a_belief_without_a_useful_promise():
    """Keep Bob's useful Green interpretation without certifying a second G3."""
    game = scenario_support.Scenario(
        3,
        {
            0: (19, 13, 0, 15, 16),
            1: (13, 14, 10, 11, 5),
            2: (12, 12, 17, 18, 4),
        },
    )
    # Alice's Five is saved; G1/G2 are publicly played and the spare G4 is
    # discarded. Bob hides the remaining G4/G5 while Cathy holds two G3s.
    for action in (20, 29, 26, 1, 7, 20, 24, 7, 20):
        update = game.advance(action)
        assert update.unresolved.tolist() == [False]
        assert update.capacity_overflow.tolist() == [False]

    # Alice's Green clue admits G3 Play and, in Bob's model, Critical G4 Save.
    # A hypothetical useful side must not become a second mandatory visible G3.
    update = game.advance(17)
    assert update.follows.tolist() == [True]
    boundary = game.inspect_cards()
    focus, side = boundary.card_note_masks[0, 2, :2]
    assert int(focus[hsm_types.CardNoteKind.PLAY]) & (1 << 12)
    assert int(focus[hsm_types.CardNoteKind.CRITICAL_SAVE]) == 1 << 13

    # The receiver cannot reserve G3 for a focus that might instead be G4.
    # Keep every live Green side belief without claiming two useful G3 copies.
    useful_green = (1 << 12) | (1 << 13) | (1 << 14)
    assert int(side[hsm_types.CardNoteKind.GOOD_TOUCH]) == useful_green
    assert int(side[hsm_types.CardNoteKind.DUPLICATED]) == 0
    assert int(boundary.note_identities[0, 2, 1]) == useful_green
    assert bool(boundary.complete.card_notes.all())


@pytest.mark.jax
def test_ambiguous_critical_save_does_not_claim_another_hands_last_copy():
    """Apply the last-copy rule to threes after their spare copies are discarded."""
    game = scenario_support.Scenario(
        3,
        {
            0: (17, 17, 0, 6, 11),
            1: (12, 12, 5, 1, 16),
            2: (2, 2, 10, 7, 22),
        },
    )
    # Three real clues leave room to discard the spare W3, G3, and R3. Bob
    # then saves Alice's W3, which may be G3 in his concealed-hand model.
    for action in (20, 20, 20, 1, 1, 1, 20, 27, 20):
        update = game.advance(action)
        assert update.unresolved.tolist() == [False]
        assert update.capacity_overflow.tolist() == [False]

    # Alice's rank-three Save protects Cathy's remaining R3. Bob cannot
    # spend the only remaining G3 on Alice merely because she might hold it.
    update = game.advance(27)
    assert update.follows.tolist() == [True]
    assert update.unresolved.tolist() == [False]
    notes = game.inspect_cards().card_note_masks[0, 2, 0]
    green_three = 1 << 12
    assert int(notes[hsm_types.CardNoteKind.GROUNDED]) & green_three
    assert int(notes[hsm_types.CardNoteKind.CRITICAL_SAVE]) & green_three
    assert int(notes[hsm_types.CardNoteKind.GOOD_TOUCH]) & green_three


@pytest.mark.jax
@pytest.mark.parametrize("identified", (False, True), ids=("possible-copy", "certain-copy"))
def test_protected_red_one_still_blocks_a_new_duplicate_touch(identified):
    """Preserve both certain and conservative possible-copy clue restrictions.

    Args:
        identified: Whether a later Red clue settles Alice's protected One.
    """
    game = scenario_support.Scenario(
        3,
        {
            0: (0, 6, 11, 16, 21),
            1: (5, 7, 12, 17, 22),
            2: (0, 8, 13, 18, 23),
        },
    )
    # Bob protects Alice's R1. Cathy either identifies its color or repeats
    # its rank, leaving a possible R1 beside her own physically distinct R1.
    for action in (20, 25, 10 if identified else 20):
        update = game.advance(action)
        assert update.unresolved.tolist() == [False]

    # Unlike a unique Five, both Red Ones can coexist. Alice must not promise
    # Cathy's fresh copy while her own protected card may already supply it.
    preview = game.evaluate((25,))
    assert preview.follows.tolist() == [[False]]
    assert preview.violations.tolist() == [[True]]
    update = game.advance(25)
    assert update.follows.tolist() == [False]
    assert update.violations.tolist() == [True]
    notes = game.inspect_cards().card_note_masks[0, 2, 0]
    assert int(notes[hsm_types.CardNoteKind.GROUNDED]) & 1
    assert int(notes[hsm_types.CardNoteKind.GOOD_TOUCH]) == 0


@pytest.mark.jax
def test_ordinary_color_clue_keeps_its_fresh_useful_side_promises():
    """Keep normal Good Touch inference when no local meaning excuses the sides."""
    # Bob's R1 is the focus; the distinct R2/R3 side cards remain useful even
    # though their original hidden possibilities also included another R1.
    game = scenario_support.Scenario(
        3,
        {
            0: (5, 6, 11, 16, 21),
            1: (0, 1, 2, 17, 22),
            2: (10, 7, 12, 18, 23),
        },
    )
    update = game.advance(10)
    assert update.follows.tolist() == [True]
    assert update.unresolved.tolist() == [False]
    notes = game.inspect_cards().card_note_masks[0, 1]
    assert int(notes[0, hsm_types.CardNoteKind.PLAY]) == 1
    assert notes[1:3, hsm_types.CardNoteKind.GOOD_TOUCH].tolist() == [30, 30]
    actions = game.evaluate((5, 6, 7))
    assert actions.follows.tolist() == [[True, False, False]]
    assert actions.violations.tolist() == [[False, True, True]]


@pytest.mark.jax
def test_ordinary_two_save_keeps_its_fresh_useful_side_promise():
    """Keep a distinct fresh Two useful beside an uncertain Two Save focus."""
    # A second copy of the saved Two would invalidate that Save itself. Merely
    # imagining that assignment cannot excuse an otherwise useful side card.
    game = scenario_support.Scenario(
        3,
        {
            0: (0, 2, 7, 12, 17),
            1: (6, 11, 8, 13, 18),
            2: (5, 10, 15, 20, 22),
        },
    )
    update = game.advance(21)
    assert update.follows.tolist() == [True]
    assert update.unresolved.tolist() == [False]
    notes = game.inspect_cards().card_note_masks[0, 1]
    twos = sum(1 << (5 * color + 1) for color in range(5))
    assert int(notes[0, hsm_types.CardNoteKind.TWO_SAVE]) == twos
    assert int(notes[1, hsm_types.CardNoteKind.GOOD_TOUCH]) == twos
