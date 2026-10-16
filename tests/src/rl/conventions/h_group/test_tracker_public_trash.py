"""Keep public Trash separate from useful convention evidence after real moves."""

import numpy as np
import pytest

from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import scenario_support


@pytest.mark.jax
def test_unclued_cards_keep_grounded_played_identities_as_public_trash():
    """Publish R1 Trash without creating a clue, useful role or play permission."""

    # Alice reveals a successful unknown R1. Bob's unknown Y2 fails, leaving
    # Alice to inspect a genuine public board with no accepted clue records.
    scenario = scenario_support.Scenario(
        2, {0: (0, 5, 10, 15, 20), 1: (1, 6, 11, 16, 21)})
    for action in (5, 6):
        update = scenario.advance(action)
        assert update.follows.tolist() == [False]
        assert update.violations.tolist() == [True]
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
    assert int(scenario.authority.fireworks[0, 0].sum()) == 1
    assert not np.asarray(scenario.state.literal_positive).any()

    # Ordinary support still allows other live cards; public R1 alone is Trash.
    boundary = scenario.inspect_cards()
    notes = np.asarray(boundary.card_note_masks[0, 0])
    grounded = notes[:, hsm_types.CardNoteKind.GROUNDED]
    assert np.all((grounded & 1) != 0)
    assert np.all((grounded & ~np.uint32(1)) != 0)
    assert notes[:, hsm_types.CardNoteKind.TRASH].tolist() == [1] * 5
    for kind in (hsm_types.CardNoteKind.GOOD_TOUCH, hsm_types.CardNoteKind.PLAY,
                 hsm_types.CardNoteKind.PROMPT, hsm_types.CardNoteKind.FINESSE):
        assert not notes[:, kind].any()
    assert not np.asarray(boundary.known_trash_by_card[0, 0]).any()
    assert not np.asarray(boundary.ready_masks[0, 0]).any()
    assert np.asarray(boundary.complete.card_notes).all()


@pytest.mark.jax
def test_literal_dead_identity_is_discardable_after_public_clues():
    """Use exact public R1 knowledge without borrowing a useful convention role."""

    # The first unknown R1 advances the stack. Later clues mark its replacement
    # literally. Their incidental verdicts are not this source's discard law.
    scenario = scenario_support.Scenario(
        2, {0: (0, 5, 10, 15, 20), 1: (1, 6, 11, 16, 21)})
    scenario.advance(5)
    original = int(scenario.state.hand_card_ids[0, 0, 4])
    assert original == 10
    for action in (10, 16, 15):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]

    # The exact original is dead, while other unclued originals remain broad.
    assert int(scenario.state.literal_masks[0, original]) == 1
    assert int(scenario.state.ready.support_masks[0, 0, 0, 4]) == 1
    assert scenario.state.ready.role_masks[0, 0, 0, 4].tolist() == [0] * 6
    boundary = scenario.inspect_cards()
    notes = boundary.card_note_masks[0, 0, 4]
    assert int(notes[hsm_types.CardNoteKind.GROUNDED]) == 1
    assert int(notes[hsm_types.CardNoteKind.TRASH]) == 1
    assert int(notes[hsm_types.CardNoteKind.GOOD_TOUCH]) == 0
    assert bool(boundary.known_trash_by_card[0, 0, 4])
    assert boundary.ready_masks[0, 0, 4].tolist() == [0] * 3
    before = scenario.evaluate((0, 4, 9))
    assert before.follows.tolist() == [[False, True, False]]
    assert before.violations.tolist() == [[True, False, True]]
    assert before.capacity_overflow.tolist() == [[False] * 3]
    assert before.unresolved.tolist() == [[False] * 3]

    # A following discard reveals only that original and leaves a fresh draw.
    update = scenario.advance(4)
    assert update.follows.tolist() == [True]
    assert update.violations.tolist() == [False]
    assert int(scenario.state.revealed_identities[0, original]) == 0
    replacement = int(scenario.state.hand_card_ids[0, 0, 4])
    assert replacement != original
    assert not bool(scenario.state.literal_positive[0, replacement])
