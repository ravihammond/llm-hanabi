"""Retire public dead duties while retaining independent original evidence."""

import numpy as np
import pytest

from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import assertion_support, scenario_support


def _earned_red_and_yellow_before_public_red_play(*, literal_two=False):
    """Earn Bob's exact Red1 and Cathy's separate Yellow1 through actual clues.

    Args:
        literal_two: Preserve Bob's ordinary R2 possibility using side-rank clues.

    Returns:
        Genuine Alice boundary with both untouched original useful promises.
    """
    # Alice's hidden unmarked R1 is a different physical copy from Bob's. Only
    # the public Red/Rank1 messages identify Bob; Yellow separately earns CathyY1.
    bob = (0, 7, 13, 19, 22) if literal_two else (0, 7, 12, 17, 22)
    history = (10, 11, 27, 23, 23, 29) if literal_two else (10, 11, 25)
    game = scenario_support.Scenario(3, {
        0: (0, 6, 11, 16, 21), 1: bob,
        2: (5, 8, 13, 18, 23),
    })
    for turn, action in enumerate(history):
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == [False]
        assert selected.unresolved.tolist() == [False]
        if not literal_two or turn < 2:
            assert selected.follows.tolist() == [True]
            assert selected.violations.tolist() == [False]
    return game


def _learned_red_with_literal_two_still_possible():
    """Earn semantic Red1 while real side-rank exclusions leave literal R1/R2.

    Returns:
        Actual Alice boundary before her unmarked other Red1 is publicly played.
    """
    # Rank3/4/5 messages truthfully touch Bob's actual side cards. Their
    # negative information narrows his old Red card without identifying Rank1.
    return _earned_red_and_yellow_before_public_red_play(literal_two=True)


@pytest.mark.jax
def test_public_red_play_retires_only_its_original_useful_promise():
    """Keep Bob's earned Red1 Trash and Cathy's independent useful Yellow1."""
    # Source semantic_trash78 begins with two independent original promises.
    # Earn both through actual clues before another original R1 is revealed;
    # no useful role, literal word or retirement flag is supplied by the test.
    game = _earned_red_and_yellow_before_public_red_play()
    assert int(game.authority.cur_player_idx[0].argmax()) == 0
    assert game.state.hand_card_ids[0, 1, 0].item() == 5
    assert game.state.hand_card_ids[0, 2, 0].item() == 10
    for observer in range(3):
        assertion_support.assert_card_facts(
            game.state, observer, 5, literal=1, support=1, good_touch=1,
            play=1, ready_play=1)
        assertion_support.assert_card_facts(
            game.state, observer, 10, support=32, good_touch=32,
            play=32, ready_play=32)
    originals = np.asarray(game.state.hand_card_ids[0, 1:]).copy()
    preview = game.evaluate((5,))

    # Public success is authoritative even if Alice's original unknown play is
    # untrusted. Retire Bob's obsolete promise without learning from her intent.
    selected = game.advance(5)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        np.testing.assert_array_equal(
            getattr(selected, name), getattr(preview, name)[:, 0])
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert game.authority.fireworks.sum(-1).tolist() == [[1, 0, 0, 0, 0]]
    assert game.state.revealed_identities[0, 0].item() == 0
    np.testing.assert_array_equal(game.state.hand_card_ids[0, 1:], originals)
    for observer in range(3):
        assertion_support.assert_card_facts(
            game.state, observer, 5, literal=1, support=1, good_touch=0,
            play=0, ready_play=0, prompt=0, finesse=0)
        assertion_support.assert_card_facts(
            game.state, observer, 10, support=32, good_touch=32,
            play=32, ready_play=32)

    # Bob's real next turn can discard the retained dead identity. Canonical
    # notes keep its exact Grounded/Trash while Cathy's unrelated Play persists.
    boundary = game.inspect_cards()
    red = boundary.card_note_masks[0, 1, 0]
    assert int(red[hsm_types.CardNoteKind.GROUNDED]) == 1
    assert int(red[hsm_types.CardNoteKind.TRASH]) == 1
    assert int(red[hsm_types.CardNoteKind.GOOD_TOUCH]) == 0
    assert int(red[hsm_types.CardNoteKind.PLAY]) == 0
    assert boundary.ready_masks[0, 1, 0].tolist() == [0] * 3
    answer = game.evaluate((0,))
    assert answer.follows.tolist() == [[True]]
    assert answer.violations.tolist() == [[False]]
    assert answer.capacity_overflow.tolist() == answer.unresolved.tolist() == [[False]]


@pytest.mark.jax
def test_retained_red_identity_is_discardable_despite_a_live_literal_alternative():
    """Keep earned Red1 discardable while ordinary knowledge still allows Red2."""
    # Source semantic_trash129 needs a retained identity inference, rather than
    # literal certainty. Actual side-rank clues leave R1/R2 on Bob's original5;
    # his earlier accepted Red meaning is what still identifies the useful R1.
    game = _learned_red_with_literal_two_still_possible()
    assert int(game.authority.cur_player_idx[0].argmax()) == 0
    assert game.state.hand_card_ids[0, 1, 0].item() == 5
    assertion_support.assert_card_facts(
        game.state, 1, 5, literal=3, grounded=3, support=1,
        positive=True, good_touch=1)
    preview = game.evaluate((5,))

    # Revealing another physical R1 ends usefulness without reviving the
    # excluded R2 interpretation or discarding the original learned identity.
    selected = game.advance(5)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        np.testing.assert_array_equal(
            getattr(selected, name), getattr(preview, name)[:, 0])
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert game.authority.fireworks.sum(-1).tolist() == [[1, 0, 0, 0, 0]]
    assert game.state.hand_card_ids[0, 1, 0].item() == 5
    assertion_support.assert_card_facts(
        game.state, 1, 5, literal=3, grounded=3, support=1,
        good_touch=0, play=0, prompt=0, finesse=0, ready_play=0)

    # Bob's real turn sees the same live ordinary alternative but can still
    # discard from retained knowledge. Diagnostic possibilities grant no duty.
    boundary = game.inspect_cards()
    red = boundary.card_note_masks[0, 1, 0]
    assert int(red[hsm_types.CardNoteKind.GROUNDED]) == 3
    assert int(red[hsm_types.CardNoteKind.TRASH]) == 1
    assert int(red[hsm_types.CardNoteKind.GOOD_TOUCH]) == 0
    assert int(red[hsm_types.CardNoteKind.PLAY]) == 0
    assert bool(boundary.known_trash_by_card[0, 1, 0])
    assert boundary.ready_masks[0, 1, 0].tolist() == [0] * 3
    answer = game.evaluate((0,))
    assert answer.follows.tolist() == [[True]]
    assert answer.violations.tolist() == [[False]]
    assert answer.capacity_overflow.tolist() == answer.unresolved.tolist() == [[False]]
