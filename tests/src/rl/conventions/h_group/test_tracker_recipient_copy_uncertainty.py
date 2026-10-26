"""Keep another player's visible cards out of their own hidden deductions."""

import pytest

from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    assert_runtime_complete,
    runtime_for,
)


@pytest.mark.jax
def test_second_five_save_keeps_red_five_in_emilys_new_card():
    """Preserve both unknown Five colors in the real seed-three replay."""
    # Reach Alice's actual turn with Emily's older Five still color-ambiguous.
    game = runtime_for(5)
    game.reset(3)
    prefix = (
        43, 29, 12, 5, 4, 47, 0, 2, 29, 4, 0, 0, 2, 17, 21, 13,
        7, 7, 40, 5, 8, 13, 26, 11, 2,
    )
    for action in prefix:
        game.advance(action)
        assert_runtime_complete(game)
    before = game.snapshot()
    assert before["observer_seat"] == 0
    older = before["hands"][4]["cards"][0]
    assert older["meanings"]["five_save"] == ["R5", "Y5", "G5", "B5"]

    # The new Chop could be Red while the older Five is Yellow or Green.
    # Seeing the older physical R5 must not settle that choice for Emily.
    clue = next(row for row in before["actions"] if row["action_id"] == 47)
    assert clue["meaning_identities"]["five_save"] == ["R5", "Y5", "G5", "B5"]
    assert clue["meaning_identities"]["delayed_play"] == ["R5"]
    assert game.advance(47) == {"follows": True, "violations": False}
    assert_runtime_complete(game)
    after = game.snapshot()
    assert after["observer_seat"] == 1

    # Bob's published model and Emily's own returned knowledge retain the same
    # alternatives. The one-copy rule forbids two R5s, not either possible R5.
    for slot in (0, 2):
        card = after["hands"][4]["cards"][slot]
        assert card["grounded"] == ["R5", "Y5", "G5"]
        assert card["meanings"]["good_touch"] == ["R5", "Y5", "G5"]
        assert card["meanings"]["five_save"] == ["R5", "Y5", "G5"]
        assert card["note_identities"] == ["R5", "Y5", "G5"]
        assert int(game.state.ready.role_masks[0, 4, 4, slot, 3]) == 16912


@pytest.mark.jax
@pytest.mark.parametrize(
    ("rank", "identified"),
    ((1, False), (2, False), (5, False), (1, True), (5, True)),
    ids=("play", "two-save", "five-save", "known-play-copy", "known-five-copy"),
)
def test_new_rank_meanings_use_recipient_knowledge(rank, identified):
    """Distinguish ambiguous protected cards from a publicly identified copy.

    Args:
        rank: Rank admitting immediate Play, Two Save or Five Save.
        identified: Whether an earlier Red clue identified Bob's old Red card.
    """
    # Bob holds four colors of one rank. The other hands hold none of that rank,
    # so each protected card starts with every color still possible for Bob.
    alice, cathy = (1, 2, 3, 6, 7), (8, 11, 12, 13, 16)
    if rank == 2:
        alice, cathy = (0, 2, 3, 4, 5), (7, 8, 9, 12, 13)
    bob = (rank - 1, rank + 4, rank + 9, rank + 14, 22)
    game = scenario_support.Scenario(
        3, {0: alice, 1: bob, 2: cathy}, draws=(rank + 19,))
    first = game.advance(19 + rank)
    assert first.follows.tolist() == [True]

    # In the control, the Red clue precedes the draw, so the new card receives
    # no negative Red information. Otherwise Bob simply draws the fifth color.
    history = (26, 15, 19 + rank, 4) if identified else (4,)
    for action in history:
        update = game.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
    assert game.state.literal_positive[0, 15].tolist() is False
    preview = game.evaluate((24 + rank,))
    selected = game.advance(24 + rank)
    assert preview.follows.tolist() == [[True]]
    assert selected.follows.tolist() == [True]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]

    # A known Red copy excludes Red; an ambiguous old copy cannot choose a
    # color for the new card. Every observer must retain that same distinction.
    colors = range(1 if identified else 0, 5)
    expected = sum(1 << (5 * color + rank - 1) for color in colors)
    role = {1: 0, 2: 4, 5: 3}[rank]
    assert game.state.ready.role_masks[0, :, 1, 4, role].tolist() == [expected] * 3
    assert game.state.ready.good_touch_masks[0, :, 1, 4].tolist() == [expected] * 3
    notes = game.inspect_cards().card_note_masks[0, 1, 4]
    category = {1: hsm_types.CardNoteKind.PLAY, 2: hsm_types.CardNoteKind.TWO_SAVE,
                5: hsm_types.CardNoteKind.FIVE_SAVE}[rank]
    assert int(notes[category]) == expected
    if identified and rank == 1:
        assert int(notes[hsm_types.CardNoteKind.GROUNDED]) & 1


@pytest.mark.jax
def test_new_critical_save_keeps_both_older_save_colors():
    """Keep Red3 and Yellow3 exchangeable across two distinct saved originals."""
    # Real discards make the two threes critical. Earlier Five clues protect
    # Bob's other cards so that his later replacement becomes the new Chop.
    game = scenario_support.Scenario(
        3, {0: (2, 0, 5, 10, 15), 1: (2, 4, 9, 14, 20),
            2: (7, 1, 6, 11, 16)}, draws=(22, 17, 7))
    for action in (24, 25, 0, 0, 25, 27):
        update = game.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
    assert game.authority.discard_pile.sum(axis=1)[0, (0, 1), 2].tolist() == [1, 1]
    assert game.state.ready.role_masks[0, :, 1, 0, 5].tolist() == [132] * 3

    # Bob draws the remaining Yellow3 only after the first rank-three clue.
    # Cathy can see the old Red3, but Bob cannot assign either saved color yet.
    for action in (24, 4):
        update = game.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
    preview = game.evaluate((27,))
    selected = game.advance(27)
    assert preview.follows.tolist() == [[True]]
    assert selected.follows.tolist() == [True]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]

    # Both original cards retain both Critical Save identities in every view.
    notes = game.inspect_cards().card_note_masks[0, 1]
    for slot in (0, 4):
        assert game.state.ready.role_masks[0, :, 1, slot, 5].tolist() == [132] * 3
        assert game.state.ready.good_touch_masks[0, :, 1, slot].tolist() == [132] * 3
        assert int(notes[slot, hsm_types.CardNoteKind.CRITICAL_SAVE]) == 132


@pytest.mark.jax
@pytest.mark.parametrize(
    ("seed", "prefix", "action", "meanings", "direct"),
    ((0, (28, 7, 9, 4, 14), 19, {"delayed_play": ["Y4"]}, False),
     (1, (28, 4), 43, {"immediate_play": ["Y1", "G1", "W1", "B1"]}, True)),
    ids=("uncertain-yellow-side-card", "uncertain-older-ones"),
)
def test_existing_play_previews_keep_recipient_card_assignments(
        seed, prefix, action, meanings, direct):
    """Keep compatible new Plays beside uncertain older cards in real games.

    Args:
        seed: Original approved game containing the ambiguous recipient cards.
        prefix: Real actions before the affected clue preview.
        action: Proposed rank or color clue to the recipient.
        meanings: Independently justified immediate or delayed alternatives.
        direct: Whether an interpretation needs no new Prompt or Finesse.
    """
    # Donald's old Yellow supplies a Prompt, so the new focus must follow it.
    # Bob's older Ones supply no prerequisite for a new One; their colors remain
    # ambiguous without permitting a lower focus to bypass a genuine Prompt.
    game = runtime_for(5)
    game.reset(seed)
    for played in prefix:
        game.advance(played)
        assert_runtime_complete(game)
    snapshot = game.snapshot()
    clue = next(row for row in snapshot["actions"] if row["action_id"] == action)
    assert clue["meaning_identities"] == meanings

    # A waiting Prompt remains a Prompt even before Bob plays the earlier Y2.
    assert clue["direct_route"] is direct
    if seed == 0:
        assert clue["prompt_route"] is True
        assert game.advance(action) == {"follows": True, "violations": False}
        assert_runtime_complete(game)
        assert game.state.ready.role_masks[0, :, 3, 1, 1].tolist() == [128] * 5
        assert game.state.ready.role_masks[0, :, 3, 3, 0].tolist() == [256] * 5


@pytest.mark.jax
def test_giver_still_rejects_an_actual_duplicate_of_an_ambiguous_card():
    """Keep visible duplicate safety separate from recipient color uncertainty."""
    # Bob's old Ones are ambiguous to him. Cathy nevertheless sees that his
    # replacement really duplicates the protected Red1, unlike the Blue1 case.
    game = scenario_support.Scenario(
        3, {0: (1, 2, 3, 6, 7), 1: (0, 5, 10, 15, 22),
            2: (8, 11, 12, 13, 16)}, draws=(0,))
    assert game.advance(20).follows.tolist() == [True]
    setup = game.advance(4)
    assert setup.capacity_overflow.tolist() == setup.unresolved.tolist() == [False]
    assert int(game.state.ready.support_masks[0, 1, 1, 0]) == 1082401

    # Restoring recipient possibilities cannot make the actual duplicate clue
    # follow. Both preview and selected advancement retain the giver's verdict.
    preview = game.evaluate((25,))
    selected = game.advance(25)
    assert preview.follows.tolist() == [[False]]
    assert preview.violations.tolist() == [[True]]
    assert selected.follows.tolist() == [False]
    assert selected.violations.tolist() == [True]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
