"""Keep receiver interpretations separate from convention compliance."""

import pytest

from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    catalogue_for,
    inspect_scenario_report,
)


def _advance(game, history, action):
    """Keep an actual public transition beside its selected action history.

    Args:
        game: Scenario carrying the real authority and tracker state.
        history: Completed public actions in their original order.
        action: Canonical action selected by the current player.

    Returns:
        Selected update containing the frozen pre-action convention verdict.
    """
    # The environment owns the event; inspection later receives exactly this
    # history rather than a fabricated convention state.
    update = game.advance(action)
    history.append(action)
    assert update.unresolved.tolist() == [False]
    assert update.capacity_overflow.tolist() == [False]
    return update


def _wrong_focus_game():
    """Reach a misleading Ones clue through genuine public transitions.

    Returns:
        The scenario and action history immediately before Bob can correct it.
    """
    # Four plays establish every One except White. After those departures,
    # Cathy holds W4, R2, W1, B1 and W3; the newer B1 is the Ones focus.
    game = scenario_support.Scenario(
        3,
        {0: (0, 20, 4, 7, 12),
         1: (5, 9, 11, 16, 21),
         2: (10, 18, 1, 15, 20)},
        draws=(2, 6, 17, 22),
    )
    history = []
    for action in (5, 5, 5, 5, 29, 29):
        _advance(game, history, action)

    # The two Five clues leave Cathy's hand untouched. Alice now gives Ones,
    # whose literal information is correct but whose focus promise is false.
    selected = _advance(game, history, 25)
    assert selected.follows.tolist() == [False]
    assert selected.violations.tolist() == [True]
    return game, history


def _cathy_cards(game, history):
    """Read Cathy's cards from the canonical boundary snapshot.

    Args:
        game: Scenario at the boundary being inspected.
        history: Every completed public action at that boundary.

    Returns:
        Cathy's canonical card records in their current hand order.
    """
    # Bob remains the actual observer before the correction. The snapshot must
    # therefore describe both the visible B1 and his prediction of Cathy's W1.
    report = inspect_scenario_report(game, history, catalogue_for(3))
    hand = next(hand for hand in report.snapshot["hands"] if hand["seat"] == 2)
    return hand["cards"]


@pytest.mark.jax
def test_observer_retains_the_receivers_false_play_belief():
    """Let Bob predict Cathy's false W1 focus without changing physical truth."""
    game, history = _wrong_focus_game()
    cards = _cathy_cards(game, history)
    side, focus = cards[2], cards[3]

    # The receiver's intended play must coexist with the observer's visible
    # identity in the same canonical result.
    assert focus["physical_identity"] == "B1"
    assert "B1" in focus["grounded"]
    assert focus["meanings"]["play"] == ["W1"]
    assert focus["meanings"]["good_touch"] == ["W1"]
    assert focus["ready"]["play"] == ["W1"]

    # The original side W1 is temporarily redundant, not permanently Trash.
    # Keeping that distinction lets a later literal correction recover it.
    assert side["physical_identity"] == "W1"
    assert "W1" in side["meanings"]["duplicated"]
    assert "W1" not in side["meanings"]["trash"]
    assert side["meanings"]["good_touch"] == []

    # Predicting the mistake never supplies a real W1 certificate or causes
    # recovery to discard unrelated factual knowledge.
    assert not bool(game.state.ready.useful_copy_guaranteed[0, 1, 2, 3])
    assert not bool(game.state.ready.simplified.any())

@pytest.mark.jax
def test_blue_correction_restores_the_original_side_belief():
    """Release the false W1 reservation when Blue literally identifies B1."""
    game, history = _wrong_focus_game()

    # The correction supplies real literal information even when it has no
    # new conventional Play or Save meaning of its own.
    _advance(game, history, 14)
    cards = _cathy_cards(game, history)
    side, focus = cards[2], cards[3]
    assert focus["grounded"] == ["B1"]
    assert focus["meanings"]["play"] == []
    assert focus["meanings"]["good_touch"] == []
    assert focus["ready"]["play"] == []
    assert side["meanings"]["good_touch"] == ["W1"]
    assert "W1" not in side["meanings"]["duplicated"]

    # The restored belief must also reach the genuine selected-action verdict,
    # followed by a successful White One play through the authority.
    selected = _advance(game, history, 7)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert int(game.authority.fireworks[0, 3].sum()) == 1

@pytest.mark.jax
def test_uncorrected_receiver_can_follow_the_clue_and_misplay():
    """Keep Cathy's pre-action convention verdict separate from physical success."""
    game, history = _wrong_focus_game()

    # Bob leaves the mistake uncorrected. His discard's convention verdict is
    # not a premise for the real public transition or Cathy's interpretation.
    _advance(game, history, 1)
    lives = int(game.authority.life_tokens.sum())
    selected = _advance(game, history, 8)

    # Cathy reasonably plays her believed W1. Revealing B1 costs a life but
    # cannot retroactively change the verdict frozen before that reveal.
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert int(game.authority.life_tokens.sum()) == lives - 1
    assert int(game.authority.fireworks[0, 3].sum()) == 0

    # The public B1 reveal removes its original promise. The replacement at
    # the end of the hand receives a fresh Stable Card ID and no W1 meaning.
    cards = _cathy_cards(game, history)
    assert cards[2]["meanings"]["good_touch"] == ["W1"]
    assert cards[4]["meanings"]["play"] == []
    assert cards[4]["meanings"]["good_touch"] == []


@pytest.mark.jax
def test_repeating_a_false_clue_does_not_make_it_factual_evidence():
    """Retain the same mistaken interpretation without promoting its authority."""
    game, history = _wrong_focus_game()

    # Bob repeats Ones before Cathy responds. Repetition cannot make the
    # visible B1 an actual useful W1 supplier for another connection.
    selected = _advance(game, history, 20)
    assert selected.violations.tolist() == [True]
    focus = _cathy_cards(game, history)[3]
    assert focus["meanings"]["play"] == ["W1"]
    assert focus["ready"]["play"] == ["W1"]
    assert not bool(game.state.ready.useful_copy_guaranteed[:, :, 2, 3].any())
    assert not bool(game.state.ready.simplified.any())


@pytest.mark.jax
def test_receiver_visible_two_save_blocker_excludes_that_reading():
    """Do not assign a Save that the recipient can visibly rule out."""
    game = scenario_support.Scenario(
        3,
        {0: (3, 11, 7, 17, 22),
         1: (8, 1, 12, 18, 23),
         2: (1, 6, 13, 16, 21)},
    )
    history = []

    # Alice sees Bob's off-chop R2, so saving Cathy's R2 is invalid. Cathy
    # also sees Alice's off-chop G2 and cannot interpret her focus as a G2 Save.
    selected = _advance(game, history, 26)
    assert selected.violations.tolist() == [True]
    focus = _cathy_cards(game, history)[0]
    assert "G2" not in focus["meanings"]["two_save"]


@pytest.mark.jax
@pytest.mark.parametrize("correction", (14, 13), ids=("positive", "negative"))
def test_false_critical_save_survives_until_a_literal_correction(correction):
    """Predict a mistaken Save until positive or negative literals refute it.

    Args:
        correction: Blue identifies the focus; White excludes its false W4.
    """
    # Alice's failed W4 play leaves just one W4 in the physical supply. Two
    # filler Five clues return the turn without touching Cathy's chop B4.
    game = scenario_support.Scenario(
        3,
        {0: (18, 2, 7, 12, 22),
         1: (1, 6, 11, 16, 21),
         2: (23, 0, 5, 10, 15)},
        draws=(24,),
    )
    history = []
    for action in (5, 29, 24):
        _advance(game, history, action)

    # Fours promises a Critical Save of W4, although the visible focus is B4.
    # Bob must predict Cathy's protective interpretation without inventing Play.
    selected = _advance(game, history, 28)
    assert selected.violations.tolist() == [True]
    focus = _cathy_cards(game, history)[0]
    assert focus["physical_identity"] == "B4"
    assert "B4" in focus["grounded"]
    assert focus["meanings"]["critical_save"] == ["W4"]
    assert focus["meanings"]["play"] == []
    assert focus["ready"]["play"] == []

    # Either clue refutes W4. Literal corrections need no new Save meaning,
    # and a negative clue can withdraw the promise without touching its focus.
    _advance(game, history, correction)
    focus = _cathy_cards(game, history)[0]
    assert "B4" in focus["grounded"]
    assert "W4" not in focus["grounded"]
    assert focus["meanings"]["critical_save"] == []
    assert focus["meanings"]["good_touch"] == []


@pytest.mark.jax
def test_impossible_save_counts_withdraw_only_the_conflicting_beliefs():
    """Recover locally when two mistaken Saves require the sole remaining W4."""
    # Alice's failed W4 leaves one copy. Fives protect Cathy's other cards,
    # so a new R4 later becomes her chop beside the already saved false W4.
    game = scenario_support.Scenario(
        3,
        {0: (18, 19, 2, 7, 12),
         1: (1, 6, 11, 16, 21),
         2: (23, 4, 9, 14, 24)},
        draws=(22, 3),
    )
    history = []
    for action in (5, 24, 24, 28, 29, 4):
        _advance(game, history, action)
    selected = _advance(game, history, 28)
    assert selected.violations.tolist() == [True]

    # Both Fours clues claim the same unique W4. That inconsistent pair must
    # not manufacture two Critical Saves or two supposedly safe discards.
    report = inspect_scenario_report(game, history, catalogue_for(3))
    hands = {hand["seat"]: hand["cards"] for hand in report.snapshot["hands"]}
    for slot, actual in ((0, "B4"), (4, "R4")):
        card = hands[2][slot]
        assert card["physical_identity"] == actual
        assert actual in card["grounded"]
        assert card["meanings"]["critical_save"] == []
        assert card["meanings"]["good_touch"] == []
        assert not card["known_trash"]
        assert not card.get("unresolved_evidence")

    # Alice's independently clued W5 does not depend on either false promise.
    assert hands[0][0]["meanings"]["five_save"] == ["W5"]
    assert not report.snapshot.get("unresolved_evidence")
    for action in report.snapshot["actions"]:
        if action["legal"]:
            assert not action.get("unresolved", False)
            assert not action.get("unresolved_evidence")


@pytest.mark.jax
def test_false_focus_preserves_an_unrelated_finesse():
    """Keep an existing response obligation when another clue is misleading."""
    # Alice's Blue clue asks Bob's newest B1 to connect Cathy's B2. Bob
    # discards a different card, leaving that original Finesse outstanding.
    game = scenario_support.Scenario(
        3,
        {0: (6, 11, 16, 21, 7),
         1: (0, 5, 10, 15, 20),
         2: (21, 8, 12, 17, 3)},
        draws=(1, 1),
    )
    history = []
    first = _advance(game, history, 19)
    assert first.follows.tolist() == [True]
    _advance(game, history, 0)

    # Cathy now clues the newly drawn R2 as though it were R1. Alice must
    # predict both Bob's mistaken focus and his unrelated, still valid B1.
    mistaken = _advance(game, history, 15)
    assert mistaken.violations.tolist() == [True]
    report = inspect_scenario_report(game, history, catalogue_for(3))
    bob = next(hand for hand in report.snapshot["hands"] if hand["seat"] == 1)
    finesse, focus = bob["cards"][3:5]
    assert "R1" in focus["meanings"]["play"]
    assert finesse["physical_identity"] == "B1"
    assert finesse["meanings"]["finesse"] == ["B1"]
    assert finesse["ready"]["finesse"] == ["B1"]


@pytest.mark.jax
def test_clue_beside_ready_finesse_keeps_existing_trusted_learning():
    """Let a permitted retouch use the unchanged trusted response learning."""
    # Literal Twos protect Bob's R2 and Cathy's B2. Alice discards G3 and Bob
    # discards W3, making both possible Saves critical before Red One is played.
    game = scenario_support.Scenario(
        4,
        {0: (0, 12, 9, 19), 1: (7, 13, 1, 17),
         2: (12, 21, 3, 18), 3: (14, 24, 8, 23)},
        draws=(20, 5, 15, 20, 10, 15, 11, 5),
    )
    history = []
    for action in (24, 24, 32, 27, 1, 3, 27, 3, 4, 37, 3, 27):
        _advance(game, history, action)

    # Threes can save G3/W3 or ask for R3 through Bob's R2 Prompt. A later
    # Blue clue establishes a separate Finesse on Alice's newest Blue One.
    selected = _advance(game, history, 30)
    assert selected.follows.tolist() == [True]
    threes = int(game.state.clues.count[0]) - 1
    for action in (3, 3):
        _advance(game, history, action)
    selected = _advance(game, history, 22)
    assert selected.follows.tolist() == [True]

    # Alice's repeated Twos now follows beside her ready Blue Finesse. The
    # accepted clue no longer supplies the old rejected-clue belief exception.
    selected = _advance(game, history, 24)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert int(game.state.clues.save_routes.masks[0, 2, threes]) == (1 << 12) | (1 << 17)

    # The Saves survive the clue itself. Bob's successful R2 then uses the
    # existing trusted response learning and leaves Cathy's R3 interpretation.
    selected = _advance(game, history, 6)
    assert selected.follows.tolist() == [True]
    report = inspect_scenario_report(game, history, catalogue_for(4))
    cathy = next(hand for hand in report.snapshot["hands"] if hand["seat"] == 2)
    focus = cathy["cards"][0]
    assert focus["physical_identity"] == "G3"
    assert focus["meanings"]["critical_save"] == []
    assert focus["meanings"]["play"] == focus["ready"]["play"] == ["R3"]

    # The next verdict reads that same learned interpretation from the snapshot.
    play = next(row for row in report.snapshot["actions"] if row["action_id"] == 4)
    assert play["follows"] is True
    assert play["violations"] is False
