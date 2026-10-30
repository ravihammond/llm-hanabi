"""Withdraw rejected delayed Plays when their original connections fail."""

import pytest

from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    catalogue_for,
    inspect_scenario_report,
)


def _advance(game, history, action):
    """Apply one real legal move while keeping its public history.

    Args:
        game: Arranged deal carrying the real authority and returned HSM state.
        history: Completed public actions in chronological order.
        action: Canonical action ID selected by the actual acting player.

    Returns:
        The selected action's verdict before learning from its public result.
    """
    # The authority supplies every clue and reveal, including convention errors.
    result = game.advance(action)
    history.append(action)
    assert result.unresolved.tolist() == [False]
    assert result.capacity_overflow.tolist() == [False]
    return result


def _snapshot(game, history):
    """Inspect the current real boundary through the canonical snapshot.

    Args:
        game: Scenario after exactly the supplied public actions.
        history: The actual actions already applied to this game.

    Returns:
        A complete canonical snapshot from the ordinary profiler calculation.
    """
    # Completeness matters because a missing answer must not imitate withdrawal.
    snapshot = inspect_scenario_report(game, history, catalogue_for(3)).snapshot
    assert not snapshot.get("unresolved_evidence")
    for hand in snapshot["hands"]:
        for card in hand["cards"]:
            assert not card.get("unresolved_evidence")
    for action in snapshot["actions"]:
        assert not action.get("unresolved", False)
        assert not action.get("unresolved_evidence")
    return snapshot


def _card(snapshot, seat, slot):
    """Read a current card without inferring anything outside the snapshot.

    Args:
        snapshot: Canonical convention report for the current acting observer.
        seat: Physical owner of the requested hand.
        slot: Current oldest-first position within that hand.

    Returns:
        The card's already-computed canonical facts.
    """
    # Seat and slot identify the visible report row; the HSM owns its meanings.
    hand = next(hand for hand in snapshot["hands"] if hand["seat"] == seat)
    return hand["cards"][slot]


def _following_move(game, history, snapshot, action):
    """Require requested, displayed and selected verdicts to agree on a move.

    Args:
        game: Genuine current authority and returned convention state.
        history: Completed public actions, extended by the selected move.
        snapshot: Canonical report immediately before this move.
        action: Independently justified action expected to follow conventions.
    """
    # Observe the decision first, then advance the same move through authority.
    displayed = next(row for row in snapshot["actions"] if row["action_id"] == action)
    requested = game.evaluate((action,))
    assert displayed["follows"] and not displayed["violations"]
    assert requested.follows.tolist() == [[True]]
    assert requested.violations.tolist() == [[False]]
    selected = _advance(game, history, action)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]


def _rejected_red_two(*, draws=()):
    """Reach Bob's possible R1 connection after Alice's rejected Red clue.

    Args:
        draws: Actual replacement cards reserved in the initial physical deck.

    Returns:
        A genuine three-player scenario and its completed four-action history.
    """
    # Bob's clued One is actually B1. Only Bob can still imagine it as R1 when
    # Alice repeats Red on Cathy's independently saved R2. Alice sees no R1.
    game = scenario_support.Scenario(
        3, {0: (4, 7, 12, 17, 22), 1: (20, 8, 13, 18, 23),
            2: (1, 6, 11, 16, 21)}, draws=draws)
    history = []
    for action in (20, 21, 24):
        assert _advance(game, history, action).follows.tolist() == [True]
    rejected = _advance(game, history, 15)
    assert rejected.follows.tolist() == [False]
    assert rejected.violations.tolist() == [True]
    return game, history


@pytest.mark.jax
def test_positive_connector_correction_withdraws_rejected_delayed_play():
    """Keep Cathy's independent Two Save after Bob's imagined R1 is disproved."""
    # The rejected clue initially has a coherent reading in Bob's own view:
    # his unknown One might supply R1 before Cathy's saved R2 is played.
    game, history = _rejected_red_two()
    before = _snapshot(game, history)
    focus = _card(before, 2, 0)
    assert focus["meanings"]["play"] == ["R2"]
    assert focus["meanings"]["two_save"] == ["R2"]
    assert focus["ready"]["play"] == []

    # Cathy positively identifies Bob's One as Blue. Alice then repeats Ones
    # so Bob again supplies the canonical observer, without changing Cathy.
    for action in (14, 19, 20):
        _advance(game, history, action)
    corrected = _snapshot(game, history)
    focus = _card(corrected, 2, 0)
    assert focus["grounded"] == ["R2"]
    assert focus["meanings"]["play"] == []
    assert focus["meanings"]["two_save"] == ["R2"]
    assert _card(corrected, 0, 0)["meanings"]["five_save"]

    # The correction still permits Bob's independent B1 play. Requested,
    # displayed and selected verdicts must agree before its public success.
    _following_move(game, history, corrected, 5)
    after = _snapshot(game, history)
    assert _card(after, 2, 0)["meanings"]["play"] == []
    assert _card(after, 2, 0)["meanings"]["two_save"] == ["R2"]


def _rejected_red_with_side(connector_hand):
    """Reach a rejected R2 promise that temporarily reserves a side identity.

    Args:
        connector_hand: Bob's actual hand, beginning with his clued B1.

    Returns:
        A genuine scenario and the four actions leading to Bob's next turn.
    """
    # Cathy's Ones clue excludes R1 from both Red cards before Alice touches
    # them. Bob can still imagine his own One connecting the focused Red card.
    game = scenario_support.Scenario(
        3, {0: (4, 7, 12, 17, 22), 1: connector_hand,
            2: (19, 15, 2, 11, 1)})
    history = []
    for action in (20, 20, 24):
        _advance(game, history, action)
    rejected = _advance(game, history, 15)
    assert rejected.violations.tolist() == [True]
    return game, history


@pytest.mark.jax
@pytest.mark.parametrize("correction", (19, 15), ids=("positive", "negative"))
def test_connector_correction_releases_only_its_dependent_reservation(correction):
    """Restore the original side belief after either kind of connector clue.

    Args:
        correction: Blue identifies Bob's One; Red excludes R1 from that One.
    """
    # The side is really R3, with R2/R3/R4 possibilities. Its initial R2
    # redundancy comes from the false focus promise, not a known physical copy.
    game, history = _rejected_red_with_side((20, 3, 13, 18, 23))
    before = _snapshot(game, history)
    side = _card(before, 2, 2)
    assert side["grounded"] == ["R2", "R3", "R4"]
    assert side["meanings"]["duplicated"] == ["R2"]
    assert side["meanings"]["good_touch"] == ["R3", "R4"]
    assert _card(before, 2, 4)["meanings"]["play"] == ["R2"]

    # Both corrections remove the same original R1 candidate. The next Five
    # clue returns Bob's observer view without supplying any replacement R1.
    for action in (29, correction, 29):
        _advance(game, history, action)
    corrected = _snapshot(game, history)
    side = _card(corrected, 2, 2)
    assert side["grounded"] == ["R2", "R3", "R4"]
    assert side["meanings"]["duplicated"] == []
    assert side["meanings"]["good_touch"] == ["R2", "R3", "R4"]
    assert _card(corrected, 2, 4)["meanings"]["play"] == []
    assert _card(corrected, 0, 0)["meanings"]["five_save"] == ["R5", "Y5", "G5", "B5"]

    # Independent Ones remain playable after recovery. Neither Bob's actual
    # B1 nor Cathy's actual W1 needs the disproved Red connection to justify it.
    _following_move(game, history, corrected, 5)
    after_bob = _snapshot(game, history)
    _following_move(game, history, after_bob, 6)
    after_cathy = _snapshot(game, history)
    assert _card(after_cathy, 2, 3)["meanings"]["play"] == []


@pytest.mark.jax
@pytest.mark.parametrize("departure", (0, 5), ids=("discard", "other-colour-play"))
def test_wrong_connector_departure_cannot_transfer_to_a_matching_draw(departure):
    """Withdraw the old R1 connection even when its replacement is really R1.

    Args:
        departure: Bob discards or successfully plays his actual Blue One.
    """
    # Reserve a real R1 as Bob's next draw. Its matching identity is deliberately
    # tempting, but a replacement was never part of Cathy's original connection.
    game, history = _rejected_red_two(draws=(0,))
    before = _snapshot(game, history)
    assert _card(before, 2, 0)["meanings"]["play"] == ["R2"]
    original = _card(before, 1, 0)["card_id"]

    # Both departures publicly reveal B1. Fives and Fours then return Bob's
    # observer view while leaving his new R1 without any positive clue.
    for action in (departure, 24, 23):
        _advance(game, history, action)
    after = _snapshot(game, history)
    focus, replacement = _card(after, 2, 0), _card(after, 1, 4)
    assert focus["grounded"] == ["R2"]
    assert focus["meanings"]["play"] == []
    assert focus["meanings"]["two_save"] == ["R2"]
    assert replacement["card_id"] != original
    assert not replacement["literal_clued"]
    assert replacement["note_identities"] == []
    for meaning in ("play", "prompt", "finesse"):
        assert replacement["meanings"][meaning] == []

    # Actually trying that unknown replacement remains a convention violation;
    # physical success must not retroactively turn it into the old connection.
    requested = game.evaluate((9,))
    displayed = next(row for row in after["actions"] if row["action_id"] == 9)
    assert requested.violations.tolist() == [[True]]
    assert displayed["violations"] and not displayed["follows"]
    assert _advance(game, history, 9).violations.tolist() == [True]
    _snapshot(game, history)


@pytest.mark.jax
def test_surviving_original_and_fulfilled_prerequisite_keep_rejected_play():
    """Keep a coherent rejected reading as its original suppliers make progress."""
    # Two clued Ones leave Bob uncertain which original can supply R1. Alice's
    # Red clue has a coherent R2 focus, but touching both R3 side cards violates
    # Good Touch. The focus is off Chop, so no Save exception excuses that touch.
    game = scenario_support.Scenario(
        3, {0: (4, 7, 12, 17, 22), 1: (20, 0, 13, 18, 23),
            2: (19, 2, 2, 15, 1)})
    history = []
    for action in (20, 20, 24):
        _advance(game, history, action)
    assert _advance(game, history, 15).violations.tolist() == [True]
    before = _snapshot(game, history)
    assert _card(before, 2, 4)["meanings"]["play"] == ["R2"]
    original_save = _card(before, 0, 0)["meanings"]["five_save"]
    assert original_save

    # Playing B1 removes one original possibility, not the other original R1.
    # Two filler clues then return Bob's view without playing that remaining One.
    _following_move(game, history, before, 5)
    for action in (24, 23):
        _advance(game, history, action)
    surviving = _snapshot(game, history)
    assert _card(surviving, 2, 4)["meanings"]["play"] == ["R2"]
    assert _card(surviving, 2, 4)["ready"]["play"] == []
    assert _card(surviving, 0, 0)["meanings"]["five_save"] == original_save

    # The remaining original R1 now fulfills the prerequisite. Its departure is
    # completion rather than refutation, and Cathy's R2 becomes a permitted play.
    _following_move(game, history, surviving, 5)
    fulfilled = _snapshot(game, history)
    assert _card(fulfilled, 2, 4)["meanings"]["play"] == ["R2"]
    assert _card(fulfilled, 2, 4)["ready"]["play"] == ["R2"]
    _following_move(game, history, fulfilled, 9)
    _snapshot(game, history)
