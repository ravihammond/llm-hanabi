"""Keep rejected clues usable through public transitions and canonical facts."""

import pytest

from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    catalogue_for,
    inspect_scenario_report,
    runtime_for,
)


SEED_ELEVEN_PREFIX = (
    9, 7, 28, 5, 18, 43, 11, 5, 11, 5, 28, 1, 5, 32, 4, 25,
    6, 0, 35, 7, 5, 0, 0, 8, 7, 11, 1, 30, 7, 1, 19, 6, 0, 15,
    2, 14, 5, 7, 10, 3,
)


def _seed_eleven_boundary():
    """Replay the original bad-clue boundary through the public runtime.

    Returns:
        Five-player runtime with Alice about to clue Bob at boundary forty.
    """
    # The same public history establishes Donald's Y3 and Bob's older Yellow.
    runtime = runtime_for(5)
    runtime.reset(11)
    for action in SEED_ELEVEN_PREFIX:
        runtime.advance(action)
    return runtime


def _assert_complete(snapshot):
    """Require complete card knowledge and action verdicts in a usable state.

    Args:
        snapshot: Canonical convention facts at the current game boundary.
    """
    # Inspect the semantic evidence, since a successful transition alone can
    # hide an unsupported duty that makes the following decisions UNKNOWN.
    assert not snapshot.get("unresolved_evidence")
    for hand in snapshot["hands"]:
        for card in hand["cards"]:
            assert not card.get("unresolved_evidence")
    for action in snapshot["actions"]:
        assert not action.get("unresolved", False)
        assert not action.get("unresolved_evidence")


@pytest.mark.jax
def test_duplicate_rank_clue_keeps_discard_knowledge_without_a_new_play():
    """Read Bob's rejected Threes clue as ordinary Trash and duplicate knowledge."""
    runtime = _seed_eleven_boundary()
    clue = next(row for row in runtime.snapshot()["actions"] if row["action_id"] == 30)
    assert clue["violations"] and not clue["follows"]
    assert runtime.advance(30) == {"follows": False, "violations": True}

    # No conventional meaning survives. The literal rank still identifies
    # expendable possibilities, without turning Donald's copy into a new Play.
    snapshot = runtime.snapshot()
    _assert_complete(snapshot)
    bob = next(hand for hand in snapshot["hands"] if hand["seat"] == 1)
    focus = bob["cards"][1]
    assert focus["grounded"] == ["R3", "Y3", "W3"]
    assert focus["meanings"]["trash"] == ["R3", "W3"]
    assert focus["meanings"]["duplicated"] == ["Y3"]
    assert focus["known_trash"]
    for meaning in ("play", "five_save", "two_save", "critical_save", "prompt", "finesse"):
        assert focus["meanings"][meaning] == []
    assert focus["ready"]["play"] == []

    # Negative information reaches untouched cards, while Alice's unrelated
    # Green Play survives and Bob can follow conventions by discarding.
    assert all(not word.endswith("3") for word in bob["cards"][0]["literal_candidates"])
    alice = next(hand for hand in snapshot["hands"] if hand["seat"] == 0)
    assert alice["cards"][0]["meanings"]["play"] == ["G4"]
    assert runtime.advance(1) == {"follows": True, "violations": False}
    _assert_complete(runtime.snapshot())


@pytest.mark.jax
def test_yellow_violation_preserves_complete_usable_receiver_knowledge():
    """Respect Bob's older useful Y5 while interpreting his new Yellow card."""
    runtime = _seed_eleven_boundary()
    clue = next(row for row in runtime.snapshot()["actions"] if row["action_id"] == 9)
    assert clue["violations"] and not clue["follows"]
    assert runtime.advance(9) == {"follows": False, "violations": True}

    # The rejected clue still colours its focus and excludes Yellow from the
    # untouched cards. Its uncertain identity never makes the calculation fail.
    snapshot = runtime.snapshot()
    _assert_complete(snapshot)
    bob = next(hand for hand in snapshot["hands"] if hand["seat"] == 1)
    focus = bob["cards"][1]
    assert focus["grounded"] == ["Y2", "Y3", "Y5"]
    assert focus["literal_clued"]
    assert all(word.startswith("Y") for word in focus["literal_candidates"])
    for slot in (2, 3):
        assert all(not word.startswith("Y") for word in bob["cards"][slot]["literal_candidates"])
    assert "Y5" not in focus["meanings"]["duplicated"]
    assert focus["meanings"]["play"] == []
    assert focus["meanings"]["good_touch"] == []
    assert focus["known_trash"]

    # Bob's older card already accounts for the sole Y5. His new card can be
    # discarded without changing physical possibilities or Alice's prior Play.
    assert bob["cards"][0]["meanings"]["good_touch"] == ["Y5"]
    alice = next(hand for hand in snapshot["hands"] if hand["seat"] == 0)
    assert alice["cards"][0]["meanings"]["play"] == ["G4"]
    assert runtime.advance(1) == {"follows": True, "violations": False}
    _assert_complete(runtime.snapshot())


@pytest.mark.jax
def test_wholly_trash_clue_keeps_literal_discard_knowledge():
    """Read a useless Ones clue without creating a new named meaning."""
    # Five genuine plays establish every One. Cathy's spare R1 is still fresh
    # when Alice gives the deliberately useless rank clue.
    game = scenario_support.Scenario(
        3, {0: (0, 5, 12, 17, 22), 1: (10, 15, 3, 8, 13),
            2: (20, 0, 6, 11, 16)}, draws=(2, 7, 12, 17, 22))
    history = [5, 5, 5, 5, 5, 22]
    for action in history:
        game.advance(action)
    before = inspect_scenario_report(game, history, catalogue_for(3)).snapshot
    clue = next(row for row in before["actions"] if row["action_id"] == 25)
    assert clue["legal"] and clue["violations"] and not clue["follows"]
    selected = game.advance(25)
    history.append(25)
    assert selected.violations.tolist() == [True]
    assert selected.unresolved.tolist() == [False]

    # With no useful conventional reading, the grounded identities all remain
    # ordinary Trash. Literal information also rules Ones out of other cards.
    snapshot = inspect_scenario_report(game, history, catalogue_for(3)).snapshot
    _assert_complete(snapshot)
    cathy = next(hand for hand in snapshot["hands"] if hand["seat"] == 2)
    focus = cathy["cards"][0]
    assert focus["literal_clued"]
    assert all(word.endswith("1") for word in focus["literal_candidates"])
    for meaning in ("play", "five_save", "two_save", "critical_save", "prompt", "finesse"):
        assert focus["meanings"][meaning] == []
    assert focus["grounded"]
    assert focus["meanings"]["trash"] == focus["grounded"]
    assert focus["known_trash"]
    assert all(not word.endswith("1") for word in cathy["cards"][1]["literal_candidates"])


@pytest.mark.jax
def test_seed_zero_bad_blue_clue_agrees_with_its_selected_verdict():
    """Keep the rejected duplicate touch and its following boundary complete."""
    # Emily's fresh Blue card is already represented by a clued copy. The
    # ordinary Bad Touch verdict is the same in inspection and actual play.
    runtime = runtime_for(5)
    runtime.reset(0)
    for action in (28, 7, 9, 4, 14, 46, 4, 12, 5, 26):
        runtime.advance(action)
    before = runtime.snapshot()
    clue = next(row for row in before["actions"] if row["action_id"] == 27)
    assert clue["violations"] and not clue["follows"]
    assert runtime.advance(27) == {"follows": False, "violations": True}

    # The selected violation still applies literal Blue information, and an
    # unrelated following action can advance the game without semantic UNKNOWN.
    snapshot = runtime.snapshot()
    _assert_complete(snapshot)
    emily = next(hand for hand in snapshot["hands"] if hand["seat"] == 4)
    assert emily["cards"][3]["literal_clued"]
    assert all(word.startswith("B") for word in emily["cards"][3]["literal_candidates"])
    following = next(action for action in snapshot["actions"] if action["follows"])
    assert runtime.advance(following["action_id"]) == {"follows": True, "violations": False}
    _assert_complete(runtime.snapshot())
