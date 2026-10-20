"""Preserve seed-three meanings and matching rejected-window regressions."""

import pytest

from rl.hsm_profiler import boundary_inspection
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    assert_runtime_complete,
    catalogue_for,
    inspect_boundary,
    runtime_for,
)


@pytest.mark.jax
@pytest.mark.parametrize("boundary", (4, 9), ids=("first-turn", "later-turn"))
def test_seed_three_red_clue_to_bob_keeps_direct_red_one(boundary):
    """Retain the immediate Red1 meaning of Emily's legal Red clue to Bob.

    Args:
        boundary: Number of genuine selected moves before Emily's Red clue.
    """
    # Replay the actual public prefix and carry every returned tracker state.
    # Setup verdicts remain the runtime's own decisions throughout this history.
    runtime = runtime_for(5)
    runtime.reset(3)
    prefix = (43, 29, 12, 5, 4, 47, 0, 2, 29)[:boundary]
    for action in prefix:
        runtime.advance(action)
        assert_runtime_complete(runtime)

    # Inspect Emily's actual turn through the same public catalogue used by the
    # profiler. Canonical action 13 is her Red clue to Bob at this boundary.
    snapshot = inspect_boundary(
        runtime.state,
        boundary_inspection.batch(runtime.authority),
        catalogue_for(5),
        len(prefix),
    )
    clue = next(row for row in snapshot["actions"] if row["action_id"] == 13)
    assert snapshot["observer_seat"] == 4
    assert clue["legal"] is True

    # Emily's earlier clued ones still include Red1, so a second blind Red1
    # promise cannot justify Red2. Its rejected window cannot delay direct Red1.
    assert clue["meaning_identities"] == {"immediate_play": ["R1"]}
    assert clue["direct_route"] is True
    assert clue["finesse_route"] is False


@pytest.mark.jax
def test_bob_uses_his_own_finesse_for_emilys_retained_and_new_meanings():
    """Exclude Bob's required Red2 from Emily's separate useful alternatives."""
    # Alice's final Red clue establishes Bob's own Red2 response. The original
    # clue to Emily predates that response and must be reconsidered in his scope.
    runtime = runtime_for(5)
    runtime.reset(3)
    prefix = (43, 29, 12, 5, 4, 47, 0, 2, 29, 4, 0, 0, 2, 17, 21, 13)
    for action in prefix:
        runtime.advance(action)
        assert_runtime_complete(runtime)
    snapshot = inspect_boundary(
        runtime.state, boundary_inspection.batch(runtime.authority),
        catalogue_for(5), len(prefix),
    )
    assert snapshot["observer_seat"] == 1
    bob = snapshot["hands"][1]["cards"][3]
    assert bob["meanings"]["finesse"] == ["R2"]
    assert bob["ready"]["finesse"] == ["R2"]

    # Preserve literal uncertainty and duplicate annotations while rejecting
    # only the alternatives that promise another useful copy of Bob's Red2.
    emily = snapshot["hands"][4]["cards"][1]
    assert emily["grounded"] == ["R2", "G2", "W2", "B2"]
    assert emily["meanings"]["good_touch"] == ["W2", "B2"]
    assert emily["meanings"]["duplicated"] == ["R2", "G2"]
    assert emily["meanings"]["play"] == ["B2"]
    assert emily["meanings"]["two_save"] == ["W2"]
    assert emily["ready"]["play"] == ["B2"]

    # A prospective clue uses the same supported recipient meanings.
    clue = next(row for row in snapshot["actions"] if row["action_id"] == 39)
    assert clue["legal"] is True
    assert clue["meaning_identities"]["immediate_play"] == ["B2"]


@pytest.mark.jax
@pytest.mark.parametrize("boundary,action,observer", ((24, 25, 4), (25, 20, 0)))
def test_rejected_green_two_cannot_delay_green_one(boundary, action, observer):
    """Apply the same rejected-window correction to seed two's Green clues.

    Args:
        boundary: Public move count before the prospective Green clue.
        action: Canonical Green clue to Donald from the actual actor.
        observer: Actual acting observer at this boundary.
    """
    # These two recorded boundaries contain the same stale lower-focus link.
    # The higher Green2 fails side-card safety; Green1 remains a direct meaning.
    runtime = runtime_for(5)
    runtime.reset(2)
    prefix = (
        9, 4, 13, 14, 7, 26, 7, 37, 26, 5, 4, 26, 6, 9, 1, 5, 6,
        41, 0, 6, 44, 5, 8, 1, 6,
    )[:boundary]
    for selected in prefix:
        runtime.advance(selected)
        assert_runtime_complete(runtime)
    snapshot = inspect_boundary(
        runtime.state, boundary_inspection.batch(runtime.authority),
        catalogue_for(5), len(prefix),
    )
    clue = next(row for row in snapshot["actions"] if row["action_id"] == action)
    assert snapshot["observer_seat"] == observer
    assert clue["legal"] is True
    assert clue["meaning_identities"]["immediate_play"] == ["G1"]
    assert clue["meaning_identities"].get("delayed_play", []) == []
    assert clue["meaning_identities"]["critical_save"] == ["G2"]
    assert clue["direct_route"] is True
    assert clue["finesse_route"] is False


@pytest.mark.jax
def test_donald_retains_delayed_red_four_through_cathys_established_play():
    """Prefer Cathy's established Red3 over Bob's merely clued second copy."""
    # Replay the actual history, including the other clued Red3 in Bob's hand.
    # That second copy has no established Play permission before Alice's clue.
    runtime = runtime_for(5)
    runtime.reset(3)
    prefix = (43, 29, 12, 5, 4, 47, 0, 2, 29, 4, 0, 0, 2, 17, 21, 13, 7, 7, 40, 5)
    for action in prefix:
        runtime.advance(action)
        assert_runtime_complete(runtime)
    before = inspect_boundary(
        runtime.state, boundary_inspection.batch(runtime.authority),
        catalogue_for(5), len(prefix),
    )
    clue = next(row for row in before["actions"] if row["action_id"] == 18)
    assert before["hands"][2]["cards"][2]["meanings"]["play"] == ["R3"]
    assert before["hands"][1]["cards"][3]["meanings"]["play"] == []

    # The selected clue must retain the same delayed meaning that Alice sees.
    # Bob observes the next boundary without borrowing his own physical R3.
    verdict = runtime.advance(18)
    assert_runtime_complete(runtime)
    after = inspect_boundary(
        runtime.state, boundary_inspection.batch(runtime.authority),
        catalogue_for(5), len(prefix) + 1,
    )
    donald = after["hands"][3]["cards"][0]
    assert after["observer_seat"] == 1
    assert donald["meanings"]["play"] == ["R4"]
    assert donald["meanings"]["good_touch"] == ["R4"]
    assert donald["note_identities"] == ["R4"]
    assert donald["grounded"] == ["R2", "R3", "R4"]
    assert donald["ready"]["play"] == []
    assert verdict == {"follows": True, "violations": False}
    assert clue["follows"] is True
    assert clue["meaning_identities"] == {"delayed_play": ["R4"]}
    assert clue["direct_route"] is True
    assert clue["prompt_route"] is False
    assert clue["finesse_route"] is False

    # Bob discards his unprotected card; Cathy's original Red3 then completes
    # the dependency, so Donald may act on the retained Red4 on his own turn.
    runtime.advance(2)
    assert_runtime_complete(runtime)
    assert runtime.advance(6) == {"follows": True, "violations": False}
    assert_runtime_complete(runtime)
    ready = inspect_boundary(
        runtime.state, boundary_inspection.batch(runtime.authority),
        catalogue_for(5), len(prefix) + 3,
    )
    assert ready["observer_seat"] == 3
    assert ready["hands"][3]["cards"][0]["ready"]["play"] == ["R4"]


@pytest.mark.jax
def test_emilys_earlier_clues_keep_delayed_play_and_critical_save_alternatives():
    """Recognize the same Red4 connection one turn earlier without losing Saves."""
    # Cathy already supplies Red3 on Emily's turn too. The old rejection hid
    # both this delayed Play and the rank clue's compatible Green4 Chop Save.
    runtime = runtime_for(5)
    runtime.reset(3)
    prefix = (43, 29, 12, 5, 4, 47, 0, 2, 29, 4, 0, 0, 2, 17, 21, 13, 7, 7, 40)
    for action in prefix:
        runtime.advance(action)
        assert_runtime_complete(runtime)
    snapshot = inspect_boundary(
        runtime.state, boundary_inspection.batch(runtime.authority),
        catalogue_for(5), len(prefix),
    )
    assert snapshot["observer_seat"] == 4
    red = next(row for row in snapshot["actions"] if row["action_id"] == 23)
    rank = next(row for row in snapshot["actions"] if row["action_id"] == 46)
    assert red["meaning_identities"] == {"delayed_play": ["R4"]}
    # One Green4 has been discarded. A rank-four clue on Chop must preserve
    # that last-copy Save possibility alongside the independently connected R4.
    assert rank["meaning_identities"] == {
        "delayed_play": ["R4"], "critical_save": ["G4"],
    }
    for clue in (red, rank):
        assert clue["follows"] is True
        assert clue["violations"] is False
        assert clue["direct_route"] is True
        assert clue["prompt_route"] is False
        assert clue["finesse_route"] is False


@pytest.mark.jax
@pytest.mark.parametrize("action", (13, 36), ids=("red", "rank-four"))
def test_bobs_known_duplicate_does_not_block_donalds_delayed_play(action):
    """Keep a delayed connection when two independently established copies exist.

    Args:
        action: Bob's actual Red or rank-four clue to Donald.
    """
    # Alice identifies Bob's already-clued Red3. Both it and Cathy's retained
    # Red3 are playable, and Donald can see the two connecting copies.
    runtime = runtime_for(5)
    runtime.reset(3)
    prefix = (43, 29, 12, 5, 4, 47, 0, 2, 29, 4, 0, 0, 2, 17, 21, 13, 7, 7, 40, 5, 8)
    for selected in prefix:
        runtime.advance(selected)
        assert_runtime_complete(runtime)
    snapshot = inspect_boundary(
        runtime.state, boundary_inspection.batch(runtime.authority),
        catalogue_for(5), len(prefix),
    )
    assert snapshot["observer_seat"] == 1
    bob = snapshot["hands"][1]["cards"][3]
    assert bob["grounded"] == bob["meanings"]["duplicated"] == ["R3"]
    discard = next(row for row in snapshot["actions"] if row["action_id"] == 3)
    assert discard["follows"] is True
    clue = next(row for row in snapshot["actions"] if row["action_id"] == action)
    assert clue["follows"] is True
    assert clue["violations"] is False
    meanings = {"delayed_play": ["R4"]}
    if action == 36:
        meanings["critical_save"] = ["G4"]
    assert clue["meaning_identities"] == meanings
    assert clue["direct_route"] is True
    assert clue["prompt_route"] is False
    assert clue["finesse_route"] is False

    # The selected update must retain its previewed meaning and leave R4
    # waiting until Cathy's original Red3 actually advances the stack.
    assert runtime.advance(action) == {"follows": True, "violations": False}
    assert_runtime_complete(runtime)
    waiting = inspect_boundary(
        runtime.state, boundary_inspection.batch(runtime.authority),
        catalogue_for(5), len(prefix) + 1,
    )
    # Bob's retained B3 Save prevents his first card from guaranteeing W3.
    # Cathy must not manufacture a W4 connection from the former false certainty.
    assert waiting["observer_seat"] == 2
    assert waiting["hands"][1]["cards"][0]["meanings"]["critical_save"] == ["B3"]
    assert waiting["hands"][3]["cards"][0]["meanings"]["play"] == ["R4"]
    assert waiting["hands"][3]["cards"][0]["ready"]["play"] == []
    assert runtime.advance(6) == {"follows": True, "violations": False}
    assert_runtime_complete(runtime)
    ready = inspect_boundary(
        runtime.state, boundary_inspection.batch(runtime.authority),
        catalogue_for(5), len(prefix) + 2,
    )
    assert ready["observer_seat"] == 3
    assert ready["hands"][3]["cards"][0]["ready"]["play"] == ["R4"]


def _assert_donald_red_four(runtime, boundary, observer, ready):
    """Inspect Donald's retained Red4 through the actual acting observer.

    Args:
        runtime: Genuine seeded runtime after its selected public moves.
        boundary: Number of actual moves already completed.
        observer: Expected acting seat at this boundary.
        ready: Whether a surviving original Red3 has completed the connection.
    """
    # Inspect the current actor's own frame; do not reuse the clue giver's
    # earlier catalogue or substitute a physical identity for Donald's note.
    snapshot = inspect_boundary(
        runtime.state, boundary_inspection.batch(runtime.authority),
        catalogue_for(5), boundary,
    )
    assert snapshot["observer_seat"] == observer
    donald = snapshot["hands"][3]["cards"][0]
    assert donald["meanings"]["play"] == ["R4"]
    assert donald["note_identities"] == ["R4"]
    assert donald["ready"]["play"] == (["R4"] if ready else [])


@pytest.mark.jax
@pytest.mark.parametrize(
    "discarded_owner,discards,play,observer",
    ((2, (2, 3, 2, 2), 7, 1), (1, (3, 3, 2, 2, 3), 6, 2)),
    ids=("cathy-discards-bob-plays", "bob-discards-cathy-plays"),
)
def test_either_original_red_three_can_survive_the_other_copys_discard(
        discarded_owner, discards, play, observer):
    """Keep the delayed Red4 until either surviving original Red3 plays.

    Args:
        discarded_owner: Cathy or Bob, whose original Red3 is discarded.
        discards: Actual intervening discards before the surviving copy plays.
        play: Canonical play action for the remaining original Red3.
        observer: Actual actor immediately before that successful play.
    """
    # Alice's Red clue identifies Bob's duplicate before his connected clue.
    # Every later departure and replacement belongs to this real public history.
    runtime = runtime_for(5)
    runtime.reset(3)
    prefix = (
        43, 29, 12, 5, 4, 47, 0, 2, 29, 4, 0, 0, 2, 17, 21, 13,
        7, 7, 40, 5, 8,
    )
    for action in prefix:
        runtime.advance(action)
        assert_runtime_complete(runtime)
    originals = {
        1: int(runtime.state.hand_card_ids[0, 1, 3]),
        2: int(runtime.state.hand_card_ids[0, 2, 2]),
    }
    focus = int(runtime.state.hand_card_ids[0, 3, 0])
    assert runtime.advance(13) == {"follows": True, "violations": False}
    assert_runtime_complete(runtime)
    boundary = len(prefix) + 1
    _assert_donald_red_four(runtime, boundary, 2, False)

    # Losing one original is not a failed connection while the other remains.
    # These setup verdicts stay production decisions, including any violations.
    for action in discards:
        runtime.advance(action)
        assert_runtime_complete(runtime)
    boundary += len(discards)
    discarded = originals[discarded_owner]
    survivor = originals[3 - discarded_owner]
    assert int(runtime.state.revealed_identities[0, discarded]) == 2
    assert not bool((runtime.state.hand_card_ids == discarded).any())
    assert bool((runtime.state.hand_card_ids == survivor).any())
    _assert_donald_red_four(runtime, boundary, observer, False)
    assert runtime.advance(play) == {"follows": True, "violations": False}
    assert_runtime_complete(runtime)
    assert int(runtime.state.revealed_identities[0, survivor]) == 2
    assert int(runtime.state.hand_card_ids[0, 3, 0]) == focus
    _assert_donald_red_four(runtime, boundary + 1, observer + 1, True)


@pytest.mark.jax
def test_cathy_retains_bobs_play_or_save_uncertainty_after_unrelated_clue():
    """Preserve Bob's unresolved Critical Save when Cathy models his hand."""
    # Alice identifies Bob's duplicate R3. His older rank-three clue still
    # allows either a W3 Play or a B3 Critical Save on his first card.
    runtime = runtime_for(5)
    runtime.reset(3)
    prefix = (
        43, 29, 12, 5, 4, 47, 0, 2, 29, 4, 0, 0, 2, 17, 21, 13,
        7, 7, 40, 5, 8,
    )
    for action in prefix:
        runtime.advance(action)
        assert_runtime_complete(runtime)
    before = inspect_boundary(
        runtime.state, boundary_inspection.batch(runtime.authority),
        catalogue_for(5), len(prefix),
    )
    assert before["observer_seat"] == 1
    bob_before = before["hands"][1]["cards"]
    assert bob_before[0]["meanings"]["critical_save"] == ["B3"]
    assert bob_before[0]["meanings"]["good_touch"] == ["W3", "B3"]
    assert bob_before[1]["meanings"]["good_touch"] == ["G3", "W3", "B3"]

    # Bob's Red clue connects Donald's R4 through the established R3 copies.
    # It provides no new evidence resolving Bob's separate Play-or-Save clue.
    assert runtime.advance(13) == {"follows": True, "violations": False}
    assert_runtime_complete(runtime)
    after = inspect_boundary(
        runtime.state, boundary_inspection.batch(runtime.authority),
        catalogue_for(5), len(prefix) + 1,
    )
    assert after["observer_seat"] == 2
    bob_after = after["hands"][1]["cards"]
    assert bob_after[0]["grounded"] == ["G3", "W3", "B3"]
    # Cathy also retains G3: she cannot see whether her own first rank-two
    # Prompt candidate is G2 or Y2. Bob sees that Y2 and rejects the Green route,
    # but Cathy's model must not borrow that concealed physical information.
    assert (
        bob_after[0]["meanings"]["critical_save"],
        bob_after[0]["meanings"]["good_touch"],
        bob_after[1]["meanings"]["good_touch"],
    ) == (["B3"], ["G3", "W3", "B3"], ["G3", "W3", "B3"])
