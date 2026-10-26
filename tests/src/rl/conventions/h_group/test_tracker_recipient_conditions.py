"""Keep a recipient's own interpretation separate from another player's response."""

import pytest

from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    catalogue_for, inspect_scenario_report,
)


def _advance(game, history, action, following=None):
    """Advance one real response without assuming incidental clue compliance.

    Args:
        game: Genuine four-player environment and its returned tracker state.
        history: Actual completed public action IDs, appended after advancement.
        action: Legal physical action to perform now.
        following: Optional independently required convention permission.

    Returns:
        Actual frozen update from the production selected operation.
    """
    # Preview and selected classification must agree before any new evidence.
    preview = game.evaluate((action,))
    result = game.advance(action)
    for field in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(result, field).tolist() == getattr(preview, field)[:, 0].tolist()
    assert result.capacity_overflow.tolist() == [False]
    assert result.unresolved.tolist() == [False]
    if following is not None:
        assert result.follows.tolist() == [following]
        assert result.violations.tolist() == [not following]
    history.append(action)
    return result


def _recipient_boundary(*, red_two=False, known_bob=False):
    """Arrange the original four-player Red focus with one prior Cathy supplier.

    Args:
        red_two: Donald's physical original15 is R2 instead of R1.
        known_bob: Establish Bob's all-threes literal knowledge through real clues.

    Returns:
        Actual scenario and its completed history at Alice's original Red18 clue.
    """
    # The default source has no injected clue knowledge. Where the historical
    # control supplies known threes, genuine public rank clues create that fact.
    game = scenario_support.Scenario(4, {
        0: (6, 11, 16, 21), 1: (7, 12, 17, 22),
        2: (8, 13, 18, 0), 3: (9, 14, 19, 1 if red_two else 0),
    })
    history = []
    if known_bob:
        # Cathy receives the unrelated fillers. Marking Alice's whole Two hand
        # would add useful promises absent from the original Bob-only premise.
        for action in (25, 26, 35, 36):
            _advance(game, history, action)
        threes = sum(1 << identity for identity in (2, 7, 12, 17, 22))
        assert game.state.literal_masks[0, 4:8].tolist() == [threes] * 4
        assert game.authority.ranks_revealed[0, 1, :, 2].tolist() == [1] * 4
        assert game.state.literal_positive[0, :4].tolist() == [False] * 4
    assert int(game.authority.cur_player_idx[0].argmax()) == 0
    assert int(game.state.hand_card_ids[0, 2, 3]) == 11
    assert int(game.state.hand_card_ids[0, 3, 3]) == 15
    _advance(game, history, 18, True)
    return game, history


def _snapshot(game, history):
    """Inspect one actual boundary through the shared canonical producer.

    Args:
        game: Actual current four-player scenario with matching authority.
        history: Exactly the public actions carried by this returned boundary.

    Returns:
        Canonical snapshot from the ordinary current numerical catalogue.
    """
    # Reuse structural compilation only. No expected note enters this call.
    report = inspect_scenario_report(game, tuple(history), catalogue_for(4))
    assert report.hsm_call_count == 1
    assert report.snapshot["boundary"] == len(history)
    return report.snapshot


def _assert_ordinary_recipient(snapshot, word, slot=3):
    """Keep the exact current focus identity separate from blind response duty.

    Args:
        snapshot: Actual canonical inspection while Donald is the real actor.
        word: Independently expected R1 or R2 identity code after the response.
        slot: Current slot retaining Donald's original15 after any compaction.
    """
    # A resolved Play is ordinary permission, never a Finesse obligation.
    focus = snapshot["hands"][3]["cards"][slot]
    assert snapshot["observer_seat"] == 3
    assert focus["card_id"] == 15
    assert focus["meanings"]["play"] == [word]
    assert focus["meanings"]["finesse"] == []
    assert focus["ready"] == {"play": [word], "prompt": [], "finesse": []}
    assert all(item["card_id"] != 15 for item in snapshot["required_finesse_cards"])
    assert snapshot["prioritized_finesse_card_id"] is None
    row = snapshot["actions"][4 + slot]
    assert row["follows"] is True
    assert row["violations"] is False
    assert row["rules"]["finesse_response"] == {"follows": False, "violations": False}


@pytest.mark.jax
@pytest.mark.parametrize("cathy_plays", (False, True), ids=("waits", "answers"))
def test_genuine_prior_response_resolves_only_the_recipients_ordinary_play(cathy_plays):
    """Keep connection183's original unanswered/answered recipient controls.

    Args:
        cathy_plays: Actual original11 R1 play instead of Cathy's legal Yellow clue.
    """
    # Donald cannot see his own R1 and retains both original Red interpretations.
    game, history = _recipient_boundary()
    before = _snapshot(game, history)
    focus = before["hands"][3]["cards"][3]
    assert focus["meanings"]["play"] == ["R1", "R2"]
    assert focus["ready"] == {"play": [], "prompt": [], "finesse": []}
    assert focus["conditions"] == []
    assert all(not card["ready"]["finesse"] for card in before["hands"][2]["cards"])
    _advance(game, history, 0)
    action = 7 if cathy_plays else 14
    cathy = _snapshot(game, history)
    assert cathy["actions"][action]["rules"]["finesse_response"]["violations"] is False
    _advance(game, history, action)
    _assert_ordinary_recipient(_snapshot(game, history), "R2" if cathy_plays else "R1")


@pytest.mark.jax
def test_resolved_original_recipient_play_survives_actual_chop_compaction():
    """Keep connection226's original15 permission after deferral and movement."""
    # The original unanswered Cathy window establishes ordinary R1 on Donald.
    game, history = _recipient_boundary()
    for action in (0, 14):
        _advance(game, history, action)
    _assert_ordinary_recipient(_snapshot(game, history), "R1")
    before = _snapshot(game, history)
    assert before["actions"][0]["follows"] is True
    _advance(game, history, 0, True)
    assert int(game.state.hand_card_ids[0, 3, 2]) == 15
    for action in (10, 21, 16):
        _advance(game, history, action)
    _assert_ordinary_recipient(_snapshot(game, history), "R1", slot=2)


@pytest.mark.jax
def test_another_owners_red_inference_does_not_resolve_the_recipient():
    """Keep connection348's own uncertainty beside Cathy's different knowledge."""
    # Actual rank clues establish Bob's excluded threes. Cathy sees Donald R2
    # and can infer her R1, while Donald cannot see that own physical R2 fact.
    game, history = _recipient_boundary(red_two=True, known_bob=True)
    actual = _snapshot(game, history)
    cathy, donald = actual["hands"][2]["cards"][3], actual["hands"][3]["cards"][3]
    assert cathy["card_id"] == 11
    assert cathy["meanings"]["finesse"] == ["R1"]
    assert donald["card_id"] == 15
    assert donald["meanings"]["play"] == ["R1", "R2"]
    assert donald["meanings"]["finesse"] == []
    assert donald["ready"] == {"play": [], "prompt": [], "finesse": []}
    assert donald["conditions"] == []


@pytest.mark.jax
def test_public_rank_two_removes_only_the_recipients_unsupported_red_one():
    """Keep connection375's literal restriction without a recipient blind duty."""
    # Bob's real rank-two clue narrows original15 before Cathy can respond.
    # Cathy's original11 still supplies the predecessor rather than moving its role.
    game, history = _recipient_boundary(red_two=True, known_bob=True)
    before = _snapshot(game, history)
    assert before["hands"][3]["cards"][3]["meanings"]["play"] == ["R1", "R2"]
    assert before["hands"][3]["cards"][3]["conditions"] == []
    _advance(game, history, 29)
    after = _snapshot(game, history)
    focus, supplier = after["hands"][3]["cards"][3], after["hands"][2]["cards"][3]
    assert focus["card_id"] == 15
    assert focus["meanings"]["play"] == ["R2"]
    assert focus["meanings"]["finesse"] == []
    assert focus["conditions"] == []
    assert supplier["card_id"] == 11
    assert supplier["meanings"]["finesse"] == ["R1"]
    assert int(game.authority.ranks_revealed[0, 3, 3, 1]) == 1
