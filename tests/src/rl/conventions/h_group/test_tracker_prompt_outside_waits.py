# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve original Prompt readings while another colour's plays wait."""

import pytest

from tests.src.rl.conventions.h_group.scenario_support import Scenario
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    assert_runtime_complete,
    catalogue_for,
    inspect_scenario_report,
    runtime_for,
)


SEED_THREE_PREFIX = (
    43, 29, 12, 5, 4, 47, 0, 2, 29, 4, 0, 0, 2, 17, 21, 13, 7, 7,
    40, 5, 8, 13, 26, 11, 2, 47, 4, 6, 4, 5, 2, 19, 2, 35, 7, 3,
    2, 4, 19, 47,
)


@pytest.mark.jax
def test_seed_three_keeps_prompt_ambiguity_until_later_yellow_evidence():
    """Preserve both Threes until the later Yellow clue establishes Y3."""
    # Replay the actual public history once. Every belief and verdict comes
    # from the production snapshot, without supplied records or expected masks.
    runtime = runtime_for(5)
    runtime.reset(3)
    snapshots = {}
    for boundary, action in enumerate(SEED_THREE_PREFIX, start=1):
        runtime.advance(action)
        assert_runtime_complete(runtime)
        if boundary in (34, 35, 40):
            snapshots[boundary] = runtime.inspect().snapshot

    # Emily already knows her own Y1 is playable. Its real play cannot erase
    # Alice's alternative Green explanation or finish the still-missing G2.
    emily = snapshots[34]["hands"][4]["cards"][3]
    assert emily["card_id"] == 35
    assert emily["meanings"]["good_touch"] == ["Y1"]
    assert emily["ready"]["play"] == ["Y1"]
    for boundary, observer, meanings in (
        (34, 4, ["Y3", "G3"]), (35, 0, ["Y3", "G3"]), (40, 0, ["Y3"]),
    ):
        snapshot = snapshots[boundary]
        assert snapshot["boundary"] == boundary
        assert snapshot["observer_seat"] == observer
        focus = snapshot["hands"][0]["cards"][2]
        assert focus["card_id"] == 25
        assert focus["grounded"] == ["Y3", "G3"]
        assert focus["meanings"]["good_touch"] == meanings
        assert focus["meanings"]["play"] == meanings
        assert focus["note_identities"] == meanings
        assert focus["ready"]["play"] == []

    # Both Threes initially wait. The later Yellow Four clue establishes Y3,
    # which still needs Y2, so neither of these boundaries permits the play.
    for boundary in (35, 40):
        snapshot = snapshots[boundary]
        action = next(row for row in snapshot["actions"] if row["action_id"] == 6)
        assert snapshot["required_finesse_cards"] == []
        assert action["legal"] is True
        assert action["follows"] is False
        assert action["violations"] is True
        assert action["rules"]["play_response"] == {
            "follows": False, "violations": True,
        }


@pytest.mark.jax
def test_seed_three_without_later_yellow_clue_allows_the_ambiguous_three():
    """Allow the ready Green explanation while Yellow still waits for a Prompt."""
    # Keep the real history through Cathy's G2. Donald then discards instead of
    # giving the Yellow clue, so no later evidence resolves Alice's ambiguity.
    runtime = runtime_for(5)
    runtime.reset(3)
    for action in (*SEED_THREE_PREFIX[:38], 0, 47):
        runtime.advance(action)
        assert_runtime_complete(runtime)
    snapshot = runtime.inspect().snapshot
    assert snapshot["boundary"] == 40
    assert snapshot["observer_seat"] == 0
    focus = snapshot["hands"][0]["cards"][2]
    assert focus["card_id"] == 25
    assert focus["physical_identity"] == "Y3"
    assert focus["grounded"] == ["Y3", "G3"]
    assert focus["meanings"]["good_touch"] == ["Y3", "G3"]
    assert focus["meanings"]["play"] == ["Y3", "G3"]
    assert focus["note_identities"] == ["Y3", "G3"]
    assert focus["ready"]["play"] == ["G3"]

    # Permission keeps both identities, even though the physical Yellow Three
    # would misplay. The canonical action and its shared reason must agree.
    action = next(row for row in snapshot["actions"] if row["action_id"] == 6)
    assert snapshot["required_finesse_cards"] == []
    assert action["legal"] is True
    assert action["follows"] is True
    assert action["violations"] is False
    assert action["rules"]["play_response"] == {
        "follows": True, "violations": False,
    }

    # Actually selecting the permitted gamble must use the same frozen verdict.
    # The public misplay then reveals Y3 and removes that original focus normally.
    assert runtime.advance(6) == {"follows": True, "violations": False}
    assert_runtime_complete(runtime)
    after = runtime.inspect().snapshot
    assert after["board"]["life_tokens"] == snapshot["board"]["life_tokens"] - 1
    assert after["board"]["score"] == snapshot["board"]["score"]
    assert all(card["card_id"] != 25 for card in after["hands"][0]["cards"])


def _delayed_yellow_scenario():
    """Establish the Yellow dependencies through real clues and public plays.

    Returns:
        The genuine scenario and its nine completed public actions.
    """
    # Public plays build Green Two. Real clues identify Bob's Y1 and Emily's
    # delayed Y2; discarding one B3 preserves Cathy's independent Save reading.
    game = Scenario(5, {
        0: (10, 1, 13, 15),
        1: (11, 5, 4, 19),
        2: (12, 7, 23, 16),
        3: (22, 0, 15, 20),
        4: (18, 6, 14, 24),
    }, draws=(2, 3, 13, 1, 2, 17))
    history = [4, 4, 43, 0, 40, 44, 1, 24, 9]
    for action in history:
        game.advance(action)
        assert_runtime_complete(game)
    return game, history


@pytest.mark.jax
def test_delayed_yellow_two_wait_loses_its_original_yellow_one_dependency():
    """Withdraw the borrowed Yellow wait when its original known One leaves."""
    # The setup produces the old ordinary Play before the incoming Four clue.
    game, history = _delayed_yellow_scenario()
    before = inspect_scenario_report(game, history, catalogue_for(5)).snapshot
    supplier = before["hands"][4]["cards"][1]
    assert supplier["card_id"] == 17
    assert supplier["grounded"] == ["Y2"]
    assert supplier["meanings"]["play"] == ["Y2"]
    assert supplier["ready"]["play"] == []
    assert before["board"]["fireworks"]["Y"] == 0
    assert "B3" in before["hands"][2]["cards"][0]["meanings"]["critical_save"]

    # Emily's Four clue needs Cathy's G3, behind her newer possible Y3. That
    # incidental Yellow play can wait for the independently established Y2.
    game.advance(31)
    history.append(31)
    assert_runtime_complete(game)
    waiting = inspect_scenario_report(game, history, catalogue_for(5)).snapshot
    focus = waiting["hands"][0]["cards"][1]
    assert focus["card_id"] == 2
    assert "G4" in focus["meanings"]["play"]
    assert focus["ready"]["play"] == []
    assert "G3" in waiting["hands"][2]["cards"][1]["meanings"]["prompt"]

    # Alice passes her focus, then Bob discards the original Y1. Yellow has
    # not advanced: the lost dependency must withdraw G4 without forcing G3
    # onto Cathy's still-ambiguous newer card.
    for action in (0, 0):
        game.advance(action)
        history.append(action)
        assert_runtime_complete(game)
    after = inspect_scenario_report(game, history, catalogue_for(5)).snapshot
    assert after["board"]["fireworks"]["Y"] == 0
    assert "Y2" not in after["hands"][4]["cards"][1]["meanings"]["play"]
    focus = after["hands"][0]["cards"][0]
    assert focus["card_id"] == 2
    assert "G4" not in focus["meanings"]["play"]
    assert "Y3" in after["hands"][2]["cards"][1]["meanings"]["good_touch"]


@pytest.mark.jax
def test_matching_green_three_ends_the_incidental_yellow_wait():
    """Release Green Four when its matching Three plays before Yellow advances."""
    # Admit the same Four while its original Prompt still borrows the old Y2.
    game, history = _delayed_yellow_scenario()
    game.advance(31)
    history.append(31)
    assert_runtime_complete(game)
    before = inspect_scenario_report(game, history, catalogue_for(5)).snapshot
    assert "G4" in before["hands"][0]["cards"][1]["meanings"]["play"]
    assert before["hands"][0]["cards"][1]["ready"]["play"] == []

    # Alice discards her chop. Bob identifies Cathy's G3 with Green, and she
    # plays it directly, leaving both outside Yellow prerequisites unplayed.
    for action in (0, 10, 4):
        game.advance(action)
        history.append(action)
        assert_runtime_complete(game)
    after = inspect_scenario_report(game, history, catalogue_for(5)).snapshot
    assert after["boundary"] == 13
    assert after["board"]["fireworks"]["G"] == 3
    assert after["board"]["fireworks"]["Y"] == 0
    supplier = after["hands"][4]["cards"][1]
    assert supplier["card_id"] == 17
    assert supplier["meanings"]["play"] == ["Y2"]
    assert supplier["ready"]["play"] == []

    # The completed Green requirement releases G4 without declaring the
    # incidental Yellow Three playable or eliminating its possible identity.
    focus = after["hands"][0]["cards"][0]
    assert focus["card_id"] == 2
    assert focus["ready"]["play"] == ["G4"]
    incidental = after["hands"][2]["cards"][0]
    assert incidental["card_id"] == 9
    assert incidental["physical_identity"] == "Y3"
    assert "Y3" in incidental["meanings"]["good_touch"]
    assert incidental["ready"]["play"] == []
