"""Use receiver beliefs for ordinary plays without changing physical knowledge."""

import pytest

from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    catalogue_for,
    inspect_scenario_report,
)


@pytest.mark.jax
def test_side_belief_permits_a_play_without_removing_grounded_trash():
    """Let Bob interpret his saved side as B3 while B1 remains physically possible."""
    # A discarded B4 makes the other B4 critical. Its necessary blue Save
    # also touches Bob's B1 without promising that the side is physically useful.
    game = scenario_support.Scenario(
        2, {0: (20, 21, 21, 23, 24), 1: (23, 20, 1, 6, 11)},
        draws=(16, 7, 0, 12))
    actions = (5, 13, 2, 13, 14, 2, 5)
    for action in actions:
        update = game.advance(action)
        assert update.unresolved.tolist() == [False]
        assert update.capacity_overflow.tolist() == [False]

    # Public B2 now makes the retained B3 interpretation playable. The actual
    # B1 remains Grounded, so that interpretation is no physical identification.
    report = inspect_scenario_report(game, actions, catalogue_for(2))
    snapshot = report.snapshot
    bob = next(hand for hand in snapshot["hands"] if hand["seat"] == 1)
    side = bob["cards"][1]
    assert side["card_id"] == 6
    assert side["physical_identity"] == "B1"
    assert "B1" in side["grounded"]
    assert side["meanings"]["good_touch"] == ["B3"]
    assert side["note_identities"] == ["B3"]

    # Known playable includes the owner's convention belief. The separate
    # Good Touch reason explains that judgment despite its physical ambiguity.
    play = next(row for row in snapshot["actions"] if row["action_id"] == 6)
    assert play["legal"] and play["follows"] and not play["violations"]
    assert play["good_touch_playable"] is True
    assert play["known_playable"] is True
    assert play["rules"]["finesse_response"]["follows"] is False

    # The genuine reveal can disprove that belief without changing the frozen
    # convention verdict or inventing a successful physical Blue3 play.
    lives = int(game.authority.life_tokens.sum())
    selected = game.advance(6)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert int(game.state.revealed_identities[0, 6]) == 20
    assert int(game.authority.fireworks[0, 4].sum()) == 2
    assert int(game.authority.life_tokens.sum()) == lives - 1
