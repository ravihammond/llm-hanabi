"""Keep simultaneous immediate Play and distinct recipient Save classes."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import action_diagnostics, hsm_types
from tests.src.rl.conventions.h_group import (
    clue_rule_test_support, recipient_meaning_test_support, scenario_support)


def _five_boundary():
    """Build two four-high stacks through successful original-card plays.

    Returns:
        Genuine Alice boundary with Bob's original Y5 still unmarked Chop.
    """
    # Save-class admission and color-eligibility controls share the same actual
    # history. Keep its physical arrangement and assertions in one factory.
    return recipient_meaning_test_support.ready_fives_boundary()


@pytest.mark.jax
def test_five_save_retains_distinct_immediate_play_after_selected_advancement():
    """Retain ready Y5/G5 Plays alongside future R5/W5/B5 Saves."""
    # This fixture requires both admission and retained note identities,
    # rather than merely the displayed Save flag from a supplied source record.
    scenario = _five_boundary()
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 24)
    for name in ("play_meaning", "five_save_meaning"):
        index = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., index].tolist() == [True]
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]
    assert diagnostic.meaning_identities[0, 0].tolist() == 16896
    assert diagnostic.meaning_identities[0, 2].tolist() == 17301520

    # The real selected clue carries its returned state into Bob's actual turn.
    # Inspection then reads both categories from that state without an actor edit.
    selected = scenario.advance(24)
    assert selected.follows.tolist() == [True]
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    focus = scenario.inspect_cards().card_note_masks[0, 1, 0]
    assert int(focus[hsm_types.CardNoteKind.PLAY]) == 16896
    assert int(focus[hsm_types.CardNoteKind.FIVE_SAVE]) == 17301520


def _critical_boundary(color):
    """Make R4 critical through its real discard beside a ready original focus.

    Args:
        color: Red color clue control rather than the rank-four control.

    Returns:
        Genuine Alice boundary with the source's exact hand and public counts.
    """
    # The color case plays R1 before discarding R4. The rank case instead
    # builds Yellow and Green to rank3, then discards that same Red rank4.
    hands = {0: (0, 3, 0, 4, 10), 1: (1, 7, 12, 17, 22),
             2: (6, 11, 16, 21, 24)}
    draws, history = (15, 20), (5, 29, 24, 0, 29, 24)
    if not color:
        hands = {0: (5, 10, 3, 0, 4), 1: (6, 11, 8, 7, 12),
                 2: (7, 12, 6, 11, 16)}
        draws = (10, 17, 21, 15, 22, 24, 20)
        # Spend tokens before building the stacks: Cathy learns her Threes,
        # then both leave through real plays. After R4 departs, Rank1 fillers
        # touch only immediate or trash identities, without requesting Fours.
        history = (27, 29, 24) + (5,) * 6 + (0, 25, 20)
    scenario = scenario_support.Scenario(3, hands, draws=draws)
    for action in history:
        setup = scenario.advance(action)
        assert setup.capacity_overflow.tolist() == [False]
        assert setup.unresolved.tolist() == [False]

    # The real plays and discard establish each public prerequisite. Setup
    # clues leave Bob's surviving original focus unmarked in both cases.
    board = [1, 0, 0, 0, 0] if color else [0, 3, 3, 0, 0]
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [board]
    assert int(scenario.authority.discard_pile.sum(axis=1)[0, 0, 3]) == 1
    expected = [[0, 4, 10, 15, 20],
                [1 if color else 8, 7, 12, 17, 22], [6, 11, 16, 21, 24]]
    physical = scenario.authority.player_hands[0].reshape((3, 5, 25))
    assert jnp.argmax(physical, axis=-1).tolist() == expected
    focus = 5 if color else 7
    assert int(scenario.state.hand_card_ids[0, 1, 0]) == focus
    assert not bool(scenario.state.literal_positive[0, focus])
    return scenario


@pytest.mark.jax
@pytest.mark.parametrize(
    ("color", "action", "play_word"), ((False, 23, 8448), (True, 10, 2)),
    ids=("critical_rank", "critical_color"))
def test_critical_save_retains_distinct_immediate_play_after_selected_advancement(
        color, action, play_word):
    """Keep a critical R4 Save separate from genuinely immediate Plays.

    Args:
        color: Original Red versus rank-four clue geometry.
        action: Genuine selected clue action at the restored Alice boundary.
        play_word: Independently worked Y4/G4 or R2 immediate Play identities.
    """
    # This fixture uses an actual discarded R4 to
    # establish criticality, not a patched count or imagined physical authority.
    scenario = _critical_boundary(color)
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, action)
    for name in ("play_meaning", "critical_save_meaning"):
        index = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., index].tolist() == [True]
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]
    assert diagnostic.meaning_identities[0, 0].tolist() == play_word
    assert diagnostic.meaning_identities[0, 4].tolist() == 8

    # Bob's actual next-turn inspection must carry both original categories.
    selected = scenario.advance(action)
    assert selected.follows.tolist() == [True]
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    focus = scenario.inspect_cards().card_note_masks[0, 1, 0]
    assert int(focus[hsm_types.CardNoteKind.PLAY]) == play_word
    assert int(focus[hsm_types.CardNoteKind.CRITICAL_SAVE]) == 8
