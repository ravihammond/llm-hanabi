"""Prefer an older clued Prompt to a fresh blind copy of the same connector."""

import pytest

from rl.conventions.h_group import action_diagnostics, hsm_types
from tests.src.rl.conventions.h_group import clue_rule_test_support, scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import original_stage


def _original_marked_red_supplier_boundary():
    """Earn one older literal Red card before drawing its fresh blind R1 rival.

    Returns:
        Genuine Alice boundary, rejected initial clue and its actual focus facts.
    """
    # Bob's unmarked Y2 Chop is outside the first Red clue. Its newest R3
    # therefore receives the unsupported focus, leaving old R1 only literal Red.
    scenario = scenario_support.Scenario(
        3, {0: (6, 11, 16, 21, 7), 1: (6, 0, 12, 17, 2),
            2: (1, 9, 13, 18, 22)}, draws=(0,))
    _, first = clue_rule_test_support.inspect_clue(scenario, 10)
    rejected = scenario.advance(10)
    assert rejected.capacity_overflow.tolist() == rejected.unresolved.tolist() == [False]

    # Bob removes the unrelated R3 and really draws the new R1. Cathy's Rank3
    # clue to Alice rotates the turn without touching either original Bob card.
    for action in (4, 22):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == update.unresolved.tolist() == [False]
    assert int(scenario.authority.turn[0]) == 3
    assert int(scenario.authority.cur_player_idx[0].argmax()) == 0
    assert int(scenario.authority.info_tokens[0].sum()) == 7
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[0] * 5]
    bob = scenario.authority.player_hands[0, 1].reshape(5, 25)
    assert bob.argmax(axis=-1).tolist() == [6, 0, 12, 17, 0]
    return scenario, rejected, first


@pytest.mark.jax
def test_older_red_prompt_precedes_a_new_unmarked_red_one():
    """Use Bob's genuinely marked R1 without instructing his fresh R1 instead."""
    # Source finesse_responses21 supplies an old literal Red card. This public
    # analogue earns that literal through a rejected off-Chop R3 focus first.
    scenario, rejected, first = _original_marked_red_supplier_boundary()
    assert rejected.follows.tolist() == [False]
    assert rejected.violations.tolist() == [True]
    assert first.focus_card_ids.tolist() == [[9]]
    state = scenario.state
    assert not bool(state.clues.accepted.any())
    assert state.hand_card_ids[0, 1].tolist() == [5, 6, 7, 8, 15]
    assert int(state.revealed_identities[0, 9]) == 2
    assert int(state.literal_masks[0, 6]) == 31
    assert bool(state.literal_positive[0, 6])
    assert not bool(state.ready.good_touch_masks[0, :, 1, 1].any())
    assert not bool(state.ready.role_masks[0, :, 1, 1].any())
    assert int(state.literal_masks[0, 15]) == hsm_types.FULL_IDENTITY_MASK
    assert not bool(state.literal_positive[0, 15])

    # The older supplier occupies slot1 after this incidental setup; stableID6
    # still precedes freshID15 in slot4, preserving the original priority law.
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 15)
    assert diagnostic.focus_card_ids.tolist() == [[10]]
    for name, expected in (("prompt_route", True), ("finesse_route", False)):
        column = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., column].tolist() == [expected]
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert verdict.capacity_overflow.tolist() == verdict.unresolved.tolist() == [False]

    # Actual admission must keep its preview and original Prompt membership.
    selected = scenario.advance(15)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    stage = original_stage(scenario.state, 0, 10, 1, 0)
    assert stage["role"] == 2
    assert stage["candidates"] == (6,)
    assert stage["done"] is False
