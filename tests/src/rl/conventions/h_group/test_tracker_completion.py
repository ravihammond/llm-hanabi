"""Keep a unique useful focus and complete original supplier chains distinct."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import action_diagnostics
from tests.src.rl.conventions.h_group import (
    clue_rule_test_support, completion_test_support, scenario_support)


def _duplicate_green_boundary():
    """Build the original single-useful G2 clue through real colored plays.

    Returns:
        Genuine Alice boundary with two original unmarked G2 recipient cards.
    """
    # The tested no-argument history and all original expectations stay the
    # same; the shared factory also serves the independent Chop-pair control.
    return completion_test_support.duplicate_twos_boundary()


@pytest.mark.jax
def test_duplicate_green_twos_reserve_only_the_focused_copy():
    """Permit the useful G2 focus and side discard, rejecting the side play."""
    # Source single_useful295's two actual G2 cards remain independent original
    # records. The clue's focus is the newer touched card, not the older side.
    scenario = _duplicate_green_boundary()
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 16)
    assert diagnostic.focus_card_ids.tolist() == [[13]]
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    selected = scenario.advance(16)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    response = scenario.evaluate((7, 6, 1))
    assert response.follows.tolist() == [[True, False, True]]
    assert response.violations.tolist() == [[False, True, False]]
    assert response.capacity_overflow.tolist() == [[False] * 3]
    assert response.unresolved.tolist() == [[False] * 3]


def _blue_completion_boundary(missing):
    """Establish Blue3 and real negative-Four information on original B5.

    Args:
        missing: Bob's newest original card is played B3 rather than needed B4.

    Returns:
        Genuine Alice boundary with original Cathy B5 off her unmarked R3 Chop.
    """
    # Alpha's actual B1/B2/B3 plays restore the source's final hand. Clues target
    # Alpha so they do not accidentally protect Cathy's R3 Chop or Bob's donor.
    scenario = scenario_support.Scenario(
        3, {0: (20, 21, 22, 0, 5), 1: (1, 7, 11, 16, 22 if missing else 23),
            2: (2, 17, 20, 24, 23)}, draws=(10, 15, 6, 12))
    for turn, action in enumerate((5, 25, 20, 5, 25, 20, 5, 25, 20, 28, 25, 4)):
        setup = scenario.advance(action)
        assert setup.capacity_overflow.tolist() == [False]
        assert setup.unresolved.tolist() == [False]
        if turn == 9:
            assert setup.follows.tolist() == [True]
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[0, 0, 0, 0, 3]]
    hands = scenario.authority.player_hands[0].reshape((3, 5, 25))
    assert jnp.argmax(hands, axis=-1).tolist() == [
        [0, 5, 10, 15, 6], [1, 7, 11, 16, 22 if missing else 23],
        [2, 17, 20, 24, 12]]
    assert scenario.state.hand_card_ids[0, 2, 3].item() == 13
    assert not bool(scenario.state.literal_positive[0, 10])
    assert not bool(scenario.state.literal_positive[0, 9])
    assert int(scenario.state.literal_masks[0, 13]) & (1 << 24)
    assert not int(scenario.state.literal_masks[0, 13]) & (1 << 23)
    return scenario


@pytest.mark.jax
@pytest.mark.parametrize("missing", (False, True), ids=("complete", "missing-b4"))
def test_blue_completion_requires_the_original_missing_rank(missing):
    """Waive the B1 side only for the independently supplied B4-to-B5 chain.

    Args:
        missing: Original negative control leaves no player capable of B4.
    """
    # Sources single_useful624/758 share the same real off-Chop B5. Seeing B5
    # alone cannot supply B4, nor permit its original trash B1 side touch.
    scenario = _blue_completion_boundary(missing)
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 19)
    expected = {"finesse_route": not missing, "good_touch": not missing,
                "save_principle": False}
    for name, value in expected.items():
        column = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., column].tolist() == [value]
    assert diagnostic.focus_card_ids.tolist() == [[13]]
    assert int(diagnostic.meaning_identities[0, 1]) == (0 if missing else 1 << 24)
    if not missing:
        for name in ("focus_good_touch", "minimum_value"):
            column = action_diagnostics.ACTION_FACT_NAMES.index(name)
            assert diagnostic.facts[..., column].tolist() == [True]
    assert verdict.follows.tolist() == [not missing]
    assert verdict.violations.tolist() == [missing]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]


@pytest.mark.jax
def test_complete_blue_stack_uses_an_original_clued_prompt():
    """Cover all useful Blue ranks through the original B4 Prompt, not a Save."""
    # Source single_useful693[prompt,False] uses actual prior Blue knowledge
    # while keeping the off-Chop B5 focus and its original Trash B1 side.
    scenario = completion_test_support.supported_blue_boundary("prompt", False)
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 19)
    expected = {"good_touch": True, "focus_good_touch": True,
                "save_principle": False, "finesse_route": False,
                "prompt_route": True, "direct_route": False,
                "minimum_value": True}
    for name, value in expected.items():
        column = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., column].tolist() == [value]
    assert diagnostic.focus_card_ids.tolist() == [[13]]
    assert int(diagnostic.meaning_identities[0, 1]) == 1 << 24
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]


@pytest.mark.jax
@pytest.mark.parametrize(
    "connection_kind, blocked", (("established", False), ("finesse", True),
                                 ("prompt", True), ("established", True)),
    ids=("established-full", "finesse-last-rank", "prompt-last-rank",
         "established-last-rank"))
def test_completion_uses_supported_connections_and_remaining_useful_ranks(connection_kind, blocked):
    """Keep every remaining original completion mode and blocked-rank control.

    Args:
        connection_kind: Original established Play, Prompt or new Finesse supplier.
        blocked: Whether discarded B4 copies make B3 the final useful Blue rank.
    """
    # The already verified Prompt/full is kept as its unchanged node.
    # These four controls complete the original five-case parameter matrix.
    scenario = completion_test_support.supported_blue_boundary(connection_kind, blocked)
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 19)
    expected = {"good_touch": True, "focus_good_touch": True, "save_principle": False,
                "finesse_route": connection_kind == "finesse",
                "prompt_route": connection_kind == "prompt",
                "direct_route": connection_kind == "established"}
    for name, value in expected.items():
        column = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., column].tolist() == [value]
    assert diagnostic.focus_card_ids.tolist() == [[13]]
    assert int(diagnostic.meaning_identities[0, 1]) == 1 << (22 if blocked else 24)
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]


@pytest.mark.jax
def test_incomplete_stack_cannot_borrow_only_the_side_negative_five_clue():
    """Reject B4 completion while the new focus can still be the useful B5."""
    # This fixture supplies negative-Five on its side only. A real earlier clue
    # produces that information; replacement focus15 receives no inherited mask.
    scenario = completion_test_support.incomplete_blue_boundary()
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 19)
    expected = {"focus_good_touch": True, "save_principle": False, "good_touch": False}
    for name, value in expected.items():
        column = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., column].tolist() == [value]
    assert diagnostic.focus_card_ids.tolist() == [[15]]
    assert verdict.follows.tolist() == [False]
    assert verdict.violations.tolist() == [True]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]
