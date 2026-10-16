"""Keep independent named Saves without guessing an owned supplier's color."""

import jax
import numpy as np
import pytest

from rl.conventions.h_group import action_diagnostics
from tests.src.rl.conventions.h_group import (
    assertion_support, clue_rule_test_support, recipient_meaning_test_support,
)


def _giver_save_boundary(save_class):
    """Build complete public prerequisites beside a genuinely uncertain giver.

    Args:
        save_class: The original Two, Five or Critical Save control.

    Returns:
        Actual Alice boundary carrying all returned public-event tracker states.
    """
    # The shared producer keeps every original default deal, public action and
    # physical prerequisite assertion; recipient controls change ownership only.
    return recipient_meaning_test_support.established_save_boundary(save_class)


@pytest.mark.jax
@pytest.mark.parametrize(
    ("save_class", "action", "supplier", "focus", "own_word", "meanings", "board"),
    (("two", 21, 2, 5, 1081345, [2112, 0, 0, 2097154, 0], [0, 1, 1, 0, 0]),
     ("five", 24, 21, 19, 8650760, [16896, 0, 17301520, 0, 0], [3, 4, 4, 3, 3]),
     ("critical", 22, 4, 8, 2162690, [4224, 0, 0, 0, 4194308], [1, 2, 2, 1, 1])),
    ids=("two", "five", "critical"))
def test_independent_save_does_not_certify_an_uncertain_owned_supplier(
        save_class, action, supplier, focus, own_word, meanings, board):
    """Keep every immediate and named Save meaning without speculative delay.

    Args:
        save_class: Every original this fixture named protection class.
        action: Genuine Alice rank clue to Bob's original Red Chop.
        supplier: Alice's surviving original lower-rank supplier ID.
        focus: Bob's surviving original unmarked Red Chop ID.
        own_word: Independently worked ready Red/White/Blue supplier ambiguity.
        meanings: Exact immediate/delayed/Five/Two/Critical focus words.
        board: Actual required precursor heights from genuine successful plays.
    """
    # The full predecessor board matters: missing earlier ranks must not hide
    # a speculative final-stage giver connection behind an unrelated failure.
    game = _giver_save_boundary(save_class)
    assert game.authority.fireworks.sum(-1).tolist() == [board]
    assertion_support.assert_card_facts(
        game.state, 0, supplier, positive=True, support=own_word,
        good_touch=own_word, play=own_word, ready_play=own_word)
    assert int(game.state.hand_card_ids[0, 1, 0]) == focus
    assert not bool(game.state.literal_positive[0, focus])
    original = [np.asarray(leaf).copy() for leaf in jax.tree.leaves(game.state)]

    # The same owned card is ready in several colors. A protective Save must
    # not turn that uncertainty into an independent exact-color certificate.
    verdict, diagnostic = clue_rule_test_support.inspect_clue(game, action)
    assert diagnostic.focus_card_ids.tolist() == [[focus]]
    assert diagnostic.meaning_identities.tolist() == [meanings]
    protection = action_diagnostics.ACTION_FACT_NAMES.index("save_principle")
    assert diagnostic.facts[..., protection].tolist() == [True]
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert verdict.capacity_overflow.tolist() == verdict.unresolved.tolist() == [False]
    for before, after in zip(original, jax.tree.leaves(game.state), strict=True):
        np.testing.assert_array_equal(before, after)

    # Carry the real returned state; selected admission agrees with inspection
    # instead of constructing the next player's facts independently.
    selected = game.advance(action)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        np.testing.assert_array_equal(getattr(verdict, name), getattr(selected, name))
