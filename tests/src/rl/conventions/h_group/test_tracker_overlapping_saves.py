"""Preserve uncertain Saves beside ordinary Plays without early readiness."""

import copy

import jax
import numpy as np
import pytest

from tests.src.rl.conventions.h_group import (
    assertion_support, clue_rule_test_support, recipient_meaning_test_support,
)


def _recipient_save_boundary(save_class):
    """Teach the recipient's lower card through the shared real public history.

    Args:
        save_class: Five or Critical protection beside the lower-rank supplier.

    Returns:
        Actual returned Alice boundary with Bob's original focus still unmarked.
    """
    # The same public producer backs the existing giver-uncertainty controls.
    # Only its dealt replacements and final genuine recipient clue differ.
    return recipient_meaning_test_support.established_save_boundary(
        save_class, giver_owned=False)


@pytest.fixture(scope="module", params=("five", "critical"))
def recipient_save_boundary(request):
    """Share each real lower-rank teaching history across observer controls.

    Args:
        request: Original Five or Critical protection class.

    Returns:
        Genuine Alice boundary beside Bob's already established lower supplier.
    """
    # Both sources keep the future protected focus untouched while public
    # plays earn the board and an actual rank clue teaches its lower supplier.
    game = _recipient_save_boundary(request.param)
    return game, request.param


@pytest.mark.jax
@pytest.mark.parametrize("observer", (0, 1, 2), ids=("giver", "recipient", "third"))
def test_delayed_plays_keep_saves_without_matching_supplier_proof(
        recipient_save_boundary, observer):
    """Resolve meaning precedence consistently in every original observer scope.

    Args:
        recipient_save_boundary: Genuine Five or Critical public-event history.
        observer: Original giver, recipient or third player's knowledge scope.
    """
    # Bob can play his lower card without knowing its colour. Another observer
    # seeing that colour cannot remove Bob's legitimate Save interpretation.
    game, save_class = recipient_save_boundary
    if save_class == "five":
        rank, supplier, focus, word = 4, 22, 19, 8650760
        ready, delayed, saved, category = 16896, 17301520, 17301520, 3
        board, meanings = [3, 4, 4, 3, 3], [16896, 17301520, 17301520, 0, 0]
    else:
        rank, supplier, focus, word = 2, 16, 8, 2162690
        ready, delayed, saved, category = 4224, 4325380, 4194308, 5
        board, meanings = [1, 2, 2, 1, 1], [4224, 4325380, 0, 0, 4194308]
    assert game.authority.fireworks.sum(-1).tolist() == [board]
    assertion_support.assert_card_facts(
        game.state, 1, supplier, positive=True, support=word,
        good_touch=word, play=word, ready_play=word)
    assert int(game.state.hand_card_ids[0, 1, 0]) == focus
    assert not bool(game.state.literal_positive[0, focus])
    before = [np.asarray(leaf).copy() for leaf in jax.tree.leaves(game.state)]
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, 20 + rank)
    assert diagnostic.focus_card_ids.tolist() == [[focus]]
    assert diagnostic.meaning_identities.tolist() == [meanings]
    for original, current in zip(before, jax.tree.leaves(game.state), strict=True):
        np.testing.assert_array_equal(original, current)

    # Advance an independent holder of the real returned arrays. Observer
    # controls inspect the same public actor instead of impersonating a seat.
    selected_game = copy.copy(game)
    selected = selected_game.advance(20 + rank)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name).tolist()
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    categories, readiness = recipient_meaning_test_support.recipient_categories(
        selected_game.state, selected_game.authority)
    assert int(categories[0, observer, 0, 0]) == ready | delayed
    assert int(categories[0, observer, 0, category]) == saved
    assert int(readiness[0, observer, 0, 0]) == ready
    _, slot = assertion_support.card_location(selected_game.state, supplier)
    assert categories[0, observer, slot, 1:3].tolist() == [0, 0]
