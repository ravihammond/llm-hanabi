"""Exclude genuinely absent originals from ordinary support and membership."""

import jax
import numpy as np
import pytest

from rl.conventions.h_group import literal, provenance
from tests.src.rl.conventions.h_group import shrinking_hand_test_support


_prepare_literal = jax.jit(literal.prepare)


def _shrinking_boundary(players):
    """Remove one actual original after the fixed deck is exhausted.

    Args:
        players: Two or four physical players for the original hand-width matrix.

    Returns:
        Actual next game, unchanged previous tracker and departing original owner.
    """
    # Both producers carry every genuine selected-update result. Their acting
    # owners still have a full original hand immediately before this removal.
    if players == 2:
        game = shrinking_hand_test_support.exhausted_two_player_game()
        owner = 0
    else:
        game = shrinking_hand_test_support.exhausted_four_player_game()
        owner = 1
    before = game.state
    shrinking_hand_test_support.advance_complete(game, (0,))
    return game, before, owner


@pytest.mark.jax
@pytest.mark.parametrize("players", (2, 4), ids=("five-slots", "four-slots"))
def test_real_no_draw_removal_excludes_absent_support_and_membership(players):
    """Keep both source hand widths after a genuine final-deck removal.

    Args:
        players: Two or four actual players, giving five or four hand slots.
    """
    # Occurrence-counters288 gave an absent position a nonempty stored word.
    # Actual deck exhaustion now creates that absence; no hand or after-state
    # is edited to manufacture it, and every surviving original stays in order.
    game, before, owner = _shrinking_boundary(players)
    old_ids = np.asarray(before.hand_card_ids[0, owner])
    current = np.asarray(game.state.hand_card_ids[0, owner])
    assert (old_ids >= 0).all()
    np.testing.assert_array_equal(current, (*old_ids[1:], -1))
    assert int(game.authority.num_cards_dealt[0]) == 50
    assert not np.asarray(game.authority.player_hands[0, owner, -1]).any()
    assert int(game.state.revealed_identities[0, old_ids[0]]) >= 0

    # A clipped absent lookup would still find real literal information. Both
    # prepared physical support and the returned public facts must exclude it
    # for every observer, while occupied neighboring originals remain possible.
    assert int(game.state.literal_masks[0, 0]) != 0
    physical = _prepare_literal(
        game.authority, game.state.hand_card_ids, game.state.literal_masks)
    assert np.asarray(physical.feasible).all()
    occupied = np.asarray(game.state.hand_card_ids[0]) >= 0
    for masks in (physical.grounded_masks, game.state.ready.grounded_masks,
                  game.state.ready.support_masks):
        assert (np.asarray(masks[0])[:, ~occupied] == 0).all()
        assert (np.asarray(masks[0])[:, occupied] != 0).all()
    assert physical.observer_masks[0, owner, :, -1].tolist() == [0] * players

    # Original membership moves with surviving cards. The newly empty position
    # names neither an earlier original nor a replacement card in either word.
    old_bits = provenance.card_bits(before.hand_card_ids[0, owner])
    current_bits = provenance.card_bits(game.state.hand_card_ids[0, owner])
    assert np.asarray(old_bits).any(axis=-1).all()
    np.testing.assert_array_equal(current_bits[:-1], old_bits[1:])
    assert current_bits[-1].tolist() == [0, 0]
    assert game.state.capacity_overflow.tolist() == [False]
    assert game.state.unresolved.tolist() == [False]
