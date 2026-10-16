"""Expose impossible literal inputs without inventing trusted action evidence."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.src.rl.conventions.h_group.matching_test_support import (
    _impossible_original_literal_frame,
)


@pytest.mark.jax
def test_impossible_original_literals_withhold_trust_until_public_reveal():
    """Keep collective failure neutral, then recover from authoritative removal."""
    # Source pruning122's local non-singleton inputs can still be collectively
    # impossible. The public HSM must expose failure rather than invent a move.
    game = _impossible_original_literal_frame()
    assert game.state.literal_masks[0, :5].tolist() == [3, 3, 3, 8, 16]
    assert game.state.unresolved.tolist() == [True]
    assert game.state.ready.support_masks[0, 0, 0].tolist() == [0] * 5
    original = [np.asarray(leaf).copy() for leaf in jax.tree.leaves(game.state)]
    answer = game.operations.evaluate(
        game.state, game.authority, jnp.asarray([[7, 7]], jnp.int32),
        jnp.asarray([[True, False]]))
    assert answer.follows.tolist() == answer.violations.tolist() == [[False, False]]
    assert answer.unresolved.tolist() == [[True, False]]
    assert answer.capacity_overflow.tolist() == [[False, False]]
    for before, after in zip(original, jax.tree.leaves(game.state), strict=True):
        np.testing.assert_array_equal(before, after)

    # Revealing that original Y1 removes the corrupt third premise. Its actual
    # public success can repair the next boundary without trusting the action.
    selected = game.advance(7)
    assert selected.follows.tolist() == selected.violations.tolist() == [False]
    assert selected.unresolved.tolist() == [True]
    assert selected.capacity_overflow.tolist() == [False]
    assert int(game.state.revealed_identities[0, 2]) == 5
    assert game.state.hand_card_ids[0, 0].tolist() == [0, 1, 3, 4, 10]
    assert game.state.unresolved.tolist() == [False]
    assert not bool(jnp.any(game.state.clues.accepted))
    assert not bool(jnp.any(game.state.ready.role_masks))


@pytest.mark.jax
def test_empty_actor_context_cannot_admit_a_trusted_clue():
    """Preserve literal clue learning while a collective actor context fails."""
    # Action-decisions81 must not turn an empty actor context into a vacuous
    # permission. Reuse the actual failed producer, rather than supplying a
    # false classification flag or a fabricated interpretation table.
    game = _impossible_original_literal_frame()
    assert game.state.unresolved.tolist() == [True]
    original = [np.asarray(leaf).copy() for leaf in jax.tree.leaves(game.state)]
    answer = game.operations.evaluate(
        game.state, game.authority, jnp.asarray([[10, 10]], jnp.int32),
        jnp.asarray([[True, False]]))
    assert answer.follows.tolist() == answer.violations.tolist() == [[False, False]]
    assert answer.unresolved.tolist() == [[True, False]]
    assert answer.capacity_overflow.tolist() == [[False, False]]
    for before, after in zip(original, jax.tree.leaves(game.state), strict=True):
        np.testing.assert_array_equal(before, after)

    # The legal Red clue still occurs publicly, without storing a trusted
    # interpretation, useful touch or response from the failed original scope.
    selected = game.advance(10)
    assert selected.follows.tolist() == selected.violations.tolist() == [False]
    assert selected.unresolved.tolist() == [True]
    assert selected.capacity_overflow.tolist() == [False]
    assert int(game.authority.turn[0]) == 1
    assert game.state.literal_masks[0, 5:8].tolist() == [31, 31, 31]
    assert not bool(jnp.any(game.state.clues.accepted))
    assert not bool(jnp.any(game.state.ready.good_touch_masks))
    assert not bool(jnp.any(game.state.ready.role_masks))
    assert not bool(jnp.any(game.state.ready.ready_masks))
