"""Keep two unmarked physical copies after a discard that violates priority."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import authority, discard_rules, literal, matching
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import (
    discard_history_test_support, matching_oracle, retained_clue_test_support,
    scenario_support,
)


_TOPOLOGY = Topology.standard(2)
_LITERAL = jax.jit(literal.prepare)
_SUPPORT = jax.jit(matching.support)
_BLUE_TWO = 1 << 21


def _original_two_copy_boundary():
    """Earn the original Red2 board without ever marking Bob's two B2s.

    Returns:
        Genuine Alice boundary with the source's ordinary component premises.
    """
    # Alice's two real plays consume R1 and R2. Bob's intervening Rank1 clues
    # address Alice alone, so both original B2s remain completely unmarked.
    game = scenario_support.Scenario(2, {
        0: (0, 1, 1, 0, 7), 1: (21, 21, 10, 15, 20)}, draws=(12, 17, 0))
    for action, touched in ((5, None), (15, [-1, -1, 3, -1, -1]),
                            (5, None), (15, [-1, 3, -1, -1, -1])):
        if action == 15:
            clue = authority.decode_clue(game.state, game.authority,
                jnp.asarray([action], jnp.int32), jnp.asarray([True]), _TOPOLOGY)
            assert (int(clue.target[0]), int(clue.kind[0]), int(clue.value[0])) == (0, 1, 0)
            assert clue.touched_card_ids.tolist() == [touched]
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert game.authority.fireworks.sum(-1).tolist() == [[2, 0, 0, 0, 0]]
    assert game.authority.player_hands[0].reshape(2, 5, 25).argmax(-1).tolist() == [
        [1, 0, 7, 12, 17], [21, 21, 10, 15, 20]]
    assert game.state.hand_card_ids[0, 0].tolist() == [2, 3, 4, 10, 11]

    # The old fixture supplied these ordinary inputs directly. Only Alice's
    # literal words and rank marks are supplied here; no prepared answer is set.
    discard_history_test_support.set_literal_hand(
        game, 0, (2 | _BLUE_TWO, 1, 1 << 7, 1 << 12, 1 << 17), (0, 1))
    retained_clue_test_support.refresh(game)
    return game


def _assert_two_original_blue_twos_remain_possible(game):
    """Validate a single physical two-copy witness using current native facts.

    Args:
        game: Actual boundary before or after Alice's violating R1 discard.
    """
    # Bob's own faces never become his knowledge. His two originals stay fully
    # unclued, and fresh ordinary support still permits B2 on both positions.
    state = game.state
    assert state.hand_card_ids[0, 1].tolist() == [5, 6, 7, 8, 9]
    assert state.literal_masks[0, 5:10].tolist() == [(1 << 25) - 1] * 5
    assert not bool(state.literal_positive[0, 5:10].any())
    assert bool(game.authority.card_knowledge[0, 1].all())
    assert not bool(authority.literal_clued_slots(game.authority)[0, 1].any())
    ordinary = _LITERAL(game.authority, state.hand_card_ids, state.literal_masks)
    assert bool(ordinary.feasible.all())
    assert int(ordinary.capacities[0, 1, 1, 21]) == 2
    for field in ("grounded_masks", "support_masks"):
        words = getattr(state.ready, field)[0, 1, 1]
        assert ((words[:2] & _BLUE_TWO) != 0).tolist() == [True, True]
        np.testing.assert_array_equal(words, ordinary.grounded_masks[0, 1, 1])
    assert not bool(state.ready.role_masks[0, 1, 1, :2].any())
    assert not bool(state.ready.ready_masks[0, 1, 1, :2].any())

    # This is one concrete ordinary assignment, not an interpretation product.
    # All five words already belong to Bob's actual current support; the tiny
    # independent counter charges the two B2s against two physical copies.
    witness = (_BLUE_TWO, _BLUE_TWO, 1 << 10, 1 << 15, 1 << 20)
    current = state.ready.support_masks[0, 1, 1]
    assert (current & jnp.asarray(witness, jnp.uint32)).tolist() == list(witness)
    capacity = ordinary.capacities[0, 1, 1]
    expected = matching_oracle.support(witness, (True,) * 5, tuple(capacity.tolist()))
    supported, feasible = _SUPPORT(jnp.asarray(witness, jnp.uint32),
        jnp.ones(5, jnp.bool_), capacity)
    assert bool(feasible) is expected.feasible is True
    assert supported.tolist() == list(expected.masks) == list(witness)


@pytest.mark.jax
def test_original_invalid_later_trash_discard_keeps_two_unclued_blue_twos():
    """Freeze the priority violation without imposing an invented one-B2 cap."""
    # This fixture sees both B2 copies from Alice's seat. Her earlier ambiguous
    # R2/B2 is therefore ordinary Trash R2, ahead of her later known Trash R1.
    game = _original_two_copy_boundary()
    original, before = game.state, game.authority
    _assert_two_original_blue_twos_remain_possible(game)
    assert original.ready.support_masks[0, 0, 0, :2].tolist() == [2, 1]
    assert int(original.literal_masks[0, 2]) == 2 | _BLUE_TWO
    facts = discard_rules.actor_facts(original, before)
    assert facts.known[0, 0, :2].tolist() == [True, True]
    assert facts.priority[0, 0, :2].tolist() == [True, False]
    preview = game.evaluate((1,))
    assert preview.follows.tolist() == [[False]]
    assert preview.violations.tolist() == [[True]]

    # The actual later R1 discard still reveals and replaces original3. Its
    # frozen refusal supplies no new trusted record or hidden copy restriction.
    selected = game.advance(1)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.state.revealed_identities[0, 3]) == 0
    assert game.state.hand_card_ids[0, 0].tolist() == [2, 4, 10, 11, 12]
    assert int(game.authority.num_cards_dealt[0]) == int(before.num_cards_dealt[0]) + 1
    assert int(game.authority.discard_pile[0].sum(axis=0).reshape(25)[0]) == 1
    assert int(game.authority.player_hands[0, 0, 4].argmax()) == 0
    assert not bool(game.state.literal_positive[0, 12])
    np.testing.assert_array_equal(game.state.early_game, original.early_game)
    for name in ("count", "accepted", "touch_masks", "touch_strength"):
        np.testing.assert_array_equal(getattr(game.state.clues, name), getattr(original.clues, name))
    _assert_two_original_blue_twos_remain_possible(game)
