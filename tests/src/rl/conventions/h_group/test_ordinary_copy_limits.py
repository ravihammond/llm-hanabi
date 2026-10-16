"""Check physical copy limits independently of positive convention roles."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import literal, matching
from tests.src.rl.conventions.h_group import matching_oracle, scenario_support


_support = jax.jit(matching.support)
_literal = jax.jit(literal.prepare)


@pytest.mark.jax
@pytest.mark.parametrize("yellow_copies", (1, 2), ids=("original-scarcity", "spare-copy"))
def test_weak_focuses_cannot_both_consume_one_physical_yellow_two(yellow_copies):
    """Charge weak physical cards even without any useful-role premise.

    Args:
        yellow_copies: Original single Y2 copy or independent spare-copy control.
    """
    # Source route_implications178 retains physical scarcity, rather than the
    # removed cross-clue implication solver. Both weak focuses remain R2/Y2;
    # the separate R1/W1 card receives no invented connector deduction.
    counts = (3,) * 6 + (yellow_copies,) + (3,) * 18
    frames = ((32769, 66, 66), (32769, 64, 64),
              (32769, 2, 64), (32769, 64, 2))
    for position, words in enumerate(frames):
        expected = matching_oracle.support(words, (True,) * 3, counts)
        domains = jnp.asarray(words, jnp.uint32)
        result, feasible = _support(
            domains, jnp.ones(3, jnp.bool_), jnp.asarray(counts, jnp.int32))
        assert bool(feasible) is (position != 1 or yellow_copies == 2)
        assert bool(feasible) is expected.feasible
        assert result.tolist() == list(expected.masks)
        assert domains.tolist() == list(words)
        if feasible:
            assert int(result[0]) == 32769


@pytest.mark.jax
def test_real_red_two_reveal_refutes_a_local_copy_assumption():
    """Reject remaining Red2 demands after their last spare copy is revealed."""
    # Source semantic_examples651 supplied an impossible three-Red2 physical
    # hand. Keep its local hypothesis, but let a valid deal and real selected
    # play provide the reveal. These supplied words are component premises,
    # not a claim that public clues could learn a false identity for original2.
    game = scenario_support.Scenario(
        2, {0: (1, 1, 4, 8, 9), 1: (10, 11, 12, 13, 14)}, draws=(5,))
    before = game.state
    words = before.literal_masks.at[0, :5].set(
        jnp.asarray((18, 2, 2, 256, 512), jnp.uint32))
    original_words = np.asarray(words).copy()
    original_frame = _literal(game.authority, before.hand_card_ids, words)
    assert original_frame.grounded_masks[0, 0, 0].tolist() == [16, 2, 2, 256, 512]
    assert int(original_frame.capacities[0, 0, 0, 1]) == 2

    # An unsupported R2 play fails physically and reveals exactly original0.
    # Its real discard consumes a copy before the remaining hypothesis is read.
    selected = game.advance(5)
    assert selected.violations.tolist() == [True]
    assert selected.unresolved.tolist() == [False]
    assert selected.capacity_overflow.tolist() == [False]
    assert int(game.state.revealed_identities[0, 0]) == 1
    assert int(game.authority.discard_pile[0].sum(axis=0).reshape(25)[1]) == 1
    assert game.state.hand_card_ids[0, 0].tolist() == [1, 2, 3, 4, 10]

    # Two retained R2 demands now have one available copy. The exact ordinary
    # component reports failure, rather than deleting a removed variant bank
    # or treating its empty answer as trusted convention knowledge.
    after = _literal(game.authority, game.state.hand_card_ids, words)
    assert int(after.capacities[0, 0, 0, 1]) == 1
    assert not bool(after.feasible[0, 0])
    assert after.grounded_masks[0, 0, 0].tolist() == [0] * 5
    domain = (2, 2, 256, 512, (1 << 25) - 1)
    oracle = matching_oracle.support(
        domain, (True,) * 5, tuple(after.capacities[0, 0, 0].tolist()))
    assert not oracle.feasible
    np.testing.assert_array_equal(words, original_words)
