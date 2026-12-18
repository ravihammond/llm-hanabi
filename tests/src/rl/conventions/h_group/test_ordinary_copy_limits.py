"""Check physical copy limits independently of positive convention roles."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import literal, matching, matching_kernel, provenance
from tests.src.rl.conventions.h_group import matching_oracle, scenario_support


_support = jax.jit(matching.support)
_literal = jax.jit(literal.prepare)


@pytest.mark.jax
def test_padded_spare_copy_check_matches_ordinary_support(monkeypatch):
    """Exercise the same spare-copy decision on forced, tight and open hands.

    Args:
        monkeypatch: Supply the ordinary bitwise union outside a GPU warp.
    """
    # The first card consumes the only red copy. The first row still has a
    # spare for each flexible slot. The next rows contain a tight pair,
    # conflicting singletons, an empty occupied card and two independent pairs.
    monkeypatch.setattr(matching_kernel, "union", provenance.union)
    words = jnp.array([[1, 15, 14, 0], [1, 7, 6, 0], [1, 1, 6, 0],
                       [1, 0, 31, 0], [3, 3, 12, 12]], jnp.uint32)
    occupied = jnp.arange(4) < jnp.array([3, 3, 3, 3, 4])[:, None]
    copies = jnp.ones(25, jnp.int32)
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    free, _, _ = jax.vmap(matching._spare_copies, (0, 0, None, None))(
        words, occupied, copies, bits)
    np.testing.assert_array_equal(free, [True, False, False, False, False])

    # A second physical copy can open a hand that was tight with only one.
    # Compare support and feasibility with the unchanged 25-identity path.
    evaluate = jax.jit(jax.vmap(matching.support, (0, 0, None)))
    for supply in (copies, copies.at[1].set(2), copies.at[0].set(0)):
        expected = evaluate(words, occupied, supply)
        padded = evaluate(words, occupied, jnp.pad(supply, (0, 7)))
        jax.tree.map(np.testing.assert_array_equal, padded, expected)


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
