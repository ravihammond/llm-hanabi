"""Locate Chop from occupied hand positions and genuine positive literal clues."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import discard_rules
from tests.src.rl.conventions.h_group import scenario_support


def _positive_clue_boundary(slots):
    """Mark chosen original Alice cards without moving any of her originals.

    Args:
        slots: Original Alice positions receiving actual positive rank clues.

    Returns:
        The genuine public boundary after Cathy's last requested rank clue.
    """
    # Alice's cards have distinct ranks, so each clue marks exactly one original.
    # Bob refunds a token using his last slot; his original R5 stays in place
    # and keeps Alice's repeated Red filler physically legal throughout.
    scenario = scenario_support.Scenario(
        3, {0: (0, 6, 12, 18, 24), 1: (4, 9, 13, 19, 22),
            2: (2, 8, 14, 15, 21)})
    for slot in slots:
        for action in (10, 4, 20 + slot):
            selected = scenario.advance(action)
            assert selected.capacity_overflow.tolist() == [False]
            assert selected.unresolved.tolist() == [False]
    assert scenario.state.hand_card_ids[0, 0].tolist() == [0, 1, 2, 3, 4]
    assert scenario.state.literal_positive[0, :5].tolist() == [
        slot in slots for slot in range(5)]
    return scenario


@pytest.mark.jax
@pytest.mark.parametrize("clued, expected", [
    ((0, 1, 2, 4), [False, False, False, True, False]),
    ((0, 1, 3, 4), [False, False, True, False, False]),
    ((0, 2), [False, True, False, False, False]),
    ((2,), [True, False, False, False, False]),
    ((0, 1, 2, 3, 4), [False] * 5),
], ids=("sole-slot3", "sole-slot2", "lowest-slot", "negative-clues", "no-chop"))
def test_only_genuine_positive_literals_determine_original_chop(clued, expected):
    """Keep every original positive/negative control at the same physical slots.

    Args:
        clued: Original source positions positively marked by actual rank clues.
        expected: Independently specified original Chop mask.
    """

    scenario = _positive_clue_boundary(clued)
    facts = discard_rules.actor_facts(scenario.state, scenario.authority)
    assert facts.chop.tolist() == [expected]
    assert facts.occupied.tolist() == [[True] * 5]

    # The untouched cards also received negative rank information. Their
    # narrowed words cannot be mistaken for positive literal clue marks.
    for slot in range(5):
        word = int(scenario.state.literal_masks[0, slot])
        assert word & (1 << (6 * slot))
        if slot not in clued:
            for rank in clued:
                rank_word = sum(1 << (5 * colour + rank) for colour in range(5))
                assert not word & rank_word


@pytest.mark.jax
def test_original_card_id_order_cannot_change_the_chop_position():
    """Keep position zero as Chop under an explicitly relabelled component map."""

    # Relabelled IDs are an explicit local component premise, not a claimed
    # public removal history. Every occupied position remains unclued.
    scenario = _positive_clue_boundary(())
    declared = scenario.state.replace(hand_card_ids=scenario.state.hand_card_ids.at[
        0, 0].set(jnp.asarray([4, 3, 2, 1, 0], jnp.int32)))
    facts = discard_rules.actor_facts(declared, scenario.authority)
    assert facts.occupied.tolist() == [[True] * 5]
    assert facts.chop.tolist() == [[True, False, False, False, False]]
