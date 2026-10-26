"""Preserve ordinary observer knowledge through the shared literal contract."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import authority, literal
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import matching_oracle, scenario_support


PREPARE_LITERAL = jax.jit(literal.prepare)


def _original_literal_owner_frames(players):
    """Declare the original small literal words on a real standard deal.

    Args:
        players: Number of public seats in the original owner schedule.

    Returns:
        Actual authority, stable registry, declared literal words and dealt hands.
    """
    # Each seat uses its own color, so the authority retains a valid standard
    # deck. Only Alpha's first pair is uncertain in the declared component input.
    topology = Topology.standard(players)
    hands = tuple(tuple(5 * seat + rank for rank in range(topology.hand_size))
                  for seat in range(players))
    raw = scenario_support.arranged_authority(players, dict(enumerate(hands)))
    before = jax.tree.map(lambda value: value[None], raw)
    registry = authority.initialize_records(before, topology)
    known = tuple(1 << identity for cards in hands for identity in cards)
    words = registry.literal_masks.at[0, :len(known)].set(
        jnp.asarray(known, jnp.uint32))
    words = words.at[0, :2].set(jnp.uint32(3))
    return before, registry, words, hands


@pytest.mark.jax
@pytest.mark.parametrize("players", (2, 3, 4, 5))
def test_unique_visible_copy_is_not_borrowed_by_hidden_hands(players):
    """Hide both relevant hands before charging the unique visible blue five.

    Args:
        players: Every supported standard player count and its hand width.
    """
    # The holder has an otherwise unclued hand; other hands use remaining copies.
    topology = Topology.standard(players)
    held = (24, 19, 14, 9, 4)[:topology.hand_size]
    raw = scenario_support.arranged_authority(players, {1: held})
    before = jax.tree.map(lambda value: value[None], raw)
    registry = authority.initialize_records(before, topology)
    result = PREPARE_LITERAL(before, registry.hand_card_ids, registry.literal_masks)

    # A foreign-owner calculation hides observer and owner together. Actual B5
    # cannot exclude a possibility from either hand while its holder is hidden.
    assert np.asarray(result.feasible).all()
    assert result.grounded_masks.shape == (
        1, players, players, topology.hand_size)
    for observer in range(players):
        for owner in range(players):
            hidden = 1 in (observer, owner)
            possible = (result.grounded_masks[0, observer, owner] & (1 << 24)) != 0
            assert np.asarray(possible).tolist() == [hidden] * topology.hand_size
            assert int(result.capacities[0, observer, owner, 24]) == int(hidden)

    # Public physical pairs can share counts while convention observers stay distinct.
    np.testing.assert_array_equal(result.observer_masks,
                                  result.grounded_masks.swapaxes(1, 2))


@pytest.mark.jax
@pytest.mark.parametrize("players", (2, 3, 4, 5))
def test_original_literal_owner_schedule_matches_each_small_physical_oracle(players):
    """Restore both concealed hand halves on their original observer coordinates.

    Args:
        players: Standard public initialization geometry under examination.
    """
    # This fixture declares ordinary literal premises, not accepted conventions.
    # Only Alpha's original first two cards remain ambiguous; all hidden pairs
    # therefore have at most four assignments for an independent tiny oracle.
    before, registry, words, hands = _original_literal_owner_frames(players)
    original = np.asarray(words).copy()
    result = PREPARE_LITERAL(before, registry.hand_card_ids, words)
    hand = Topology.standard(players).hand_size
    assert result.grounded_masks.shape == (1, players, players, hand)
    assert np.asarray(result.feasible).all()

    # Each frame hides its actual two hands before charging visible copies.
    # Neither hidden physical identity chooses which ambiguous edge survives.
    for observer in range(players):
        for owner in range(players):
            hidden = (observer,) if owner == observer else (observer, owner)
            counts = [3, 2, 2, 2, 1] * 5
            for seat, cards in enumerate(hands):
                if seat not in hidden:
                    for identity in cards:
                        counts[identity] -= 1
            domains = tuple(int(original[0, seat * hand + slot])
                            for seat in hidden for slot in range(hand))
            expected = matching_oracle.support(domains, (True,) * len(domains), counts)
            assert expected.feasible
            owner_offset = 0 if owner == observer else hand
            assert result.grounded_masks[0, observer, owner].tolist() == list(
                expected.masks[owner_offset:owner_offset + hand])
            assert result.observer_masks[0, observer, owner].tolist() == list(
                expected.masks[:hand])
            assert result.capacities[0, observer, owner].tolist() == counts
    np.testing.assert_array_equal(words, original)
