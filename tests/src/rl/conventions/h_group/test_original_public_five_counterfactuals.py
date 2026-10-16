"""Remove an original counterfactual only after a real cross-card public clue.

The literal premises are supplied components on a genuine valid deal.
The current two-hidden-hand frame retains the original unique-copy law without
recreating every-owner variant pruning or historical membership layouts.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import authority, literal, records, support_lanes
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support


def _original_counterfactual_five_boundary():
    """Arrange the original two uncertain Fives on a real authority.

    Returns:
        Alice's genuine turn with supplied original public literal premises.
    """
    # Alice really holds Yellow5 and Bob holds the sole Red5. Both uncertain
    # public words remain valid; Bob's Yellow3 side card makes Yellow legal.
    hands = {0: (9, 1, 6, 11, 16), 1: (4, 2, 7, 12, 17), 2: (0, 3, 8, 13, 18)}
    game = scenario_support.Scenario(3, hands)
    words = tuple(1 << identity for hand in hands.values() for identity in hand)
    words = jnp.asarray(words, jnp.uint32).at[0].set(528).at[5].set(16777232)
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    public = ((words[:, None] & bits) != 0).reshape((1, 3, 5, 25))
    game.authority = game.authority.replace(
        card_knowledge=public.astype(game.authority.card_knowledge.dtype))

    # Public initialization owns all resulting facts. These supplied literals
    # do not claim a prior clue history or install any counterfactual role cache.
    game.state = game.operations.initialize(game.authority)
    return game


@jax.jit
def _original_both_hidden_five_pair(state, boundary):
    """Read Alice and Bob together without using either concealed physical face.

    Args:
        state: Current original-card registry and public literal ledger.
        boundary: Genuine current authority, before or after the real clue.

    Returns:
        Shared supported pair words, remaining physical capacities and feasibility.
    """
    # ObserverAlice0/ownerBob1 is the actual pair hiding BOTH original hands.
    # Cathy remains visible and supplies only independent public copy charges.
    physical = literal.prepare_observers(
        boundary, state.hand_card_ids, state.literal_masks,
        jnp.asarray(((0,),), jnp.int32))
    words = jnp.concatenate((physical.observer_masks[0, 0, 1],
                             physical.grounded_masks[0, 0, 1]))
    return words, physical.capacities[0, 0, 1], physical.feasible[0, 1]


def _original_five_save_alternatives():
    """Declare current Red5/Yellow5 Save alternatives for original Alice0.

    Returns:
        Native immutable local meanings, without a public admission claim.
    """
    # This supplied original component keeps both counterfactual protective
    # identities. A new literal restriction changes compatibility, not payloads.
    empty = records.empty_save_routes(())
    return records.make_save_routes(
        empty.identities.at[:2].set(jnp.asarray((4, 9), jnp.int8)),
        empty.kinds.at[:2].set(3), empty.alive.at[:2].set(True))


@jax.jit
def _original_five_save_views(state, words, capacity, saves):
    """Read the original Save meanings against the same fresh physical pair.

    Args:
        state: Current stable-card registry and unchanged reveal ledger.
        words: Fresh jointly supported Alice/Bob words from literal preparation.
        capacity: That same pair's remaining public physical copies.
        saves: Original declared Red5/Yellow5 local alternatives.

    Returns:
        Actual local compatibility of the two original Save meanings.
    """
    # No SELF-projected semantic word selects a hidden Alice or Bob face. Both
    # original hands consume the one shared current physical pair calculation.
    cards = state.hand_card_ids[0, :2].reshape(-1)
    local = support_lanes.group_views(
        records.empty_play_routes(()), saves, jnp.int32(0), cards,
        state.revealed_identities[0], words, jnp.zeros((10, 2), jnp.uint32),
        jnp.zeros(10, jnp.bool_), jnp.ones(10, jnp.bool_), capacity,
        jnp.uint32(0), jnp.uint32(1082401))
    return local.possible[5:7]


@pytest.mark.jax
@pytest.mark.parametrize("action,alice_word,bob_word", (
    (11, 528, 16777232), (10, 512, 16)), ids=("yellow-keeps-counterfactual", "red-spends-unique-copy"))
def test_real_public_clue_excludes_only_the_original_cross_card_five_counterfactual(
        action, alice_word, bob_word):
    """Retain the Yellow control and Red5 cross-card copy exclusion.

    Args:
        action: Actual Alice Yellow or Red clue to Bob.
        alice_word: Independently expected post-clue original0 physical possibilities.
        bob_word: Independently expected post-clue original5 public possibilities.
    """
    # Before either real clue, a counterfactual Bob Blue5 leaves Red5 available
    # to Alice. Actual hidden faces cannot select the unique-copy assignment.
    game = _original_counterfactual_five_boundary()
    original = game.state
    saves = _original_five_save_alternatives()
    original_saves = [np.asarray(value).copy() for value in jax.tree.leaves(saves)]
    words, capacity, feasible = _original_both_hidden_five_pair(original, game.authority)
    assert (int(words[0]), int(words[5]), int(capacity[4]), bool(feasible)) == (528, 16777232, 1, True)
    assert _original_five_save_views(original, words, capacity, saves).tolist() == [True, True]
    clue = authority.decode_clue(
        original, game.authority, jnp.asarray((action,), jnp.int32),
        jnp.asarray((True,), jnp.bool_), Topology.standard(3))
    assert clue.giver.tolist() == [0] and clue.target.tolist() == [1]
    assert clue.kind.tolist() == [0] and clue.value.tolist() == [action - 10]
    assert bool(clue.touched[0, 0]) is (action == 10)
    original_hands = np.asarray(original.hand_card_ids).copy()
    selected = game.advance(action)
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert game.state.literal_masks[0, (0, 5)].tolist() == [528, bob_word]
    words, capacity, feasible = _original_both_hidden_five_pair(game.state, game.authority)
    assert (int(words[0]), int(words[5]), int(capacity[4]), bool(feasible)) == (alice_word, bob_word, 1, True)
    possible = _original_five_save_views(game.state, words, capacity, saves)
    assert possible.tolist() == [action == 11, True]
    np.testing.assert_array_equal(game.state.hand_card_ids, original_hands)
    assert original.literal_masks[0, (0, 5)].tolist() == [528, 16777232]
    for before, after in zip(original_saves, jax.tree.leaves(saves), strict=True):
        np.testing.assert_array_equal(before, after)
