"""Preserve decisions when only an actor's concealed original identity changes."""

import jax
import numpy as np
import pytest

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support


@pytest.mark.jax
@pytest.mark.parametrize("players", (2, 3, 4, 5))
def test_initial_public_registry_contains_knowledge_for_every_topology(players):
    """Initialize each standard geometry without retaining the physical world.

    Args:
        players: Every supported player count and its corresponding hand width.
    """
    # Sources: test_authority_projection.py::test_every_topology_projects_all_observer_owner_frames,
    # test_initialize_retains_only_guarded_root_variants (retained public registry).
    # A genuine standard deal feeds the public initializer, with no saved meanings.
    topology = Topology.standard(players)
    held = (24, 19, 14, 9, 4)[:topology.hand_size]
    game = scenario_support.Scenario(players, {1: held})
    state = game.state
    shape = (1, players, players, topology.hand_size)
    dealt = players * topology.hand_size
    expected_ids = np.arange(dealt).reshape((1, players, topology.hand_size))
    np.testing.assert_array_equal(state.hand_card_ids, expected_ids)
    assert state.ready.grounded_masks.shape == shape
    assert state.ready.support_masks.shape == shape
    assert state.ready.role_masks.shape == shape + (6,)
    assert state.ready.ready_masks.shape == shape + (3,)
    np.testing.assert_array_equal(state.ready.support_masks,
                                  state.ready.grounded_masks)

    # No concealed original is copied into the public literal or reveal ledger.
    assert state.literal_masks.tolist() == [[hsm_types.FULL_IDENTITY_MASK] * 50]
    assert state.revealed_identities.tolist() == [[-1] * 50]
    assert state.early_game.tolist() == [[True] * players]
    assert state.clues.count.tolist() == [0]
    for values in (state.literal_positive, state.clues.accepted,
                   state.ready.good_touch_masks, state.ready.duplicated_masks,
                   state.ready.role_masks, state.ready.ready_masks,
                   state.capacity_overflow, state.unresolved):
        assert not np.asarray(values).any()
    assert np.asarray(state.ready.grounded_masks).all()
    for observer in range(players):
        for owner in range(players):
            hidden = 1 in (observer, owner)
            possible = (state.ready.grounded_masks[0, observer, owner]
                        & (1 << 24)) != 0
            assert np.asarray(possible).tolist() == [hidden] * topology.hand_size
    assert not hasattr(state, "player_hands")
    assert not hasattr(state, "deck")


@pytest.mark.jax
def test_actor_hidden_identity_cannot_change_opening_classification():
    """Keep both original R1 and B5 controls without an inconsistent physical deal."""

    # Only Alice's hidden original and the unused deck exchange identities.
    # Bob's visible hand and every public clue, count and board input stay equal.
    hands = {0: (0, 5, 10, 15, 20), 1: (1, 6, 11, 16, 21)}
    first = scenario_support.Scenario(2, hands)
    second = scenario_support.Scenario(2, {**hands, 0: (24, 5, 10, 15, 20)})
    np.testing.assert_array_equal(first.authority.player_hands[:, 1],
                                  second.authority.player_hands[:, 1])
    # Bob legitimately sees Alice's changed card: his own B5 possibility differs.
    assert np.all((np.asarray(first.state.ready.grounded_masks[0, 1, 1])
                   & (1 << 24)) != 0)
    assert np.all((np.asarray(second.state.ready.grounded_masks[0, 1, 1])
                   & (1 << 24)) == 0)

    # The owner cannot read either actual original or either unused draw order.
    for field in ("grounded_masks", "support_masks", "good_touch_masks",
                  "duplicated_masks", "role_masks", "ready_masks"):
        np.testing.assert_array_equal(getattr(first.state.ready, field)[:, 0, 0],
                                      getattr(second.state.ready, field)[:, 0, 0])
    for field in ("literal_masks", "literal_positive", "revealed_identities"):
        np.testing.assert_array_equal(getattr(first.state, field),
                                      getattr(second.state, field))

    # Compare every requested action and every status, including illegal NOOP.
    actions = tuple(range(Topology.standard(2).action_count))
    original_leaves = [np.asarray(value).copy()
                       for value in jax.tree.leaves(first.state)]
    left, right = first.evaluate(actions), second.evaluate(actions)
    for actual, changed in zip(jax.tree.leaves(left), jax.tree.leaves(right)):
        np.testing.assert_array_equal(actual, changed)
    assert not np.asarray(left.capacity_overflow).any()
    assert not np.asarray(left.unresolved).any()
    for original, current in zip(original_leaves, jax.tree.leaves(first.state)):
        np.testing.assert_array_equal(original, current)
