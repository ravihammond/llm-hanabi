"""Public authority projection tests for the forward HSM."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from obl.obl_train.conventions.h_group import HSM
from obl.obl_train.conventions.h_group.topology import Topology


def test_standard_topologies_have_exact_action_geometry() -> None:
    """Each player count has its own standard hand and action axes."""

    observed = {
        players: (
            Topology.standard(players).hand_size,
            Topology.standard(players).action_count,
            Topology.standard(players).noop_action_id,
        )
        for players in range(2, 6)
    }

    assert observed == {
        2: (5, 21, 20),
        3: (5, 31, 30),
        4: (4, 39, 38),
        5: (4, 49, 48),
    }


@pytest.mark.jax
def test_initialize_assigns_stable_cards_without_revealing_own_hand() -> None:
    """Initial state uses stable IDs and each owner's literal knowledge."""

    environment = jaxmarl.make("hanabi", num_agents=2, shuffle_player_order=False)
    _, authority = environment.reset(jax.random.PRNGKey(0))
    authority_batch = jax.tree.map(lambda value: value[None], authority)

    state = HSM(Topology.standard(2)).initialize(authority_batch)

    assert state.hand_card_ids.tolist() == [[list(range(5)), list(range(5, 10))]]
    assert state.hand_card_ids.shape == (1, 2, 5)
    assert state.literal_identity_masks.shape == (1, 2, 50)
    assert state.literal_identity_masks[0, 0, 0] == jnp.uint32((1 << 25) - 1)
    visible_identity = int(jnp.argmax(authority.player_hands[0, 0].reshape(-1)))
    assert state.literal_identity_masks[0, 1, 0] == jnp.uint32(
        1 << visible_identity
    )


@pytest.mark.jax
def test_hidden_own_physical_identity_cannot_change_classification() -> None:
    """Classification uses owner knowledge rather than hidden physical truth."""

    environment = jaxmarl.make("hanabi", num_agents=2, shuffle_player_order=False)
    _, authority = environment.reset(jax.random.PRNGKey(17))
    red_one = jax.nn.one_hot(0, 25, dtype=jnp.float32).reshape(5, 5)
    blue_five = jax.nn.one_hot(24, 25, dtype=jnp.float32).reshape(5, 5)
    first = authority.replace(
        player_hands=authority.player_hands.at[0, 0].set(red_one)
    )
    second = authority.replace(
        player_hands=authority.player_hands.at[0, 0].set(blue_five)
    )
    first = jax.tree.map(lambda value: value[None], first)
    second = jax.tree.map(lambda value: value[None], second)
    topology = Topology.standard(2)
    machine = HSM(topology)
    action_ids = jnp.arange(topology.action_count, dtype=jnp.int32)[None, :]
    legal = environment.get_legal_moves(authority)["agent_0"][None, :].astype(
        jnp.bool_
    )

    first_result = machine.evaluate_actions(
        machine.initialize(first), first, action_ids, legal
    )
    second_result = machine.evaluate_actions(
        machine.initialize(second), second, action_ids, legal
    )

    assert jnp.array_equal(first_result.follows, second_result.follows)
    assert jnp.array_equal(first_result.violations, second_result.violations)
    assert jnp.array_equal(
        first_result.capacity_overflow, second_result.capacity_overflow
    )
