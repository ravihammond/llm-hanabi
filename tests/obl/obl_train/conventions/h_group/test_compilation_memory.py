"""Topology-specific JIT and bounded-memory integration tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from obl.obl_train.conventions.h_group import HSM
from obl.obl_train.conventions.h_group.topology import Topology


_PROTOTYPE_FIVE_PLAYER_BYTES = 15_461


def _reset_batch(num_players: int, batch_size: int) -> tuple[object, object]:
    """Return a raw environment and deterministic batched reset authority."""

    environment = jaxmarl.make(
        "hanabi", num_agents=num_players, shuffle_player_order=False
    )
    keys = jax.random.split(jax.random.PRNGKey(num_players), batch_size)
    _, authority = jax.vmap(environment.reset)(keys)
    return environment, authority


def _bytes_per_game(state: object) -> int:
    """Count physical persistent-array bytes in one HSM lane."""

    return sum(
        int(leaf[0].size * leaf.dtype.itemsize) for leaf in jax.tree.leaves(state)
    )


@pytest.mark.jax
def test_persistent_state_is_bounded_and_smaller_for_smaller_topologies() -> None:
    """Topology-sized axes remain monotonic and below the prototype baseline."""

    observed = []
    for num_players in range(2, 6):
        _, authority = _reset_batch(num_players, 1)
        state = HSM(Topology.standard(num_players)).initialize(authority)
        observed.append(_bytes_per_game(state))

    assert observed == sorted(observed)
    assert len(set(observed)) == 4
    assert observed[-1] <= _PROTOTYPE_FIVE_PLAYER_BYTES


@pytest.mark.jax
def test_every_standard_topology_compiles_its_exact_action_catalogue() -> None:
    """Two through five players each compile a distinct static catalogue graph."""

    for num_players in range(2, 6):
        environment, authority = _reset_batch(num_players, 1)
        topology = Topology.standard(num_players)
        machine = HSM(topology)
        state = machine.initialize(authority)
        action_ids = jnp.arange(topology.action_count, dtype=jnp.int32)[None, :]
        unbatched = jax.tree.map(lambda value: value[0], authority)
        legal = environment.get_legal_moves(unbatched)["agent_0"][None, :].astype(
            jnp.bool_
        )

        compiled = jax.jit(machine.evaluate_actions).lower(
            state, authority, action_ids, legal
        ).compile()
        result = jax.block_until_ready(
            compiled(state, authority, action_ids, legal)
        )

        assert result.follows.shape == (1, topology.action_count)
        assert result.violations.shape == (1, topology.action_count)
        assert result.capacity_overflow.shape == (1, topology.action_count)


@pytest.mark.jax
def test_1024_selected_games_execute_as_one_batched_jax_call() -> None:
    """The training-width path compiles and returns one result per game lane."""

    batch_size = 1_024
    environment, before = _reset_batch(2, batch_size)
    topology = Topology.standard(2)
    selected = jnp.full((batch_size,), topology.hand_size, dtype=jnp.int32)
    actions = {
        "agent_0": selected,
        "agent_1": jnp.full(
            (batch_size,), topology.noop_action_id, dtype=jnp.int32
        ),
    }
    keys = jax.random.split(jax.random.PRNGKey(1_024), batch_size)
    _, after, _, dones, _ = jax.vmap(environment.step)(keys, before, actions)
    machine = HSM(topology)
    state = machine.initialize(before)
    legal = jnp.ones((batch_size,), dtype=jnp.bool_)
    compiled = jax.jit(machine.step_selected).lower(
        state, before, after, selected, legal, dones["__all__"]
    ).compile()

    result = jax.block_until_ready(
        compiled(state, before, after, selected, legal, dones["__all__"])
    )

    assert result.follows.shape == (batch_size,)
    assert result.violations.shape == (batch_size,)
    assert result.capacity_overflow.shape == (batch_size,)
    assert result.next_state.early_game.shape == (batch_size,)
