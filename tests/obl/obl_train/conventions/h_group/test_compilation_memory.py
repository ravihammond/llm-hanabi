"""Topology-specific JIT and bounded-memory integration tests."""

from __future__ import annotations

from functools import partial
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from obl.obl_train.conventions.h_group import HSM
from obl.obl_train.conventions.h_group.authority import _project_safe_actions
from obl.obl_train.conventions.h_group.machine import _evaluate_actions_profiled
from obl.obl_train.conventions.h_group.topology import Topology

_COMPACT_STATE_BYTE_CEILING = 5_400
_TRANSIENT_BATCH_BYTE_CEILING = 900 * 1_024 * 1_024
_EXPECTED_STATE_BYTES = {2: 5_387, 3: 5_392, 4: 5_009, 5: 5_013}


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
def test_persistent_state_fits_the_compact_variant_representation() -> None:
    """Every topology remains below the bounded observer-variant ceiling."""

    observed = []
    for num_players in range(2, 6):
        _, authority = _reset_batch(num_players, 1)
        state = HSM(Topology.standard(num_players)).initialize(authority)
        observed.append(_bytes_per_game(state))

    assert observed == list(_EXPECTED_STATE_BYTES.values())
    assert max(observed) <= _COMPACT_STATE_BYTE_CEILING


@pytest.mark.jax
def test_grounded_safe_projection_is_independent_of_action_width() -> None:
    """Grounded belief storage has no candidate-action coordinate."""

    _, authority = _reset_batch(5, 1)
    topology = Topology.standard(5)
    state = HSM(topology).initialize(authority)
    one, _ = _project_safe_actions(
        state,
        authority,
        jnp.zeros((1, 1), dtype=jnp.int32),
        topology,
    )
    catalogue, _ = _project_safe_actions(
        state,
        authority,
        jnp.arange(topology.action_count, dtype=jnp.int32)[None],
        topology,
    )

    assert one.belief_masks.shape == (1, 32, 50)
    assert one.frame_copy_capacities.shape == (1, 32, 25)
    assert one.observer_copy_capacities.shape == (1, 32, 25)
    assert all(
        jnp.array_equal(left, right)
        for left, right in zip(jax.tree.leaves(one), jax.tree.leaves(catalogue))
    )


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

        compiled = (
            jax.jit(machine.evaluate_actions)
            .lower(state, authority, action_ids, legal)
            .compile()
        )
        result = jax.block_until_ready(compiled(state, authority, action_ids, legal))

        assert result.follows.shape == (1, topology.action_count)
        assert result.violations.shape == (1, topology.action_count)
        assert result.capacity_overflow.shape == (1, topology.action_count)


@pytest.mark.jax
def test_five_player_profiled_catalogue_executes_within_50_milliseconds() -> None:
    """The complete one-game profiler pass stays within its latency budget."""

    environment, authority = _reset_batch(5, 1)
    topology = Topology.standard(5)
    state = HSM(topology).initialize(authority)
    action_ids = jnp.arange(topology.action_count, dtype=jnp.int32)[None, :]
    unbatched = jax.tree.map(lambda value: value[0], authority)
    legal = environment.get_legal_moves(unbatched)["agent_0"][None, :].astype(jnp.bool_)
    evaluate = partial(_evaluate_actions_profiled, topology=topology)
    compiled = jax.jit(evaluate).lower(state, authority, action_ids, legal).compile()
    jax.block_until_ready(compiled(state, authority, action_ids, legal))
    samples = []
    for _ in range(5):
        started = perf_counter()
        jax.block_until_ready(compiled(state, authority, action_ids, legal))
        samples.append(perf_counter() - started)

    assert median(samples) < 0.050


@pytest.mark.jax
def test_1024_selected_games_execute_as_one_batched_jax_call() -> None:
    """The training-width path compiles and returns one result per game lane."""

    batch_size = 1_024
    environment, before = _reset_batch(2, batch_size)
    topology = Topology.standard(2)
    selected = jnp.full((batch_size,), topology.hand_size, dtype=jnp.int32)
    actions = {
        "agent_0": selected,
        "agent_1": jnp.full((batch_size,), topology.noop_action_id, dtype=jnp.int32),
    }
    keys = jax.random.split(jax.random.PRNGKey(1_024), batch_size)
    _, after, _, dones, _ = jax.vmap(environment.step)(keys, before, actions)
    machine = HSM(topology)
    state = machine.initialize(before)
    legal = jnp.ones((batch_size,), dtype=jnp.bool_)
    compiled = (
        jax.jit(machine.step_selected)
        .lower(state, before, after, selected, legal, dones["__all__"])
        .compile()
    )
    memory = compiled.memory_analysis()

    result = jax.block_until_ready(
        compiled(state, before, after, selected, legal, dones["__all__"])
    )

    assert memory is not None
    assert memory.temp_size_in_bytes <= _TRANSIENT_BATCH_BYTE_CEILING
    assert result.follows.shape == (batch_size,)
    assert result.violations.shape == (batch_size,)
    assert result.capacity_overflow.shape == (batch_size,)
    assert result.next_state.variant_early_game.shape == (batch_size, 32)
