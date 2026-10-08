# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check compiled HSM shapes and stored memory sizes.

Compile action-list and selected-action calls for standard player counts.
Compare stored bytes with explicit limits and check that repeated action queries
reuse the same belief dimensions.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from rl.hsm_profiler import configuration
from rl.conventions import h_group
from rl.conventions.h_group import authority as authority_lib
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler import compilation
from rl.hsm_profiler import runtime as runtime_lib

# Packed prerequisites and removal-indexed relationship clauses stay compact.
_PERSISTENT_STATE_BYTE_LIMIT = 10_000
_EXPECTED_STATE_BYTES = {2: 6_668, 3: 7_473, 4: 7_890, 5: 8_694}


@pytest.mark.jax
@pytest.mark.parametrize("num_players", (2, 3, 4, 5))
@pytest.mark.parametrize("catalogue", [False, True], ids=["selected", "catalogue"])
def test_single_game_runtime_buffers_remain_in_kilobytes(
    catalogue: bool, num_players: int,
) -> None:
    """Keep one game's compiled temporary storage below 600 decimal kilobytes.

    Compile the production HSM operation and inspect the compiler's
    argument, output, and temporary buffers separately from executable code.

    Args:
        catalogue: Whether to inspect the full profiled action catalogue.
        num_players: Standard player count selecting the compiled hand geometry.
    """
    # Every standard geometry must meet the same independent storage ceilings.
    environment, authority = _reset_batch(num_players, 1)
    machine = h_group.HSM(game_topology.Topology.standard(num_players))
    state = machine.initialize(authority)
    if catalogue:
        raw = jax.tree.map(lambda value: value[0], authority)
        _, _, legal = boundary_inspection.acting_legal(environment, raw)
        compiled = compilation.compile_catalogue(
            machine.topology, state, authority, legal[None]
        )
    else:
        compiled = compilation.compile_selected_step(machine, state, authority)
    _assert_compiled_memory(
        compiled, state, num_players, "catalogue" if catalogue else "selected"
    )


def _assert_compiled_memory(compiled, state, num_players, operation) -> None:
    """Report actual compiler buffers and enforce each game's memory limits.

    Args:
        compiled: Executable whose compiler reports the allocated runtime buffers.
        state: Persistent HSM arrays with a leading independent-game dimension.
        num_players: Standard player count identifying this executable's geometry.
        operation: Selected update or complete catalogue being measured.
    """
    # Keep the complete allocation visible; divide only by the number of games.
    memory = compiled.memory_analysis()
    assert memory is not None
    batch_size = int(state.early_game_active.shape[0])
    sizes = {
        "arguments": memory.argument_size_in_bytes,
        "outputs": memory.output_size_in_bytes,
        "temporaries": memory.temp_size_in_bytes,
        "aliases": memory.alias_size_in_bytes,
        "generated_code": memory.generated_code_size_in_bytes,
    }
    temporary_per_game = sizes["temporaries"] / batch_size
    persistent_per_game = _bytes_per_game(state)
    print({"players": num_players, "operation": operation, "games": batch_size,
           **sizes, "temporary_bytes_per_game": temporary_per_game,
           "persistent_bytes_per_game": persistent_per_game})

    # Aliasing and generated code never reduce the measured temporary allocation.
    assert all(size >= 0 for size in sizes.values()), sizes
    assert sizes["arguments"] / batch_size < 1_000_000, sizes
    assert sizes["outputs"] / batch_size < 1_000_000, sizes
    assert temporary_per_game < 600_000, sizes
    assert persistent_per_game < _PERSISTENT_STATE_BYTE_LIMIT, persistent_per_game


def _reset_batch(num_players: int, batch_size: int) -> tuple[object, object]:
    """Reset a game batch with a key based on player count.

    Build the standard engine without shuffled seating and split its
    player-count key into one key per game. Reset those games together for
    reproducible compilation inputs.

    Args:
        num_players: Player count selecting the standard hand and action
            dimensions.
        batch_size: Number of independent reset games in the compilation input.

    Returns:
        A tuple (environment, authority) containing the engine and reset state
        with a leading batch_size game dimension.
    """
    # Reset the same topology and seed used by the established memory cases.
    environment = jaxmarl.make(
        "hanabi", num_agents=num_players, shuffle_player_order=False
    )
    keys = jax.random.split(jax.random.PRNGKey(num_players), batch_size)
    _, authority = jax.vmap(environment.reset)(keys)
    return environment, authority


def _bytes_per_game(state: object) -> int:
    """Count the bytes in one game's stored HSM arrays.

    Read the first game from every state array and multiply its element count by
    its dtype size. Add those amounts without including Python objects or
    temporary calculation arrays.

    Args:
        state: Batched HSM state whose first game's stored arrays are counted.

    Returns:
        The sum of array bytes stored for the first game.
    """
    # Count only retained array payloads, without host or executable overhead.
    return sum(
        int(leaf[0].size * leaf.dtype.itemsize) for leaf in jax.tree.leaves(state)
    )


@pytest.mark.jax
def test_persistent_state_fits_the_compact_variant_representation() -> None:
    """Check the exact stored state size for each player count.

    Initialize each standard game size and count its stored bytes. Compare the
    totals with the expected table and memory ceiling, and check that temporary
    beliefs and assignments are absent from persistent state.
    """
    # Each topology must keep its existing compact representation exactly.
    observed = []
    for num_players in range(2, 6):
        _, authority = _reset_batch(num_players, 1)
        state = h_group.HSM(game_topology.Topology.standard(num_players)).initialize(
            authority
        )
        observed.append(_bytes_per_game(state))

    assert max(observed) < _PERSISTENT_STATE_BYTE_LIMIT, observed
    assert observed == list(_EXPECTED_STATE_BYTES.values())
    assert "semantic_identity_masks" not in state.__dataclass_fields__
    assert "matching" not in state.__dataclass_fields__


@pytest.mark.jax
def test_belief_projection_is_independent_of_action_width() -> None:
    """Check that one action and a full list share the same beliefs.

    Replay two actions and project the resulting state for a single action and
    the full action list. Check belief dimensions, retained Trash support,
    copy-count shapes, and equality of every projected array.
    """
    # Reach the same real boundary before comparing different query widths.
    runtime = runtime_lib.BoundaryRuntime(
        configuration.parse_args(
            ["--inspect-boundary", "--num-players", "5", "--seed", "0"]
        )
    )
    for action_id in (28, 7):
        runtime.advance(action_id)
    topology = runtime.topology
    state = runtime.state
    authority = boundary_inspection.batch(runtime.authority)
    one, _ = authority_lib.project_safe_actions(
        state,
        authority,
        jnp.zeros((1, 1), dtype=jnp.int32),
        topology,
    )
    catalogue, _ = authority_lib.project_safe_actions(
        state,
        authority,
        jnp.arange(topology.action_count, dtype=jnp.int32)[None],
        topology,
    )

    assert one.grounded_masks.shape == (1, 32, 5, 4)
    assert one.semantic_identity_masks.shape == (1, 32, 5, 4)
    assert one.card_notes.masks.shape == (1, 32, 5, 4, 10)
    assert bool(
        jnp.any(
            one.card_notes.masks[..., int(hsm_types.CardNoteKind.DUPLICATED)] & (1 << 20)
        )
    )
    assert one.grounding.subject_capacities.shape == (1, 32, 25)
    assert one.grounding.observer_capacities.shape == (1, 32, 25)
    assert all(
        jnp.array_equal(left, right)
        for left, right in zip(jax.tree.leaves(one), jax.tree.leaves(catalogue))
    )


@pytest.mark.jax
def test_every_standard_topology_compiles_its_exact_action_catalogue() -> None:
    """Check full action-list compilation for every standard layout.

    Reset each player count and compile its HSM evaluator with the complete
    legal-action mask. Run the executable and check that all three result arrays
    use that layout's exact action count.
    """
    # Compile the full legal catalogue independently for every hand geometry.
    for num_players in range(2, 6):
        environment, authority = _reset_batch(num_players, 1)
        topology = game_topology.Topology.standard(num_players)
        machine = h_group.HSM(topology)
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


@pytest.mark.parametrize("num_players", (2, 5))
@pytest.mark.jax
def test_1024_selected_games_execute_as_one_batched_jax_call(
    num_players: int,
) -> None:
    """Check a compiled selected step over 1,024 games.

    Play one card in each game and compile their shared HSM update. Run the
    executable, enforce the same per-game memory limits as one game, and check
    result shapes without storage overflow.

    Args:
        num_players: Player count selecting the standard hand and action
            dimensions.
    """
    # Advance a real batch before checking the shared compiled step's outputs.
    batch_size = 1_024
    environment, before = _reset_batch(num_players, batch_size)
    topology = game_topology.Topology.standard(num_players)
    selected = jnp.full((batch_size,), topology.hand_size, dtype=jnp.int32)
    actions = {
        agent: (
            selected
            if player == 0
            else jnp.full_like(selected, topology.noop_action_id)
        )
        for player, agent in enumerate(environment.agents)
    }
    keys = jax.random.split(jax.random.PRNGKey(1_024), batch_size)
    _, after, _, dones, _ = jax.vmap(environment.step)(keys, before, actions)
    machine = h_group.HSM(topology)
    state = machine.initialize(before)
    legal = jnp.ones((batch_size,), dtype=jnp.bool_)
    # Use the same compiler policy as the production profiler and live runtime.
    compiled = compilation.compile_selected_step(machine, state, before)
    result = jax.block_until_ready(
        compiled(state, before, after, selected, legal, dones["__all__"])
    )

    _assert_compiled_memory(compiled, state, num_players, "selected")
    assert result.follows.shape == (batch_size,)
    assert result.violations.shape == (batch_size,)
    assert result.capacity_overflow.shape == (batch_size,)
    assert not bool(jnp.any(result.capacity_overflow))
    assert result.next_state.early_game_active.shape == (batch_size,)
