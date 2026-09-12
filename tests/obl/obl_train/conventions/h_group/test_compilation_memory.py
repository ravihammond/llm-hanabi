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

from llm_hanabi.hsm_profiler import configuration
from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group import authority as authority_lib
from obl.obl_train.conventions.h_group import game_topology
from obl.obl_train.conventions.h_group import hsm_types
from obl.obl_train.conventions.h_group.profiler import boundary_inspection
from obl.obl_train.conventions.h_group.profiler import runtime as runtime_lib

_COMPACT_STATE_BYTE_CEILING = 5_400
_EXPECTED_STATE_BYTES = {2: 5_356, 3: 5_361, 4: 4_978, 5: 4_982}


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
    return sum(
        int(leaf[0].size * leaf.dtype.itemsize)
        for leaf in jax.tree.leaves(state)
    )


@pytest.mark.jax
def test_persistent_state_fits_the_compact_variant_representation() -> None:
    """Check the exact stored state size for each player count.

    Initialize each standard game size and count its stored bytes. Compare the
    totals with the expected table and memory ceiling, and check that temporary
    beliefs and assignments are absent from persistent state.
    """
    observed = []
    for num_players in range(2, 6):
        _, authority = _reset_batch(num_players, 1)
        state = h_group.HSM(
            game_topology.Topology.standard(num_players)
        ).initialize(authority)
        observed.append(_bytes_per_game(state))

    assert observed == list(_EXPECTED_STATE_BYTES.values())
    assert max(observed) <= _COMPACT_STATE_BYTE_CEILING
    assert "semantic_identity_masks" not in state.__dataclass_fields__
    assert "matching" not in state.__dataclass_fields__


@pytest.mark.jax
def test_belief_projection_is_independent_of_action_width() -> None:
    """Check that one action and a full list share the same beliefs.

    Replay two actions and project the resulting state for a single action and
    the full action list. Check belief dimensions, retained Trash support,
    copy-count shapes, and equality of every projected array.
    """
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
    assert one.card_notes.masks.shape == (1, 32, 5, 4, 9)
    assert bool(
        jnp.any(
            one.card_notes.masks[..., int(hsm_types.CardNoteKind.TRASH)]
            & (1 << 20)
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
    for num_players in range(2, 6):
        environment, authority = _reset_batch(num_players, 1)
        topology = game_topology.Topology.standard(num_players)
        machine = h_group.HSM(topology)
        state = machine.initialize(authority)
        action_ids = jnp.arange(topology.action_count, dtype=jnp.int32)[None, :]
        unbatched = jax.tree.map(lambda value: value[0], authority)
        legal = environment.get_legal_moves(unbatched)["agent_0"][
            None, :
        ].astype(jnp.bool_)

        compiled = (
            jax.jit(machine.evaluate_actions)
            .lower(state, authority, action_ids, legal)
            .compile()
        )
        result = jax.block_until_ready(
            compiled(state, authority, action_ids, legal)
        )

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
    executable, inspect its memory report, and check per-game result shapes
    without storage overflow.

    Args:
        num_players: Player count selecting the standard hand and action
            dimensions.
    """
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
    assert memory.generated_code_size_in_bytes >= 0
    assert memory.argument_size_in_bytes >= 0
    assert memory.alias_size_in_bytes >= 0
    assert result.follows.shape == (batch_size,)
    assert result.violations.shape == (batch_size,)
    assert result.capacity_overflow.shape == (batch_size,)
    assert not bool(jnp.any(result.capacity_overflow))
    assert result.next_state.early_game_active.shape == (batch_size,)
