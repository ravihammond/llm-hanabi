"""Measure the bounded propagation kernel separately from the complete HSM.

Run with ``uv run python scripts/benchmark_hgroup_propagation.py``. JAX uses
the available backend, including a configured GPU. Timings are synchronized
whole-batch measurements, never batch duration divided by the number of games.
"""

import argparse
from contextlib import redirect_stdout
import io
import json
import time

import jax
import jax.numpy as jnp
with redirect_stdout(io.StringIO()):
    import jaxmarl

from rl.conventions import h_group
from rl.conventions.h_group import authority, constraint_propagation, game_topology
from rl.conventions.h_group import identity_relationships


def prepare(players, batch_size):
    """Build independent games with retained, physically satisfied supplier clauses.

    Args:
        players: Standard Hanabi player count.
        batch_size: Number of independent games in the compiled call.

    Returns:
        State, literal masks and physical masks for the production kernel.
    """
    # Controlled clauses exercise every observer without capturing any game.
    environment = jaxmarl.make("hanabi", num_agents=players, shuffle_player_order=False)
    keys = jax.random.split(jax.random.PRNGKey(4), batch_size)
    _, public = jax.vmap(environment.reset)(keys)
    machine = h_group.HSM(game_topology.Topology.standard(players))
    state = machine.initialize(public)
    literal, _, physical, _ = authority._current_hand_facts(state, public)
    for observer in range(players):
        actor = jnp.full((batch_size,), (observer + 1) % players, jnp.int32)
        sources = jnp.zeros_like(state.hand_card_ids, dtype=bool).at[:, observer, :2].set(True)
        enabled = jnp.zeros((batch_size, players), bool).at[:, observer].set(True)
        state = identity_relationships.insert_coverage(
            state, jnp.full((batch_size,), 40 + observer), actor,
            physical[:, observer, 0], sources, enabled,
        )
    return state, literal, physical


def measure(players, batch_size, iterations):
    """Compile once and measure persistent storage, scratch, and warm latency.

    Args:
        players: Standard player count.
        batch_size: Number of independent games.
        iterations: Number of synchronized warm calls.

    Returns:
        JSON-compatible measurements explicitly limited to this kernel.
    """
    # Inputs remain dynamic, so compilation cannot replace the calculation by constants.
    arguments = prepare(players, batch_size)
    started = time.perf_counter()
    executable = jax.jit(constraint_propagation.advance).lower(*arguments).compile()
    cold_seconds = time.perf_counter() - started
    jax.block_until_ready(executable(*arguments))
    durations = []
    for _ in range(iterations):
        started = time.perf_counter()
        jax.block_until_ready(executable(*arguments))
        durations.append(time.perf_counter() - started)
    memory = executable.memory_analysis()
    fields = ("argument_size_in_bytes", "output_size_in_bytes", "temp_size_in_bytes", "alias_size_in_bytes")
    sizes = {name: getattr(memory, name) for name in fields}
    persistent = sum(value.nbytes for value in jax.tree.leaves(arguments[0])) // batch_size
    return dict(scope="propagation kernel only", backend=jax.default_backend(),
                players=players, batch_size=batch_size, compile_seconds=cold_seconds,
                persistent_bytes_per_game=persistent, compiled_batch_bytes=sizes,
                temporary_bytes_per_game=memory.temp_size_in_bytes / batch_size,
                whole_batch_seconds=durations, mean_seconds=sum(durations) / iterations,
                maximum_seconds=max(durations))


def main():
    """Read workload arguments and print measurements for the available device."""
    # The same command works locally and on the user's GPU training machine.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--players", type=int, choices=(2, 3, 4, 5), default=5)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args()
    if args.batch_size < 1 or args.iterations < 1:
        parser.error("batch size and iterations must be positive")
    print(json.dumps(measure(args.players, args.batch_size, args.iterations), indent=2))


if __name__ == "__main__":
    main()
