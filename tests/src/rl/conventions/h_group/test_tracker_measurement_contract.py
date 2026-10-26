"""Measure current persistent arrays without inheriting retired storage caps."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import HSM
from rl.conventions.h_group.game_topology import Topology
from rl.hsm_profiler import boundary_inspection, compilation
from tests.support.hgroup_benchmark import metrics
from tests.src.rl.conventions.h_group import scenario_support


def _original_initialized_measurement_state(players):
    """Initialize the real standard deal without compiling action consumers.

    Args:
        players: Original standard player count selecting the physical geometry.

    Returns:
        Actual singleton tracker arrays from the canonical compiled initializer.
    """
    # The shared authority builder owns the complete physical deck and scalar
    # normalization. No hand-written ReadyFacts or expected byte counts enter
    # initialization, and no selected update or catalogue is prepared here.
    authority = scenario_support.arranged_authority(players, {})
    batched = boundary_inspection.batch(authority)
    initialize = jax.jit(HSM(Topology.standard(players)).initialize)
    return jax.block_until_ready(initialize(batched))


@pytest.mark.jax
@pytest.mark.parametrize("players", (2, 3, 4, 5))
def test_actual_initialized_arrays_match_profiler_bytes_for_every_topology(players):
    """Count every actual state buffer in each original standard geometry.

    Args:
        players: Original two-through-five-player initialization control.
    """
    # Actual canonical initialization
    # supplies the arrays; this measures persistent storage rather than running
    # selected/catalogue compilation or claiming their temporary-buffer sizes.
    state = _original_initialized_measurement_state(players)

    # NumPy reports the concrete host buffer payload for each game-zero leaf.
    # The profiler must account for every leaf, including empty original banks,
    # without a hard-coded size table, forbidden-field list or numerical cap.
    leaves = jax.tree.leaves(state)
    assert leaves
    expected = sum(np.asarray(leaf[0]).nbytes for leaf in leaves)
    measured = boundary_inspection.state_bytes(state)
    assert isinstance(measured, int)
    assert measured == expected
    assert measured > 0


def _original_compiled_measurement(players, catalogue):
    """Compile the actual original selected or inspection authority ABI.

    Args:
        players: Original two-through-five-player physical topology.
        catalogue: Inspect the canonical catalogue rather than selected update.

    Returns:
        Original initialized arrays, actual executable and synchronized result.
    """
    # Existing adapters own the compiler policy. A selected operation receives
    # a real first-card transition; inspection receives actual engine legality.
    game = scenario_support.Scenario(players, {})
    topology = Topology.standard(players)
    state, before = game.state, game.authority
    if catalogue:
        _, _, legal = scenario_support._actor_inputs(before, game.environment)
        legal = legal[None].astype(jnp.bool_)
        compiled = compilation.compile_catalogue(topology, state, before, legal)
        result = compiled(state, before, legal)
    else:
        after, _ = scenario_support.advance_authority(before, topology.hand_size, game.key)
        compiled = compilation.compile_selected_step(HSM(topology), state, before)
        result = compiled(state, before, after,
            jnp.asarray([topology.hand_size], jnp.int32),
            jnp.asarray([True]), jnp.asarray([False]))
    return state, compiled, jax.block_until_ready(result)


@pytest.mark.jax
@pytest.mark.parametrize("players", (2, 3, 4, 5))
@pytest.mark.parametrize("catalogue", (False, True), ids=("selected", "catalogue"))
def test_original_standard_compilations_report_actual_buffers_separately(players, catalogue):
    """Retain the actual compiler statistics without obsolete tiny caps.

    Args:
        players: Each original standard physical geometry.
        catalogue: Original selected or full canonical inspection operation.
    """
    # Compiler buffers and actual retained arrays are separate observations.
    # The accepted benchmark owns current memory ceilings and process RSS;
    # this original matrix must not revive 600kB or compact-variant thresholds.
    state, compiled, result = _original_compiled_measurement(players, catalogue)
    memory = metrics.executable_memory(compiled)
    assert memory["available"] is True
    fields = memory["size_fields_bytes"]
    names = ("argument_size_in_bytes", "output_size_in_bytes", "temp_size_in_bytes",
             "alias_size_in_bytes", "generated_code_size_in_bytes")
    assert all(isinstance(fields[name], int) and fields[name] >= 0 for name in names)
    assert fields["argument_size_in_bytes"] > 0 and fields["output_size_in_bytes"] > 0
    expected = sum(np.asarray(leaf[0]).nbytes for leaf in jax.tree.leaves(state))
    assert boundary_inspection.state_bytes(state) == expected > 0

    # The executed operation keeps its public output geometry while the
    # compiler's temporary and generated-code sizes remain separately visible.
    verdict = result.result if catalogue else result
    shape = (1, Topology.standard(players).action_count) if catalogue else (1,)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(verdict, name).shape == shape
        assert getattr(verdict, name).dtype == jnp.bool_
    assert not bool(verdict.capacity_overflow.any())
    print({"players": players, "operation": "catalogue" if catalogue else "selected",
           "persistent_array_bytes": expected, "executable": memory})
