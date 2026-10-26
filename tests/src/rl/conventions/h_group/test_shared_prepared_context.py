"""Share original records while keeping observer and owner knowledge apart."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import knowledge
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import (
    observer_attribution_test_support as cases,
)


@pytest.mark.jax
def test_nonzero_observer_uses_one_geometry_column_for_every_owner():
    """Keep observer one isolated while sharing its prepared original bank."""
    # Alice retains an original conditional group; Bob does not. Selecting Bob
    # must neither borrow Alice's group nor use his seat as a local column
    # index.
    game = cases.component_game(cases.observation_case())
    prepare = jax.jit(
        partial(knowledge.prepare_context, topology=Topology.standard(2)))
    full = prepare(game.state, game.authority)
    selected = prepare(
        game.state, game.authority, observer_ids=jnp.asarray([[1]], jnp.int32))

    # Geometry has no modeled-owner axis and belongs only to this context.
    assert full.geometry.focus_position.shape == (1, 2, 64)
    assert selected.geometry.focus_position.shape == (1, 1, 64)
    assert selected.geometry.routes.positions.shape == (1, 1, 64, 5, 4, 5)
    assert selected.geometry.program is not None
    assert not hasattr(game.state, "geometry")
    assert int(full.geometry.focus_position[0, 0, 0]) == 5
    assert int(selected.geometry.focus_position[0, 0, 0]) == -1

    # Compare semantic fields and every saved SELF round, not only final flags.
    for field in ("support", "dependencies", "sources", "feasible", "geometry",
                  "self_count_sources"):
        expected = jax.tree.map(
            lambda value: value[:, 1:2], getattr(full, field))
        for found, wanted in zip(jax.tree.leaves(getattr(selected, field)),
                                 jax.tree.leaves(expected)):
            np.testing.assert_array_equal(found, wanted)
    for field in ("self_support", "self_dependencies", "self_sources"):
        expected = jax.tree.map(
            lambda value: value[:, :, 1:2], getattr(full, field))
        for found, wanted in zip(jax.tree.leaves(getattr(selected, field)),
                                 jax.tree.leaves(expected)):
            np.testing.assert_array_equal(found, wanted)
