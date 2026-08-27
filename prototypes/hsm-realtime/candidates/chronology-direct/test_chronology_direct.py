"""Differential tests for direct chronological Knowledge compilation."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group.history.interpretation import (
    compile_chronological_knowledge,
)
from obl.obl_train.conventions.h_group.solver.capacities import selected_runtime_shape

_HERE = Path(__file__).resolve().parent


def _load(path: Path, name: str):
    """Load one prototype module from its isolated path."""

    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


direct = _load(_HERE / "chronology_direct.py", "tested_direct_chronology")
fixture = _load(
    _HERE.parent / "integrated-dense-engine" / "trusted_fixture.py",
    "tested_direct_fixture",
)


def _prepared(boundary_count: int):
    """Build one trusted source-shaped replay boundary and request."""

    replay, lane = fixture.lane_at_boundary(boundary_count)
    boundary_index = lane.archive.transition_count.astype(jnp.int16)
    request = replay.selected_evaluation_request(
        lane.archive,
        boundary=boundary_index,
        perspective_player=lane.archive.current_player[boundary_index],
        mcvp_enabled=False,
    )
    return replay.prepare(lane.archive, request), request


@pytest.mark.parametrize("boundary_count", [0, 3])
@pytest.mark.parametrize(
    "compiler",
    [
        direct.compile_chronological_knowledge_direct,
        direct.compile_chronological_knowledge_vmap,
    ],
)
def test_direct_compilation_matches_protected(boundary_count, compiler) -> None:
    """Require exact tree equality at the current and historical seams."""

    boundary, request = _prepared(boundary_count)
    shape = selected_runtime_shape(5)
    expected = compile_chronological_knowledge(boundary, request, shape)
    actual = compiler(boundary, request, shape)
    assert bool(actual.valid_input & actual.frontier_within_bound)
    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, expected, actual.compilation)
    )
