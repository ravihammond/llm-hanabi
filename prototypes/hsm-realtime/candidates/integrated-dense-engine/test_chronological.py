"""Differential tests for adaptive chronological Knowledge compilation."""

from __future__ import annotations

import contextlib
import importlib.util
import io
from pathlib import Path

import jax
import jax.numpy as jnp

from llm_hanabi.game_seed import key_from_game_seed
from obl.obl_train.conventions.h_group.history.interpretation import (
    compile_chronological_knowledge,
)
from obl.obl_train.conventions.h_group.profiler.trusted_preset_games import (
    load_trusted_preset_games,
)
from obl.obl_train.conventions.h_group.replay import CanonicalReplay
from obl.obl_train.conventions.h_group.solver.capacities import selected_runtime_shape

_ROOT = Path(__file__).parent
_SPEC = importlib.util.spec_from_file_location(
    "integrated_chronological", _ROOT / "chronological.py"
)
assert _SPEC is not None and _SPEC.loader is not None
chronological = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(chronological)


def _lane_at_boundary(boundary_count: int, seed: int = 0):
    """Build a trusted five-player archive prefix without HSM evaluation."""

    with contextlib.redirect_stdout(io.StringIO()):
        import jaxmarl

    environment = jaxmarl.make("hanabi", num_agents=5)
    key = key_from_game_seed(seed)
    _, authority = environment.reset(key)
    replay = CanonicalReplay()
    lane = replay.initialize_from_authority(
        generation_id=replay.generation_id(key), authority_state=authority
    )
    actions = load_trusted_preset_games(seed + 1)[seed].canonical_action_ids
    for action in actions[:boundary_count]:
        lane = replay.advance(
            lane, selected_action_id=jnp.asarray(action, dtype=jnp.int8)
        )
    return replay, lane


def _prepared(boundary_count: int, seed: int = 0):
    """Return one observer-relative selected request and prepared boundary."""

    replay, lane = _lane_at_boundary(boundary_count, seed)
    boundary_index = lane.archive.transition_count.astype(jnp.int16)
    request = replay.selected_evaluation_request(
        lane.archive,
        boundary=boundary_index,
        perspective_player=lane.archive.current_player[boundary_index],
        mcvp_enabled=False,
    )
    return replay.prepare(lane.archive, request), request


def _assert_compilation_equal(expected, actual) -> None:
    """Compare every protected compilation leaf exactly."""

    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, expected, actual)
    )


def test_turn_zero_chronological_compilation_matches() -> None:
    """Turn zero covers the severe no-history path."""

    boundary, request = _prepared(0)
    shape = selected_runtime_shape(5)
    expected = compile_chronological_knowledge(boundary, request, shape)
    actual = chronological.compile_chronological_knowledge_fast(
        boundary, request, shape
    )
    assert bool(actual.valid_input & actual.frontier_within_bound)
    _assert_compilation_equal(expected, actual.compilation)


def test_three_turn_chronological_compilation_matches() -> None:
    """A trusted history exercises distinct historical actor frames."""

    boundary, request = _prepared(3)
    shape = selected_runtime_shape(5)
    expected = compile_chronological_knowledge(boundary, request, shape)
    actual = chronological.compile_chronological_knowledge_fast(
        boundary, request, shape
    )
    assert bool(actual.valid_input & actual.frontier_within_bound)
    assert int(actual.maximum_frontier_count) <= 8
    _assert_compilation_equal(expected, actual.compilation)
