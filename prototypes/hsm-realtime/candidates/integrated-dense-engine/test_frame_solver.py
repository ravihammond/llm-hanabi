"""Differential checks for the integrated candidate's frame-solver seam."""

from __future__ import annotations

import contextlib
import importlib.util
import io
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from llm_hanabi.game_seed import key_from_game_seed
from obl.obl_train.conventions.h_group.replay import CanonicalReplay
from obl.obl_train.conventions.h_group.solver.capacities import selected_runtime_shape
from obl.obl_train.conventions.h_group.solver.knowledge import solve_knowledge_frame
from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    compile_action_local_plan,
    knowledge_frame_id,
)
from obl.obl_train.conventions.h_group.solver.state import initialize_solver_state
from obl.obl_train.conventions.h_group.solver.vocabulary import KnowledgeFrameKind

_MODULE_PATH = Path(__file__).with_name("frame_solver.py")
_SPEC = importlib.util.spec_from_file_location("integrated_frame_solver", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
frame_solver = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(frame_solver)


def _five_player_literal_plan(seed: int = 0):
    """Compile one five-player Turn-0 literal plan through protected code."""

    with contextlib.redirect_stdout(io.StringIO()):
        import jaxmarl

    environment = jaxmarl.make("hanabi", num_agents=5)
    key = key_from_game_seed(seed)
    _, authority_state = environment.reset(key)
    replay = CanonicalReplay()
    lane = replay.initialize_from_authority(
        generation_id=replay.generation_id(key), authority_state=authority_state
    )
    boundary_index = lane.archive.transition_count.astype(jnp.int16)
    perspective = lane.archive.current_player[boundary_index].astype(jnp.int8)
    request = replay.selected_evaluation_request(
        lane.archive,
        boundary=boundary_index,
        perspective_player=perspective,
        mcvp_enabled=False,
    )
    boundary = replay.prepare(lane.archive, request)
    plan = compile_action_local_plan(
        boundary.replay, request, selected_runtime_shape(5)
    )
    frame_id = knowledge_frame_id(
        request.target_boundary,
        boundary.actor,
        boundary.replay.num_players,
        KnowledgeFrameKind.CURRENT_ACTOR,
    )
    return plan, frame_id


def test_turn_zero_five_player_frame_matches_protected_solver() -> None:
    """Compare exact satisfiability, validity, and supported domains."""

    plan, frame_id = _five_player_literal_plan()
    state = initialize_solver_state(plan)
    expected = solve_knowledge_frame(plan, frame_id, state)
    actual = frame_solver.solve_knowledge_frame_fast(plan, frame_id, state)
    assert bool(actual.valid_input)
    assert bool(actual.frontier_within_bound)
    assert int(actual.frontier_count) <= 8
    assert bool(actual.solution.satisfiable) == bool(expected.satisfiable)
    np.testing.assert_array_equal(actual.solution.card_valid, expected.card_valid)
    np.testing.assert_array_equal(
        actual.solution.identity_domains, expected.identity_domains
    )


def test_jit_matches_eager_on_turn_zero_plan() -> None:
    """Keep the adapter traceable without host control on the timed path."""

    plan, frame_id = _five_player_literal_plan(seed=1)
    state = initialize_solver_state(plan)
    eager = frame_solver.solve_knowledge_frame_fast(plan, frame_id, state)
    compiled = frame_solver.solve_knowledge_frame_fast_jit(plan, frame_id, state)
    jax.block_until_ready(compiled)
    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, eager, compiled)
    )
