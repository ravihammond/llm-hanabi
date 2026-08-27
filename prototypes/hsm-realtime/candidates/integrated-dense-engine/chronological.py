"""Exact chronological-knowledge adapter using the frontier DP component."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.history.interpretation import (
    ChronologicalKnowledgeCompilation,
    _map_valid_prefix,
)
from obl.obl_train.conventions.h_group.replay.limits import MAX_HAND_SIZE
from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    compile_action_local_plan,
    knowledge_frame_id,
)
from obl.obl_train.conventions.h_group.solver.state import initialize_solver_state
from obl.obl_train.conventions.h_group.solver.vocabulary import KnowledgeFrameKind

_ROOT = Path(__file__).parent
_SPEC = importlib.util.spec_from_file_location(
    "integrated_frame_solver_for_chronology", _ROOT / "frame_solver.py"
)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError("cannot load frame_solver.py")
frame_solver = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(frame_solver)


class _RootProjection(NamedTuple):
    """One historical actor-hand projection and specialization evidence."""

    hand_valid: jax.Array
    hand_card_ids: jax.Array
    candidate_masks: jax.Array
    valid_input: jax.Array
    within_bound: jax.Array
    frontier_count: jax.Array


class FastChronologicalResult(NamedTuple):
    """Protected-compatible compilation plus exact specialization status."""

    compilation: ChronologicalKnowledgeCompilation
    valid_input: jax.Array
    frontier_within_bound: jax.Array
    maximum_frontier_count: jax.Array


def _project_root(
    root_id,
    represented_valid,
    represented_boundary,
    represented_actor,
    boundary,
    request,
    plan,
    solver_state,
    current_projection,
):
    """Solve or reuse one valid chronological actor hand."""

    root_boundary = represented_boundary[root_id]
    root_actor = represented_actor[root_id]

    def project_valid(_):
        hand_ids = boundary.actors.hand_card_ids[root_boundary]
        hand_valid = boundary.actors.hand_valid[root_boundary]
        same_current = (root_boundary == request.target_boundary) & (
            root_actor == boundary.actor
        )

        def solve_historical(_):
            frame_id = knowledge_frame_id(
                root_boundary,
                root_actor,
                boundary.replay.num_players,
                KnowledgeFrameKind.CURRENT_ACTOR,
            )
            result = frame_solver.solve_knowledge_frame_fast(
                plan, frame_id, solver_state
            )
            safe_cards = jnp.maximum(hand_ids, 0)
            masks = jnp.where(
                hand_valid,
                result.solution.identity_domains[safe_cards],
                jnp.uint32(0),
            )
            return _RootProjection(
                hand_valid,
                hand_ids,
                masks,
                result.valid_input,
                result.frontier_within_bound,
                result.frontier_count,
            )

        return jax.lax.cond(
            same_current, lambda _: current_projection, solve_historical, None
        )

    return jax.lax.cond(
        represented_valid[root_id],
        project_valid,
        lambda _: _RootProjection(
            jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.bool_),
            jnp.full((MAX_HAND_SIZE,), -1, dtype=jnp.int8),
            jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.uint32),
            jnp.asarray(True),
            jnp.asarray(True),
            jnp.asarray(0, dtype=jnp.int32),
        ),
        None,
    )


def compile_chronological_knowledge_fast(boundary, request, shape):
    """Compile the current protected literal plan with adaptive exact frames."""

    archive = boundary.replay
    plan = compile_action_local_plan(archive, request, shape)
    frame_id = knowledge_frame_id(
        request.target_boundary,
        boundary.actor,
        archive.num_players,
        KnowledgeFrameKind.CURRENT_ACTOR,
    )
    solver_state = initialize_solver_state(plan)
    current = frame_solver.solve_knowledge_frame_fast(plan, frame_id, solver_state)
    hand_valid = boundary.actors.hand_valid[request.target_boundary]
    hand_ids = boundary.hand_card_ids
    safe_cards = jnp.maximum(hand_ids, 0)
    candidate_masks = jnp.where(
        hand_valid,
        current.solution.identity_domains[safe_cards],
        jnp.uint32(0),
    )
    current_projection = _RootProjection(
        hand_valid,
        hand_ids,
        candidate_masks,
        current.valid_input,
        current.frontier_within_bound,
        current.frontier_count,
    )
    represented_boundary = jnp.arange(
        shape.history.target_bound + 1, dtype=jnp.int16
    )
    represented_valid = represented_boundary <= request.target_boundary
    represented_actor = boundary.actors.actor[represented_boundary]
    empty = _RootProjection(
        jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.bool_),
        jnp.full((MAX_HAND_SIZE,), -1, dtype=jnp.int8),
        jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.uint32),
        jnp.asarray(True),
        jnp.asarray(True),
        jnp.asarray(0, dtype=jnp.int32),
    )
    projected = _map_valid_prefix(
        represented_valid,
        empty,
        lambda root: _project_root(
            root,
            represented_valid,
            represented_boundary,
            represented_actor,
            boundary,
            request,
            plan,
            solver_state,
            current_projection,
        ),
    )
    compilation = ChronologicalKnowledgeCompilation(
        plan=plan,
        actor_candidate_identity_masks=projected.candidate_masks,
        solver_state=solver_state,
        hand_valid=hand_valid,
        hand_card_ids=hand_ids,
        candidate_identity_masks=candidate_masks,
    )
    return FastChronologicalResult(
        compilation=compilation,
        valid_input=jnp.all(~represented_valid | projected.valid_input),
        frontier_within_bound=jnp.all(
            ~represented_valid | projected.within_bound
        ),
        maximum_frontier_count=jnp.max(
            jnp.where(represented_valid, projected.frontier_count, 0)
        ),
    )
