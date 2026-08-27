"""Exact chronological Knowledge from already prepared actor domains."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from obl.obl_train.conventions.h_group.history.interpretation import (
    ChronologicalKnowledgeCompilation,
)
from obl.obl_train.conventions.h_group.replay.limits import MAX_HAND_SIZE
from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    compile_action_local_plan,
)
from obl.obl_train.conventions.h_group.solver.state import initialize_solver_state

_HERE = Path(__file__).resolve().parent
_FRAME_SOLVER_PATH = _HERE.parent / "integrated-dense-engine" / "frame_solver.py"
_SPEC = importlib.util.spec_from_file_location(
    "chronology_direct_frame_solver", _FRAME_SOLVER_PATH
)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"cannot load {_FRAME_SOLVER_PATH}")
frame_solver = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(frame_solver)


class _Projection(NamedTuple):
    """One exact actor-frame hand projection."""

    hand_valid: jax.Array
    hand_card_ids: jax.Array
    candidate_masks: jax.Array
    valid_input: jax.Array
    within_bound: jax.Array
    frontier_count: jax.Array


class DirectChronologicalResult(NamedTuple):
    """Protected-compatible compilation and specialization evidence."""

    compilation: ChronologicalKnowledgeCompilation
    valid_input: jax.Array
    frontier_within_bound: jax.Array
    maximum_frontier_count: jax.Array


def _empty_projection() -> _Projection:
    """Return canonical structural padding for one absent boundary."""

    return _Projection(
        jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.bool_),
        jnp.full((MAX_HAND_SIZE,), -1, dtype=jnp.int8),
        jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.uint32),
        jnp.asarray(True),
        jnp.asarray(True),
        jnp.asarray(0, dtype=jnp.int32),
    )


def _solve_actor_projection(boundary, root_boundary, represented_valid):
    """Solve one literal CURRENT_ACTOR frame without generic table scans."""

    def solve(_):
        born = boundary.replay.card_birth_boundary
        card_valid = (born >= 0) & (born <= root_boundary)
        domains = boundary.actors.identity_domains[root_boundary]
        physical = frame_solver._adaptive_physical_solve(domains, card_valid)
        hand_valid = boundary.actors.hand_valid[root_boundary]
        hand_ids = boundary.actors.hand_card_ids[root_boundary]
        safe_cards = jnp.maximum(hand_ids, 0)
        candidate_masks = jnp.where(
            hand_valid,
            physical.supported_domains[safe_cards],
            jnp.uint32(0),
        )
        return _Projection(
            hand_valid,
            hand_ids,
            candidate_masks,
            physical.valid_input,
            physical.frontier_within_bound,
            physical.frontier_count,
        )

    return lax.cond(represented_valid, solve, lambda _: _empty_projection(), None)


def _compile(boundary, request, shape, *, vectorized: bool):
    """Compile direct actor projections with a static sequential or SIMD map."""

    plan = compile_action_local_plan(boundary.replay, request, shape)
    solver_state = initialize_solver_state(plan)
    root_boundary = jnp.arange(shape.history.target_bound + 1, dtype=jnp.int16)
    represented_valid = root_boundary <= request.target_boundary

    def solve_one(coordinate):
        root, valid = coordinate
        return _solve_actor_projection(boundary, root, valid)

    coordinates = (root_boundary, represented_valid)
    projected = (
        jax.vmap(solve_one)(coordinates)
        if vectorized
        else lax.map(solve_one, coordinates)
    )
    target = request.target_boundary.astype(jnp.int32)
    hand_valid = projected.hand_valid[target]
    hand_ids = projected.hand_card_ids[target]
    compilation = ChronologicalKnowledgeCompilation(
        plan=plan,
        actor_candidate_identity_masks=projected.candidate_masks,
        solver_state=solver_state,
        hand_valid=hand_valid,
        hand_card_ids=hand_ids,
        candidate_identity_masks=projected.candidate_masks[target],
    )
    return DirectChronologicalResult(
        compilation,
        jnp.all(~represented_valid | projected.valid_input),
        jnp.all(~represented_valid | projected.within_bound),
        jnp.max(jnp.where(represented_valid, projected.frontier_count, 0)),
    )


def compile_chronological_knowledge_direct(boundary, request, shape):
    """Compile exact literal Knowledge with a valid-prefix sequential map."""

    return _compile(boundary, request, shape, vectorized=False)


def compile_chronological_knowledge_vmap(boundary, request, shape):
    """Compile exact literal Knowledge with static cross-boundary vectorization."""

    return _compile(boundary, request, shape, vectorized=True)


compile_chronological_knowledge_direct_jit = jax.jit(
    compile_chronological_knowledge_direct, static_argnames=("shape",)
)
compile_chronological_knowledge_vmap_jit = jax.jit(
    compile_chronological_knowledge_vmap, static_argnames=("shape",)
)
