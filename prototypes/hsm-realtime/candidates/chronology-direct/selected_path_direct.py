"""Integrated selected-action diagnostic using direct chronological Knowledge."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.history.interpretation import (
    prepare_current_action,
)
from obl.obl_train.conventions.h_group.rules.clues.licenses import (
    clue_action_license_capacity,
)
from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    knowledge_frame_id,
)
from obl.obl_train.conventions.h_group.solver.solve import _prepare_action_plan
from obl.obl_train.conventions.h_group.solver.vocabulary import KnowledgeFrameKind

_HERE = Path(__file__).resolve().parent


def _load(path: Path, name: str):
    """Load one isolated prototype module without package installation."""

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


direct = _load(_HERE / "chronology_direct.py", "direct_selected_chronology")
integrated = _load(
    _HERE.parent / "integrated-dense-engine" / "selected_path.py",
    "direct_base_selected_path",
)


def _evaluate_selected_action(lane, selected_action_id, *, vectorized):
    """Evaluate the integrated path with one direct chronology schedule."""

    boundary_index = lane.archive.transition_count.astype(jnp.int16)
    request = integrated._REPLAY.selected_evaluation_request(
        lane.archive,
        boundary=boundary_index,
        perspective_player=lane.archive.current_player[boundary_index].astype(
            jnp.int8
        ),
        mcvp_enabled=False,
    )
    boundary = integrated._REPLAY.prepare(lane.archive, request)
    compiler = (
        direct.compile_chronological_knowledge_vmap
        if vectorized
        else direct.compile_chronological_knowledge_direct
    )
    fast = compiler(boundary, request, integrated._SHAPE)
    accepted = integrated.accepted_history.interpret_accepted_actions_with_fit(
        boundary, fast.compilation, request
    )
    history = accepted.history
    frame_id = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        boundary.replay.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    context = integrated.selected_classifier.build_dense_physical_context(
        history.plan, frame_id
    )
    dense_fixed_point = integrated.historical_dense.resolve_mistaken_actions_dense(
        request, history, integrated._SHAPE, context
    )
    fixed_point = dense_fixed_point.resolution
    prepared = prepare_current_action(
        boundary,
        fast.compilation,
        request,
        history,
        fixed_point.disabled_sources,
    )
    current = integrated.current_action.compile_current_action_with_fit(
        boundary, fast.compilation, request, prepared, selected_action_id
    )
    finalized = current.finalized
    compact, compact_fit = _prepare_action_plan(
        finalized.plan,
        root_boundary=request.target_boundary,
        selected_action_id=selected_action_id,
        disabled_sources=fixed_point.disabled_sources,
        license_row_capacity=clue_action_license_capacity(5, 4),
        physical_predicate_width=4,
    )
    fit = (
        fast.valid_input
        & fast.frontier_within_bound
        & dense_fixed_point.within_capacity
        & dense_fixed_point.valid_input
        & accepted.accepted_complete_fit
        & current.current_complete_fit
        & compact_fit
        & integrated.historical_dense.plan_all_false_certificate(finalized.plan)
    )
    fold = integrated.selected_classifier.classify_dense_action_with_context(
        compact,
        context=context,
        frame_id=frame_id,
        selected_action_id=selected_action_id,
        capacity_fit=fit,
    )
    return integrated.DensePathResult(
        fold.final_follow, fold.final_violation, fold.valid_input
    )


def evaluate_selected_action_direct(lane, selected_action_id):
    """Evaluate the selected path with a valid-prefix sequential map."""

    return _evaluate_selected_action(lane, selected_action_id, vectorized=False)


def evaluate_selected_action_vmap(lane, selected_action_id):
    """Evaluate the selected path with full-capacity frame vectorization."""

    return _evaluate_selected_action(lane, selected_action_id, vectorized=True)


evaluate_selected_action_direct_jit = jax.jit(evaluate_selected_action_direct)
evaluate_selected_action_vmap_jit = jax.jit(evaluate_selected_action_vmap)
