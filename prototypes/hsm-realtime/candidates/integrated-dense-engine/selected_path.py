"""Complete selected-action composition for the leading research prototype."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.history.interpretation import (
    prepare_current_action,
)
from obl.obl_train.conventions.h_group.replay import CanonicalReplay
from obl.obl_train.conventions.h_group.rules.clues.licenses import (
    clue_action_license_capacity,
)
from obl.obl_train.conventions.h_group.solver.capacities import (
    selected_runtime_shape,
)
from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    knowledge_frame_id,
)
from obl.obl_train.conventions.h_group.solver.solve import _prepare_action_plan
from obl.obl_train.conventions.h_group.solver.vocabulary import KnowledgeFrameKind

_ROOT = Path(__file__).parent
_REPLAY = CanonicalReplay()
_SHAPE = selected_runtime_shape(5)


def _load_sibling(name: str):
    """Load one isolated sibling module without package installation."""

    path = _ROOT / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"integrated_{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


chronological = _load_sibling("chronological")
selected_classifier = _load_sibling("selected_classifier")
historical_dense = _load_sibling("historical_dense")
accepted_history = _load_sibling("accepted_history")
current_action = _load_sibling("current_action")


class DensePathResult(NamedTuple):
    """Selected hierarchy output plus specialization and capacity evidence."""

    follows: jax.Array
    violates: jax.Array
    valid_input: jax.Array


def evaluate_selected_action_dense(lane, selected_action_id) -> DensePathResult:
    """Evaluate one five-player action through the complete prototype path."""

    boundary_index = lane.archive.transition_count.astype(jnp.int16)
    request = _REPLAY.selected_evaluation_request(
        lane.archive,
        boundary=boundary_index,
        perspective_player=lane.archive.current_player[boundary_index].astype(
            jnp.int8
        ),
        mcvp_enabled=False,
    )
    boundary = _REPLAY.prepare(lane.archive, request)
    fast_compilation = chronological.compile_chronological_knowledge_fast(
        boundary, request, _SHAPE
    )
    compilation = fast_compilation.compilation
    accepted = accepted_history.interpret_accepted_actions_with_fit(
        boundary, compilation, request
    )
    history = accepted.history
    frame_id = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        boundary.replay.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    context = selected_classifier.build_dense_physical_context(
        history.plan, frame_id
    )
    dense_fixed_point = historical_dense.resolve_mistaken_actions_dense(
        request, history, _SHAPE, context
    )
    fixed_point = dense_fixed_point.resolution
    prepared = prepare_current_action(
        boundary,
        compilation,
        request,
        history,
        fixed_point.disabled_sources,
    )
    current = current_action.compile_current_action_with_fit(
        boundary,
        compilation,
        request,
        prepared,
        selected_action_id,
    )
    finalized = current.finalized
    compact, compact_fit = _prepare_action_plan(
        finalized.plan,
        root_boundary=request.target_boundary,
        selected_action_id=selected_action_id,
        disabled_sources=fixed_point.disabled_sources,
        license_row_capacity=clue_action_license_capacity(
            _SHAPE.topology.num_players, _SHAPE.topology.hand_size
        ),
        physical_predicate_width=_SHAPE.topology.hand_size,
    )
    capacity_fit = (
        fast_compilation.valid_input
        & fast_compilation.frontier_within_bound
        & dense_fixed_point.within_capacity
        & dense_fixed_point.valid_input
        & accepted.accepted_complete_fit
        & current.current_complete_fit
        & compact_fit
        & historical_dense.plan_all_false_certificate(finalized.plan)
    )
    fold = selected_classifier.classify_dense_action_with_context(
        compact,
        context=context,
        frame_id=frame_id,
        selected_action_id=selected_action_id,
        capacity_fit=capacity_fit,
    )
    return DensePathResult(
        fold.final_follow,
        fold.final_violation,
        fold.valid_input,
    )


evaluate_selected_action_dense_jit = jax.jit(evaluate_selected_action_dense)
