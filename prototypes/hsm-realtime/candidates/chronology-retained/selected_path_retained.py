"""Integrated selected-action prototype with persistent exact chronology."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.history.interpretation import (
    prepare_current_action,
)
from obl.obl_train.conventions.h_group.replay import HGroupLaneState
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
    """Load one existing isolated prototype module read-only."""

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


retained = _load(_HERE / "chronology_retained.py", "retained_chronology_core")
integrated = _load(
    _HERE.parent / "integrated-dense-engine" / "selected_path.py",
    "retained_base_selected_path",
)


class RetainedSelectedResult(NamedTuple):
    """Selected hierarchy output, persistent state, and schedule evidence."""

    follows: jax.Array
    violates: jax.Array
    valid_input: jax.Array
    state: retained.RetainedChronologyState
    protocol_valid: jax.Array
    used_full_rebuild: jax.Array
    used_adaptive_fallback: jax.Array
    solved_root_count: jax.Array


class RetainedSelectedCarry(NamedTuple):
    """Atomically paired archive lane and opaque retained chronology state."""

    lane: HGroupLaneState
    state: retained.RetainedChronologyState


def initialize_selected_state(lane):
    """Initialize the retained state paired with a boundary-zero lane."""

    return retained.empty_retained_chronology_state(
        lane.archive.generation_id, integrated._SHAPE
    )


def initialize_selected_carry(lane):
    """Create the supported boundary-zero archive/state carry."""

    return RetainedSelectedCarry(lane, initialize_selected_state(lane))


def _compile_selected_plan(boundary, request, chronology, selected_action_id):
    """Run the existing integrated semantic stages after retained chronology."""

    compilation = chronology.compilation
    accepted = integrated.accepted_history.interpret_accepted_actions_with_fit(
        boundary, compilation, request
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
    dense_fixed = integrated.historical_dense.resolve_mistaken_actions_dense(
        request, history, integrated._SHAPE, context
    )
    fixed = dense_fixed.resolution
    prepared = prepare_current_action(
        boundary,
        compilation,
        request,
        history,
        fixed.disabled_sources,
    )
    current = integrated.current_action.compile_current_action_with_fit(
        boundary, compilation, request, prepared, selected_action_id
    )
    compact, compact_fit = _prepare_action_plan(
        current.finalized.plan,
        root_boundary=request.target_boundary,
        selected_action_id=selected_action_id,
        disabled_sources=fixed.disabled_sources,
        license_row_capacity=clue_action_license_capacity(5, 4),
        physical_predicate_width=4,
    )
    fit = (
        chronology.validity.exact_output
        & dense_fixed.within_capacity
        & dense_fixed.valid_input
        & accepted.accepted_complete_fit
        & current.current_complete_fit
        & compact_fit
        & integrated.historical_dense.plan_all_false_certificate(
            current.finalized.plan
        )
    )
    fold = integrated.selected_classifier.classify_dense_action_with_context(
        compact,
        context=context,
        frame_id=frame_id,
        selected_action_id=selected_action_id,
        capacity_fit=fit,
    )
    return fold


def _selected_output_valid(chronology, semantic_valid):
    """Conjoin exact retained evidence with downstream semantic validity."""

    return (
        chronology.validity.exact_output
        & chronology.validity.protocol_valid
        & semantic_valid
    )


def evaluate_selected_action_retained(
    lane, selected_action_id, state, *, mcvp_enabled: bool = False
):
    """Evaluate one complete five-player action and return updated chronology."""

    boundary_index = lane.archive.transition_count.astype(jnp.int16)
    request = integrated._REPLAY.selected_evaluation_request(
        lane.archive,
        boundary=boundary_index,
        perspective_player=lane.archive.current_player[boundary_index].astype(
            jnp.int8
        ),
        mcvp_enabled=mcvp_enabled,
    )
    boundary = integrated._REPLAY.prepare(lane.archive, request)
    chronology = retained.compile_chronological_knowledge_retained(
        boundary, request, state, integrated._SHAPE
    )
    fold = _compile_selected_plan(
        boundary, request, chronology, selected_action_id
    )
    valid = _selected_output_valid(chronology, fold.valid_input)
    return RetainedSelectedResult(
        fold.final_follow,
        fold.final_violation,
        valid,
        chronology.state,
        chronology.validity.protocol_valid,
        chronology.validity.used_full_rebuild,
        chronology.validity.used_adaptive_fallback,
        chronology.validity.solved_root_count,
    )


def _prepare_selected_input(lane, *, mcvp_enabled: bool):
    """Build one selected request and prepared boundary for batched routing."""

    boundary_index = lane.archive.transition_count.astype(jnp.int16)
    request = integrated._REPLAY.selected_evaluation_request(
        lane.archive,
        boundary=boundary_index,
        perspective_player=lane.archive.current_player[boundary_index].astype(
            jnp.int8
        ),
        mcvp_enabled=mcvp_enabled,
    )
    return integrated._REPLAY.prepare(lane.archive, request), request


def evaluate_selected_action_retained_batch(
    lanes, selected_action_ids, states, *, mcvp_enabled: bool = False
):
    """Evaluate lanes with one batch-level chronology schedule decision."""

    boundaries, requests = jax.vmap(
        lambda lane: _prepare_selected_input(
            lane, mcvp_enabled=mcvp_enabled
        )
    )(lanes)
    chronology = retained.compile_chronological_knowledge_retained_batch(
        boundaries, requests, states, integrated._SHAPE
    )
    folds = jax.vmap(_compile_selected_plan)(
        boundaries, requests, chronology, selected_action_ids
    )
    valid = _selected_output_valid(chronology, folds.valid_input)
    return RetainedSelectedResult(
        folds.final_follow,
        folds.final_violation,
        valid,
        chronology.state,
        chronology.validity.protocol_valid,
        chronology.validity.used_full_rebuild,
        chronology.validity.used_adaptive_fallback,
        chronology.validity.solved_root_count,
    )


def evaluate_and_advance_selected_carry(
    carry, selected_action_id, *, mcvp_enabled: bool = False
):
    """Atomically adopt archive/state only after an exact valid evaluation."""

    result = evaluate_selected_action_retained(
        carry.lane,
        selected_action_id,
        carry.state,
        mcvp_enabled=mcvp_enabled,
    )
    # Archive advance is pure: an invalid result computes this value
    # speculatively but never adopts either its archive or chronology state.
    advanced = RetainedSelectedCarry(
        integrated._REPLAY.advance(
            carry.lane, selected_action_id=selected_action_id
        ),
        result.state,
    )
    next_carry = jax.lax.cond(
        result.valid_input,
        lambda values: values[0],
        lambda values: values[1],
        (advanced, carry),
    )
    return next_carry, result


evaluate_selected_action_retained_jit = jax.jit(
    evaluate_selected_action_retained, static_argnames=("mcvp_enabled",)
)
evaluate_selected_action_retained_batch_jit = jax.jit(
    evaluate_selected_action_retained_batch,
    static_argnames=("mcvp_enabled",),
)
evaluate_and_advance_selected_carry_jit = jax.jit(
    evaluate_and_advance_selected_carry,
    static_argnames=("mcvp_enabled",),
)
