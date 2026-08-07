"""Shared semantic rule, hierarchy reducer, and workflow projections."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from ..archive import ObserverReplayProjection
from ..contract import (
    MAX_ACTIONS,
    ActionClassification,
    Classifier,
    HSMEvaluationRequest,
)
from .boundary import BoundaryPlan, prepare_boundary
from .plan import compile_action
from .solver import fold_feasible_worlds


@struct.dataclass
class Classification:
    """Hierarchy-resolved result for one action-local solve."""

    active: jnp.ndarray
    follow: jnp.ndarray
    violation: jnp.ndarray


def analyze_action(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    action_id: jnp.ndarray,
) -> Classification:
    """Run boundary preparation, lowering, physical solve, and reduction."""

    boundary = prepare_boundary(projection, request)
    return _analyze_boundary_action(boundary, request, action_id)


def _analyze_boundary_action(
    boundary: BoundaryPlan,
    request: HSMEvaluationRequest,
    action_id: jnp.ndarray,
) -> Classification:
    """Analyze one action after action-independent preparation."""

    plan = compile_action(boundary, request, action_id)
    worlds = fold_feasible_worlds(plan)
    violation = plan.active & worlds.every_world_unlicensed_play
    return Classification(
        active=plan.active,
        follow=jnp.asarray(False, dtype=jnp.bool_),
        violation=violation,
    )


def project_selected_action(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    action_id: jnp.ndarray,
    classification: ActionClassification,
) -> ActionClassification:
    """Apply the training specialization to exactly one selected action."""

    analyzed = analyze_action(projection, request, action_id)
    safe_action = jnp.clip(action_id.astype(jnp.int32), 0, MAX_ACTIONS - 1)
    rule_violation = classification.rule_violation_mask.at[
        int(Classifier.PLAY_RESPONSE), safe_action
    ].set(
        jnp.where(
            analyzed.active,
            analyzed.violation,
            classification.rule_violation_mask[
                int(Classifier.PLAY_RESPONSE), safe_action
            ],
        )
    )
    any_violation = jnp.any(rule_violation, axis=0)
    any_follow = jnp.any(classification.rule_follow_mask, axis=0)
    return classification.replace(
        final_follow_mask=any_follow & ~any_violation,
        final_violation_mask=any_violation,
        rule_violation_mask=rule_violation,
    )


def project_profiler_catalogue(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    classification: ActionClassification,
) -> ActionClassification:
    """Apply the profiler specialization as independent action-local solves."""

    boundary = prepare_boundary(projection, request)
    action_axis = jnp.arange(MAX_ACTIONS, dtype=jnp.int8)
    analyzed = jax.vmap(
        lambda action_id: _analyze_boundary_action(boundary, request, action_id)
    )(action_axis)
    play_row = classification.rule_violation_mask[int(Classifier.PLAY_RESPONSE)]
    play_row = jnp.where(analyzed.active, analyzed.violation, play_row)
    rule_violation = classification.rule_violation_mask.at[
        int(Classifier.PLAY_RESPONSE)
    ].set(play_row)
    any_violation = jnp.any(rule_violation, axis=0)
    any_follow = jnp.any(classification.rule_follow_mask, axis=0)
    return classification.replace(
        final_follow_mask=any_follow & ~any_violation,
        final_violation_mask=any_violation,
        rule_violation_mask=rule_violation,
    )
