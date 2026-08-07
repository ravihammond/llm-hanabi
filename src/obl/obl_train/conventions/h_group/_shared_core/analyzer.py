"""Analyze the first Boundary-0 behavior through both workflow projections.

This module composes private boundary preparation, action-local lowering, the
physical world fold, and violation-wins hierarchy reduction. Its projections
update only the migrated unlicensed-play behavior; all nonzero boundaries and
inactive actions preserve the existing classification.
"""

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
    """Hierarchy-resolved scalar result for one action-local solve.

    Attributes:
        active: Whether the Boundary-0 unlicensed-play rule owns this action.
        follow: Whether the migrated rule classifies the action as Follow.
        violation: Whether the migrated rule classifies the action as Violation.
    """

    active: jnp.ndarray
    follow: jnp.ndarray
    violation: jnp.ndarray


def analyze_action(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    action_id: jnp.ndarray,
) -> Classification:
    """Analyze one action without constructing a profiler action axis."""

    boundary = prepare_boundary(projection, request)
    return _analyze_boundary_action(boundary, request, action_id)


def _analyze_boundary_action(
    boundary: BoundaryPlan,
    request: HSMEvaluationRequest,
    action_id: jnp.ndarray,
) -> Classification:
    """Analyze one action after observer-relative Boundary-0 preparation."""

    plan = compile_action(boundary, request, action_id)
    worlds = fold_feasible_worlds(plan)
    violation = plan.active & worlds.every_world_unlicensed_play
    return Classification(
        active=plan.active,
        follow=jnp.asarray(False, dtype=jnp.bool_),
        violation=violation,
    )


def _resolve_hierarchy(
    classification: ActionClassification,
    rule_violation: jnp.ndarray,
) -> ActionClassification:
    """Resolve Follow and Violation once after updating one rule row."""

    any_violation = jnp.any(rule_violation, axis=0)
    any_follow = jnp.any(classification.rule_follow_mask, axis=0)
    return classification.replace(
        final_follow_mask=any_follow & ~any_violation,
        final_violation_mask=any_violation,
        rule_violation_mask=rule_violation,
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
    return _resolve_hierarchy(classification, rule_violation)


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
    return _resolve_hierarchy(classification, rule_violation)
