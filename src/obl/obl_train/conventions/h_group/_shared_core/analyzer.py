"""Analyze the first literal-history behavior through both workflow projections.

This module composes private boundary preparation, action-local lowering, the
physical world fold, and violation-wins hierarchy reduction. Its projections
update only the migrated clue-free play behavior; clue-derived convention
history remains with the legacy semantic migration owned by issue #206.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from ..contract import (
    MAX_ACTIONS,
    ActionClassification,
    Classifier,
    HSMEvaluationRequest,
)
from .boundary import BoundaryPlan
from .plan import ConventionApplicationState, compile_action
from .solver import fold_feasible_worlds


@struct.dataclass
class Classification:
    """Hierarchy-resolved scalar result for one action-local solve.

    Attributes:
        active: Whether the clue-free play rule owns this action.
        follow: Whether the migrated rule classifies the action as Follow.
        violation: Whether the migrated rule classifies the action as Violation.
    """

    active: jnp.ndarray
    follow: jnp.ndarray
    violation: jnp.ndarray


def analyze_action(
    boundary: BoundaryPlan,
    request: HSMEvaluationRequest,
    action_id: jnp.ndarray,
) -> Classification:
    """Analyze one action from the workflow's once-prepared boundary."""

    return _analyze_boundary_action(boundary, request, action_id)


def _analyze_boundary_action(
    boundary: BoundaryPlan,
    request: HSMEvaluationRequest,
    action_id: jnp.ndarray,
) -> Classification:
    """Analyze one action after observer-relative boundary preparation."""

    plan = compile_action(boundary, request, action_id)
    worlds = fold_feasible_worlds(plan)
    playable_state = worlds.justification_states[0]
    non_playable_state = worlds.justification_states[1]
    follow = plan.active & (
        playable_state == int(ConventionApplicationState.TRUE)
    )
    # Complementary applications are unresolved together. Violation therefore
    # requires both that playable is not proven and non-playable remains possible.
    violation = (
        plan.active
        & worlds.feasible
        & (playable_state != int(ConventionApplicationState.TRUE))
        & (non_playable_state != int(ConventionApplicationState.FALSE))
    )
    return Classification(
        active=plan.active,
        follow=follow,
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
    boundary: BoundaryPlan,
    request: HSMEvaluationRequest,
    action_id: jnp.ndarray,
    classification: ActionClassification,
) -> ActionClassification:
    """Apply the training specialization to exactly one selected action."""

    analyzed = analyze_action(boundary, request, action_id)
    safe_action = jnp.clip(action_id.astype(jnp.int32), 0, MAX_ACTIONS - 1)
    rule_follow = classification.rule_follow_mask.at[
        int(Classifier.PLAY_RESPONSE), safe_action
    ].set(
        jnp.where(
            analyzed.active,
            analyzed.follow,
            classification.rule_follow_mask[int(Classifier.PLAY_RESPONSE), safe_action],
        )
    )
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
    return _resolve_hierarchy(
        classification.replace(rule_follow_mask=rule_follow),
        rule_violation,
    )


def project_profiler_catalogue(
    boundary: BoundaryPlan,
    request: HSMEvaluationRequest,
    classification: ActionClassification,
) -> ActionClassification:
    """Apply the profiler specialization as independent action-local solves."""

    action_axis = jnp.arange(MAX_ACTIONS, dtype=jnp.int8)
    analyzed = jax.vmap(
        lambda action_id: _analyze_boundary_action(boundary, request, action_id)
    )(action_axis)
    play_follow = classification.rule_follow_mask[int(Classifier.PLAY_RESPONSE)]
    play_follow = jnp.where(analyzed.active, analyzed.follow, play_follow)
    play_row = classification.rule_violation_mask[int(Classifier.PLAY_RESPONSE)]
    play_row = jnp.where(analyzed.active, analyzed.violation, play_row)
    rule_follow = classification.rule_follow_mask.at[int(Classifier.PLAY_RESPONSE)].set(
        play_follow
    )
    rule_violation = classification.rule_violation_mask.at[
        int(Classifier.PLAY_RESPONSE)
    ].set(play_row)
    return _resolve_hierarchy(
        classification.replace(rule_follow_mask=rule_follow),
        rule_violation,
    )
