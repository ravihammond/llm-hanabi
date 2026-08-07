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
from .hierarchy import project_action_hierarchy, reduce_hierarchy
from .plan import ConventionApplicationState, compile_action
from .solver import WorldFold, fold_profiler_worlds, fold_training_worlds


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


@struct.dataclass
class ProfiledClassification:
    """One profiler classification plus projection-owned work evidence."""

    classification: Classification
    training_worlds_visited: jnp.ndarray
    profiler_worlds_visited: jnp.ndarray


@struct.dataclass
class CatalogueProjection:
    """Profiler catalogue projection and aggregate hierarchy work."""

    classification: ActionClassification
    training_worlds_visited: jnp.ndarray
    profiler_worlds_visited: jnp.ndarray


def _classify_worlds(active: jnp.ndarray, worlds: WorldFold) -> Classification:
    """Reduce feasible-world semantic facts to one hierarchy result."""

    playable_state = worlds.justification_states[0]
    non_playable_state = worlds.justification_states[1]
    rule_follow = active & worlds.feasible & (
        playable_state == int(ConventionApplicationState.TRUE)
    )
    rule_violation = (
        active
        & worlds.feasible
        & (non_playable_state != int(ConventionApplicationState.FALSE))
    )
    hierarchy = reduce_hierarchy(rule_follow[None], rule_violation[None])
    return Classification(
        active=active,
        follow=hierarchy.follow,
        violation=hierarchy.violation,
    )


def analyze_action(
    boundary: BoundaryPlan,
    request: HSMEvaluationRequest,
    action_id: jnp.ndarray,
) -> Classification:
    """Analyze one action from the workflow's once-prepared boundary."""

    plan = compile_action(boundary, request, action_id)
    return _classify_worlds(plan.active, fold_training_worlds(plan))


def _analyze_profiler_action(
    boundary: BoundaryPlan,
    request: HSMEvaluationRequest,
    action_id: jnp.ndarray,
) -> ProfiledClassification:
    """Exhaust one action and derive its equivalent training work."""

    plan = compile_action(boundary, request, action_id)
    worlds = fold_profiler_worlds(plan)
    training_worlds_visited = jnp.where(
        plan.active,
        jnp.where(worlds.witness_valid[0], jnp.int8(1), jnp.int8(2)),
        jnp.int8(0),
    )
    return ProfiledClassification(
        classification=_classify_worlds(plan.active, worlds),
        training_worlds_visited=training_worlds_visited,
        profiler_worlds_visited=worlds.worlds_visited,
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
    return project_action_hierarchy(
        classification,
        rule_follow,
        rule_violation,
    )


def project_profiler_catalogue(
    boundary: BoundaryPlan,
    request: HSMEvaluationRequest,
    classification: ActionClassification,
) -> CatalogueProjection:
    """Apply the profiler specialization as independent action-local solves."""

    action_axis = jnp.arange(MAX_ACTIONS, dtype=jnp.int8)
    analyzed = jax.vmap(
        lambda action_id: _analyze_profiler_action(boundary, request, action_id)
    )(action_axis)
    action_classification = analyzed.classification
    play_follow = classification.rule_follow_mask[int(Classifier.PLAY_RESPONSE)]
    play_follow = jnp.where(
        action_classification.active,
        action_classification.follow,
        play_follow,
    )
    play_row = classification.rule_violation_mask[int(Classifier.PLAY_RESPONSE)]
    play_row = jnp.where(
        action_classification.active,
        action_classification.violation,
        play_row,
    )
    rule_follow = classification.rule_follow_mask.at[int(Classifier.PLAY_RESPONSE)].set(
        play_follow
    )
    rule_violation = classification.rule_violation_mask.at[
        int(Classifier.PLAY_RESPONSE)
    ].set(play_row)
    return CatalogueProjection(
        classification=project_action_hierarchy(
            classification,
            rule_follow,
            rule_violation,
        ),
        training_worlds_visited=jnp.sum(
            analyzed.training_worlds_visited,
            dtype=jnp.int32,
        ),
        profiler_worlds_visited=jnp.sum(
            analyzed.profiler_worlds_visited,
            dtype=jnp.int32,
        ),
    )
