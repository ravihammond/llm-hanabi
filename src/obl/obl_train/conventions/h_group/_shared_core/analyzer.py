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
from .solver import (
    TrainingWorldFold,
    WorldFold,
    fold_profiler_worlds,
    fold_training_worlds,
)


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
    """One profiler classification plus projection-owned work evidence.

    Attributes:
        classification: Hierarchy result for one catalogue action.
        hierarchy_work: Training-equivalent and exhaustive profiler branch work.
    """

    classification: Classification
    hierarchy_work: "HierarchyWork"


@struct.dataclass
class HierarchyWork:
    """Semantic-branch work for both hierarchy projections.

    Attributes:
        training_worlds_visited: Branches training needs before the pair is final.
        profiler_worlds_visited: Branches the exhaustive profiler evaluates.
    """

    training_worlds_visited: jnp.ndarray
    profiler_worlds_visited: jnp.ndarray


@struct.dataclass
class CatalogueProjection:
    """Profiler catalogue projection and aggregate hierarchy work.

    Attributes:
        classification: Hierarchy-resolved catalogue classification.
        hierarchy_work: Aggregate branch work across active catalogue actions.
    """

    classification: ActionClassification
    hierarchy_work: HierarchyWork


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


def _classify_training_worlds(
    active: jnp.ndarray,
    worlds: TrainingWorldFold,
) -> Classification:
    """Reduce the minimal selected-action fold to one hierarchy result."""

    hierarchy = reduce_hierarchy(
        (active & worlds.feasible & ~worlds.false_feasible)[None],
        (active & worlds.false_feasible)[None],
    )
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
    return _classify_training_worlds(plan.active, fold_training_worlds(plan))


def _analyze_profiler_action(
    boundary: BoundaryPlan,
    request: HSMEvaluationRequest,
    action_id: jnp.ndarray,
) -> ProfiledClassification:
    """Exhaust one action and derive its equivalent training work."""

    plan = compile_action(boundary, request, action_id)
    worlds = fold_profiler_worlds(plan)
    # A feasible false branch is the profiler evidence that training would stop
    # after its first branch; otherwise training must also visit the true branch.
    training_worlds_visited = jnp.where(
        plan.active,
        jnp.where(
            worlds.feasible & ~worlds.query_known,
            jnp.int8(1),
            jnp.int8(2),
        ),
        jnp.int8(0),
    )
    return ProfiledClassification(
        classification=_classify_worlds(plan.active, worlds),
        hierarchy_work=HierarchyWork(
            training_worlds_visited=training_worlds_visited,
            profiler_worlds_visited=worlds.worlds_visited,
        ),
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
        hierarchy_work=HierarchyWork(
            training_worlds_visited=jnp.sum(
                analyzed.hierarchy_work.training_worlds_visited,
                dtype=jnp.int32,
            ),
            profiler_worlds_visited=jnp.sum(
                analyzed.hierarchy_work.profiler_worlds_visited,
                dtype=jnp.int32,
            ),
        ),
    )
