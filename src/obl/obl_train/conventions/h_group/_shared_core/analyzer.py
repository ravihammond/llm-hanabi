"""Analyze migrated current play and discard behavior in both projections.

This module composes private boundary preparation, action-local lowering, the
physical world fold, and violation-wins hierarchy reduction. Its projections
update current play, Trash-before-chop, and Early Game behavior. Prompt,
Finesse, and clue-derived history remain owned by later migration tickets.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from ..contract import (
    MAX_ACTIONS,
    MAX_HAND_SIZE,
    ActionClassification,
    Classifier,
    EvidenceFlag,
    HSMEvaluationRequest,
    HSMResult,
)
from .boundary import BoundaryPlan
from .hierarchy import project_action_hierarchy
from .plan import SolverPlan, compile_action
from .solver import (
    TrainingWorldFold,
    WorldFold,
    fold_profiler_worlds,
    fold_training_worlds,
)


@struct.dataclass
class Classification:
    """Migrated current-action facts from one action-local solve.

    Attributes:
        active: Whether the current-action family owns this action.
        play_follow: Current play is a supported ready response.
        play_violation: Current play lacks every supported response.
        trash_follow: Current discard is known Trash or the ordinary chop.
        trash_violation: Current discard is neither permitted target.
        early_follow: Early Game positively licenses this discard.
        early_violation: A retained clue vetoes this Early Game chop discard.
        known_trash: The selected discard is known Trash.
        chop: The selected discard occupies the stable ordinary chop slot.
    """

    active: jnp.ndarray
    play_follow: jnp.ndarray
    play_violation: jnp.ndarray
    trash_follow: jnp.ndarray
    trash_violation: jnp.ndarray
    early_follow: jnp.ndarray
    early_violation: jnp.ndarray
    known_trash: jnp.ndarray
    chop: jnp.ndarray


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


def _ready_play_slot(
    boundary: BoundaryPlan,
    result: HSMResult,
    slot: jnp.ndarray,
) -> jnp.ndarray:
    """Return whether one Stable Card owns an established ready Play."""

    connections = result.play_connections
    identity_axis = jnp.arange(25, dtype=jnp.int16)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    prerequisite_possible = (
        connections.prerequisite_identity_masks[:, :, None]
        & identity_bits[None, None, :]
    ) != 0
    identity_fulfilled = (
        boundary.replay.fireworks[
            boundary.replay.target_boundary,
            identity_axis // 5,
        ]
        > identity_axis % 5
    )
    prerequisite_fulfilled = jnp.all(
        ~prerequisite_possible | identity_fulfilled[None, None, :],
        axis=2,
    )
    prerequisite_axis = jnp.arange(connections.prerequisite_card_ids.shape[1])
    prerequisite_valid = (
        prerequisite_axis[None, :] < connections.prerequisite_count[:, None]
    )
    ready_connection = connections.valid & jnp.all(
        ~prerequisite_valid | prerequisite_fulfilled,
        axis=1,
    )
    return jnp.any(
        ready_connection & (connections.focus_card_id == boundary.hand_card_ids[slot])
    )


def _classify_action(
    boundary: BoundaryPlan,
    result: HSMResult,
    plan: SolverPlan,
    worlds: WorldFold | TrainingWorldFold,
    action_id: jnp.ndarray,
    qualifying_clue_remains: jnp.ndarray,
) -> Classification:
    """Derive current play/discard facts from one exact physical fold."""

    action = jnp.clip(action_id.astype(jnp.int32), 0, MAX_ACTIONS - 1)
    slot = plan.slot.astype(jnp.int32)
    known_query = worlds.feasible & worlds.query_known
    save_peer = (
        (result.card_notes.five_save_identity_mask[slot] != 0)
        | (result.card_notes.two_save_identity_mask[slot] != 0)
        | (result.card_notes.critical_save_identity_mask[slot] != 0)
    )
    play_follow = (
        plan.active
        & plan.is_play
        & (known_query | _ready_play_slot(boundary, result, slot))
        & ~save_peer
    )
    prompt_or_finesse = (
        result.action_classification.rule_follow_mask[
            int(Classifier.PROMPT_RESPONSE), action
        ]
        | result.action_classification.rule_follow_mask[
            int(Classifier.FINESSE_RESPONSE), action
        ]
    )
    play_violation = plan.active & plan.is_play & ~(play_follow | prompt_or_finesse)

    supported = worlds.supported_identity_masks
    known_trash_by_slot = (
        boundary.physical.cell_valid
        & (supported != 0)
        & ((supported & ~boundary.trash_identity_mask) == 0)
    )
    chop_slot = jnp.min(
        jnp.where(
            boundary.physical.cell_valid
            & ~(boundary.literal_gotten | known_trash_by_slot),
            jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32),
            MAX_HAND_SIZE,
        )
    )
    known_trash = plan.active & plan.is_discard & known_trash_by_slot[slot]
    chop = (
        plan.active
        & plan.is_discard
        & (slot == chop_slot)
        & (chop_slot < boundary.hand_size)
    )
    has_known_trash = jnp.any(known_trash_by_slot)
    discard_target = jnp.where(has_known_trash, known_trash, chop)
    trash_follow = plan.active & plan.is_discard & discard_target
    trash_violation = plan.active & plan.is_discard & ~discard_target

    early_follow = (
        plan.active
        & plan.is_discard
        & boundary.early_game
        & (known_trash | (chop & ~qualifying_clue_remains))
    )
    early_violation = (
        plan.active
        & plan.is_discard
        & boundary.early_game
        & chop
        & qualifying_clue_remains
        & ~known_trash
    )
    return Classification(
        active=plan.active,
        play_follow=play_follow,
        play_violation=play_violation,
        trash_follow=trash_follow,
        trash_violation=trash_violation,
        early_follow=early_follow,
        early_violation=early_violation,
        known_trash=known_trash,
        chop=chop,
    )


def analyze_action(
    boundary: BoundaryPlan,
    request: HSMEvaluationRequest,
    action_id: jnp.ndarray,
    result: HSMResult,
    qualifying_clue_remains: jnp.ndarray,
) -> Classification:
    """Analyze one action from the workflow's once-prepared boundary."""

    plan = compile_action(boundary, request, action_id)
    return _classify_action(
        boundary,
        result,
        plan,
        fold_training_worlds(plan),
        action_id,
        qualifying_clue_remains,
    )


def _analyze_profiler_action(
    boundary: BoundaryPlan,
    request: HSMEvaluationRequest,
    action_id: jnp.ndarray,
    result: HSMResult,
) -> ProfiledClassification:
    """Exhaust one action and derive its equivalent training work."""

    plan = compile_action(boundary, request, action_id)
    worlds = fold_profiler_worlds(plan)
    clue_meaning = jnp.any(
        result.action_classification.focused_meaning_mask,
        axis=1,
    )
    tempo = result.action_classification.semantic_evidence_mask[
        :, int(EvidenceFlag.TEMPO)
    ]
    qualifying_clue_remains = jnp.any(
        result.action_classification.final_follow_mask & clue_meaning & ~tempo
    )
    # A feasible false branch is the profiler evidence that training would stop
    # after its first branch; otherwise training must also visit the true branch.
    training_worlds_visited = jnp.where(
        plan.active,
        jnp.where(
            plan.exhaustive_training,
            worlds.worlds_visited,
            jnp.where(
                worlds.feasible & ~worlds.query_known,
                jnp.int8(1),
                jnp.int8(2),
            ),
        ),
        jnp.int8(0),
    )
    return ProfiledClassification(
        classification=_classify_action(
            boundary,
            result,
            plan,
            worlds,
            action_id,
            qualifying_clue_remains,
        ),
        hierarchy_work=HierarchyWork(
            training_worlds_visited=training_worlds_visited,
            profiler_worlds_visited=worlds.worlds_visited,
        ),
    )


def project_selected_action(
    boundary: BoundaryPlan,
    request: HSMEvaluationRequest,
    action_id: jnp.ndarray,
    result: HSMResult,
    qualifying_clue_remains: jnp.ndarray,
) -> ActionClassification:
    """Apply the training specialization to exactly one selected action."""

    classification = result.action_classification
    analyzed = analyze_action(
        boundary,
        request,
        action_id,
        result,
        qualifying_clue_remains,
    )
    safe_action = jnp.clip(action_id.astype(jnp.int32), 0, MAX_ACTIONS - 1)
    rule_follow = classification.rule_follow_mask
    rule_violation = classification.rule_violation_mask
    for classifier, follow, violation in (
        (Classifier.PLAY_RESPONSE, analyzed.play_follow, analyzed.play_violation),
        (
            Classifier.TRASH_BEFORE_CHOP,
            analyzed.trash_follow,
            analyzed.trash_violation,
        ),
        (Classifier.EARLY_GAME, analyzed.early_follow, analyzed.early_violation),
    ):
        row = int(classifier)
        rule_follow = rule_follow.at[row, safe_action].set(
            jnp.where(analyzed.active, follow, rule_follow[row, safe_action])
        )
        rule_violation = rule_violation.at[row, safe_action].set(
            jnp.where(analyzed.active, violation, rule_violation[row, safe_action])
        )
    evidence = classification.semantic_evidence_mask
    evidence = evidence.at[safe_action, int(EvidenceFlag.KNOWN_TRASH_DISCARD)].set(
        jnp.where(
            analyzed.active,
            analyzed.known_trash,
            evidence[safe_action, int(EvidenceFlag.KNOWN_TRASH_DISCARD)],
        )
    )
    evidence = evidence.at[safe_action, int(EvidenceFlag.CHOP_DISCARD)].set(
        jnp.where(
            analyzed.active,
            analyzed.chop,
            evidence[safe_action, int(EvidenceFlag.CHOP_DISCARD)],
        )
    )
    return project_action_hierarchy(
        classification.replace(semantic_evidence_mask=evidence),
        rule_follow,
        rule_violation,
    )


def project_profiler_catalogue(
    boundary: BoundaryPlan,
    request: HSMEvaluationRequest,
    result: HSMResult,
) -> CatalogueProjection:
    """Apply the profiler specialization as independent action-local solves."""

    classification = result.action_classification
    action_axis = jnp.arange(MAX_ACTIONS, dtype=jnp.int8)
    analyzed = jax.vmap(
        lambda action_id: _analyze_profiler_action(
            boundary,
            request,
            action_id,
            result,
        )
    )(action_axis)
    action_classification = analyzed.classification
    rule_follow = classification.rule_follow_mask
    rule_violation = classification.rule_violation_mask
    for classifier, follow, violation in (
        (
            Classifier.PLAY_RESPONSE,
            action_classification.play_follow,
            action_classification.play_violation,
        ),
        (
            Classifier.TRASH_BEFORE_CHOP,
            action_classification.trash_follow,
            action_classification.trash_violation,
        ),
        (
            Classifier.EARLY_GAME,
            action_classification.early_follow,
            action_classification.early_violation,
        ),
    ):
        row = int(classifier)
        rule_follow = rule_follow.at[row].set(
            jnp.where(action_classification.active, follow, rule_follow[row])
        )
        rule_violation = rule_violation.at[row].set(
            jnp.where(action_classification.active, violation, rule_violation[row])
        )
    evidence = classification.semantic_evidence_mask
    evidence = evidence.at[:, int(EvidenceFlag.KNOWN_TRASH_DISCARD)].set(
        jnp.where(
            action_classification.active,
            action_classification.known_trash,
            evidence[:, int(EvidenceFlag.KNOWN_TRASH_DISCARD)],
        )
    )
    evidence = evidence.at[:, int(EvidenceFlag.CHOP_DISCARD)].set(
        jnp.where(
            action_classification.active,
            action_classification.chop,
            evidence[:, int(EvidenceFlag.CHOP_DISCARD)],
        )
    )
    return CatalogueProjection(
        classification=project_action_hierarchy(
            classification.replace(semantic_evidence_mask=evidence),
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
