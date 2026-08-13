"""Analyze migrated current actions through both retained projections.

This module consumes canonical boundary preparation, action-local lowering, the
physical world fold, and violation-wins hierarchy reduction. Its projections
update direct focused clues, Prompt/Finesse connections and responses, Good
Touch, Save Principle, static MCVP, current play, Trash-before-chop, and Early
Game behavior.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from flax import struct

from ..contract import (
    MAX_ACTIONS,
    MAX_HAND_SIZE,
    ActionClassification,
    Classifier,
    EvidenceFlag,
    FollowViolation,
    HSMResult,
    ObligationKind,
)
from ..replay import (
    ActionKind,
    HSMEvaluationRequest,
    PreparedReplayBoundary,
    select_chop_slot,
)
from .clue_availability import direct_qualifying_clue_remains
from .connections import (
    current_obligation_candidate_card_ids,
    effective_gotten,
)
from .hierarchy import project_action_hierarchy, reduce_hierarchy
from .physical import copy_supported_identity_membership
from .plan import SolverPlan, compile_action
from .solver import (
    TrainingWorldFold,
    WorldFold,
    fold_profiler_worlds,
    fold_training_worlds,
)

if TYPE_CHECKING:
    from ..compiler import SelectedActionSemantics


def _known_trash(
    candidate_membership: jnp.ndarray,
    trash_identity_membership: jnp.ndarray,
    valid: jnp.ndarray,
) -> jnp.ndarray:
    """Return cards whose every observer-possible identity is Trash."""

    return (
        valid
        & jnp.any(candidate_membership, axis=-1)
        & jnp.all(~candidate_membership | trash_identity_membership, axis=-1)
    )


def is_early_game(
    boundary: PreparedReplayBoundary,
    target: jnp.ndarray,
) -> jnp.ndarray:
    """Return whether no prior non-Trash ordinary chop discard occurred.

    Historical hands use the acting player's prepared pre-action knowledge.
    Exact copy support is solved here, downstream of canonical replay.
    """

    projection = boundary.replay

    def classify_prior(index: jnp.ndarray, early_game: jnp.ndarray) -> jnp.ndarray:
        """Inspect one prior transition while Early Game can still end."""

        def classify_discard(current: jnp.ndarray) -> jnp.ndarray:
            """Clear Early Game for a non-Trash ordinary chop discard."""

            prepared = boundary.actors
            hands = prepared.hand_card_ids[index]
            valid = prepared.hand_valid[index]
            candidate_masks = prepared.candidate_identity_masks[index]
            identity_axis = jnp.arange(25, dtype=jnp.uint32)
            identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis)
            candidate_membership = copy_supported_identity_membership(
                (candidate_masks[:, None] & identity_bits[None, :]) != 0,
                valid,
                prepared.remaining_identity_counts[index],
            )
            known_trash = _known_trash(
                candidate_membership,
                prepared.trash_identity_membership[index],
                valid,
            )
            gotten = prepared.literal_gotten[index]
            chop_slot = select_chop_slot(valid, gotten | known_trash)
            safe_chop = jnp.clip(chop_slot, 0, MAX_HAND_SIZE - 1)
            is_non_trash_chop = (
                (chop_slot < projection.hand_size)
                & (projection.transition_card_id[index] == hands[safe_chop])
                & ~known_trash[safe_chop]
            )
            return current & ~is_non_trash_chop

        inspect = early_game & (
            projection.transition_action_kind[index] == int(ActionKind.DISCARD)
        )
        return jax.lax.cond(
            inspect,
            classify_discard,
            lambda current: current,
            early_game,
        )

    return jax.lax.fori_loop(
        0,
        target.astype(jnp.int32),
        classify_prior,
        jnp.asarray(True, dtype=jnp.bool_),
    )


@struct.dataclass
class CurrentActionFacts:
    """Migrated current-action facts from one action-local solve.

    Attributes:
        active: Whether the current-action family owns this action.
        play_follow: Current play is a supported ready response.
        play_violation: Current play lacks every supported response.
        prompt_follow: Current play answers a surviving Prompt obligation.
        finesse_follow: Current play answers a surviving Finesse obligation.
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
    prompt_follow: jnp.ndarray
    finesse_follow: jnp.ndarray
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

    classification: CurrentActionFacts
    hierarchy_work: "HierarchyWork"


@struct.dataclass
class HierarchyWork:
    """Semantic-branch work for both hierarchy projections.

    Attributes:
        training_worlds_visited: Branches training needs before the pair is final.
        profiler_worlds_visited: Branches the exhaustive profiler evaluates.
        local_propagation_steps: Incident cardinality constraints processed.
    """

    training_worlds_visited: jnp.ndarray
    profiler_worlds_visited: jnp.ndarray
    local_propagation_steps: jnp.ndarray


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
    boundary: PreparedReplayBoundary,
    semantics: SelectedActionSemantics,
    slot: jnp.ndarray,
) -> jnp.ndarray:
    """Return whether the Stable Card in one HSM Hand Slot has a ready Play.

    A Play Connection is ready only when every identity allowed for each valid
    prerequisite is already below the corresponding firework. A Grounded
    Repair that makes the focus physically ambiguous must itself establish an
    immediately playable identity; ordinary clue ambiguity remains
    convention-resolved.

    Args:
        boundary: Prepared observer-relative hand geometry and public stacks.
        semantics: Width-one semantic state containing established connections.
        slot: Scalar HSM Hand Slot selected by the play action.

    Returns:
        Whether an established ready connection owns the selected Stable Card.
    """

    identity_axis = jnp.arange(25, dtype=jnp.int16)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    prerequisite_possible = (
        semantics.connection_prerequisite_identity_masks[:, :, None]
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
    prerequisite_axis = jnp.arange(
        semantics.connection_prerequisite_identity_masks.shape[1]
    )
    prerequisite_valid = (
        prerequisite_axis[None, :] < semantics.connection_prerequisite_count[:, None]
    )
    ready_connection = semantics.connection_valid & jnp.all(
        ~prerequisite_valid | prerequisite_fulfilled,
        axis=1,
    )
    focus_card = boundary.hand_card_ids[slot]
    safe_focus_card = jnp.clip(focus_card, 0, boundary.replay.card_identity_mask.size - 1)
    focus_repaired = boundary.replay.grounded_repair_valid[
        boundary.replay.target_boundary, safe_focus_card
    ]
    focus_domain = boundary.candidate_identity_masks[slot]
    focus_possible = (focus_domain & identity_bits) != 0
    repaired_focus_known_playable = jnp.all(
        ~focus_possible | boundary.playable_identity_membership
    )
    return jnp.any(
        ready_connection
        & (semantics.connection_focus_card_id == focus_card)
    ) & (~focus_repaired | repaired_focus_known_playable)


def _classify_action(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    semantics: SelectedActionSemantics,
    plan: SolverPlan,
    worlds: WorldFold | TrainingWorldFold,
    qualifying_clue_remains: jnp.ndarray,
    early_game: jnp.ndarray,
) -> CurrentActionFacts:
    """Derive current play/discard facts from one exact physical fold.

    Args:
        boundary: Once-prepared observer-relative Replay Boundary.
        request: Authority-legality and observer evaluation coordinate.
        semantics: Retained width-one historical and clue semantic facts.
        plan: Action-local physical and semantic SolverPlan.
        worlds: Exact selected or exhaustive feasible-world fold.
        qualifying_clue_remains: Whether Early Game still has a clue veto.
        early_game: Whether public history remains in Early Game.

    Returns:
        Current-action rule and evidence facts before hierarchy reduction.
    """

    qualifying_clue_remains = (
        qualifying_clue_remains
        | direct_qualifying_clue_remains(boundary, request, semantics)
    )

    slot = plan.condition_cells[0].astype(jnp.int32)
    is_play = plan.action_kind == int(ActionKind.PLAY)
    is_discard = plan.action_kind == int(ActionKind.DISCARD)
    known_query = worlds.feasible & worlds.query_known
    save_peer = (
        (semantics.five_save_identity_mask[slot] != 0)
        | (semantics.two_save_identity_mask[slot] != 0)
        | (semantics.critical_save_identity_mask[slot] != 0)
    )
    play_follow = (
        plan.active
        & is_play
        & (known_query | _ready_play_slot(boundary, semantics, slot))
        & ~save_peer
    )
    current_candidate = current_obligation_candidate_card_ids(
        obligation_valid=semantics.obligation_valid,
        obligation_candidate_card_ids=semantics.obligation_candidate_card_ids,
        obligation_current_candidate_index=(
            semantics.obligation_current_candidate_index
        ),
    )
    selected_obligation = (
        plan.active
        & is_play
        & semantics.obligation_valid
        & (semantics.obligation_owner_player == boundary.actor)
        & (current_candidate == boundary.hand_card_ids[slot])
    )
    prompt_follow = jnp.any(
        selected_obligation & (semantics.obligation_kind == int(ObligationKind.PROMPT))
    )
    finesse_follow = jnp.any(
        selected_obligation & (semantics.obligation_kind == int(ObligationKind.FINESSE))
    )
    play_violation = (
        plan.active & is_play & ~(play_follow | prompt_follow | finesse_follow)
    )

    supported = worlds.supported_identity_membership
    known_trash_by_slot = (
        boundary.cell_valid
        & jnp.any(supported, axis=1)
        & jnp.all(
            ~supported | boundary.trash_identity_membership,
            axis=1,
        )
    )
    effective_gotten_by_card = effective_gotten(
        boundary.replay.literal_gotten_before[boundary.replay.target_boundary],
        obligation_valid=(
            semantics.obligation_valid
            & (semantics.obligation_owner_player == boundary.actor)
        ),
        obligation_kind=semantics.obligation_kind,
        obligation_candidate_card_ids=semantics.obligation_candidate_card_ids,
        obligation_current_candidate_index=(
            semantics.obligation_current_candidate_index
        ),
    )
    effective_gotten_by_slot = (
        effective_gotten_by_card[
            jnp.clip(boundary.hand_card_ids, 0, effective_gotten_by_card.size - 1)
        ]
        & boundary.cell_valid
    )
    chop_slot = jnp.min(
        jnp.where(
            boundary.cell_valid & ~(effective_gotten_by_slot | known_trash_by_slot),
            jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32),
            MAX_HAND_SIZE,
        )
    )
    known_trash = plan.active & is_discard & known_trash_by_slot[slot]
    chop = (
        plan.active
        & is_discard
        & (slot == chop_slot)
        & (chop_slot < boundary.hand_size)
    )
    has_known_trash = jnp.any(known_trash_by_slot)
    discard_target = jnp.where(has_known_trash, known_trash, chop)
    trash_follow = plan.active & is_discard & discard_target
    trash_violation = plan.active & is_discard & ~discard_target

    early_follow = (
        plan.active
        & is_discard
        & early_game
        & (known_trash | (chop & ~qualifying_clue_remains))
    )
    early_violation = (
        plan.active
        & is_discard
        & early_game
        & chop
        & qualifying_clue_remains
        & ~known_trash
    )
    return CurrentActionFacts(
        active=plan.active,
        play_follow=play_follow,
        play_violation=play_violation,
        prompt_follow=prompt_follow,
        finesse_follow=finesse_follow,
        trash_follow=trash_follow,
        trash_violation=trash_violation,
        early_follow=early_follow,
        early_violation=early_violation,
        known_trash=known_trash,
        chop=chop,
    )


def analyze_selected_semantics(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    action_id: jnp.ndarray,
    semantics: SelectedActionSemantics,
    qualifying_clue_remains: jnp.ndarray,
    early_game: jnp.ndarray,
) -> CurrentActionFacts:
    """Analyze one selected action from width-one retained semantic state.

    Args:
        boundary: Workflow's once-prepared observer-relative boundary.
        request: Selected-action evaluation coordinate.
        action_id: Already-authority-legal Canonical Action ID.
        semantics: Width-one semantic state retained from the shared compiler.
        qualifying_clue_remains: Whether an opening clue veto remains.
        early_game: Whether public history remains in Early Game.

    Returns:
        Current-action facts ready for hierarchy projection.
    """

    plan = compile_action(boundary, request, action_id)
    return _classify_action(
        boundary,
        request,
        semantics,
        plan,
        fold_training_worlds(plan),
        qualifying_clue_remains,
        early_game,
    )


def _analyze_profiler_action(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    action_id: jnp.ndarray,
    result: HSMResult,
    early_game: jnp.ndarray,
) -> ProfiledClassification:
    """Exhaust one profiler action and derive equivalent training work.

    Args:
        boundary: Once-prepared observer-relative boundary.
        request: Profiler coordinate and authority legal-action mask.
        action_id: Canonical Action ID independently solved by the catalogue.
        result: Retained all-action historical and clue semantics.
        early_game: Whether public history remains in Early Game.

    Returns:
        Current-action facts and branch counts for both projections.
    """

    from ..compiler import select_action_semantics

    plan = compile_action(boundary, request, action_id)
    worlds = fold_profiler_worlds(plan)
    semantics = select_action_semantics(result, action_id)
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
    # A feasible false branch makes a Play violation final after one physical
    # evaluation. Otherwise training attempts both semantic choices but counts
    # only the branches whose propagated domains require a physical solve.
    training_worlds_visited = jnp.where(
        plan.active,
        jnp.where(
            plan.action_kind == int(ActionKind.DISCARD),
            worlds.worlds_visited,
            jnp.where(
                worlds.feasible & ~worlds.query_known,
                jnp.int8(1),
                worlds.worlds_visited,
            ),
        ),
        jnp.int8(0),
    )
    return ProfiledClassification(
        classification=_classify_action(
            boundary,
            request,
            semantics,
            plan,
            worlds,
            qualifying_clue_remains,
            early_game,
        ),
        hierarchy_work=HierarchyWork(
            training_worlds_visited=training_worlds_visited,
            profiler_worlds_visited=worlds.worlds_visited,
            local_propagation_steps=worlds.local_propagation_steps,
        ),
    )


def _project_current_action_facts(
    classification: ActionClassification,
    analyzed: CurrentActionFacts,
    action_id: jnp.ndarray | None = None,
) -> ActionClassification:
    """Install migrated facts and run the sole hierarchy reducer.

    Direct-clue rows already contain the immutable Post-Clue Projection's
    semantic facts. Reaching this function is their only final-classification
    route: selected training and the profiler catalogue both reduce those same
    rows here, after current play/discard facts have been installed.

    Args:
        classification: Retained action rows and evidence to update.
        analyzed: Scalar selected-action facts or catalogue-width facts.
        action_id: Scalar selected action, or ``None`` for catalogue-width data.

    Returns:
        Hierarchy-resolved Action Classification with migrated facts installed.
    """

    rule_follow = classification.rule_follow_mask
    rule_violation = classification.rule_violation_mask
    for classifier, follow, violation in _current_action_rule_rows(analyzed):
        row = int(classifier)
        if action_id is None:
            rule_follow = rule_follow.at[row].set(
                jnp.where(analyzed.active, follow, rule_follow[row])
            )
            rule_violation = rule_violation.at[row].set(
                jnp.where(analyzed.active, violation, rule_violation[row])
            )
        else:
            rule_follow = rule_follow.at[row, action_id].set(
                jnp.where(analyzed.active, follow, rule_follow[row, action_id])
            )
            rule_violation = rule_violation.at[row, action_id].set(
                jnp.where(
                    analyzed.active,
                    violation,
                    rule_violation[row, action_id],
                )
            )

    evidence = classification.semantic_evidence_mask
    for flag, value in (
        (EvidenceFlag.KNOWN_TRASH_DISCARD, analyzed.known_trash),
        (EvidenceFlag.CHOP_DISCARD, analyzed.chop),
    ):
        column = int(flag)
        if action_id is None:
            evidence = evidence.at[:, column].set(
                jnp.where(analyzed.active, value, evidence[:, column])
            )
        else:
            evidence = evidence.at[action_id, column].set(
                jnp.where(analyzed.active, value, evidence[action_id, column])
            )
    return project_action_hierarchy(
        classification.replace(semantic_evidence_mask=evidence),
        rule_follow,
        rule_violation,
    )


def _current_action_rule_rows(
    analyzed: CurrentActionFacts,
) -> tuple[tuple[Classifier, jnp.ndarray, jnp.ndarray | bool], ...]:
    """Return the one shared current-action classifier row specification."""

    return (
        (Classifier.PLAY_RESPONSE, analyzed.play_follow, analyzed.play_violation),
        (Classifier.PROMPT_RESPONSE, analyzed.prompt_follow, False),
        (Classifier.FINESSE_RESPONSE, analyzed.finesse_follow, False),
        (
            Classifier.TRASH_BEFORE_CHOP,
            analyzed.trash_follow,
            analyzed.trash_violation,
        ),
        (Classifier.EARLY_GAME, analyzed.early_follow, analyzed.early_violation),
    )


def project_selected_follow_violation(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    action_id: jnp.ndarray,
    semantics: SelectedActionSemantics,
    qualifying_clue_remains: jnp.ndarray,
    early_game: jnp.ndarray,
) -> FollowViolation:
    """Reduce one selected action without publishing an action table.

    Args:
        boundary: Once-prepared observer-relative boundary.
        request: Selected-action evaluation coordinate.
        action_id: Already-authority-legal Canonical Action ID.
        semantics: Width-one semantic facts produced by the shared solve.
        qualifying_clue_remains: Whether an opening clue veto remains.
        early_game: Whether public history remains in Early Game.

    Returns:
        The hierarchy-resolved Follow and Violation pair.
    """

    analyzed = analyze_selected_semantics(
        boundary,
        request,
        action_id,
        semantics,
        qualifying_clue_remains,
        early_game,
    )
    rule_follow = semantics.rule_follow
    rule_violation = semantics.rule_violation
    for classifier, follow, violation in _current_action_rule_rows(analyzed):
        row = int(classifier)
        rule_follow = rule_follow.at[row].set(
            jnp.where(analyzed.active, follow, rule_follow[row])
        )
        rule_violation = rule_violation.at[row].set(
            jnp.where(analyzed.active, violation, rule_violation[row])
        )
    hierarchy = reduce_hierarchy(rule_follow, rule_violation)
    return FollowViolation(
        follows=hierarchy.follow,
        violates=hierarchy.violation,
    )


def project_profiler_catalogue(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    result: HSMResult,
    early_game: jnp.ndarray,
) -> CatalogueProjection:
    """Project independently solved current-action facts onto the catalogue.

    Args:
        boundary: Once-prepared observer-relative boundary shared by actions.
        request: Profiler coordinate and authority legal-action mask.
        result: Retained all-action semantics to update.
        early_game: Whether public history remains in Early Game.

    Returns:
        Hierarchy-resolved catalogue plus aggregate selected/exhaustive work.
    """

    classification = result.action_classification
    action_axis = jnp.arange(MAX_ACTIONS, dtype=jnp.int8)
    analyzed = jax.vmap(
        lambda action_id: _analyze_profiler_action(
            boundary,
            request,
            action_id,
            result,
            early_game,
        )
    )(action_axis)
    action_classification = analyzed.classification
    return CatalogueProjection(
        classification=_project_current_action_facts(
            classification,
            action_classification,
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
            local_propagation_steps=jnp.sum(
                analyzed.hierarchy_work.local_propagation_steps,
                dtype=jnp.int32,
            ),
        ),
    )
