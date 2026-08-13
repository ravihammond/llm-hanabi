"""Project current Play and Discard rules from the canonical exact solve.

Current-action rules consume the exact Candidate Identity Masks already
produced by chronological knowledge solving.  Selected training and profiling
therefore share one rule kernel and differ only in their width and final
projection; this module owns no physical solver, plan, or replay preparation.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from ...projections.selected import FollowViolation
from ...projections.semantic import HSMResult
from ...replay.limits import MAX_ACTIONS, MAX_HAND_SIZE, NUM_IDENTITIES
from ...replay.preparation import PreparedReplayBoundary
from ...replay.projection import HSMEvaluationRequest
from ...solver.hierarchy import project_action_hierarchy, reduce_hierarchy
from ..evidence import ActionClassification
from ..meaning import Classifier, EvidenceFlag
from ..relationships.connections import (
    current_obligation_candidate_card_ids,
    effective_gotten,
)
from ..relationships.state import ObligationKind


@struct.dataclass
class SelectedActionSemantics:
    """Minimal semantic state retained for one selected training action.

    This state contains no action catalogue, profiler telemetry, diagnostic
    capacity, rich failure, or decision-ledger fields. Historical connections
    and obligations remain because current Play/Discard classification consumes
    them directly.

    Attributes:
        rule_follow: Per-classifier Follow values for the selected action.
        rule_violation: Per-classifier Violation values for the selected action.
        five_save_identity_mask: Five Save identities by current HSM Hand Slot.
        two_save_identity_mask: Two Save identities by current HSM Hand Slot.
        critical_save_identity_mask: Critical Save identities by HSM Hand Slot.
        connection_valid: Valid retained Play Connections.
        connection_focus_card_id: Focus Stable Card for each Play Connection.
        connection_prerequisite_count: Active prerequisite count by connection.
        connection_prerequisite_identity_masks: Required identities by connection.
        obligation_valid: Valid retained Prompt/Finesse obligations.
        obligation_kind: Prompt or Finesse kind by obligation.
        obligation_owner_player: Owning player by obligation.
        obligation_candidate_card_ids: Ordered candidate Stable Cards.
        obligation_current_candidate_index: Active candidate index by obligation.
    """

    rule_follow: jnp.ndarray
    rule_violation: jnp.ndarray
    five_save_identity_mask: jnp.ndarray
    two_save_identity_mask: jnp.ndarray
    critical_save_identity_mask: jnp.ndarray
    connection_valid: jnp.ndarray
    connection_focus_card_id: jnp.ndarray
    connection_prerequisite_count: jnp.ndarray
    connection_prerequisite_identity_masks: jnp.ndarray
    obligation_valid: jnp.ndarray
    obligation_kind: jnp.ndarray
    obligation_owner_player: jnp.ndarray
    obligation_candidate_card_ids: jnp.ndarray
    obligation_current_candidate_index: jnp.ndarray


def select_action_semantics(
    result: HSMResult,
    selected_action_id: jnp.ndarray,
) -> SelectedActionSemantics:
    """Narrow a solved result to width-one Play/Discard rule state.

    Args:
        result: Shared semantic solve whose selected facts are retained.
        selected_action_id: Already-authority-legal Canonical Action ID.

    Returns:
        Rule-owned semantic state without an action catalogue or diagnostics.
    """

    safe_action = jnp.clip(selected_action_id.astype(jnp.int32), 0, MAX_ACTIONS - 1)
    classification = result.action_classification
    connections = result.play_connections
    obligations = result.obligations
    return SelectedActionSemantics(
        rule_follow=classification.rule_follow_mask[:, safe_action],
        rule_violation=classification.rule_violation_mask[:, safe_action],
        five_save_identity_mask=result.card_notes.five_save_identity_mask,
        two_save_identity_mask=result.card_notes.two_save_identity_mask,
        critical_save_identity_mask=result.card_notes.critical_save_identity_mask,
        connection_valid=connections.valid,
        connection_focus_card_id=connections.focus_card_id,
        connection_prerequisite_count=connections.prerequisite_count,
        connection_prerequisite_identity_masks=(
            connections.prerequisite_identity_masks
        ),
        obligation_valid=obligations.valid,
        obligation_kind=obligations.kind,
        obligation_owner_player=obligations.owner_player,
        obligation_candidate_card_ids=obligations.candidate_card_ids,
        obligation_current_candidate_index=obligations.current_candidate_index,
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


def _ready_play_slot(
    boundary: PreparedReplayBoundary,
    semantics: SelectedActionSemantics,
    slot: jnp.ndarray,
) -> jnp.ndarray:
    """Return whether the Stable Card in one HSM Hand Slot has a ready Play.

    A Play Connection is ready only after every identity allowed for each
    valid prerequisite is already below the corresponding firework. The slot
    is resolved to its Stable Card ID only for matching the connection focus.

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
    return jnp.any(
        ready_connection
        & (semantics.connection_focus_card_id == boundary.hand_card_ids[slot])
    )


def _classify_action(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    action_id: jnp.ndarray,
    semantics: SelectedActionSemantics,
    candidate_identity_masks: jnp.ndarray,
    qualifying_clue_remains: jnp.ndarray,
    early_game: jnp.ndarray,
) -> CurrentActionFacts:
    """Derive current Play/Discard facts from canonical exact domains.

    Args:
        boundary: Once-prepared observer-relative Replay Boundary.
        request: Evaluation coordinate and authority-provided legal actions.
        action_id: Candidate Canonical Action ID.
        semantics: Retained width-one historical and clue semantic facts.
        candidate_identity_masks: Exactly supported current-actor card domains
            returned by the chronological Knowledge Frame solve.
        qualifying_clue_remains: Whether Early Game still has a clue veto.
        early_game: Whether public history remains in Early Game.

    Returns:
        Current-action rule and evidence facts before hierarchy reduction.
    """

    action = action_id.astype(jnp.int32)
    hand_size = boundary.hand_size.astype(jnp.int32)
    play_slot = action - hand_size
    is_play = (play_slot >= 0) & (play_slot < hand_size)
    is_discard = (action >= 0) & (action < hand_size)
    slot = jnp.clip(jnp.where(is_play, play_slot, action), 0, MAX_HAND_SIZE - 1)
    action_legal = request.legal_action_mask[
        jnp.clip(action, 0, request.legal_action_mask.size - 1)
    ]
    active = (
        boundary.active
        & boundary.fixed_evidence_feasible
        & action_legal
        & (is_play | is_discard)
        & boundary.cell_valid[slot]
    )
    identity_bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    )
    supported = (candidate_identity_masks[:, None] & identity_bits[None, :]) != 0
    query_membership = jnp.where(
        is_play,
        boundary.playable_identity_membership,
        boundary.trash_identity_membership,
    )
    selected_supported = supported[slot]
    known_query = jnp.any(selected_supported) & jnp.all(
        ~selected_supported | query_membership
    )
    save_peer = (
        (semantics.five_save_identity_mask[slot] != 0)
        | (semantics.two_save_identity_mask[slot] != 0)
        | (semantics.critical_save_identity_mask[slot] != 0)
    )
    play_follow = (
        active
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
        active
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
    play_violation = active & is_play & ~(play_follow | prompt_follow | finesse_follow)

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
    known_trash = active & is_discard & known_trash_by_slot[slot]
    chop = active & is_discard & (slot == chop_slot) & (chop_slot < boundary.hand_size)
    has_known_trash = jnp.any(known_trash_by_slot)
    discard_target = jnp.where(has_known_trash, known_trash, chop)
    trash_follow = active & is_discard & discard_target
    trash_violation = active & is_discard & ~discard_target

    early_follow = (
        active
        & is_discard
        & early_game
        & (known_trash | (chop & ~qualifying_clue_remains))
    )
    early_violation = (
        active & is_discard & early_game & chop & qualifying_clue_remains & ~known_trash
    )
    return CurrentActionFacts(
        active=active,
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
    candidate_identity_masks: jnp.ndarray,
    qualifying_clue_remains: jnp.ndarray,
    early_game: jnp.ndarray,
) -> CurrentActionFacts:
    """Analyze one selected action from width-one retained semantic state.

    Args:
        boundary: Workflow's once-prepared observer-relative boundary.
        request: Selected-action evaluation coordinate.
        action_id: Already-authority-legal Canonical Action ID.
        semantics: Width-one semantic state retained from the shared compiler.
        candidate_identity_masks: Exact current-actor Candidate Identity Masks.
        qualifying_clue_remains: Whether an opening clue veto remains.
        early_game: Whether public history remains in Early Game.

    Returns:
        Current-action facts ready for hierarchy projection.
    """

    return _classify_action(
        boundary,
        request,
        action_id,
        semantics,
        candidate_identity_masks,
        qualifying_clue_remains,
        early_game,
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
    candidate_identity_masks: jnp.ndarray,
    qualifying_clue_remains: jnp.ndarray,
    early_game: jnp.ndarray,
) -> FollowViolation:
    """Reduce one selected action without publishing an action table.

    Args:
        boundary: Once-prepared observer-relative boundary.
        request: Selected-action evaluation coordinate.
        action_id: Already-authority-legal Canonical Action ID.
        semantics: Width-one semantic facts produced by the shared solve.
        candidate_identity_masks: Exact current-actor Candidate Identity Masks.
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
        candidate_identity_masks,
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
    candidate_identity_masks: jnp.ndarray,
    early_game: jnp.ndarray,
) -> ActionClassification:
    """Project the shared current-action kernel across the legal catalogue.

    Args:
        boundary: Once-prepared observer-relative boundary shared by actions.
        request: Profiler coordinate and authority legal-action mask.
        result: Retained all-action semantics to update.
        candidate_identity_masks: Exact current-actor Candidate Identity Masks.
        early_game: Whether public history remains in Early Game.

    Returns:
        Hierarchy-resolved catalogue classification.
    """

    classification = result.action_classification
    clue_meaning = jnp.any(classification.focused_meaning_mask, axis=1)
    tempo = classification.semantic_evidence_mask[:, int(EvidenceFlag.TEMPO)]
    qualifying_clue_remains = jnp.any(
        classification.final_follow_mask & clue_meaning & ~tempo
    )
    action_axis = jnp.arange(MAX_ACTIONS, dtype=jnp.int8)
    analyzed = jax.vmap(
        lambda action_id: _classify_action(
            boundary,
            request,
            action_id,
            select_action_semantics(result, action_id),
            candidate_identity_masks,
            qualifying_clue_remains,
            early_game,
        )
    )(action_axis)
    return _project_current_action_facts(classification, analyzed)
