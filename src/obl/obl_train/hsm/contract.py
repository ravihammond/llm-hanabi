"""Numeric, fixed-shape public contract for the production HSM.

This module owns schemas only. It deliberately contains no archive replay,
convention interpretation, solver, workflow adapter, reward, or policy logic.
"""

from __future__ import annotations

from enum import IntEnum

import jax.numpy as jnp
from flax import struct

from .config import SemanticProfile

MAX_PLAYERS = 5
MAX_HAND_SIZE = 5
NUM_IDENTITIES = 25
MAX_ACTIONS = 49
MAX_CARDS = 50
MAX_TRANSITIONS = 108
MAX_BOUNDARIES = MAX_TRANSITIONS + 1
MAX_CONNECTIONS = MAX_CARDS
MAX_OBLIGATIONS = MAX_CARDS
NUM_CLASSIFIERS = 9
NUM_FOCUSED_MEANINGS = 4
NUM_EVIDENCE_FLAGS = 6

NULL_CARD_ID = -1
NULL_PLAYER_ID = -1
NULL_ACTION_ID = -1
NULL_CLUE_VALUE = -1


class ActionKind(IntEnum):
    """Accepted, turn-advancing Canonical Transition action kinds."""

    DISCARD = 0
    PLAY = 1
    REVEAL_COLOR = 2
    REVEAL_RANK = 3


class Classifier(IntEnum):
    """Fixed hierarchy-resolved HSM Classification Rows."""

    FOCUSED_CLUE = 0
    PLAY_RESPONSE = 1
    PROMPT_RESPONSE = 2
    FINESSE_RESPONSE = 3
    GOOD_TOUCH = 4
    SAVE_PRINCIPLE = 5
    MCVP = 6
    EARLY_GAME = 7
    TRASH_BEFORE_CHOP = 8


class FocusedMeaning(IntEnum):
    """Peer meanings exposed for a focused clue action."""

    PLAY = 0
    FIVE_SAVE = 1
    TWO_SAVE = 2
    CRITICAL_SAVE = 3


class EvidenceFlag(IntEnum):
    """Fixed action-level HSM Semantic Evidence flags."""

    TEMPO = 0
    PLAY_READY = 1
    PLAY_WAITING = 2
    SAVE_PRINCIPLE_APPLIED = 3
    KNOWN_TRASH_DISCARD = 4
    CHOP_DISCARD = 5


class ObligationKind(IntEnum):
    """Kinds of bounded replay-derived obligation projections."""

    NONE = 0
    PROMPT = 1
    FINESSE = 2


class ExactStatus(IntEnum):
    """The only statuses a successfully published HSM Result may carry."""

    EXACT_TRUSTED = 1
    EXACT_RELAXED = 2


@struct.dataclass
class BoundaryZeroGame:
    """Authority-neutral physical input for an Archive Generation.

    HSM Hand Slot zero is the oldest/rightmost card. Invalid hand and draw
    entries are canonical padding and their identity entries must be zero.
    """

    num_players: jnp.ndarray
    hand_size: jnp.ndarray
    first_player: jnp.ndarray
    initial_hand_valid: jnp.ndarray
    initial_hand_identity: jnp.ndarray
    draw_pile_valid: jnp.ndarray
    draw_pile_identity: jnp.ndarray


@struct.dataclass
class CanonicalTransition:
    """Minimal accepted action payload recorded between Replay Boundaries."""

    action_kind: jnp.ndarray
    card_id: jnp.ndarray
    target_player: jnp.ndarray
    clue_value: jnp.ndarray
    clue_is_color: jnp.ndarray


@struct.dataclass
class GroundedRepair:
    """Card-local Physical Identity restriction available from one boundary."""

    generation_id: jnp.ndarray
    available_from_boundary: jnp.ndarray
    card_id: jnp.ndarray
    allowed_identity_mask: jnp.ndarray
    excluded_identity_mask: jnp.ndarray


@struct.dataclass
class HSMEvaluationRequest:
    """Complete input selecting one observer-relative semantic evaluation."""

    target_boundary: jnp.ndarray
    evidence_boundary: jnp.ndarray
    perspective_player: jnp.ndarray
    action_count: jnp.ndarray
    noop_action_id: jnp.ndarray
    legal_action_mask: jnp.ndarray
    semantic_profile: SemanticProfile


@struct.dataclass
class CardNotes:
    """Observer-relative semantic identity masks for current HSM Hand Slots."""

    valid: jnp.ndarray
    stable_card_id: jnp.ndarray
    candidate_identity_mask: jnp.ndarray
    play_identity_mask: jnp.ndarray
    ready_play_identity_mask: jnp.ndarray
    waiting_play_identity_mask: jnp.ndarray
    five_save_identity_mask: jnp.ndarray
    two_save_identity_mask: jnp.ndarray
    critical_save_identity_mask: jnp.ndarray
    prompt_identity_mask: jnp.ndarray
    finesse_identity_mask: jnp.ndarray
    good_touch_identity_mask: jnp.ndarray
    trash_identity_mask: jnp.ndarray


@struct.dataclass
class PlayConnections:
    """Complete bounded Play paths and their ordered prerequisites."""

    valid: jnp.ndarray
    focus_card_id: jnp.ndarray
    focus_identity_mask: jnp.ndarray
    prerequisite_count: jnp.ndarray
    prerequisite_card_ids: jnp.ndarray
    prerequisite_identity_masks: jnp.ndarray


@struct.dataclass
class Obligations:
    """Complete bounded Prompt and Finesse obligation projections."""

    valid: jnp.ndarray
    kind: jnp.ndarray
    owner_player: jnp.ndarray
    focus_card_id: jnp.ndarray
    focus_identity_mask: jnp.ndarray
    candidate_count: jnp.ndarray
    current_candidate_index: jnp.ndarray
    candidate_card_ids: jnp.ndarray
    candidate_identity_masks: jnp.ndarray


@struct.dataclass
class ActionClassification:
    """Final, per-rule, focused-meaning, and evidence action axes."""

    available: jnp.ndarray
    action_valid: jnp.ndarray
    final_follow_mask: jnp.ndarray
    final_violation_mask: jnp.ndarray
    rule_follow_mask: jnp.ndarray
    rule_violation_mask: jnp.ndarray
    focused_meaning_mask: jnp.ndarray
    semantic_evidence_mask: jnp.ndarray


@struct.dataclass
class RelaxedSources:
    """Exact minimum-relaxation source information."""

    count: jnp.ndarray
    valid: jnp.ndarray
    source_transition_index: jnp.ndarray


@struct.dataclass
class SolverDiagnostics:
    """Correctness-bearing exact-solver completion diagnostics."""

    retained_interpretation_count: jnp.ndarray
    decision_count: jnp.ndarray
    propagation_count: jnp.ndarray
    exact_knowledge_query_count: jnp.ndarray
    minimum_relaxed_source_count: jnp.ndarray


@struct.dataclass
class CapacityDiagnostics:
    """Structural usage reported against the frozen contract bounds."""

    within_proven_capacity: jnp.ndarray
    transition_count: jnp.ndarray
    card_count: jnp.ndarray
    connection_count: jnp.ndarray
    obligation_count: jnp.ndarray
    transition_capacity: jnp.ndarray
    card_capacity: jnp.ndarray
    connection_capacity: jnp.ndarray
    obligation_capacity: jnp.ndarray


@struct.dataclass
class HSMResult:
    """The sole complete semantic result shared by every workflow."""

    generation_id: jnp.ndarray
    target_boundary: jnp.ndarray
    evidence_boundary: jnp.ndarray
    perspective_player: jnp.ndarray
    semantic_profile_id: jnp.ndarray
    exact_status: jnp.ndarray
    card_notes: CardNotes
    play_connections: PlayConnections
    obligations: Obligations
    action_classification: ActionClassification
    relaxed_sources: RelaxedSources
    solver_diagnostics: SolverDiagnostics
    capacity_diagnostics: CapacityDiagnostics


def empty_hsm_result(
    *,
    generation_id: jnp.ndarray,
    request: HSMEvaluationRequest,
    exact_status: ExactStatus,
) -> HSMResult:
    """Construct a canonically padded result for implementations and fixtures.

    This helper allocates schema storage only. An empty result is not an error
    fallback and must never be published in place of unresolved exact work.

    Args:
        generation_id: Nonzero Archive Generation ID.
        request: Evaluation coordinates and legal-action projection.
        exact_status: Exact completion status supplied by an implementation.

    Returns:
        A complete fixed-shape HSM Result with no semantic rows populated.
    """

    hand_bool = jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.bool_)
    hand_ids = jnp.full((MAX_HAND_SIZE,), NULL_CARD_ID, dtype=jnp.int8)
    hand_masks = jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.uint32)
    connection_bool = jnp.zeros((MAX_CONNECTIONS,), dtype=jnp.bool_)
    connection_ids = jnp.full((MAX_CONNECTIONS,), NULL_CARD_ID, dtype=jnp.int8)
    connection_masks = jnp.zeros((MAX_CONNECTIONS,), dtype=jnp.uint32)
    connection_matrix_ids = jnp.full(
        (MAX_CONNECTIONS, MAX_CARDS), NULL_CARD_ID, dtype=jnp.int8
    )
    connection_matrix_masks = jnp.zeros((MAX_CONNECTIONS, MAX_CARDS), dtype=jnp.uint32)
    obligation_bool = jnp.zeros((MAX_OBLIGATIONS,), dtype=jnp.bool_)
    obligation_ids = jnp.full((MAX_OBLIGATIONS,), NULL_CARD_ID, dtype=jnp.int8)
    action_valid = jnp.arange(MAX_ACTIONS, dtype=jnp.int8) < request.action_count
    action_bool = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)

    return HSMResult(
        generation_id=jnp.asarray(generation_id, dtype=jnp.uint32),
        target_boundary=request.target_boundary,
        evidence_boundary=request.evidence_boundary,
        perspective_player=request.perspective_player,
        semantic_profile_id=request.semantic_profile.profile_id,
        exact_status=jnp.asarray(int(exact_status), dtype=jnp.uint8),
        card_notes=CardNotes(
            valid=hand_bool,
            stable_card_id=hand_ids,
            candidate_identity_mask=hand_masks,
            play_identity_mask=hand_masks,
            ready_play_identity_mask=hand_masks,
            waiting_play_identity_mask=hand_masks,
            five_save_identity_mask=hand_masks,
            two_save_identity_mask=hand_masks,
            critical_save_identity_mask=hand_masks,
            prompt_identity_mask=hand_masks,
            finesse_identity_mask=hand_masks,
            good_touch_identity_mask=hand_masks,
            trash_identity_mask=hand_masks,
        ),
        play_connections=PlayConnections(
            valid=connection_bool,
            focus_card_id=connection_ids,
            focus_identity_mask=connection_masks,
            prerequisite_count=jnp.zeros((MAX_CONNECTIONS,), dtype=jnp.int8),
            prerequisite_card_ids=connection_matrix_ids,
            prerequisite_identity_masks=connection_matrix_masks,
        ),
        obligations=Obligations(
            valid=obligation_bool,
            kind=jnp.zeros((MAX_OBLIGATIONS,), dtype=jnp.uint8),
            owner_player=jnp.full((MAX_OBLIGATIONS,), NULL_PLAYER_ID, dtype=jnp.int8),
            focus_card_id=obligation_ids,
            focus_identity_mask=jnp.zeros((MAX_OBLIGATIONS,), dtype=jnp.uint32),
            candidate_count=jnp.zeros((MAX_OBLIGATIONS,), dtype=jnp.int8),
            current_candidate_index=jnp.full((MAX_OBLIGATIONS,), -1, dtype=jnp.int8),
            candidate_card_ids=jnp.full(
                (MAX_OBLIGATIONS, MAX_HAND_SIZE), NULL_CARD_ID, dtype=jnp.int8
            ),
            candidate_identity_masks=jnp.zeros(
                (MAX_OBLIGATIONS, MAX_HAND_SIZE), dtype=jnp.uint32
            ),
        ),
        action_classification=ActionClassification(
            available=jnp.asarray(False, dtype=jnp.bool_),
            action_valid=action_valid,
            final_follow_mask=action_bool,
            final_violation_mask=action_bool,
            rule_follow_mask=jnp.zeros((NUM_CLASSIFIERS, MAX_ACTIONS), dtype=jnp.bool_),
            rule_violation_mask=jnp.zeros(
                (NUM_CLASSIFIERS, MAX_ACTIONS), dtype=jnp.bool_
            ),
            focused_meaning_mask=jnp.zeros(
                (MAX_ACTIONS, NUM_FOCUSED_MEANINGS), dtype=jnp.bool_
            ),
            semantic_evidence_mask=jnp.zeros(
                (MAX_ACTIONS, NUM_EVIDENCE_FLAGS), dtype=jnp.bool_
            ),
        ),
        relaxed_sources=RelaxedSources(
            count=jnp.asarray(0, dtype=jnp.int16),
            valid=jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_),
            source_transition_index=jnp.full((MAX_TRANSITIONS,), -1, dtype=jnp.int16),
        ),
        solver_diagnostics=SolverDiagnostics(
            retained_interpretation_count=jnp.asarray(1, dtype=jnp.int32),
            decision_count=jnp.asarray(0, dtype=jnp.int32),
            propagation_count=jnp.asarray(0, dtype=jnp.int32),
            exact_knowledge_query_count=jnp.asarray(0, dtype=jnp.int32),
            minimum_relaxed_source_count=jnp.asarray(0, dtype=jnp.int16),
        ),
        capacity_diagnostics=CapacityDiagnostics(
            within_proven_capacity=jnp.asarray(True, dtype=jnp.bool_),
            transition_count=jnp.asarray(0, dtype=jnp.int16),
            card_count=jnp.asarray(0, dtype=jnp.int8),
            connection_count=jnp.asarray(0, dtype=jnp.int8),
            obligation_count=jnp.asarray(0, dtype=jnp.int8),
            transition_capacity=jnp.asarray(MAX_TRANSITIONS, dtype=jnp.int16),
            card_capacity=jnp.asarray(MAX_CARDS, dtype=jnp.int8),
            connection_capacity=jnp.asarray(MAX_CONNECTIONS, dtype=jnp.int8),
            obligation_capacity=jnp.asarray(MAX_OBLIGATIONS, dtype=jnp.int8),
        ),
    )


def validate_hsm_result(
    result: HSMResult,
    request: HSMEvaluationRequest,
) -> None:
    """Validate public action-classification invariants in eager code.

    Args:
        result: Complete result to validate before publication.
        request: Request whose legal-action geometry produced the result.

    Raises:
        ValueError: If masks overlap, classify NOOP, classify illegal actions,
            or populate padded action slots.
    """

    classification = result.action_classification
    overlap = jnp.logical_and(
        classification.final_follow_mask,
        classification.final_violation_mask,
    )
    if bool(jnp.any(overlap)):
        raise ValueError("final follow and violation masks must be disjoint")

    classified = jnp.logical_or(
        classification.final_follow_mask,
        classification.final_violation_mask,
    )
    noop_action_id = int(request.noop_action_id)
    if bool(classified[noop_action_id]):
        raise ValueError("acting-player NOOP must remain semantically neutral")
    if bool(
        jnp.any(jnp.logical_and(classified, jnp.logical_not(request.legal_action_mask)))
    ):
        raise ValueError("HSM classification must be a subset of legal actions")
    if bool(
        jnp.any(
            jnp.logical_and(classified, jnp.logical_not(classification.action_valid))
        )
    ):
        raise ValueError("padded action slots cannot be semantically classified")
