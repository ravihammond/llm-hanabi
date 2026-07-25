"""Numeric, fixed-shape public contract for the canonical HSM.

This module owns schemas only. It deliberately contains no archive replay,
convention interpretation, solver, workflow adapter, reward, or policy logic.
"""

from __future__ import annotations

from dataclasses import dataclass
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
STANDARD_IDENTITY_COPY_COUNTS = (3, 2, 2, 2, 1) * 5

NULL_CARD_ID = -1
NULL_PLAYER_ID = -1
NULL_ACTION_ID = -1
NULL_CLUE_VALUE = -1


@dataclass(frozen=True, slots=True)
class FullDiagnosticMode:
    """Static executable mode that materializes complete HSM diagnostics."""


@dataclass(frozen=True, slots=True)
class SelectedActionMode:
    """Static executable mode that projects exactly one selected action."""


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


class HSMEvaluationFailureCategory(IntEnum):
    """Typed failure categories that replace partial semantic publication."""

    OBSERVER_EVIDENCE_UNSATISFIABLE = 1
    SEMANTIC_PROGRAM_UNSATISFIABLE = 2
    STRUCTURAL_INVARIANT_FAILURE = 3


@struct.dataclass
class BoundaryZeroGame:
    """Authority-neutral physical input for an Archive Generation.

    HSM Hand Slot zero is the oldest/rightmost card. Invalid hand and draw
    entries are canonical padding and their identity entries must be zero.

    Attributes:
        num_players: Number of seats in the standard Hanabi topology.
        hand_size: Live HSM Hand Slots per player for this topology.
        first_player: Seat that acts at Boundary 0.
        initial_hand_valid: Validity mask over player and hand-slot axes.
        initial_hand_identity: Physical Card Identity for each initial slot.
        draw_pile_valid: Validity mask over the canonically padded draw pile.
        draw_pile_identity: Physical Card Identity for each draw-pile entry.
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
    """Minimal accepted action payload recorded between Replay Boundaries.

    Attributes:
        action_kind: Numeric accepted-action kind.
        card_id: Stable Card ID for a guarded play or discard payload.
        target_player: Absolute clue recipient seat for a guarded clue payload.
        clue_value: Zero-based color or rank value for a guarded clue payload.
        clue_is_color: Whether a guarded clue payload names a color.
    """

    action_kind: jnp.ndarray
    card_id: jnp.ndarray
    target_player: jnp.ndarray
    clue_value: jnp.ndarray
    clue_is_color: jnp.ndarray


@struct.dataclass
class GroundedRepair:
    """Card-local Physical Identity restriction available from one boundary.

    Attributes:
        generation_id: Archive Generation ID to which the repair applies.
        available_from_boundary: First evidence boundary that admits the repair.
        card_id: Stable Card ID constrained by the repair.
        allowed_identity_mask: Allowed Physical Card Identities.
        excluded_identity_mask: Excluded Physical Card Identities.
    """

    generation_id: jnp.ndarray
    available_from_boundary: jnp.ndarray
    card_id: jnp.ndarray
    allowed_identity_mask: jnp.ndarray
    excluded_identity_mask: jnp.ndarray


@struct.dataclass
class HSMEvaluationRequest:
    """Complete input selecting one observer-relative semantic evaluation.

    Attributes:
        target_boundary: Replay Boundary whose meaning is interpreted.
        evidence_boundary: Equal-or-later boundary supplying grounded evidence.
        perspective_player: Player whose Observer Replay Projection is used.
        action_count: Number of Canonical Action IDs in the selected topology.
        noop_action_id: Topology's Canonical NOOP Action ID.
        legal_action_mask: Sole physical-legality mask over the fixed action axis.
        semantic_profile: Stable Level-1 semantic configuration.
    """

    target_boundary: jnp.ndarray
    evidence_boundary: jnp.ndarray
    perspective_player: jnp.ndarray
    action_count: jnp.ndarray
    noop_action_id: jnp.ndarray
    legal_action_mask: jnp.ndarray
    semantic_profile: SemanticProfile


@struct.dataclass
class CardNotes:
    """Observer-relative semantic identity masks for current HSM Hand Slots.

    Attributes:
        valid: Valid current HSM Hand Slots.
        stable_card_id: Stable Card ID occupying each valid slot.
        candidate_identity_mask: Observer-possible identities for each card.
        play_identity_mask: Identities supported by the unified Play meaning.
        ready_play_identity_mask: Play identities with no unmet prerequisite.
        waiting_play_identity_mask: Play identities with ordered prerequisites.
        five_save_identity_mask: Identities supported by 5 Save.
        two_save_identity_mask: Identities supported by 2 Save.
        critical_save_identity_mask: Identities supported by Critical Save.
        prompt_identity_mask: Identities supported by a Prompt obligation.
        finesse_identity_mask: Identities supported by a Finesse obligation.
        good_touch_identity_mask: Identities supported by Good Touch.
        trash_identity_mask: Identities known to be Trash.
    """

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
    """Complete bounded Play paths and their ordered prerequisites.

    Attributes:
        valid: Valid Play connection rows.
        source_transition_index: Canonical Transition that established the Play.
        available_from_boundary: First Replay Boundary containing its evidence.
        provenance_id: Stable bounded provenance row for the explanation.
        focus_card_id: Stable Card ID promised to become playable.
        focus_identity_mask: Supported identities for the focused card.
        prerequisite_count: Number of ordered prerequisites in each row.
        prerequisite_card_ids: Ordered prerequisite Stable Card IDs.
        prerequisite_identity_masks: Supported identities for prerequisites.
    """

    valid: jnp.ndarray
    source_transition_index: jnp.ndarray
    available_from_boundary: jnp.ndarray
    provenance_id: jnp.ndarray
    focus_card_id: jnp.ndarray
    focus_identity_mask: jnp.ndarray
    prerequisite_count: jnp.ndarray
    prerequisite_card_ids: jnp.ndarray
    prerequisite_identity_masks: jnp.ndarray


@struct.dataclass
class Obligations:
    """Complete bounded Prompt and Finesse obligation projections.

    Attributes:
        valid: Valid obligation rows.
        source_transition_index: Canonical Transition that established the obligation.
        available_from_boundary: First Replay Boundary containing its evidence.
        provenance_id: Stable bounded provenance row for the obligation.
        kind: Numeric Prompt or Finesse obligation kind.
        owner_player: Unique player that owns the obligation.
        focus_card_id: Stable Card ID whose Play path owns the obligation.
        focus_identity_mask: Supported identities for the focused card.
        candidate_count: Number of ordered candidates in the owner's hand.
        current_candidate_index: Candidate currently expected to respond.
        candidate_card_ids: Ordered candidate Stable Card IDs.
        candidate_identity_masks: Supported identities for candidates.
    """

    valid: jnp.ndarray
    source_transition_index: jnp.ndarray
    available_from_boundary: jnp.ndarray
    provenance_id: jnp.ndarray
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
    """Final, per-rule, focused-meaning, and evidence action axes.

    Attributes:
        available: Whether the perspective owns the decision boundary.
        action_valid: Valid Canonical Action IDs for the selected topology.
        final_follow_mask: Final convention-following actions.
        final_violation_mask: Final convention-violating actions.
        rule_follow_mask: Per-classifier convention-following actions.
        rule_violation_mask: Per-classifier convention-violating actions.
        focused_meaning_mask: Peer focused meanings by action.
        semantic_evidence_mask: Explanatory evidence flags by action.
    """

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
    """Exact minimum-relaxation source information.

    Attributes:
        count: Number of relaxed convention sources.
        valid: Valid relaxed-source rows.
        source_transition_index: Canonical Transition that emitted each source.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    source_transition_index: jnp.ndarray


@struct.dataclass
class SolverDiagnostics:
    """Correctness-bearing exact-solver completion diagnostics.

    Attributes:
        retained_interpretation_count: Exact interpretations aggregated.
        decision_count: Finite-domain decisions represented by the solve.
        propagation_count: Propagation work performed.
        exact_knowledge_query_count: Exact POSSIBLE/KNOWN queries performed.
        minimum_relaxed_source_count: Proven minimum source relaxation count.
    """

    retained_interpretation_count: jnp.ndarray
    decision_count: jnp.ndarray
    propagation_count: jnp.ndarray
    exact_knowledge_query_count: jnp.ndarray
    minimum_relaxed_source_count: jnp.ndarray


@struct.dataclass
class CapacityDiagnostics:
    """Structural usage reported against the frozen contract bounds.

    Attributes:
        within_proven_capacity: Whether all structural proofs remain satisfied.
        transition_count: Canonical Transitions used.
        card_count: Stable Card IDs used.
        connection_count: Play connection rows used.
        obligation_count: Prompt/Finesse obligation rows used.
        transition_capacity: Frozen Canonical Transition capacity.
        card_capacity: Frozen Stable Card capacity.
        connection_capacity: Frozen Play connection capacity.
        obligation_capacity: Frozen obligation capacity.
    """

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
    """The sole complete semantic result shared by every workflow.

    Attributes:
        generation_id: Archive Generation ID interpreted by this result.
        target_boundary: Replay Boundary whose meaning was interpreted.
        evidence_boundary: Boundary supplying grounded evidence.
        perspective_player: Player perspective used for replay projection.
        semantic_profile_id: Stable identity of the semantic configuration.
        exact_status: Exact Trusted or Exact Relaxed completion status.
        card_notes: Observer-relative current-hand semantic notes.
        play_connections: Complete bounded Play paths.
        obligations: Complete bounded Prompt/Finesse obligations.
        action_classification: Final, per-rule, meaning, and evidence axes.
        relaxed_sources: Exact minimum-relaxation source details.
        solver_diagnostics: Exact-solver completion diagnostics.
        capacity_diagnostics: Frozen-capacity usage diagnostics.
    """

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


@struct.dataclass
class HSMDiagnoses:
    """Fixed-shape complete diagnoses materialized by full-diagnostic mode.

    The current chronological implementation has one canonical exact semantic
    interpretation. The leading validity axis makes that interpretation
    explicit, so reduction padding can never be mistaken for an empty success.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    card_notes: CardNotes
    play_connections: PlayConnections
    obligations: Obligations
    action_classification: ActionClassification


@struct.dataclass
class HSMConsensusProjection:
    """Claims shared by every valid diagnosis in a full result."""

    card_notes: CardNotes
    play_connections: PlayConnections
    obligations: Obligations
    action_classification: ActionClassification


@struct.dataclass
class HSMFullDiagnosticResult:
    """Successful full-diagnostic payload for one evaluation coordinate."""

    result: HSMResult
    diagnoses: HSMDiagnoses
    consensus: HSMConsensusProjection


@struct.dataclass
class HSMSelectedActionResult:
    """Successful exact projection for one selected Canonical Action ID."""

    generation_id: jnp.ndarray
    target_boundary: jnp.ndarray
    evidence_boundary: jnp.ndarray
    perspective_player: jnp.ndarray
    semantic_profile_id: jnp.ndarray
    exact_status: jnp.ndarray
    selected_action_id: jnp.ndarray
    final_follow: jnp.ndarray
    final_violation: jnp.ndarray
    rule_follow_mask: jnp.ndarray
    rule_violation_mask: jnp.ndarray


@struct.dataclass
class HSMEvaluationFailure:
    """Fixed-shape typed failure published instead of an HSM success."""

    category: jnp.ndarray
    generation_id: jnp.ndarray
    target_boundary: jnp.ndarray
    evidence_boundary: jnp.ndarray
    perspective_player: jnp.ndarray
    semantic_profile_id: jnp.ndarray


@struct.dataclass
class HSMFullDiagnosticOutcome:
    """Mutually exclusive full-diagnostic success or typed failure."""

    success_valid: jnp.ndarray
    failure_valid: jnp.ndarray
    success: HSMFullDiagnosticResult
    failure: HSMEvaluationFailure

    @property
    def generation_id(self) -> jnp.ndarray:
        """Coordinate convenience for successful diagnostic consumers."""

        return self.success.result.generation_id

    @property
    def target_boundary(self) -> jnp.ndarray:
        """Target Replay Boundary of the padded full result."""

        return self.success.result.target_boundary

    @property
    def evidence_boundary(self) -> jnp.ndarray:
        """Evidence Replay Boundary of the padded full result."""

        return self.success.result.evidence_boundary

    @property
    def perspective_player(self) -> jnp.ndarray:
        """Selected observer of the padded full result."""

        return self.success.result.perspective_player

    @property
    def semantic_profile_id(self) -> jnp.ndarray:
        """Semantic profile identity of the padded full result."""

        return self.success.result.semantic_profile_id

    @property
    def exact_status(self) -> jnp.ndarray:
        """Exact completion status of the padded full result."""

        return self.success.result.exact_status

    @property
    def card_notes(self) -> CardNotes:
        """Card diagnostics of the padded full result."""

        return self.success.result.card_notes

    @property
    def play_connections(self) -> PlayConnections:
        """Play diagnostics of the padded full result."""

        return self.success.result.play_connections

    @property
    def obligations(self) -> Obligations:
        """Obligation diagnostics of the padded full result."""

        return self.success.result.obligations

    @property
    def action_classification(self) -> ActionClassification:
        """Action table of the padded full result."""

        return self.success.result.action_classification

    @property
    def relaxed_sources(self) -> RelaxedSources:
        """Source diagnostics of the padded full result."""

        return self.success.result.relaxed_sources

    @property
    def solver_diagnostics(self) -> SolverDiagnostics:
        """Solver diagnostics of the padded full result."""

        return self.success.result.solver_diagnostics

    @property
    def capacity_diagnostics(self) -> CapacityDiagnostics:
        """Capacity diagnostics of the padded full result."""

        return self.success.result.capacity_diagnostics


@struct.dataclass
class HSMSelectedActionOutcome:
    """Mutually exclusive selected-action success or typed failure."""

    success_valid: jnp.ndarray
    failure_valid: jnp.ndarray
    success: HSMSelectedActionResult
    failure: HSMEvaluationFailure


@struct.dataclass
class ActionTimeClassificationRecord:
    """Detached selected-action meaning captured before its transition.

    This is a pure projection of one current-turn :class:`HSMResult`. It stores
    the classification that a workflow actually consumed, rather than a key
    that could later be used to recompute meaning from a changed archive.

    Attributes:
        generation_id: Archive Generation ID of the action boundary.
        target_boundary: Pre-transition Replay Boundary.
        evidence_boundary: Equal action-time evidence boundary.
        perspective_player: Acting player whose result was selected.
        semantic_profile_id: Stable semantic profile used for classification.
        exact_status: Exact Trusted or Exact Relaxed completion status.
        selected_action_id: Canonical Action ID selected at the boundary.
        final_follow: Final following classification for the selected action.
        final_violation: Final violating classification for the selected action.
        rule_follow_mask: Per-classifier following rows for the action.
        rule_violation_mask: Per-classifier violating rows for the action.
        focused_meaning_mask: Peer focused meanings for the action.
        semantic_evidence_mask: Explanatory evidence flags for the action.
        relaxed_source_count: Number of relaxed source events in the result.
        relaxed_source_valid: Valid rows in the frozen relaxed-source detail.
        relaxed_source_transition_index: Frozen relaxed source event indices.
    """

    generation_id: jnp.ndarray
    target_boundary: jnp.ndarray
    evidence_boundary: jnp.ndarray
    perspective_player: jnp.ndarray
    semantic_profile_id: jnp.ndarray
    exact_status: jnp.ndarray
    selected_action_id: jnp.ndarray
    final_follow: jnp.ndarray
    final_violation: jnp.ndarray
    rule_follow_mask: jnp.ndarray
    rule_violation_mask: jnp.ndarray
    focused_meaning_mask: jnp.ndarray
    semantic_evidence_mask: jnp.ndarray
    relaxed_source_count: jnp.ndarray
    relaxed_source_valid: jnp.ndarray
    relaxed_source_transition_index: jnp.ndarray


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
            source_transition_index=jnp.full((MAX_CONNECTIONS,), -1, dtype=jnp.int16),
            available_from_boundary=jnp.full((MAX_CONNECTIONS,), -1, dtype=jnp.int16),
            provenance_id=jnp.full((MAX_CONNECTIONS,), -1, dtype=jnp.int16),
            focus_card_id=connection_ids,
            focus_identity_mask=connection_masks,
            prerequisite_count=jnp.zeros((MAX_CONNECTIONS,), dtype=jnp.int8),
            prerequisite_card_ids=connection_matrix_ids,
            prerequisite_identity_masks=connection_matrix_masks,
        ),
        obligations=Obligations(
            valid=obligation_bool,
            source_transition_index=jnp.full((MAX_OBLIGATIONS,), -1, dtype=jnp.int16),
            available_from_boundary=jnp.full((MAX_OBLIGATIONS,), -1, dtype=jnp.int16),
            provenance_id=jnp.full((MAX_OBLIGATIONS,), -1, dtype=jnp.int16),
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


def _outcome_status(
    result: HSMResult,
    request: HSMEvaluationRequest,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Derive fixed-shape success validity and failure category under JIT."""

    classification = result.action_classification
    final_overlap = jnp.any(
        classification.final_follow_mask & classification.final_violation_mask
    )
    rule_overlap = jnp.any(
        classification.rule_follow_mask & classification.rule_violation_mask
    )
    final_classified = (
        classification.final_follow_mask | classification.final_violation_mask
    )
    rule_classified = jnp.any(
        classification.rule_follow_mask | classification.rule_violation_mask,
        axis=0,
    )
    classified = final_classified | rule_classified
    semantic_payload = (
        jnp.any(classified)
        | jnp.any(classification.focused_meaning_mask)
        | jnp.any(classification.semantic_evidence_mask)
    )
    structural_failure = (
        ~result.capacity_diagnostics.within_proven_capacity
        | final_overlap
        | rule_overlap
        | (~classification.available & semantic_payload)
        | classified[request.noop_action_id.astype(jnp.int32)]
        | jnp.any(classified & ~request.legal_action_mask)
        | jnp.any(classified & ~classification.action_valid)
    )
    semantic_failure = result.solver_diagnostics.retained_interpretation_count < 1
    success_valid = ~structural_failure & ~semantic_failure
    category = jnp.where(
        structural_failure,
        int(HSMEvaluationFailureCategory.STRUCTURAL_INVARIANT_FAILURE),
        jnp.where(
            semantic_failure,
            int(HSMEvaluationFailureCategory.SEMANTIC_PROGRAM_UNSATISFIABLE),
            0,
        ),
    ).astype(jnp.uint8)
    return success_valid, category


def full_diagnostic_outcome(
    result: HSMResult,
    request: HSMEvaluationRequest,
) -> HSMFullDiagnosticOutcome:
    """Publish one complete full-diagnostic success from an exact result."""

    success_valid, category = _outcome_status(result, request)
    diagnosis_valid = jnp.asarray([success_valid], dtype=jnp.bool_)
    diagnoses = HSMDiagnoses(
        count=success_valid.astype(jnp.int32),
        valid=diagnosis_valid,
        card_notes=result.card_notes,
        play_connections=result.play_connections,
        obligations=result.obligations,
        action_classification=result.action_classification,
    )
    consensus = HSMConsensusProjection(
        card_notes=result.card_notes,
        play_connections=result.play_connections,
        obligations=result.obligations,
        action_classification=result.action_classification,
    )
    failure = HSMEvaluationFailure(
        category=category,
        generation_id=result.generation_id,
        target_boundary=result.target_boundary,
        evidence_boundary=result.evidence_boundary,
        perspective_player=result.perspective_player,
        semantic_profile_id=result.semantic_profile_id,
    )
    return HSMFullDiagnosticOutcome(
        success_valid=success_valid,
        failure_valid=~success_valid,
        success=HSMFullDiagnosticResult(
            result=result,
            diagnoses=diagnoses,
            consensus=consensus,
        ),
        failure=failure,
    )


def selected_action_outcome(
    result: HSMResult,
    request: HSMEvaluationRequest,
    selected_action_id: jnp.ndarray,
) -> HSMSelectedActionOutcome:
    """Publish one exact selected-action success without diagnostic tables."""

    success_valid, category = _outcome_status(result, request)
    action_id = selected_action_id.astype(jnp.int32)
    classification = result.action_classification
    success = HSMSelectedActionResult(
        generation_id=result.generation_id,
        target_boundary=result.target_boundary,
        evidence_boundary=result.evidence_boundary,
        perspective_player=result.perspective_player,
        semantic_profile_id=result.semantic_profile_id,
        exact_status=result.exact_status,
        selected_action_id=selected_action_id,
        final_follow=classification.final_follow_mask[action_id],
        final_violation=classification.final_violation_mask[action_id],
        rule_follow_mask=classification.rule_follow_mask[:, action_id],
        rule_violation_mask=classification.rule_violation_mask[:, action_id],
    )
    failure = HSMEvaluationFailure(
        category=category,
        generation_id=result.generation_id,
        target_boundary=result.target_boundary,
        evidence_boundary=result.evidence_boundary,
        perspective_player=result.perspective_player,
        semantic_profile_id=result.semantic_profile_id,
    )
    return HSMSelectedActionOutcome(
        success_valid=success_valid,
        failure_valid=~success_valid,
        success=success,
        failure=failure,
    )


def full_diagnostic_failure_outcome(
    result: HSMResult,
    request: HSMEvaluationRequest,
    category: HSMEvaluationFailureCategory,
) -> HSMFullDiagnosticOutcome:
    """Replace a malformed full result with one typed failure outcome."""

    outcome = full_diagnostic_outcome(result, request)
    diagnoses = outcome.success.diagnoses.replace(
        count=jnp.asarray(0, dtype=jnp.int32),
        valid=jnp.zeros_like(outcome.success.diagnoses.valid),
    )
    return outcome.replace(
        success_valid=jnp.asarray(False, dtype=jnp.bool_),
        failure_valid=jnp.asarray(True, dtype=jnp.bool_),
        success=outcome.success.replace(diagnoses=diagnoses),
        failure=outcome.failure.replace(
            category=jnp.asarray(int(category), dtype=jnp.uint8)
        ),
    )


def selected_action_failure_outcome(
    result: HSMResult,
    request: HSMEvaluationRequest,
    selected_action_id: jnp.ndarray,
    category: HSMEvaluationFailureCategory,
) -> HSMSelectedActionOutcome:
    """Replace a malformed selected projection with one typed failure outcome."""

    outcome = selected_action_outcome(result, request, selected_action_id)
    return outcome.replace(
        success_valid=jnp.asarray(False, dtype=jnp.bool_),
        failure_valid=jnp.asarray(True, dtype=jnp.bool_),
        failure=outcome.failure.replace(
            category=jnp.asarray(int(category), dtype=jnp.uint8)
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
        ValueError: If capacity is exceeded, unavailable semantics are populated,
            masks overlap, classify NOOP or illegal actions, or populate padded
            action slots.
    """

    if not bool(result.capacity_diagnostics.within_proven_capacity):
        raise ValueError("HSM Result exceeds a proven structural capacity")
    if int(result.solver_diagnostics.retained_interpretation_count) < 1:
        raise ValueError("HSM Result must retain at least one exact interpretation")

    classification = result.action_classification
    overlap = jnp.logical_and(
        classification.final_follow_mask,
        classification.final_violation_mask,
    )
    if bool(jnp.any(overlap)):
        raise ValueError("final follow and violation masks must be disjoint")
    rule_overlap = jnp.logical_and(
        classification.rule_follow_mask,
        classification.rule_violation_mask,
    )
    if bool(jnp.any(rule_overlap)):
        raise ValueError(
            "classification-row follow and violation masks must be disjoint"
        )

    final_classified = jnp.logical_or(
        classification.final_follow_mask,
        classification.final_violation_mask,
    )
    rule_classified = jnp.any(
        jnp.logical_or(
            classification.rule_follow_mask,
            classification.rule_violation_mask,
        ),
        axis=0,
    )
    classified = jnp.logical_or(final_classified, rule_classified)
    action_semantics_populated = jnp.logical_or(
        jnp.any(classified),
        jnp.logical_or(
            jnp.any(classification.focused_meaning_mask),
            jnp.any(classification.semantic_evidence_mask),
        ),
    )
    if not bool(classification.available) and bool(action_semantics_populated):
        raise ValueError(
            "action semantics must be empty when classification is unavailable"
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
