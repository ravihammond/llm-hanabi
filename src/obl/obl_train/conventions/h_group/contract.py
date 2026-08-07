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
from .identity import canonical_semantic_program_digest

MAX_PLAYERS = 5
MAX_HAND_SIZE = 5
NUM_IDENTITIES = 25
MAX_ACTIONS = 49
MAX_CARDS = 50
MAX_TRANSITIONS = 89
MAX_BOUNDARIES = MAX_TRANSITIONS + 1
# A source can see at most every card outside their own hand. Physical
# predicate sets retain one clause per possible owner/chop alternative and one
# atom per source-visible card without allocating archive-wide Cartesian rows.
MAX_PHYSICAL_PREDICATE_CLAUSES = MAX_PLAYERS
MAX_PHYSICAL_PREDICATE_ATOMS = (MAX_PLAYERS - 1) * MAX_HAND_SIZE
MAX_CONNECTIONS = MAX_CARDS
MAX_OBLIGATIONS = MAX_CARDS
# Complete advanced-Prompt replay currently retains 78 distinct semantic
# signatures, including correlated Card Note domains. The reviewed device
# bound leaves room for the additional hidden-source partitions, while the
# independent obligation worlds require hundreds of Physical Guard clauses.
MAX_DIAGNOSES = 96
MAX_DIAGNOSIS_GUARD_CLAUSES = 512
# Frozen shared compiler declaration axis used by the compact semantic reducer.
MAX_DIAGNOSTIC_OUTPUTS = 2124
NUM_CLASSIFIERS = 9
NUM_FOCUSED_MEANINGS = 4
NUM_EVIDENCE_FLAGS = 8
STANDARD_IDENTITY_COPY_COUNTS = (3, 2, 2, 2, 1) * 5
MAX_HSM_PROFILE_DECISIONS = 1474
HSM_PROFILE_COUNTER_COUNT = 21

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


@struct.dataclass
class FollowViolation:
    """Width-one hierarchy result consumed by selected-action training.

    Attributes:
        follows: Whether the selected action follows the convention hierarchy.
        violates: Whether the selected action violates the convention hierarchy.
    """

    follows: jnp.ndarray
    violates: jnp.ndarray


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
    PLAY_PROMPT = 6
    PLAY_FINESSE = 7


class HSMProfileCounter(IntEnum):
    """Stable overflow-flag coordinates for profiler search counters."""

    EXACT_SOLVER_INVOCATIONS = 0
    MISTAKEN_ACTION_FIXED_POINT_PASSES = 1
    HISTORICAL_MULTI_ROOT_SOLVER_INVOCATIONS = 2
    HISTORICAL_ROOTS_EVALUATED = 3
    DECISION_CHOICE_ATTEMPTS = 4
    IMMEDIATELY_INCONSISTENT_CHOICES = 5
    COMPLETED_RESIDUALS = 6
    RETAINED_INTERPRETATIONS = 7
    SEMANTIC_CELLS_ATTEMPTED = 8
    SEMANTIC_CELLS_VERIFIED = 9
    KNOWLEDGE_FRAME_SOLVES = 10
    CARDINALITY_PASSES_EXECUTED = 11
    CARDINALITY_PASSES_AVOIDED = 12
    MATCHING_REQUESTS = 13
    MATCHING_TRAVERSALS = 14
    COMPLETED_STATE_REUSES = 15
    CACHE_MISSES = 16
    CACHE_FALLBACKS = 17
    PARALLEL_LANE_FORKS = 18
    BACKPRESSURE_DESCENTS = 19
    PEAK_ACTIVE_LANES = 20


class HSMApplicationRule(IntEnum):
    """Stable rule identities for numeric Convention Application declarations."""

    CARD_NOTE = 1
    PLAY_CONNECTION = 2
    CONNECTION_OBLIGATION = 3
    FOCUSED_ACTION_MEANING = 4
    ACTION_SEMANTIC_EVIDENCE = 5


class HSMApplicationMeaning(IntEnum):
    """Stable meaning identities for numeric Convention Applications."""

    PLAY_NOTE = 1
    READY_PLAY_NOTE = 2
    WAITING_PLAY_NOTE = 3
    FIVE_SAVE_NOTE = 4
    TWO_SAVE_NOTE = 5
    CRITICAL_SAVE_NOTE = 6
    PROMPT_NOTE = 7
    FINESSE_NOTE = 8
    GOOD_TOUCH_NOTE = 9
    CONNECTION_FOCUS = 16
    CONNECTION_PREREQUISITE = 17
    OBLIGATION_FOCUS = 18
    OBLIGATION_CANDIDATE = 19
    FOCUSED_PLAY = 32
    FOCUSED_FIVE_SAVE = 33
    FOCUSED_TWO_SAVE = 34
    FOCUSED_CRITICAL_SAVE = 35
    EVIDENCE_TEMPO = 48
    EVIDENCE_PLAY_READY = 49
    EVIDENCE_PLAY_WAITING = 50
    EVIDENCE_SAVE_PRINCIPLE_APPLIED = 51
    EVIDENCE_KNOWN_TRASH_DISCARD = 52
    EVIDENCE_CHOP_DISCARD = 53
    EVIDENCE_PLAY_PROMPT = 54
    EVIDENCE_PLAY_FINESSE = 55


class HSMApplicationSubjectKind(IntEnum):
    """Stable subject kinds for numeric Convention Applications."""

    STABLE_CARD = 1
    PLAY_CONNECTION = 2
    CONNECTION_OBLIGATION = 3
    CANONICAL_ACTION = 4


class ObligationKind(IntEnum):
    """Kinds of bounded replay-derived obligation projections."""

    NONE = 0
    PROMPT = 1
    FINESSE = 2


class HSMEvaluationFailureCategory(IntEnum):
    """Typed failure categories that replace partial semantic publication."""

    OBSERVER_EVIDENCE_UNSATISFIABLE = 1
    SEMANTIC_PROGRAM_UNSATISFIABLE = 2
    STRUCTURAL_INVARIANT_FAILURE = 3


class HSMEvaluationPhase(IntEnum):
    """Stable evaluation phases at which a typed failure may originate."""

    ARCHIVE_PROJECTION = 1
    SEMANTIC_COMPILATION = 2
    EXACT_SOLVING = 3
    RESULT_PROJECTION = 4
    STRUCTURAL_VALIDATION = 5


class HSMSemanticCoordinateKind(IntEnum):
    """Privacy-safe kinds of coordinates carried by failure explanations."""

    EVALUATION = 1
    STABLE_CARD = 2
    TRANSITION = 3
    RULE = 4
    ACTION = 5
    EVIDENCE = 6


class HSMInvariantDefect(IntEnum):
    """Canonical structural defects ordered by publication precedence."""

    CAPACITY_EXCEEDED = 1
    FINAL_CLASSIFICATION_OVERLAP = 2
    RULE_CLASSIFICATION_OVERLAP = 3
    UNAVAILABLE_CLASSIFICATION_PAYLOAD = 4
    NOOP_CLASSIFIED = 5
    ILLEGAL_ACTION_CLASSIFIED = 6
    PADDED_ACTION_CLASSIFIED = 7
    UNSUPPORTED_TOPOLOGY = 8
    EVALUATION_COORDINATE_INVALID = 9
    CAPACITY_MANIFEST_MISMATCH = 10
    MALFORMED_COMPILED_STRUCTURE = 11
    QUERY_DEPENDENCY_CYCLE = 12
    DIAGNOSIS_SET_EMPTY = 13


# One row is retained for every observable defect coordinate, rather than one
# row per defect kind. The ordering matches HSMInvariantDefect precedence.
MAX_INVARIANT_FAILURES = (
    2
    + MAX_ACTIONS
    + NUM_CLASSIFIERS * MAX_ACTIONS
    + MAX_ACTIONS
    + 1
    + MAX_ACTIONS
    + MAX_ACTIONS
)
MAX_UNSATISFIABLE_CORE_ROWS = MAX_TRANSITIONS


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
class ModeledSelfBeliefs:
    """Profiler-only modeled self-beliefs for every physical Seat ID.

    Attributes:
        player_valid: Valid physical Seat IDs in the configured topology.
        card_notes: Modeled notes indexed by Seat ID and HSM Hand Slot.
    """

    player_valid: jnp.ndarray
    card_notes: CardNotes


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
        clue_focus_slot: Selected HSM Hand Slot for each legal clue, or -1.
    """

    available: jnp.ndarray
    action_valid: jnp.ndarray
    final_follow_mask: jnp.ndarray
    final_violation_mask: jnp.ndarray
    rule_follow_mask: jnp.ndarray
    rule_violation_mask: jnp.ndarray
    focused_meaning_mask: jnp.ndarray
    semantic_evidence_mask: jnp.ndarray
    clue_focus_slot: jnp.ndarray


@struct.dataclass
class MistakenActions:
    """Historical actions proven violating in every compatible world.

    Attributes:
        count: Number of universally proven mistaken transitions.
        valid: Dense Canonical Transition validity mask.
        transition_index: Canonical Transition identity for every valid row.
        historical_actor: Acting player at each mistaken transition.
        action_id: Accepted Canonical Action ID at the pre-action boundary.
        rule_violation_mask: Universally true rule-level violation proof rows.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    transition_index: jnp.ndarray
    historical_actor: jnp.ndarray
    action_id: jnp.ndarray
    rule_violation_mask: jnp.ndarray


@struct.dataclass
class SolverDiagnostics:
    """Correctness-bearing exact-solver completion diagnostics.

    Attributes:
        retained_interpretation_count: Exact interpretations aggregated.
        decision_count: Finite-domain decisions represented by the solve.
        propagation_count: Propagation work performed.
        exact_knowledge_query_count: Exact POSSIBLE/KNOWN queries performed.
        branch_create_count: Child subtrees admitted to Work Arena lanes.
        completed_branch_count: Residual branches solved completely.
        reused_residual_count: Completed residuals reused by later routes.
        distinct_guard_reuse_count: New Physical Guards retained after reuse.
        cache_miss_count: Completed residual index misses.
        cache_fallback_count: Exact recomputations caused by index capacity.
        knowledge_frame_solve_request_count: Complete frame answers requested.
        knowledge_frame_cache_hit_count: Complete exact frame-key hits.
        knowledge_frame_cache_miss_count: Complete exact frame-key misses.
        knowledge_frame_cache_fallback_count: Disabled/full frame-cache solves.
        knowledge_query_cache_hit_count: Complete exact query-key hits.
        knowledge_query_cache_miss_count: Complete exact query-key misses.
        knowledge_query_cache_fallback_count: Disabled/full query-cache solves.
        cardinality_pass_avoided_count: Fixed-point passes skipped by reuse.
        cardinality_propagation_pass_count: Fixed-point passes actually run.
        matching_request_count: Base and edge feasibility answers requested.
        complete_matching_traversal_count: Complete matching traversals run.
        exact_matching_reused_result_count: Edge answers from shared exact work.
        supported_identity_edge_count: Card/identity edges with full witnesses.
        matching_avoided_duplicate_work_count: Full edge traversals avoided.
        branch_release_count: Retired Work Arena branches cleared.
        peak_active_lane_count: Maximum concurrent active Work Arena lanes.
        backpressure_count: Splits retained locally while all lanes were active.
        selected_exact_solver_invocation_count: Current action-local exact
            solves. A selected-action request contributes one; a catalogue
            contributes one for each authority-legal action.
        mistaken_action_fixed_point_pass_count: Historical fixed-point passes.
        historical_multi_root_solver_invocation_count: Historical shared solves.
        historical_root_evaluation_count: Historical roots evaluated by passes.
        decision_choice_attempt_count: Candidate Decision values attempted.
        immediately_inconsistent_choice_count: Choices rejected by propagation.
        semantic_cell_attempt_count: Maximal physical semantic cells considered.
        semantic_cell_verified_count: Cells surviving exact physical checks.
        search_decision_mask: Represented Decisions retained by relevance slicing.
        per_decision_choice_attempt_count: Attempts attributed per Decision.
        per_decision_feasible_child_count: Consistent children per Decision.
        per_decision_contradictory_child_count: Rejected children per Decision.
        per_decision_completed_residual_count: Leaves below each Decision.
        search_counter_overflow: Whether a scalar search counter saturated.
        per_decision_counter_overflow: Per-Decision ledger saturation flags.
    """

    retained_interpretation_count: jnp.ndarray
    decision_count: jnp.ndarray
    propagation_count: jnp.ndarray
    exact_knowledge_query_count: jnp.ndarray
    branch_create_count: jnp.ndarray
    completed_branch_count: jnp.ndarray
    reused_residual_count: jnp.ndarray
    distinct_guard_reuse_count: jnp.ndarray
    cache_miss_count: jnp.ndarray
    cache_fallback_count: jnp.ndarray
    knowledge_frame_solve_request_count: jnp.ndarray
    knowledge_frame_cache_hit_count: jnp.ndarray
    knowledge_frame_cache_miss_count: jnp.ndarray
    knowledge_frame_cache_fallback_count: jnp.ndarray
    knowledge_query_cache_hit_count: jnp.ndarray
    knowledge_query_cache_miss_count: jnp.ndarray
    knowledge_query_cache_fallback_count: jnp.ndarray
    cardinality_pass_avoided_count: jnp.ndarray
    cardinality_propagation_pass_count: jnp.ndarray
    matching_request_count: jnp.ndarray
    complete_matching_traversal_count: jnp.ndarray
    exact_matching_reused_result_count: jnp.ndarray
    supported_identity_edge_count: jnp.ndarray
    matching_avoided_duplicate_work_count: jnp.ndarray
    branch_release_count: jnp.ndarray
    peak_active_lane_count: jnp.ndarray
    backpressure_count: jnp.ndarray
    selected_exact_solver_invocation_count: jnp.ndarray
    mistaken_action_fixed_point_pass_count: jnp.ndarray
    historical_multi_root_solver_invocation_count: jnp.ndarray
    historical_root_evaluation_count: jnp.ndarray
    decision_choice_attempt_count: jnp.ndarray
    immediately_inconsistent_choice_count: jnp.ndarray
    semantic_cell_attempt_count: jnp.ndarray
    semantic_cell_verified_count: jnp.ndarray
    search_decision_mask: jnp.ndarray
    per_decision_choice_attempt_count: jnp.ndarray
    per_decision_feasible_child_count: jnp.ndarray
    per_decision_contradictory_child_count: jnp.ndarray
    per_decision_completed_residual_count: jnp.ndarray
    search_counter_overflow: jnp.ndarray
    per_decision_counter_overflow: jnp.ndarray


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
class HSMProfileProgramStatistics:
    """Fixed-shape semantic-program counts retained by the profiler."""

    historical_roots: jnp.ndarray
    current_roots: jnp.ndarray
    rule_candidates: jnp.ndarray
    connections: jnp.ndarray
    obligations: jnp.ndarray
    represented_decisions: jnp.ndarray
    relevant_search_decisions: jnp.ndarray
    pruned_decisions: jnp.ndarray


@struct.dataclass
class HSMProfileSearchStatistics:
    """Structured exact-search, feasibility, reuse, and scheduling counts."""

    exact_solver_invocations: jnp.ndarray
    mistaken_action_fixed_point_passes: jnp.ndarray
    historical_multi_root_solver_invocations: jnp.ndarray
    historical_roots_evaluated: jnp.ndarray
    decision_choice_attempts: jnp.ndarray
    immediately_inconsistent_choices: jnp.ndarray
    completed_residuals: jnp.ndarray
    retained_interpretations: jnp.ndarray
    semantic_cells_attempted: jnp.ndarray
    semantic_cells_verified: jnp.ndarray
    knowledge_frame_solves: jnp.ndarray
    cardinality_passes_executed: jnp.ndarray
    cardinality_passes_avoided: jnp.ndarray
    matching_requests: jnp.ndarray
    matching_traversals: jnp.ndarray
    completed_state_reuses: jnp.ndarray
    cache_misses: jnp.ndarray
    cache_fallbacks: jnp.ndarray
    parallel_lane_forks: jnp.ndarray
    backpressure_descents: jnp.ndarray
    peak_active_lanes: jnp.ndarray
    counter_overflow: jnp.ndarray


@struct.dataclass
class HSMProfileDecisionLedger:
    """Bounded per-decision coordinates and aggregate traversal work."""

    valid: jnp.ndarray
    decision_index: jnp.ndarray
    kind: jnp.ndarray
    card_id: jnp.ndarray
    source_id: jnp.ndarray
    root_boundary: jnp.ndarray
    rule_id: jnp.ndarray
    domain_width: jnp.ndarray
    relevant: jnp.ndarray
    choice_attempts: jnp.ndarray
    feasible_children: jnp.ndarray
    contradictory_children: jnp.ndarray
    completed_residuals: jnp.ndarray
    counter_overflow: jnp.ndarray
    truncated: jnp.ndarray


@struct.dataclass
class HSMProfileGameState:
    """Public Hanabi state accompanying profiler beliefs and explanations."""

    first_player: jnp.ndarray
    current_player: jnp.ndarray
    information_tokens: jnp.ndarray
    life_tokens: jnp.ndarray
    fireworks: jnp.ndarray
    discard_counts: jnp.ndarray
    cards_remaining: jnp.ndarray
    final_turns_remaining: jnp.ndarray
    terminal: jnp.ndarray


@struct.dataclass
class HSMProfileTelemetry:
    """Same-run fixed-shape sidecar for one profiler convention computation.

    This sidecar contains the authority's legal actions, aggregate action
    classifications with action-indexed clue focus slots, acting-player card
    notes, all-player modeled self-beliefs, and bounded search statistics. It
    optionally annotates a separately evaluated policy proposal. It
    deliberately contains no selected-action HSM outcome, HSM Diagnosis rows,
    or correlated physical worlds.

    Attributes:
        semantic_result_valid: Whether the profiler semantic result completed.
        failure_category: Command-owned category for an unsuccessful result.
        failure_phase: Command-owned phase for an unsuccessful result.
        outer_observer_seat: Player whose observer-relative view was evaluated.
        historical_actor_frames: Historical actor knowledge frames evaluated.
        independent_outer_perspective_evaluations: Outer-observer evaluations.
        training_hierarchy_worlds_visited: Semantic branches training would
            visit across the legal catalogue before each pair became final.
        profiler_hierarchy_worlds_visited: Semantic branches exhaustively
            evaluated by the profiler across the legal catalogue.
        program: Bounded program-shape statistics from the same computation.
        search: Bounded aggregate search statistics from the same computation.
        decisions: Optional bounded per-decision work ledger.
        game_state: Public authority state at the inspected Replay Boundary.
        policy_action_valid: Whether a separate policy proposal is present.
        policy_action_id: Canonical Action ID of that policy proposal.
        legal_action_mask: Authority-legal actions at the inspected boundary.
        action_classification: Hierarchy-resolved legal-action catalogue.
        rule_candidate_mask: Rules compiled for each candidate action.
        mistaken_actions: Universally proven historical Mistaken Actions.
        diagnostic_capacity_used: Legacy bounded diagnostic capacity usage.
        card_notes: Observer-relative notes for the acting player's hand.
        modeled_self_beliefs: Observer-relative modeled beliefs for all players.
        capacity_diagnostics: Fixed-capacity usage and overflow evidence.
    """

    semantic_result_valid: jnp.ndarray
    failure_category: jnp.ndarray
    failure_phase: jnp.ndarray
    outer_observer_seat: jnp.ndarray
    historical_actor_frames: jnp.ndarray
    independent_outer_perspective_evaluations: jnp.ndarray
    training_hierarchy_worlds_visited: jnp.ndarray
    profiler_hierarchy_worlds_visited: jnp.ndarray
    program: HSMProfileProgramStatistics
    search: HSMProfileSearchStatistics
    decisions: HSMProfileDecisionLedger | None
    game_state: HSMProfileGameState
    policy_action_valid: jnp.ndarray
    policy_action_id: jnp.ndarray
    legal_action_mask: jnp.ndarray
    action_classification: ActionClassification
    rule_candidate_mask: jnp.ndarray
    mistaken_actions: MistakenActions
    diagnostic_capacity_used: jnp.ndarray
    card_notes: CardNotes
    modeled_self_beliefs: ModeledSelfBeliefs
    capacity_diagnostics: CapacityDiagnostics


@struct.dataclass
class HSMResult:
    """The sole complete semantic result shared by every workflow.

    Attributes:
        generation_id: Archive Generation ID interpreted by this result.
        target_boundary: Replay Boundary whose meaning was interpreted.
        evidence_boundary: Boundary supplying grounded evidence.
        perspective_player: Player perspective used for replay projection.
        semantic_program_id: Fixed 256-bit canonical rule-program identity.
        semantic_profile_id: Stable identity of the semantic configuration.
        card_notes: Observer-relative current-hand semantic notes.
        play_connections: Complete bounded Play paths.
        obligations: Complete bounded Prompt/Finesse obligations.
        action_classification: Final, per-rule, meaning, and evidence axes.
        mistaken_actions: Universally proven historical Mistaken Actions.
        solver_diagnostics: Exact-solver completion diagnostics.
        capacity_diagnostics: Frozen-capacity usage diagnostics.
    """

    generation_id: jnp.ndarray
    target_boundary: jnp.ndarray
    evidence_boundary: jnp.ndarray
    perspective_player: jnp.ndarray
    semantic_program_id: jnp.ndarray
    semantic_profile_id: jnp.ndarray
    card_notes: CardNotes
    play_connections: PlayConnections
    obligations: Obligations
    action_classification: ActionClassification
    mistaken_actions: MistakenActions
    solver_diagnostics: SolverDiagnostics
    capacity_diagnostics: CapacityDiagnostics


@struct.dataclass
class ConventionApplications:
    """Compiler-declared Convention Application assignments by diagnosis.

    Attributes:
        count: Number of valid application declarations in each diagnosis.
        valid: Valid declaration rows on the shared application axis.
        applicable: Exact Boolean assignment for every declaration.
        source_transition_index: Originating Canonical Transition.
        historical_actor: Actor at the originating transition.
        outer_observer: Observer whose convention meaning is compiled.
        rule_id: Stable compiler-declared rule identity.
        meaning_id: Stable compiler-declared meaning identity.
        subject_kind: Stable kind of the affected semantic subject.
        subject_id: Stable identifier of the affected semantic subject.
        provenance_id: Stable result-level semantic provenance row.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    applicable: jnp.ndarray
    source_transition_index: jnp.ndarray
    historical_actor: jnp.ndarray
    outer_observer: jnp.ndarray
    rule_id: jnp.ndarray
    meaning_id: jnp.ndarray
    subject_kind: jnp.ndarray
    subject_id: jnp.ndarray
    provenance_id: jnp.ndarray


@struct.dataclass
class HSMPhysicalGuard:
    """Exact symbolic-cell guards tied to canonical program evidence.

    Each valid clause is the conjunction of the canonical physical program,
    its Convention Application assignment, and the per-card identity domains
    carried here.  The domains are not independent Cartesian products.  They
    are an internal numeric-to-host seam: browser transport publishes only a
    SHA-256 commitment derived from the complete clause.

    Attributes:
        count: Number of valid clauses for every diagnosis.
        valid: Valid clause rows.
        application_valid: Application conjuncts represented by each clause.
        application_applicable: Exact Boolean value of every conjunct.
        card_valid: Stable Card rows constrained by the symbolic cell.
        identity_domain_mask: Exact residual identity domain for each card row.
        physical_feasibility_proven: Exact physical verifier accepted the clause.
        evidence_boundary: Canonical evidence coordinate interpreting the clause.
        semantic_profile_id: Stable semantic configuration interpreting the clause.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    application_valid: jnp.ndarray
    application_applicable: jnp.ndarray
    card_valid: jnp.ndarray
    identity_domain_mask: jnp.ndarray
    physical_feasibility_proven: jnp.ndarray
    evidence_boundary: jnp.ndarray
    semantic_profile_id: jnp.ndarray


@struct.dataclass
class HSMExactPhysicalGuardClauses:
    """Compact exact guard clauses returned by the exact executable.

    Public application conjunctions and request metadata are derived after the
    exact executable has synchronized. This carrier therefore retains only the
    correctness-bearing clause data that cannot be reconstructed on the host.

    Attributes:
        count: Number of valid clauses for every diagnosis.
        valid: Valid clause rows.
        identity_domain_mask: Exact residual identity domain for each card row.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    identity_domain_mask: jnp.ndarray


@struct.dataclass
class HSMDiagnoses:
    """Fixed-shape complete diagnoses materialized by full-diagnostic mode.

    Every semantic field has the same leading diagnosis axis. Equal complete
    compiler-declared signatures share one row and accumulate exact Physical
    Guard clauses; incompatible meanings never get unioned into a mixed row.

    Attributes:
        count: Number of valid HSM Diagnosis rows.
        valid: Validity mask for padded HSM Diagnosis rows.
        convention_applications: Convention Application assignments.
        physical_guard: Exact application clauses with opaque physical proof.
        card_notes: Correlated card notes for each valid interpretation.
        play_connections: Correlated Play Connections.
        obligations: Correlated Connection Obligations.
        action_classification: Correlated HSM Classification Rows.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    convention_applications: ConventionApplications
    physical_guard: HSMPhysicalGuard
    card_notes: CardNotes
    play_connections: PlayConnections
    obligations: Obligations
    action_classification: ActionClassification


@struct.dataclass
class HSMExactDiagnoses:
    """Compact diagnosis rows returned by the exact executable.

    The semantic diagnosis fields already have their final public values.
    Physical guard clauses remain compact until host publication constructs
    the frozen diagnosis-by-clause-by-application contract.

    Attributes:
        count: Number of valid diagnosis rows.
        valid: Validity mask for padded diagnosis rows.
        convention_applications: Exact application assignments by diagnosis.
        physical_guard_clauses: Compact correctness-bearing physical clauses.
        card_notes: Correlated card notes for each diagnosis.
        play_connections: Correlated Play Connections.
        obligations: Correlated Connection Obligations.
        action_classification: Correlated HSM Classification Rows.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    convention_applications: ConventionApplications
    physical_guard_clauses: HSMExactPhysicalGuardClauses
    card_notes: CardNotes
    play_connections: PlayConnections
    obligations: Obligations
    action_classification: ActionClassification


@struct.dataclass
class HSMConsensusProjection:
    """Claims shared by every valid diagnosis in a full result.

    Attributes:
        card_notes: Card notes shared by every diagnosis.
        play_connections: Play Connections shared by every diagnosis.
        obligations: Connection Obligations shared by every diagnosis.
        action_classification: Classification claims shared by every diagnosis.
    """

    card_notes: CardNotes
    play_connections: PlayConnections
    obligations: Obligations
    action_classification: ActionClassification


@struct.dataclass
class HSMFullDiagnosticPayload:
    """Successful full-diagnostic payload for one evaluation coordinate.

    Attributes:
        result: Complete HSM Result for the coordinate.
        diagnoses: Complete fixed-shape HSM Diagnosis rows.
        consensus: Claims shared by every valid diagnosis.
    """

    result: HSMResult
    diagnoses: HSMDiagnoses
    consensus: HSMConsensusProjection


@struct.dataclass
class HSMFullDiagnosticComputation:
    """Internal complete candidate before publication policy is applied.

    Attributes:
        result: Aggregate public HSM result.
        diagnoses: Every correlated compiler-declared semantic signature.
        consensus: Claims shared by every materialized diagnosis.
        capacity_exceeded: Whether exact diagnosis/guard materialization overflowed.
    """

    result: HSMResult
    diagnoses: HSMDiagnoses
    consensus: HSMConsensusProjection
    capacity_exceeded: jnp.ndarray


@struct.dataclass
class HSMExactFullDiagnosticComputation:
    """Compact exact-stage result awaiting host publication expansion.

    Attributes:
        result: Aggregate public HSM result.
        diagnoses: Compact correlated exact diagnosis rows.
        consensus: Claims shared by every materialized diagnosis.
        capacity_exceeded: Whether diagnosis/guard materialization overflowed.
    """

    result: HSMResult
    diagnoses: HSMExactDiagnoses
    consensus: HSMConsensusProjection
    capacity_exceeded: jnp.ndarray


@struct.dataclass
class HSMSelectedActionProjection:
    """Successful exact projection for one selected Canonical Action ID.

    Attributes:
        generation_id: Archive Generation ID interpreted by this projection.
        target_boundary: Replay Boundary whose action is classified.
        evidence_boundary: Replay Boundary supplying Observer-Legal Evidence.
        perspective_player: Selected outer observer.
        semantic_profile_id: Stable semantic-profile identity.
        semantic_program_id: Fixed 256-bit canonical rule-program identity.
        selected_action_id: Projected Canonical Action ID.
        mistaken_actions: Universally proven historical Mistaken Actions.
        final_follow: Aggregate Follow for the selected action.
        final_violation: Aggregate Violation for the selected action.
        rule_follow_mask: Per-row Follow classifications.
        rule_violation_mask: Per-row Violation classifications.
    """

    generation_id: jnp.ndarray
    target_boundary: jnp.ndarray
    evidence_boundary: jnp.ndarray
    perspective_player: jnp.ndarray
    semantic_program_id: jnp.ndarray
    semantic_profile_id: jnp.ndarray
    selected_action_id: jnp.ndarray
    mistaken_actions: MistakenActions
    final_follow: jnp.ndarray
    final_violation: jnp.ndarray
    rule_follow_mask: jnp.ndarray
    rule_violation_mask: jnp.ndarray


@struct.dataclass
class HSMInvariantFailure:
    """Complete canonical report of structural publication defects.

    Rows follow :class:`HSMInvariantDefect` order. Indices are semantic
    coordinates, not Physical Card Identities; ``-1`` is canonical padding.

    Attributes:
        primary_defect: First active defect in canonical precedence order.
        count: Number of active defect rows.
        valid: Validity mask over the fixed report rows.
        defect: Typed defect for each valid row.
        transition_index: Affected Canonical Transition, when applicable.
        rule_index: Affected classification rule, when applicable.
        subject_index: Affected action or other semantic subject.
        evidence_boundary: Evidence coordinate associated with each defect.
        provenance_id: Correctness-bearing provenance row, when available.
    """

    primary_defect: jnp.ndarray
    count: jnp.ndarray
    valid: jnp.ndarray
    defect: jnp.ndarray
    transition_index: jnp.ndarray
    rule_index: jnp.ndarray
    subject_index: jnp.ndarray
    evidence_boundary: jnp.ndarray
    provenance_id: jnp.ndarray


@struct.dataclass
class HSMUnsatisfiableCore:
    """One deterministic subset-minimal privacy-safe logical core.

    Stable Card IDs are opaque Archive-Generation-local subjects. Physical
    Card Identities and Candidate Identity Masks are deliberately absent.

    Attributes:
        count: Number of valid core coordinates.
        valid: Validity mask over the fixed core rows.
        coordinate_kind: Semantic coordinate kind for each valid row.
        transition_index: Affected Canonical Transition, when applicable.
        rule_index: Affected H-Group rule, when applicable.
        subject_index: Opaque card, action, or other semantic subject.
        evidence_boundary: Evidence coordinate supporting each core row.
        provenance_id: Correctness-bearing provenance row, when available.
        subset_minimal: Whether deletion of any retained coordinate is
            proof-guided satisfiable.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    coordinate_kind: jnp.ndarray
    transition_index: jnp.ndarray
    rule_index: jnp.ndarray
    subject_index: jnp.ndarray
    evidence_boundary: jnp.ndarray
    provenance_id: jnp.ndarray
    subset_minimal: jnp.ndarray


@struct.dataclass
class HSMEvaluationFailure:
    """Fixed-shape typed failure published instead of an HSM success.

    Attributes:
        category: Typed failure category.
        phase: Evaluation phase that detected the failure.
        generation_id: Failed Archive Generation ID.
        target_boundary: Failed target Replay Boundary.
        evidence_boundary: Failed evidence Replay Boundary.
        perspective_player: Selected outer observer.
        topology_id: Standard-Hanabi player count identifying the topology.
        capacity_manifest_id: Raw 256-bit generated manifest digest.
        semantic_program_id: Stable semantic-program identity.
        semantic_profile_id: Stable semantic-profile identity.
        legal_action_mask: Authority legal-action projection for the coordinate.
        unsatisfiable_core: Logical core or canonical padding.
        invariant_failure: Complete structural report or canonical padding.
    """

    category: jnp.ndarray
    phase: jnp.ndarray
    generation_id: jnp.ndarray
    target_boundary: jnp.ndarray
    evidence_boundary: jnp.ndarray
    perspective_player: jnp.ndarray
    topology_id: jnp.ndarray
    capacity_manifest_id: jnp.ndarray
    semantic_program_id: jnp.ndarray
    semantic_profile_id: jnp.ndarray
    legal_action_mask: jnp.ndarray
    unsatisfiable_core: HSMUnsatisfiableCore
    invariant_failure: HSMInvariantFailure


@struct.dataclass
class HSMFullDiagnosticOutcome:
    """Mutually exclusive full-diagnostic success or typed failure.

    Attributes:
        success_valid: Whether the success payload is active.
        failure_valid: Whether the failure payload is active.
        success: Complete diagnostic payload or canonical padding.
        failure: Typed failure or canonical padding.
    """

    success_valid: jnp.ndarray
    failure_valid: jnp.ndarray
    success: HSMFullDiagnosticPayload
    failure: HSMEvaluationFailure


@struct.dataclass
class HSMSelectedActionOutcome:
    """Mutually exclusive selected-action success or typed failure.

    Attributes:
        success_valid: Whether the selected-action projection is active.
        failure_valid: Whether the failure payload is active.
        success: Exact selected-action projection or canonical padding.
        failure: Typed failure or canonical padding.
    """

    success_valid: jnp.ndarray
    failure_valid: jnp.ndarray
    success: HSMSelectedActionProjection
    failure: HSMEvaluationFailure


@struct.dataclass
class HSMProfiledCatalogueComputation:
    """Diagnosis-free all-action profiler result with same-run telemetry."""

    success_valid: jnp.ndarray
    failure_valid: jnp.ndarray
    failure: HSMEvaluationFailure
    telemetry: HSMProfileTelemetry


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
        selected_action_id: Canonical Action ID selected at the boundary.
        final_follow: Final following classification for the selected action.
        final_violation: Final violating classification for the selected action.
        rule_follow_mask: Per-classifier following rows for the action.
        rule_violation_mask: Per-classifier violating rows for the action.
    """

    generation_id: jnp.ndarray
    target_boundary: jnp.ndarray
    evidence_boundary: jnp.ndarray
    perspective_player: jnp.ndarray
    semantic_profile_id: jnp.ndarray
    selected_action_id: jnp.ndarray
    final_follow: jnp.ndarray
    final_violation: jnp.ndarray
    rule_follow_mask: jnp.ndarray
    rule_violation_mask: jnp.ndarray


def empty_hsm_result(
    *,
    generation_id: jnp.ndarray,
    request: HSMEvaluationRequest,
) -> HSMResult:
    """Construct a canonically padded result for implementations and fixtures.

    This helper allocates schema storage only. An empty result is not an error
    fallback and must never be published in place of unresolved exact work.

    Args:
        generation_id: Nonzero Archive Generation ID.
        request: Evaluation coordinates and legal-action projection.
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
        semantic_program_id=canonical_semantic_program_digest(),
        semantic_profile_id=request.semantic_profile.profile_id,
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
            clue_focus_slot=jnp.full((MAX_ACTIONS,), -1, dtype=jnp.int8),
        ),
        mistaken_actions=MistakenActions(
            count=jnp.asarray(0, dtype=jnp.int16),
            valid=jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_),
            transition_index=jnp.full((MAX_TRANSITIONS,), -1, dtype=jnp.int16),
            historical_actor=jnp.full((MAX_TRANSITIONS,), -1, dtype=jnp.int8),
            action_id=jnp.full((MAX_TRANSITIONS,), -1, dtype=jnp.int8),
            rule_violation_mask=jnp.zeros(
                (MAX_TRANSITIONS, NUM_CLASSIFIERS), dtype=jnp.bool_
            ),
        ),
        solver_diagnostics=SolverDiagnostics(
            retained_interpretation_count=jnp.asarray(1, dtype=jnp.int32),
            decision_count=jnp.asarray(0, dtype=jnp.int32),
            propagation_count=jnp.asarray(0, dtype=jnp.int32),
            exact_knowledge_query_count=jnp.asarray(0, dtype=jnp.int32),
            branch_create_count=jnp.asarray(0, dtype=jnp.int32),
            completed_branch_count=jnp.asarray(0, dtype=jnp.int32),
            reused_residual_count=jnp.asarray(0, dtype=jnp.int32),
            distinct_guard_reuse_count=jnp.asarray(0, dtype=jnp.int32),
            cache_miss_count=jnp.asarray(0, dtype=jnp.int32),
            cache_fallback_count=jnp.asarray(0, dtype=jnp.int32),
            knowledge_frame_solve_request_count=jnp.asarray(0, dtype=jnp.int32),
            knowledge_frame_cache_hit_count=jnp.asarray(0, dtype=jnp.int32),
            knowledge_frame_cache_miss_count=jnp.asarray(0, dtype=jnp.int32),
            knowledge_frame_cache_fallback_count=jnp.asarray(0, dtype=jnp.int32),
            knowledge_query_cache_hit_count=jnp.asarray(0, dtype=jnp.int32),
            knowledge_query_cache_miss_count=jnp.asarray(0, dtype=jnp.int32),
            knowledge_query_cache_fallback_count=jnp.asarray(0, dtype=jnp.int32),
            cardinality_pass_avoided_count=jnp.asarray(0, dtype=jnp.int32),
            cardinality_propagation_pass_count=jnp.asarray(0, dtype=jnp.int32),
            matching_request_count=jnp.asarray(0, dtype=jnp.int32),
            complete_matching_traversal_count=jnp.asarray(0, dtype=jnp.int32),
            exact_matching_reused_result_count=jnp.asarray(0, dtype=jnp.int32),
            supported_identity_edge_count=jnp.asarray(0, dtype=jnp.int32),
            matching_avoided_duplicate_work_count=jnp.asarray(0, dtype=jnp.int32),
            branch_release_count=jnp.asarray(0, dtype=jnp.int32),
            peak_active_lane_count=jnp.asarray(0, dtype=jnp.int32),
            backpressure_count=jnp.asarray(0, dtype=jnp.int32),
            selected_exact_solver_invocation_count=jnp.asarray(
                0,
                dtype=jnp.int32,
            ),
            mistaken_action_fixed_point_pass_count=jnp.asarray(
                0,
                dtype=jnp.int32,
            ),
            historical_multi_root_solver_invocation_count=jnp.asarray(
                0,
                dtype=jnp.int32,
            ),
            historical_root_evaluation_count=jnp.asarray(0, dtype=jnp.int32),
            decision_choice_attempt_count=jnp.asarray(0, dtype=jnp.int32),
            immediately_inconsistent_choice_count=jnp.asarray(
                0,
                dtype=jnp.int32,
            ),
            semantic_cell_attempt_count=jnp.asarray(0, dtype=jnp.int32),
            semantic_cell_verified_count=jnp.asarray(0, dtype=jnp.int32),
            search_decision_mask=jnp.zeros(
                (MAX_HSM_PROFILE_DECISIONS,),
                dtype=jnp.bool_,
            ),
            per_decision_choice_attempt_count=jnp.zeros(
                (MAX_HSM_PROFILE_DECISIONS,),
                dtype=jnp.int32,
            ),
            per_decision_feasible_child_count=jnp.zeros(
                (MAX_HSM_PROFILE_DECISIONS,),
                dtype=jnp.int32,
            ),
            per_decision_contradictory_child_count=jnp.zeros(
                (MAX_HSM_PROFILE_DECISIONS,),
                dtype=jnp.int32,
            ),
            per_decision_completed_residual_count=jnp.zeros(
                (MAX_HSM_PROFILE_DECISIONS,),
                dtype=jnp.int32,
            ),
            search_counter_overflow=jnp.asarray(False, dtype=jnp.bool_),
            per_decision_counter_overflow=jnp.zeros(
                (MAX_HSM_PROFILE_DECISIONS, 4),
                dtype=jnp.bool_,
            ),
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


def empty_hsm_profile_telemetry(
    *,
    include_decisions: bool = False,
) -> HSMProfileTelemetry:
    """Return inactive profiler storage for the compile-time detail projection.

    Args:
        include_decisions: Whether to allocate the bounded search-choice ledger.

    Returns:
        Inactive fixed-shape telemetry. ``decisions`` is ``None`` unless the
        ledger was requested.
    """

    scalar = jnp.asarray(0, dtype=jnp.int32)
    hand_valid = jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.bool_)
    hand_ids = jnp.full((MAX_HAND_SIZE,), NULL_CARD_ID, dtype=jnp.int8)
    hand_masks = jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.uint32)
    modeled_player_valid = jnp.zeros((MAX_PLAYERS,), dtype=jnp.bool_)
    modeled_hand_valid = jnp.zeros(
        (MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.bool_
    )
    modeled_hand_ids = jnp.full(
        (MAX_PLAYERS, MAX_HAND_SIZE), NULL_CARD_ID, dtype=jnp.int8
    )
    modeled_hand_masks = jnp.zeros(
        (MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.uint32
    )
    decisions = None
    if include_decisions:
        decision_valid = jnp.zeros((MAX_HSM_PROFILE_DECISIONS,), dtype=jnp.bool_)
        decision_int16 = jnp.full(
            (MAX_HSM_PROFILE_DECISIONS,),
            -1,
            dtype=jnp.int16,
        )
        decision_counts = jnp.zeros(
            (MAX_HSM_PROFILE_DECISIONS,),
            dtype=jnp.int32,
        )
        decisions = HSMProfileDecisionLedger(
            valid=decision_valid,
            decision_index=decision_int16,
            kind=jnp.zeros((MAX_HSM_PROFILE_DECISIONS,), dtype=jnp.uint8),
            card_id=jnp.full(
                (MAX_HSM_PROFILE_DECISIONS,),
                NULL_CARD_ID,
                dtype=jnp.int8,
            ),
            source_id=decision_int16,
            root_boundary=decision_int16,
            rule_id=decision_int16,
            domain_width=jnp.zeros(
                (MAX_HSM_PROFILE_DECISIONS,),
                dtype=jnp.uint8,
            ),
            relevant=decision_valid,
            choice_attempts=decision_counts,
            feasible_children=decision_counts,
            contradictory_children=decision_counts,
            completed_residuals=decision_counts,
            counter_overflow=jnp.zeros(
                (MAX_HSM_PROFILE_DECISIONS, 4),
                dtype=jnp.bool_,
            ),
            truncated=jnp.asarray(False, dtype=jnp.bool_),
        )
    search = HSMProfileSearchStatistics(
        exact_solver_invocations=scalar,
        mistaken_action_fixed_point_passes=scalar,
        historical_multi_root_solver_invocations=scalar,
        historical_roots_evaluated=scalar,
        decision_choice_attempts=scalar,
        immediately_inconsistent_choices=scalar,
        completed_residuals=scalar,
        retained_interpretations=scalar,
        semantic_cells_attempted=scalar,
        semantic_cells_verified=scalar,
        knowledge_frame_solves=scalar,
        cardinality_passes_executed=scalar,
        cardinality_passes_avoided=scalar,
        matching_requests=scalar,
        matching_traversals=scalar,
        completed_state_reuses=scalar,
        cache_misses=scalar,
        cache_fallbacks=scalar,
        parallel_lane_forks=scalar,
        backpressure_descents=scalar,
        peak_active_lanes=scalar,
        counter_overflow=jnp.zeros(
            (HSM_PROFILE_COUNTER_COUNT,),
            dtype=jnp.bool_,
        ),
    )
    return HSMProfileTelemetry(
        semantic_result_valid=jnp.asarray(False, dtype=jnp.bool_),
        failure_category=jnp.asarray(0, dtype=jnp.uint8),
        failure_phase=jnp.asarray(0, dtype=jnp.uint8),
        outer_observer_seat=jnp.asarray(NULL_PLAYER_ID, dtype=jnp.int8),
        historical_actor_frames=jnp.asarray(0, dtype=jnp.int16),
        independent_outer_perspective_evaluations=jnp.asarray(0, dtype=jnp.int8),
        training_hierarchy_worlds_visited=jnp.asarray(0, dtype=jnp.int32),
        profiler_hierarchy_worlds_visited=jnp.asarray(0, dtype=jnp.int32),
        program=HSMProfileProgramStatistics(
            historical_roots=scalar,
            current_roots=scalar,
            rule_candidates=scalar,
            connections=scalar,
            obligations=scalar,
            represented_decisions=scalar,
            relevant_search_decisions=scalar,
            pruned_decisions=scalar,
        ),
        search=search,
        decisions=decisions,
        game_state=HSMProfileGameState(
            first_player=jnp.asarray(-1, dtype=jnp.int8),
            current_player=jnp.asarray(-1, dtype=jnp.int8),
            information_tokens=jnp.asarray(0, dtype=jnp.int8),
            life_tokens=jnp.asarray(0, dtype=jnp.int8),
            fireworks=jnp.zeros((5,), dtype=jnp.int8),
            discard_counts=jnp.zeros((NUM_IDENTITIES,), dtype=jnp.int8),
            cards_remaining=jnp.asarray(0, dtype=jnp.int8),
            final_turns_remaining=jnp.asarray(-1, dtype=jnp.int8),
            terminal=jnp.asarray(False, dtype=jnp.bool_),
        ),
        policy_action_valid=jnp.asarray(False, dtype=jnp.bool_),
        policy_action_id=jnp.asarray(NULL_ACTION_ID, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        action_classification=ActionClassification(
            available=jnp.asarray(False, dtype=jnp.bool_),
            action_valid=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
            final_follow_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
            final_violation_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
            rule_follow_mask=jnp.zeros(
                (NUM_CLASSIFIERS, MAX_ACTIONS),
                dtype=jnp.bool_,
            ),
            rule_violation_mask=jnp.zeros(
                (NUM_CLASSIFIERS, MAX_ACTIONS),
                dtype=jnp.bool_,
            ),
            focused_meaning_mask=jnp.zeros(
                (MAX_ACTIONS, NUM_FOCUSED_MEANINGS),
                dtype=jnp.bool_,
            ),
            semantic_evidence_mask=jnp.zeros(
                (MAX_ACTIONS, NUM_EVIDENCE_FLAGS),
                dtype=jnp.bool_,
            ),
            clue_focus_slot=jnp.full((MAX_ACTIONS,), -1, dtype=jnp.int8),
        ),
        rule_candidate_mask=jnp.zeros(
            (NUM_CLASSIFIERS, MAX_ACTIONS),
            dtype=jnp.bool_,
        ),
        mistaken_actions=MistakenActions(
            count=jnp.asarray(0, dtype=jnp.int16),
            valid=jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_),
            transition_index=jnp.full(
                (MAX_TRANSITIONS,),
                -1,
                dtype=jnp.int16,
            ),
            historical_actor=jnp.full(
                (MAX_TRANSITIONS,),
                NULL_PLAYER_ID,
                dtype=jnp.int8,
            ),
            action_id=jnp.full(
                (MAX_TRANSITIONS,),
                NULL_ACTION_ID,
                dtype=jnp.int8,
            ),
            rule_violation_mask=jnp.zeros(
                (MAX_TRANSITIONS, NUM_CLASSIFIERS),
                dtype=jnp.bool_,
            ),
        ),
        diagnostic_capacity_used=scalar,
        card_notes=CardNotes(
            valid=hand_valid,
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
        modeled_self_beliefs=ModeledSelfBeliefs(
            player_valid=modeled_player_valid,
            card_notes=CardNotes(
                valid=modeled_hand_valid,
                stable_card_id=modeled_hand_ids,
                candidate_identity_mask=modeled_hand_masks,
                play_identity_mask=modeled_hand_masks,
                ready_play_identity_mask=modeled_hand_masks,
                waiting_play_identity_mask=modeled_hand_masks,
                five_save_identity_mask=modeled_hand_masks,
                two_save_identity_mask=modeled_hand_masks,
                critical_save_identity_mask=modeled_hand_masks,
                prompt_identity_mask=modeled_hand_masks,
                finesse_identity_mask=modeled_hand_masks,
                good_touch_identity_mask=modeled_hand_masks,
                trash_identity_mask=modeled_hand_masks,
            ),
        ),
        capacity_diagnostics=CapacityDiagnostics(
            within_proven_capacity=jnp.asarray(False, dtype=jnp.bool_),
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
