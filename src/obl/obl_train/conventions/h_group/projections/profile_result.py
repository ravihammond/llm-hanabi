"""Profiler-only result, telemetry, and typed failure projection."""

from __future__ import annotations

from enum import IntEnum

import jax.numpy as jnp
from flax import struct

from ..history.mistaken import MistakenActions
from ..replay.limits import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    MAX_TRANSITIONS,
    NULL_ACTION_ID,
    NULL_CARD_ID,
    NULL_PLAYER_ID,
    NUM_IDENTITIES,
)
from ..rules.evidence import ActionClassification, CardNotes
from ..rules.meaning import NUM_CLASSIFIERS, NUM_EVIDENCE_FLAGS, NUM_FOCUSED_MEANINGS
from ..rules.relationships.state import MAX_CONNECTIONS, MAX_OBLIGATIONS
from ..solver.diagnostics import CapacityDiagnostics

MAX_HSM_PROFILE_DECISIONS = 1474
HSM_PROFILE_COUNTER_COUNT = 18
MAX_UNSATISFIABLE_CORE_ROWS = MAX_TRANSITIONS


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


class HSMEvaluationFailureCategory(IntEnum):
    """Typed failure categories that replace partial semantic publication."""

    OBSERVER_EVIDENCE_UNSATISFIABLE = 1
    SEMANTIC_PROGRAM_UNSATISFIABLE = 2


class HSMEvaluationPhase(IntEnum):
    """Stable evaluation phases at which a typed failure may originate."""

    ARCHIVE_PROJECTION = 1
    SEMANTIC_COMPILATION = 2
    EXACT_SOLVING = 3
    RESULT_PROJECTION = 4


class HSMSemanticCoordinateKind(IntEnum):
    """Privacy-safe kinds of coordinates carried by failure explanations."""

    EVALUATION = 1
    STABLE_CARD = 2
    TRANSITION = 3
    RULE = 4
    ACTION = 5
    EVIDENCE = 6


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
class HSMProfileProgramStatistics:
    """Fixed-shape semantic-program counts retained by the profiler.

    Attributes:
        historical_roots: Owned historical roots value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        current_roots: Owned current roots value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        rule_candidates: Owned rule candidates value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        connections: Owned connections value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        obligations: Owned obligations value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        represented_decisions: Owned represented decisions value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        relevant_search_decisions: Owned relevant search decisions value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        pruned_decisions: Owned pruned decisions value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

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
    """Structured exact-search, feasibility, and reuse counts.

    Attributes:
        exact_solver_invocations: Owned exact solver invocations value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        mistaken_action_fixed_point_passes: Owned mistaken action fixed point passes value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        historical_multi_root_solver_invocations: Owned historical multi root solver invocations value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        historical_roots_evaluated: Owned historical roots evaluated value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        decision_choice_attempts: Owned decision choice attempts value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        immediately_inconsistent_choices: Owned immediately inconsistent choices value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        completed_residuals: Owned completed residuals value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        retained_interpretations: Owned retained interpretations value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        semantic_cells_attempted: Owned semantic cells attempted value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        semantic_cells_verified: Owned semantic cells verified value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        knowledge_frame_solves: Owned knowledge frame solves value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        cardinality_passes_executed: Owned cardinality passes executed value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        cardinality_passes_avoided: Owned cardinality passes avoided value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        matching_requests: Owned matching requests value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        matching_traversals: Owned matching traversals value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        completed_state_reuses: Owned completed state reuses value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        cache_misses: Owned cache misses value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        cache_fallbacks: Owned cache fallbacks value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        counter_overflow: Owned counter overflow value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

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
    counter_overflow: jnp.ndarray


@struct.dataclass
class HSMProfileDecisionLedger:
    """Bounded per-decision coordinates and aggregate traversal work.

    Attributes:
        valid: Owned valid value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        decision_index: Owned decision index value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        kind: Owned kind value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        card_id: Owned card id value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        source_id: Owned source id value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        root_boundary: Owned root boundary value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        rule_id: Owned rule id value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        domain_width: Owned domain width value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        relevant: Owned relevant value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        choice_attempts: Owned choice attempts value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        feasible_children: Owned feasible children value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        contradictory_children: Owned contradictory children value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        completed_residuals: Owned completed residuals value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        counter_overflow: Owned counter overflow value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        truncated: Owned truncated value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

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
    """Public Hanabi state accompanying profiler beliefs and explanations.

    Attributes:
        first_player: Owned first player value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        current_player: Owned current player value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        information_tokens: Owned information tokens value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        life_tokens: Owned life tokens value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        fireworks: Owned fireworks value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        discard_counts: Owned discard counts value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        cards_remaining: Owned cards remaining value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        final_turns_remaining: Owned final turns remaining value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        terminal: Owned terminal value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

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
    """Command-owned fixed-shape detail for one profiler computation.

    This detail contains the authority's legal actions, aggregate action
    classifications with action-indexed clue focus slots, acting-player card
    notes, all-player modeled self-beliefs, and bounded search statistics. It
    deliberately contains no selected-action outcome, policy proposal, or
    correlated physical worlds.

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
        local_propagation_steps: Incident cardinality constraints processed by
            the current action-local exact solver.
        program: Bounded program-shape statistics from the same computation.
        search: Bounded aggregate search statistics from the same computation.
        decisions: Optional bounded per-decision work ledger.
        game_state: Public authority state at the inspected Replay Boundary.
        legal_action_mask: Authority-legal actions at the inspected boundary.
        action_classification: Hierarchy-resolved legal-action catalogue.
        rule_candidate_mask: Rules compiled for each candidate action.
        mistaken_actions: Universally proven historical Mistaken Actions.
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
    local_propagation_steps: jnp.ndarray
    program: HSMProfileProgramStatistics
    search: HSMProfileSearchStatistics
    decisions: HSMProfileDecisionLedger | None
    game_state: HSMProfileGameState
    legal_action_mask: jnp.ndarray
    action_classification: ActionClassification
    rule_candidate_mask: jnp.ndarray
    mistaken_actions: MistakenActions
    card_notes: CardNotes
    modeled_self_beliefs: ModeledSelfBeliefs
    capacity_diagnostics: CapacityDiagnostics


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
        legal_action_mask: Authority legal-action projection for the coordinate.
        unsatisfiable_core: Logical core or canonical padding.
    """

    category: jnp.ndarray
    phase: jnp.ndarray
    generation_id: jnp.ndarray
    target_boundary: jnp.ndarray
    evidence_boundary: jnp.ndarray
    perspective_player: jnp.ndarray
    topology_id: jnp.ndarray
    legal_action_mask: jnp.ndarray
    unsatisfiable_core: HSMUnsatisfiableCore


@struct.dataclass
class HSMProfiledCatalogueComputation:
    """Diagnosis-free all-action profiler result with same-run telemetry.

    Attributes:
        success_valid: Owned success valid value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        failure_valid: Owned failure valid value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        failure: Owned failure value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        telemetry: Owned telemetry value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

    success_valid: jnp.ndarray
    failure_valid: jnp.ndarray
    failure: HSMEvaluationFailure
    telemetry: HSMProfileTelemetry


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
    modeled_hand_valid = jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.bool_)
    modeled_hand_ids = jnp.full(
        (MAX_PLAYERS, MAX_HAND_SIZE), NULL_CARD_ID, dtype=jnp.int8
    )
    modeled_hand_masks = jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.uint32)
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
        local_propagation_steps=jnp.asarray(0, dtype=jnp.int32),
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
