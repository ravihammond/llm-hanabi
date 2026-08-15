"""Compose the two workflow projections over one prepared exact evaluation.

Selected training and profiler catalogue evaluation share chronology,
multi-root compilation, exact solving, and hierarchy. They diverge only at
their static collectors and final workflow-owned projections; this owner never
normalizes or mutates replay state.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

import jax
import jax.numpy as jnp

from .chronological_knowledge import (
    ChronologicalKnowledgeCompilation,
    compile_chronological_knowledge,
    compile_multi_root_semantics,
)
from .profile_status import profiled_catalogue_status
from .knowledge import (
    project_compiled_knowledge,
    project_modeled_self_beliefs,
    project_profiled_catalogue_knowledge,
)
from .profile_result import (
    HSM_PROFILE_COUNTER_COUNT,
    HSMProfileCounter,
    HSMProfiledCatalogueComputation,
    empty_hsm_profile_telemetry,
)
from .selected import FollowViolation
from ..replay.preparation import PreparedReplayBoundary
from ..replay.projection import HSMEvaluationRequest
from ..rules.play_discard.early_game import is_early_game
from ..solver.capacities import RuntimeShape
from ..solver.limits import MAX_DECISION_DIAGNOSTIC_ROWS
from ..solver.decisions import profile_decision_coordinates
from .chronological_knowledge import CompiledMultiRootSemantics
from ..solver.vocabulary import KnowledgeFrameKind


class HSMNamedRegion(str, Enum):
    """Compiler-visible semantic regions shared by both execution models."""

    OBSERVER_REPLAY_PROJECTION = "observer_replay_projection"
    CHRONOLOGICAL_KNOWLEDGE_COMPILATION = "chronological_knowledge_compilation"
    MULTI_ROOT_SEMANTIC_COMPILATION = "multi_root_semantic_compilation"
    EXACT_SOLVING_RESULT_PROJECTION = "exact_solving_result_projection"


SELECTED_ACTION_HSM_SCOPE = "selected_action_hsm"
PROFILE_CATALOGUE_HSM_SCOPE = "profile_catalogue_hsm"


def _active_source_rows(
    program: Any,
    row_source_ids: jnp.ndarray,
    disabled_source_transitions: jnp.ndarray,
) -> jnp.ndarray:
    """Return rows whose canonical Source survives Mistaken retraction.

    Source-less current rows remain active. Historical rows require a valid
    Source whose transition is not present in the resolved disabled mask.

    Args:
        program: Canonical program containing the Source table.
        row_source_ids: Source row per projected item; ``-1`` means current.
        disabled_source_transitions: Resolved ``[MAX_TRANSITIONS]`` mask.

    Returns:
        Boolean activity with the same leading shape as ``row_source_ids``.
    """

    sources = program.sources
    has_source = row_source_ids >= 0
    safe_source = jnp.clip(row_source_ids, 0, sources.valid.size - 1)
    transition = sources.source_transition_index[safe_source].astype(jnp.int32)
    safe_transition = jnp.clip(
        transition,
        0,
        disabled_source_transitions.size - 1,
    )
    source_active = (
        sources.valid[safe_source]
        & (transition >= 0)
        & ~disabled_source_transitions[safe_transition]
    )
    return ~has_source | source_active


def _compile_chronological_knowledge(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    *,
    runtime_shape: RuntimeShape,
    knowledge_queries_enabled: bool = True,
) -> ChronologicalKnowledgeCompilation:
    """Compile trusted chronological knowledge."""

    with jax.named_scope(HSMNamedRegion.CHRONOLOGICAL_KNOWLEDGE_COMPILATION.value):
        return compile_chronological_knowledge(
            boundary,
            request,
            runtime_shape,
            knowledge_queries_enabled=knowledge_queries_enabled,
        )


def _compile_multi_root_semantics(
    boundary: PreparedReplayBoundary,
    compilation: ChronologicalKnowledgeCompilation,
    request: HSMEvaluationRequest,
    early_game: jnp.ndarray,
    selected_action_id: jnp.ndarray | None = None,
) -> CompiledMultiRootSemantics:
    """Compile trusted multi-root semantics.

    ``selected_action_id`` limits current-root license materialization. Base
    semantic construction emits independently indexed action-local plans for
    every authority-legal action.
    """

    with jax.named_scope(HSMNamedRegion.MULTI_ROOT_SEMANTIC_COMPILATION.value):
        return compile_multi_root_semantics(
            boundary,
            compilation,
            request,
            early_game,
            selected_action_id=selected_action_id,
        )


def _solve_and_project_selected_action(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    multi_root: CompiledMultiRootSemantics,
    selected_action_id: jnp.ndarray,
    *,
    runtime_shape: RuntimeShape,
) -> FollowViolation:
    """Solve once and return the minimal selected-action outcome.

    Args:
        boundary: Once-prepared observer-relative Replay Boundary.
        request: Selected observer, chronology coordinate, and authority mask.
        compilation: Historical knowledge shared with profiler candidates.
        multi_root: Shared compiled semantic roots containing the selected row.
        selected_action_id: Authority-legal Canonical Action ID to classify.
        runtime_shape: Static supported-topology capacities for exact solving.

    Returns:
        Width-one hierarchy-resolved Follow and Violation Booleans. Both cannot
        be true, and no profiler detail or Physical Truth Overlay is retained.
    """

    with jax.named_scope(HSMNamedRegion.EXACT_SOLVING_RESULT_PROJECTION.value):
        selected_context = project_compiled_knowledge(
            boundary,
            request,
            compilation,
            multi_root,
            selected_action_id,
            runtime_shape,
        )
        safe_action = jnp.clip(
            selected_action_id.astype(jnp.int32),
            0,
            selected_context.action_classification.final_follow_mask.size - 1,
        )
        return FollowViolation(
            follows=selected_context.action_classification.final_follow_mask[
                safe_action
            ],
            violates=selected_context.action_classification.final_violation_mask[
                safe_action
            ],
        )


def _solve_and_project_profiled_catalogue(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    multi_root: CompiledMultiRootSemantics,
    *,
    runtime_shape: RuntimeShape,
    include_decisions: bool,
) -> HSMProfiledCatalogueComputation:
    """Solve and retain the complete profiler catalogue without a selection.

    Args:
        boundary: Once-prepared observer-relative boundary state.
        request: Catalogue coordinate and authority-legal action mask.
        compilation: Chronological knowledge shared by all candidate actions.
        multi_root: Compiled historical and current action semantics.
        runtime_shape: Static topology-specific capacity contract.
        include_decisions: Whether to retain the bounded search-choice ledger.

    Returns:
        The complete catalogue computation with optional decision detail.
    """

    with jax.named_scope(HSMNamedRegion.EXACT_SOLVING_RESULT_PROJECTION.value):
        result, finalized_multi_root = project_profiled_catalogue_knowledge(
            boundary,
            request,
            compilation,
            multi_root,
            runtime_shape,
        )
        result, modeled_self_beliefs = project_modeled_self_beliefs(
            boundary,
            request,
            compilation,
            finalized_multi_root,
            result,
        )
        success_valid, failure = profiled_catalogue_status(
            result,
            request,
        )
        telemetry = _profile_telemetry_from_result(
            result,
            request,
            finalized_multi_root,
            boundary.replay,
            modeled_self_beliefs,
            success_valid=success_valid,
            failure=failure,
            include_decisions=include_decisions,
        )
        return HSMProfiledCatalogueComputation(
            success_valid=success_valid,
            failure_valid=~success_valid,
            failure=failure,
            telemetry=telemetry,
        )


def _profile_telemetry_from_result(
    result: Any,
    request: Any,
    multi_root: Any,
    projection: Any,
    modeled_self_beliefs: Any | None = None,
    *,
    success_valid: jnp.ndarray,
    failure: Any,
    include_decisions: bool,
) -> Any:
    """Project bounded telemetry from the already-computed HSM Result.

    Args:
        result: Same-solve semantic result for the legal catalogue.
        request: Catalogue coordinate and authority-legal action mask.
        multi_root: Compiled historical and current action semantics.
        projection: Observer replay projection used by the solve.
        modeled_self_beliefs: Optional precomputed multi-hand belief projection.
        success_valid: Whether the semantic result completed successfully.
        failure: Failure value paired with the semantic result.
        include_decisions: Whether to retain the bounded search-choice ledger.

    Returns:
        Profiler telemetry whose decision ledger is absent unless requested.
    """

    telemetry = empty_hsm_profile_telemetry(include_decisions=include_decisions)
    if modeled_self_beliefs is None:
        modeled_self_beliefs = telemetry.modeled_self_beliefs
    program = multi_root.program
    roots = multi_root.roots
    historical_roots = roots.valid & (roots.root_boundary < request.target_boundary)
    current_roots = roots.valid & (roots.root_boundary == request.target_boundary)
    represented_decisions = jnp.sum(
        program.decisions.valid
        & _active_source_rows(
            program,
            program.decisions.source_id,
            result.mistaken_actions.valid,
        ),
        dtype=jnp.int32,
    )
    relevant_decisions = jnp.sum(
        result.solver_diagnostics.search_decision_mask,
        dtype=jnp.int32,
    )
    frame_is_historical_actor = (
        program.knowledge_frames.valid
        & (
            program.knowledge_frames.kind
            == jnp.asarray(int(KnowledgeFrameKind.CURRENT_ACTOR), dtype=jnp.uint8)
        )
        & (program.knowledge_frames.boundary < request.target_boundary)
    )
    diagnostics = result.solver_diagnostics
    search_values = (
        diagnostics.selected_exact_solver_invocation_count.astype(jnp.int32),
        diagnostics.mistaken_action_fixed_point_pass_count.astype(jnp.int32),
        diagnostics.historical_multi_root_solver_invocation_count.astype(jnp.int32),
        diagnostics.historical_root_evaluation_count.astype(jnp.int32),
        diagnostics.decision_choice_attempt_count.astype(jnp.int32),
        diagnostics.immediately_inconsistent_choice_count.astype(jnp.int32),
        diagnostics.completed_branch_count.astype(jnp.int32),
        diagnostics.retained_interpretation_count.astype(jnp.int32),
        diagnostics.semantic_cell_attempt_count.astype(jnp.int32),
        diagnostics.semantic_cell_verified_count.astype(jnp.int32),
        diagnostics.knowledge_frame_solve_request_count.astype(jnp.int32),
        diagnostics.cardinality_propagation_pass_count.astype(jnp.int32),
        diagnostics.cardinality_pass_avoided_count.astype(jnp.int32),
        diagnostics.matching_request_count.astype(jnp.int32),
        diagnostics.complete_matching_traversal_count.astype(jnp.int32),
        diagnostics.reused_residual_count.astype(jnp.int32),
        diagnostics.cache_miss_count.astype(jnp.int32),
        diagnostics.cache_fallback_count.astype(jnp.int32),
    )
    if len(search_values) != HSM_PROFILE_COUNTER_COUNT:
        raise AssertionError("profile counter schema is out of sync")
    counter_limit = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
    counter_overflow = jnp.stack(
        tuple(value == counter_limit for value in search_values)
    )
    exact_search_overflow_coordinates = jnp.asarray(
        (
            int(HSMProfileCounter.DECISION_CHOICE_ATTEMPTS),
            int(HSMProfileCounter.IMMEDIATELY_INCONSISTENT_CHOICES),
            int(HSMProfileCounter.COMPLETED_RESIDUALS),
            int(HSMProfileCounter.SEMANTIC_CELLS_ATTEMPTED),
            int(HSMProfileCounter.SEMANTIC_CELLS_VERIFIED),
        ),
        dtype=jnp.int32,
    )
    counter_overflow = counter_overflow.at[exact_search_overflow_coordinates].max(
        diagnostics.search_counter_overflow
    )
    ledger = telemetry.decisions
    if include_decisions:
        assert ledger is not None
        decision_capacity = min(
            program.decisions.valid.shape[0],
            MAX_DECISION_DIAGNOSTIC_ROWS,
        )
        decision_active = _active_source_rows(
            program,
            program.decisions.source_id,
            result.mistaken_actions.valid,
        )
        decision_card, decision_source, decision_root, decision_rule = (
            profile_decision_coordinates(program)
        )
        ledger = ledger.replace(
            valid=ledger.valid.at[:decision_capacity].set(
                program.decisions.valid[:decision_capacity]
                & decision_active[:decision_capacity]
            ),
            decision_index=ledger.decision_index.at[:decision_capacity].set(
                jnp.arange(decision_capacity, dtype=jnp.int16)
            ),
            kind=ledger.kind.at[:decision_capacity].set(
                program.decisions.kind[:decision_capacity]
            ),
            card_id=ledger.card_id.at[:decision_capacity].set(
                decision_card[:decision_capacity].astype(jnp.int8)
            ),
            source_id=ledger.source_id.at[:decision_capacity].set(
                decision_source[:decision_capacity]
            ),
            root_boundary=ledger.root_boundary.at[:decision_capacity].set(
                decision_root[:decision_capacity]
            ),
            rule_id=ledger.rule_id.at[:decision_capacity].set(
                decision_rule[:decision_capacity]
            ),
            domain_width=ledger.domain_width.at[:decision_capacity].set(
                jax.lax.population_count(
                    program.decisions.domain_mask[:decision_capacity]
                ).astype(jnp.uint8)
            ),
            relevant=ledger.relevant.at[:decision_capacity].set(
                diagnostics.search_decision_mask[:decision_capacity]
            ),
            choice_attempts=ledger.choice_attempts.at[:decision_capacity].set(
                diagnostics.per_decision_choice_attempt_count[:decision_capacity]
            ),
            feasible_children=ledger.feasible_children.at[:decision_capacity].set(
                diagnostics.per_decision_feasible_child_count[:decision_capacity]
            ),
            contradictory_children=ledger.contradictory_children.at[
                :decision_capacity
            ].set(
                diagnostics.per_decision_contradictory_child_count[:decision_capacity]
            ),
            completed_residuals=ledger.completed_residuals.at[:decision_capacity].set(
                diagnostics.per_decision_completed_residual_count[:decision_capacity]
            ),
            counter_overflow=ledger.counter_overflow.at[:decision_capacity].set(
                diagnostics.per_decision_counter_overflow[:decision_capacity]
            ),
            truncated=program.decisions.count > MAX_DECISION_DIAGNOSTIC_ROWS,
        )
    search = telemetry.search.replace(
        exact_solver_invocations=search_values[
            int(HSMProfileCounter.EXACT_SOLVER_INVOCATIONS)
        ],
        mistaken_action_fixed_point_passes=search_values[
            int(HSMProfileCounter.MISTAKEN_ACTION_FIXED_POINT_PASSES)
        ],
        historical_multi_root_solver_invocations=search_values[
            int(HSMProfileCounter.HISTORICAL_MULTI_ROOT_SOLVER_INVOCATIONS)
        ],
        historical_roots_evaluated=search_values[
            int(HSMProfileCounter.HISTORICAL_ROOTS_EVALUATED)
        ],
        decision_choice_attempts=search_values[
            int(HSMProfileCounter.DECISION_CHOICE_ATTEMPTS)
        ],
        immediately_inconsistent_choices=search_values[
            int(HSMProfileCounter.IMMEDIATELY_INCONSISTENT_CHOICES)
        ],
        completed_residuals=search_values[int(HSMProfileCounter.COMPLETED_RESIDUALS)],
        retained_interpretations=search_values[
            int(HSMProfileCounter.RETAINED_INTERPRETATIONS)
        ],
        semantic_cells_attempted=search_values[
            int(HSMProfileCounter.SEMANTIC_CELLS_ATTEMPTED)
        ],
        semantic_cells_verified=search_values[
            int(HSMProfileCounter.SEMANTIC_CELLS_VERIFIED)
        ],
        knowledge_frame_solves=search_values[
            int(HSMProfileCounter.KNOWLEDGE_FRAME_SOLVES)
        ],
        cardinality_passes_executed=search_values[
            int(HSMProfileCounter.CARDINALITY_PASSES_EXECUTED)
        ],
        cardinality_passes_avoided=search_values[
            int(HSMProfileCounter.CARDINALITY_PASSES_AVOIDED)
        ],
        matching_requests=search_values[int(HSMProfileCounter.MATCHING_REQUESTS)],
        matching_traversals=search_values[int(HSMProfileCounter.MATCHING_TRAVERSALS)],
        completed_state_reuses=search_values[
            int(HSMProfileCounter.COMPLETED_STATE_REUSES)
        ],
        cache_misses=search_values[int(HSMProfileCounter.CACHE_MISSES)],
        cache_fallbacks=search_values[int(HSMProfileCounter.CACHE_FALLBACKS)],
        counter_overflow=counter_overflow,
    )
    licenses = program.action_licenses
    current_license = (
        licenses.valid
        & (licenses.root_boundary == request.target_boundary)
        & (licenses.classifier_id >= 0)
        & (licenses.action_id >= 0)
    )
    rule_candidate_mask = (
        jnp.zeros_like(telemetry.rule_candidate_mask)
        .at[
            jnp.maximum(licenses.classifier_id, 0),
            jnp.maximum(licenses.action_id, 0),
        ]
        .max(current_license, mode="drop")
    )
    boundary = request.target_boundary
    game_state = telemetry.game_state.replace(
        first_player=projection.current_player[0],
        current_player=projection.current_player[boundary],
        information_tokens=projection.information_tokens[boundary],
        life_tokens=projection.life_tokens[boundary],
        fireworks=projection.fireworks[boundary],
        discard_counts=projection.discard_counts[boundary],
        cards_remaining=(
            jnp.asarray(50, dtype=jnp.int16)
            - jnp.sum(
                (projection.card_birth_boundary >= 0)
                & (projection.card_birth_boundary <= boundary),
                dtype=jnp.int16,
            )
        ).astype(jnp.int8),
        final_turns_remaining=projection.final_turns_remaining[boundary],
        terminal=projection.terminal[boundary],
    )
    return telemetry.replace(
        semantic_result_valid=success_valid,
        failure_category=failure.category,
        failure_phase=failure.phase,
        outer_observer_seat=request.perspective_player,
        historical_actor_frames=jnp.sum(
            frame_is_historical_actor,
            dtype=jnp.int16,
        ),
        independent_outer_perspective_evaluations=jnp.asarray(1, dtype=jnp.int8),
        program=telemetry.program.replace(
            historical_roots=jnp.sum(historical_roots, dtype=jnp.int32),
            current_roots=jnp.sum(current_roots, dtype=jnp.int32),
            rule_candidates=jnp.sum(
                program.action_licenses.valid
                & _active_source_rows(
                    program,
                    program.action_licenses.source_id,
                    result.mistaken_actions.valid,
                ),
                dtype=jnp.int32,
            ),
            connections=jnp.sum(
                program.play_connections.valid
                & _active_source_rows(
                    program,
                    program.play_connections.source_id,
                    result.mistaken_actions.valid,
                ),
                dtype=jnp.int32,
            ),
            obligations=jnp.sum(
                program.obligations.valid
                & _active_source_rows(
                    program,
                    program.obligations.source_id,
                    result.mistaken_actions.valid,
                ),
                dtype=jnp.int32,
            ),
            represented_decisions=represented_decisions,
            relevant_search_decisions=relevant_decisions,
            pruned_decisions=jnp.maximum(
                represented_decisions - relevant_decisions,
                0,
            ),
        ),
        search=search,
        decisions=ledger,
        game_state=game_state,
        legal_action_mask=request.legal_action_mask,
        action_classification=result.action_classification,
        rule_candidate_mask=rule_candidate_mask,
        mistaken_actions=result.mistaken_actions,
        card_notes=result.card_notes,
        modeled_self_beliefs=modeled_self_beliefs,
        capacity_diagnostics=result.capacity_diagnostics,
    )


def evaluate_profiled_catalogue_jax(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    *,
    runtime_shape: RuntimeShape,
    include_decisions: bool,
) -> HSMProfiledCatalogueComputation:
    """Compose one fixed-capacity all-action profiler evaluation as pure JAX.

    Args:
        boundary: Once-prepared observer-relative replay input.
        request: Observer-relative catalogue coordinate and legal-action mask.
        runtime_shape: Private topology-derived profiler layout.
        include_decisions: Whether to retain the bounded search-choice ledger.

    Returns:
        The complete catalogue computation with optional decision detail.
    """

    with jax.named_scope(PROFILE_CATALOGUE_HSM_SCOPE):
        compilation = _compile_chronological_knowledge(
            boundary,
            request,
            runtime_shape=runtime_shape,
            knowledge_queries_enabled=False,
        )
        early_game = is_early_game(
            boundary,
            request.target_boundary,
            compilation.roots.candidate_identity_masks,
        )

        multi_root = _compile_multi_root_semantics(
            boundary,
            compilation,
            request,
            early_game,
            selected_action_id=None,
        )
        return _solve_and_project_profiled_catalogue(
            boundary,
            request,
            compilation,
            multi_root,
            runtime_shape=runtime_shape,
            include_decisions=include_decisions,
        )


def _evaluate_selected_action_computation_jax(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    selected_action_id: jnp.ndarray,
    *,
    runtime_shape: RuntimeShape,
) -> FollowViolation:
    """Compose one fixed-capacity selected-action HSM as pure JAX.

    The caller owns the outer ``jax.jit`` boundary. Keeping the four semantic
    regions in this one function lets training and profiling compile them as
    part of the surrounding production step while retaining named profiler
    regions.

    Args:
        boundary: Once-prepared observer-relative replay input.
        request: Runtime evaluation coordinate, including Replay Boundary.
        selected_action_id: Runtime Canonical Action ID to classify.
        runtime_shape: Private topology-derived selected-action layout.

    Returns:
        The selected action's hierarchy-resolved Follow and Violation pair.

    """

    with jax.named_scope(SELECTED_ACTION_HSM_SCOPE):
        compilation = _compile_chronological_knowledge(
            boundary,
            request,
            runtime_shape=runtime_shape,
            knowledge_queries_enabled=False,
        )
        early_game = is_early_game(
            boundary,
            request.target_boundary,
            compilation.roots.candidate_identity_masks,
        )

        multi_root = _compile_multi_root_semantics(
            boundary,
            compilation,
            request,
            early_game,
            selected_action_id,
        )
        return _solve_and_project_selected_action(
            boundary,
            request,
            compilation,
            multi_root,
            selected_action_id,
            runtime_shape=runtime_shape,
        )


def evaluate_selected_action_jax(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    selected_action_id: jnp.ndarray,
    *,
    runtime_shape: RuntimeShape,
) -> FollowViolation:
    """Return the width-one selected-action training projection.

    Args:
        boundary: Once-prepared observer-relative replay input.
        request: Observer-relative coordinate for the selected action.
        selected_action_id: Authority-legal Canonical Action ID to classify.
        runtime_shape: Private topology-derived selected-action layout.

    Returns:
        The hierarchy-resolved Follow and Violation pair.
    """

    return _evaluate_selected_action_computation_jax(
        boundary,
        request,
        selected_action_id,
        runtime_shape=runtime_shape,
    )
