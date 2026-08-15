"""Own the concrete all-legal-action profiler projection."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from ..history.interpretation import (
    ChronologicalKnowledgeCompilation,
    compile_chronological_knowledge,
    interpret_accepted_actions,
)
from .profile_status import profiled_catalogue_status
from .profiler_knowledge import project_profiled_catalogue_knowledge
from .profile_result import (
    HSM_PROFILE_COUNTER_COUNT,
    HSMProfileCounter,
    HSMProfiledCatalogueComputation,
    empty_hsm_profile_telemetry,
)
from ..replay import CanonicalReplay, HGroupLaneState
from ..replay.preparation import PreparedReplayBoundary
from ..replay.projection import HSMEvaluationRequest
from ..solver.capacities import RuntimeShape, profiler_runtime_shape
from ..history.interpretation import PreparedHistory
from ..solver.vocabulary import KnowledgeFrameKind
from ..solver.work import saturating_add_count

_PROFILE_SCOPE = "profile_catalogue_hsm"
_REPLAY = CanonicalReplay()


def _active_source_rows(
    plan: Any,
    row_source_ids: jnp.ndarray,
    disabled_sources: jnp.ndarray,
) -> jnp.ndarray:
    """Return rows whose canonical Source survives Mistaken retraction.

    Source-less current rows remain active. Historical rows require a valid
    Source row outside the resolved disabled set.

    Args:
        plan: Canonical plan containing the Source table.
        row_source_ids: Source row per projected item; ``-1`` means current.
        disabled_sources: Resolved canonical Source-row mask.

    Returns:
        Boolean activity with the same leading shape as ``row_source_ids``.
    """

    sources = plan.sources
    if disabled_sources.shape != sources.valid.shape:
        raise ValueError("disabled Source mask must match the canonical Source axis")
    has_source = row_source_ids >= 0
    safe_source = jnp.clip(row_source_ids, 0, sources.valid.size - 1)
    source_active = sources.valid[safe_source] & ~disabled_sources[safe_source]
    return ~has_source | source_active


def _compile_chronological_knowledge(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    *,
    runtime_shape: RuntimeShape,
    knowledge_queries_enabled: bool = True,
) -> ChronologicalKnowledgeCompilation:
    """Compile trusted chronological knowledge."""

    with jax.named_scope("chronological_knowledge_compilation"):
        return compile_chronological_knowledge(
            boundary,
            request,
            runtime_shape,
            knowledge_queries_enabled=knowledge_queries_enabled,
        )


def _interpret_accepted_actions(
    boundary: PreparedReplayBoundary,
    compilation: ChronologicalKnowledgeCompilation,
    request: HSMEvaluationRequest,
) -> PreparedHistory:
    """Compile trusted accepted-action semantics.

    Base semantic construction emits the accepted Canonical Action at each
    historical root. Current action selection occurs after Source resolution.
    """

    with jax.named_scope("accepted_action_interpretation"):
        return interpret_accepted_actions(
            boundary,
            compilation,
            request,
        )


def _solve_and_project_profiled_catalogue(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    history: PreparedHistory,
    *,
    runtime_shape: RuntimeShape,
    include_decisions: bool,
) -> HSMProfiledCatalogueComputation:
    """Solve and retain the complete profiler catalogue without a selection.

    Args:
        boundary: Once-prepared observer-relative boundary state.
        request: Catalogue coordinate and authority-legal action mask.
        compilation: Chronological knowledge shared by all candidate actions.
        history: Compiled historical and current action semantics.
        runtime_shape: Static topology-specific capacity contract.
        include_decisions: Whether to retain the bounded search-choice ledger.

    Returns:
        The complete catalogue computation with optional decision detail.
    """

    with jax.named_scope("exact_solving_result_projection"):
        result, finalized_history, modeled_self_beliefs = (
            project_profiled_catalogue_knowledge(
                boundary,
                request,
                compilation,
                history,
                runtime_shape,
            )
        )
        success_valid, failure = profiled_catalogue_status(
            result,
            request,
        )
        telemetry = _profile_telemetry_from_result(
            result,
            request,
            finalized_history,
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
    history: Any,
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
        history: Compiled historical and current action semantics.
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
    plan = history.plan
    historical_roots = history.historical_roots.valid
    diagnostics = result.solver_diagnostics
    current_root_count = diagnostics.selected_exact_solver_invocation_count
    represented_decisions = diagnostics.decision_count
    relevant_decisions = jnp.sum(
        result.decision_detail.valid & result.decision_detail.relevant,
        dtype=jnp.int32,
    )
    frame_is_historical_actor = (
        plan.knowledge_frames.valid
        & (
            plan.knowledge_frames.kind
            == jnp.asarray(int(KnowledgeFrameKind.CURRENT_ACTOR), dtype=jnp.uint8)
        )
        & (plan.knowledge_frames.boundary < request.target_boundary)
    )
    search_values = (
        diagnostics.selected_exact_solver_invocation_count.astype(jnp.int32),
        diagnostics.mistaken_action_fixed_point_pass_count.astype(jnp.int32),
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
        detail = result.decision_detail
        ledger = ledger.replace(
            valid=detail.valid,
            action_id=detail.action_id,
            decision_index=detail.decision_index,
            kind=detail.kind,
            card_id=detail.card_id,
            source_id=detail.source_id,
            root_boundary=detail.root_boundary,
            rule_id=detail.rule_id,
            domain_width=detail.domain_width,
            relevant=detail.relevant,
            choice_attempts=detail.choice_attempts,
            feasible_children=detail.feasible_children,
            contradictory_children=detail.contradictory_children,
            completed_residuals=detail.completed_residuals,
            counter_overflow=detail.counter_overflow,
            truncated=detail.truncated,
        )
    search = telemetry.search.replace(
        exact_solver_invocations=search_values[
            int(HSMProfileCounter.EXACT_SOLVER_INVOCATIONS)
        ],
        mistaken_action_fixed_point_passes=search_values[
            int(HSMProfileCounter.MISTAKEN_ACTION_FIXED_POINT_PASSES)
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
    licenses = plan.action_licenses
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
        plan=telemetry.plan.replace(
            historical_roots=jnp.sum(historical_roots, dtype=jnp.int32),
            current_roots=current_root_count,
            rule_candidates=saturating_add_count(
                jnp.sum(
                    plan.action_licenses.valid
                    & _active_source_rows(
                        plan,
                        plan.action_licenses.source_id,
                        history.disabled_sources,
                    ),
                    dtype=jnp.int32,
                ),
                diagnostics.current_rule_candidate_count,
            ),
            connections=saturating_add_count(
                jnp.sum(
                    plan.play_connections.valid
                    & _active_source_rows(
                        plan,
                        plan.play_connections.source_id,
                        history.disabled_sources,
                    ),
                    dtype=jnp.int32,
                ),
                diagnostics.current_connection_count,
            ),
            obligations=saturating_add_count(
                jnp.sum(
                    plan.obligations.valid
                    & _active_source_rows(
                        plan,
                        plan.obligations.source_id,
                        history.disabled_sources,
                    ),
                    dtype=jnp.int32,
                ),
                diagnostics.current_obligation_count,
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


def _evaluate_profiled_catalogue(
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

    with jax.named_scope(_PROFILE_SCOPE):
        compilation = _compile_chronological_knowledge(
            boundary,
            request,
            runtime_shape=runtime_shape,
            knowledge_queries_enabled=False,
        )
        history = _interpret_accepted_actions(
            boundary,
            compilation,
            request,
        )
        return _solve_and_project_profiled_catalogue(
            boundary,
            request,
            compilation,
            history,
            runtime_shape=runtime_shape,
            include_decisions=include_decisions,
        )


def evaluate_profiled_catalogue(
    lane: HGroupLaneState,
    *,
    perspective_player: jnp.ndarray,
    legal_action_mask: jnp.ndarray,
    include_decisions: bool,
    num_players: int,
) -> tuple[HGroupLaneState, jnp.ndarray, Any]:
    """Evaluate every authority-legal candidate from one replay boundary."""

    boundary_index = lane.archive.transition_count.astype(jnp.int16)
    request = _REPLAY.profile_evaluation_request(
        lane.archive,
        boundary=boundary_index,
        perspective_player=perspective_player,
        legal_action_mask=legal_action_mask,
    )
    with jax.named_scope("observer_replay_projection"):
        prepared_boundary = _REPLAY.prepare(lane.archive, request)
    computation = _evaluate_profiled_catalogue(
        prepared_boundary,
        request,
        runtime_shape=profiler_runtime_shape(num_players),
        include_decisions=include_decisions,
    )
    telemetry = computation.telemetry.replace(
        semantic_result_valid=computation.success_valid,
        failure_category=computation.failure.category,
        failure_phase=computation.failure.phase,
    )
    return lane, computation.success_valid, jax.lax.stop_gradient(telemetry)
