"""Knowledge ownership moved from the mature compiler."""

from __future__ import annotations


from typing import (
    TYPE_CHECKING,
    Any,
)

import jax
import jax.numpy as jnp
from jax import lax


from ..history.chronology import resolve_mistaken_actions
from ..replay.projection import (
    HSMEvaluationRequest,
    ObserverReplayProjection,
)


from ..replay.limits import (
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    MAX_TRANSITIONS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)

from .profile_result import ModeledSelfBeliefs

from ..rules.meaning import EvidenceFlag

from .semantic import (
    HSMResult,
    empty_hsm_result,
)
from ..solver.diagnostics import SolverDiagnostics
from ..solver.capacities import (
    license_contribution_count,
    selected_action_license_count,
)

if TYPE_CHECKING:
    from ..solver.capacities import RuntimeShape
from ..solver.program import KnowledgeFrameKind

from ..rules.play_discard.current_actions import select_action_semantics
from ..solver.work import (
    DEFAULT_COMPLETED_STATE_CAPACITY,
    DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
    add_knowledge_work_counts,
    empty_knowledge_work_counts,
)
from ..solver.results import (
    KnowledgeWorkCounts,
    SchedulerDiagnostics,
)

from ..solver.knowledge import solve_knowledge_frame

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_RANK_ZERO_IDENTITY_MASK = sum(1 << identity for identity in range(0, 25, 5))
_FRAME_KIND_COUNT = len(KnowledgeFrameKind)
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.uint8)
_LICENSE_CONTRIBUTION_COUNT = license_contribution_count(MAX_HAND_SIZE)
_MAX_PLAY_PREREQUISITES = MAX_HAND_SIZE
_MAX_HISTORICAL_FOCUS_LANES = 5
_PHYSICAL_SEMANTIC_VARIANT_COUNT = MAX_PLAYERS + 1
from ..history.card_notes import project_historical_card_notes
from ..history.source_projection import ProjectedBaseKnowledge
from ..rules.clues.post_clue import compile_post_clue_projection
from ..rules.relationships.historical import (
    project_historical_connections,
    project_historical_connections_at_boundary,
    project_obligation_notes,
)
from ..rules.relationships.projection import HistoricalSemanticTape
from ..solver.knowledge_plan import (
    ChronologicalKnowledgeCompilation,
    CompiledMultiRootSemantics,
    SelectedKnowledgeProjection,
    apply_evidence_grounding,
    knowledge_frame_id,
)


def scheduler_knowledge_work_counts(
    scheduler: SchedulerDiagnostics,
) -> KnowledgeWorkCounts:
    """Project exact-solver scheduler counters to the shared knowledge shape."""

    return empty_knowledge_work_counts().replace(
        frame_solve_requests=scheduler.knowledge_frame_solve_requests,
        frame_cache_hits=scheduler.knowledge_frame_cache_hits,
        frame_cache_misses=scheduler.knowledge_frame_cache_misses,
        frame_cache_fallbacks=scheduler.knowledge_frame_cache_fallbacks,
        query_cache_hits=scheduler.knowledge_query_cache_hits,
        query_cache_misses=scheduler.knowledge_query_cache_misses,
        query_cache_fallbacks=scheduler.knowledge_query_cache_fallbacks,
        cardinality_passes_avoided=scheduler.cardinality_passes_avoided,
        cardinality_propagation_passes=(scheduler.cardinality_propagation_passes),
        matching_requests=scheduler.matching_requests,
        complete_matching_traversals=scheduler.complete_matching_traversals,
        exact_matching_reused_results=scheduler.exact_matching_reused_results,
        supported_identity_edges=scheduler.supported_identity_edges,
        matching_avoided_duplicate_work=(scheduler.matching_avoided_duplicate_work),
        semantic_cells_attempted=jnp.asarray(0, dtype=jnp.int32),
        semantic_cells_verified=jnp.asarray(0, dtype=jnp.int32),
        semantic_cell_counter_overflow=jnp.asarray(False, dtype=jnp.bool_),
        mistaken_action_fixed_point_passes=jnp.asarray(0, dtype=jnp.int32),
        historical_multi_root_solver_invocations=jnp.asarray(
            0,
            dtype=jnp.int32,
        ),
        historical_roots_evaluated=jnp.asarray(0, dtype=jnp.int32),
    )


def merge_knowledge_work_diagnostics(
    diagnostics: SolverDiagnostics,
    work: KnowledgeWorkCounts,
) -> SolverDiagnostics:
    """Add exact-knowledge work to the public saturating diagnostics."""

    current = empty_knowledge_work_counts().replace(
        frame_solve_requests=diagnostics.knowledge_frame_solve_request_count,
        frame_cache_hits=diagnostics.knowledge_frame_cache_hit_count,
        frame_cache_misses=diagnostics.knowledge_frame_cache_miss_count,
        frame_cache_fallbacks=diagnostics.knowledge_frame_cache_fallback_count,
        query_cache_hits=diagnostics.knowledge_query_cache_hit_count,
        query_cache_misses=diagnostics.knowledge_query_cache_miss_count,
        query_cache_fallbacks=diagnostics.knowledge_query_cache_fallback_count,
        cardinality_passes_avoided=diagnostics.cardinality_pass_avoided_count,
        cardinality_propagation_passes=(diagnostics.cardinality_propagation_pass_count),
        matching_requests=diagnostics.matching_request_count,
        complete_matching_traversals=(diagnostics.complete_matching_traversal_count),
        exact_matching_reused_results=(diagnostics.exact_matching_reused_result_count),
        supported_identity_edges=diagnostics.supported_identity_edge_count,
        matching_avoided_duplicate_work=(
            diagnostics.matching_avoided_duplicate_work_count
        ),
        semantic_cells_attempted=diagnostics.semantic_cell_attempt_count,
        semantic_cells_verified=diagnostics.semantic_cell_verified_count,
        semantic_cell_counter_overflow=diagnostics.search_counter_overflow,
        mistaken_action_fixed_point_passes=(
            diagnostics.mistaken_action_fixed_point_pass_count
        ),
        historical_multi_root_solver_invocations=(
            diagnostics.historical_multi_root_solver_invocation_count
        ),
        historical_roots_evaluated=(diagnostics.historical_root_evaluation_count),
        decision_choice_attempts=diagnostics.decision_choice_attempt_count,
        immediately_inconsistent_choices=(
            diagnostics.immediately_inconsistent_choice_count
        ),
        completed_residuals=diagnostics.completed_branch_count,
        retained_interpretations=diagnostics.retained_interpretation_count,
        completed_state_reuses=diagnostics.reused_residual_count,
        cache_misses=diagnostics.cache_miss_count,
        cache_fallbacks=diagnostics.cache_fallback_count,
        search_decision_mask=diagnostics.search_decision_mask,
        per_decision_choice_attempts=(diagnostics.per_decision_choice_attempt_count),
        per_decision_feasible_children=(diagnostics.per_decision_feasible_child_count),
        per_decision_contradictory_children=(
            diagnostics.per_decision_contradictory_child_count
        ),
        per_decision_completed_residuals=(
            diagnostics.per_decision_completed_residual_count
        ),
        search_counter_overflow=diagnostics.search_counter_overflow,
        per_decision_counter_overflow=(diagnostics.per_decision_counter_overflow),
    )
    totals = add_knowledge_work_counts(current, work)
    return diagnostics.replace(
        knowledge_frame_solve_request_count=totals.frame_solve_requests,
        knowledge_frame_cache_hit_count=totals.frame_cache_hits,
        knowledge_frame_cache_miss_count=totals.frame_cache_misses,
        knowledge_frame_cache_fallback_count=totals.frame_cache_fallbacks,
        knowledge_query_cache_hit_count=totals.query_cache_hits,
        knowledge_query_cache_miss_count=totals.query_cache_misses,
        knowledge_query_cache_fallback_count=totals.query_cache_fallbacks,
        cardinality_pass_avoided_count=totals.cardinality_passes_avoided,
        cardinality_propagation_pass_count=(totals.cardinality_propagation_passes),
        matching_request_count=totals.matching_requests,
        complete_matching_traversal_count=totals.complete_matching_traversals,
        exact_matching_reused_result_count=totals.exact_matching_reused_results,
        supported_identity_edge_count=totals.supported_identity_edges,
        matching_avoided_duplicate_work_count=(totals.matching_avoided_duplicate_work),
        semantic_cell_attempt_count=totals.semantic_cells_attempted,
        semantic_cell_verified_count=totals.semantic_cells_verified,
        search_counter_overflow=(
            totals.search_counter_overflow | totals.semantic_cell_counter_overflow
        ),
        mistaken_action_fixed_point_pass_count=(
            totals.mistaken_action_fixed_point_passes
        ),
        historical_multi_root_solver_invocation_count=(
            totals.historical_multi_root_solver_invocations
        ),
        historical_root_evaluation_count=totals.historical_roots_evaluated,
        decision_choice_attempt_count=totals.decision_choice_attempts,
        immediately_inconsistent_choice_count=(totals.immediately_inconsistent_choices),
        completed_branch_count=totals.completed_residuals,
        retained_interpretation_count=totals.retained_interpretations,
        reused_residual_count=totals.completed_state_reuses,
        cache_miss_count=totals.cache_misses,
        cache_fallback_count=totals.cache_fallbacks,
        search_decision_mask=totals.search_decision_mask,
        per_decision_choice_attempt_count=(totals.per_decision_choice_attempts),
        per_decision_feasible_child_count=(totals.per_decision_feasible_children),
        per_decision_contradictory_child_count=(
            totals.per_decision_contradictory_children
        ),
        per_decision_completed_residual_count=(totals.per_decision_completed_residuals),
        per_decision_counter_overflow=(totals.per_decision_counter_overflow),
    )


def _include_mistaken_action_knowledge_work(
    result: HSMResult,
    work: KnowledgeWorkCounts,
) -> HSMResult:
    """Add historical-root exact-knowledge work to published diagnostics."""

    return result.replace(
        solver_diagnostics=merge_knowledge_work_diagnostics(
            result.solver_diagnostics,
            work,
        )
    )
