"""Project exact knowledge-solving work into bounded workflow diagnostics."""

from __future__ import annotations

from .profile_semantic import ProfileSemanticResult, SolverDiagnostics
from ..solver.work import KnowledgeWorkCounts
from ..solver.work import add_knowledge_work_counts, empty_knowledge_work_counts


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
        search_counter_overflow=diagnostics.search_counter_overflow,
    )
    totals = add_knowledge_work_counts(current, work)
    return diagnostics.replace(
        knowledge_frame_solve_request_count=totals.frame_solve_requests,
        knowledge_frame_cache_hit_count=totals.frame_cache_hits,
        knowledge_frame_cache_miss_count=totals.frame_cache_misses,
        knowledge_frame_cache_fallback_count=totals.frame_cache_fallbacks,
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
        historical_root_evaluation_count=totals.historical_roots_evaluated,
        decision_choice_attempt_count=totals.decision_choice_attempts,
        immediately_inconsistent_choice_count=(totals.immediately_inconsistent_choices),
        completed_branch_count=totals.completed_residuals,
        retained_interpretation_count=totals.retained_interpretations,
        reused_residual_count=totals.completed_state_reuses,
        cache_miss_count=totals.cache_misses,
        cache_fallback_count=totals.cache_fallbacks,
    )


def include_knowledge_work(
    result: ProfileSemanticResult,
    work: KnowledgeWorkCounts,
) -> ProfileSemanticResult:
    """Add one exact-knowledge work contribution to profiler diagnostics."""

    return result.replace(
        solver_diagnostics=merge_knowledge_work_diagnostics(
            result.solver_diagnostics,
            work,
        )
    )
