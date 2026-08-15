"""Project exact chronological knowledge into workflow-owned semantic rows."""

from __future__ import annotations

import jax.numpy as jnp
from jax import lax

from ..history.fixed_point import resolve_mistaken_actions
from ..history.interpretation import (
    ChronologicalKnowledgeCompilation,
    PreparedHistory,
    compile_current_action_plan,
    prepare_current_action,
)
from ..replay.preparation import PreparedReplayBoundary
from ..replay.projection import HSMEvaluationRequest
from ..solver.capacities import RuntimeShape
from .profile_projection import project_profiled_action
from .profile_semantic import ProfileSemanticResult, empty_profile_semantic_result
from .profiler_work import include_knowledge_work


def project_base_knowledge(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    semantic_actor: jnp.ndarray,
) -> ProfileSemanticResult:
    """Prepare the literal result template for canonical Plan projection.

    Args:
        boundary: Prepared replay and actor-relative physical evidence.
        request: Target/evidence boundaries and selected observer perspective.
        compilation: Transient plan and observer-facing hand projection.
        semantic_actor: Roster Player whose convention meaning is projected.

    Returns:
        Literal hand coordinates and capacity diagnostics. Convention notes,
        relationships, and action meaning are projected only from the solved
        canonical Plan.
    """

    archive = boundary.replay
    result = empty_profile_semantic_result(
        generation_id=archive.generation_id,
        request=request,
    )
    card_notes = result.card_notes.replace(
        valid=compilation.hand_valid,
        stable_card_id=jnp.where(
            compilation.hand_valid,
            compilation.hand_card_ids,
            jnp.asarray(-1, dtype=jnp.int8),
        ),
        candidate_identity_mask=compilation.candidate_identity_masks,
    )
    classification = result.action_classification.replace(
        available=(
            ~archive.terminal[request.target_boundary]
            & (semantic_actor == request.perspective_player)
        )
    )
    card_count = jnp.sum(
        (archive.card_birth_boundary >= 0)
        & (archive.card_birth_boundary <= request.target_boundary),
        dtype=jnp.int16,
    )
    capacity = result.capacity_diagnostics.replace(
        transition_count=request.target_boundary,
        card_count=card_count.astype(jnp.int8),
    )
    return result.replace(
        card_notes=card_notes,
        action_classification=classification,
        capacity_diagnostics=capacity,
    )


def project_profiled_catalogue_knowledge(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    history: PreparedHistory,
    shape: RuntimeShape,
    legal_action_mask: jnp.ndarray,
) -> tuple[ProfileSemanticResult, PreparedHistory]:
    """Project compiled knowledge through the concrete profiler collector.

    Args:
        boundary: Prepared replay and actor-relative physical evidence.
        request: Target/evidence coordinate being evaluated.
        compilation: Chronological Knowledge compilation for the request.
        history: Accepted action plans and their chronological Source ownership.
        shape: Private proof-derived topology and solver bounds.
        legal_action_mask: Authority-legal candidates to compile and solve.

    Returns:
        Exact hierarchy-resolved result and the canonical plan finalized
        from the resolved disabled-Source mask.
    """

    projection = boundary.replay
    (
        fixed_point,
        mistaken_work,
        historical_roots_within_capacity,
    ) = resolve_mistaken_actions(
        request,
        history,
        shape,
    )
    prepared_current = prepare_current_action(
        boundary,
        compilation,
        request,
        history,
        fixed_point.disabled_sources,
    )
    semantic_actor = projection.current_player[request.target_boundary]
    result = project_base_knowledge(
        boundary,
        request,
        compilation,
        semantic_actor,
    )
    result = result.replace(
        capacity_diagnostics=result.capacity_diagnostics.replace(
            within_proven_capacity=(
                result.capacity_diagnostics.within_proven_capacity
                & historical_roots_within_capacity
            )
        )
    )

    def project_candidate(
        action_index: jnp.ndarray,
        current: ProfileSemanticResult,
    ) -> ProfileSemanticResult:
        """Compile, exactly solve, and immediately retain one legal candidate."""

        action_id = action_index.astype(jnp.int8)

        def project(active: ProfileSemanticResult) -> ProfileSemanticResult:
            candidate = compile_current_action_plan(
                boundary,
                compilation,
                request,
                prepared_current,
                action_id,
            )
            return project_profiled_action(
                candidate.plan,
                boundary,
                request,
                active,
                action_id,
                shape,
                disabled_sources=fixed_point.disabled_sources,
                merge_cache_capacity=shape.caches.merges,
                knowledge_cache_capacity=shape.caches.knowledge_queries,
                within_capacity=candidate.within_capacity,
            )

        return lax.cond(
            legal_action_mask[action_index],
            project,
            lambda active: active,
            current,
        )

    aggregate = lax.fori_loop(
        0,
        legal_action_mask.size,
        project_candidate,
        result,
    )
    projected = include_knowledge_work(
        aggregate.replace(mistaken_actions=fixed_point.mistaken_actions),
        mistaken_work,
    )
    return projected, prepared_current.history
