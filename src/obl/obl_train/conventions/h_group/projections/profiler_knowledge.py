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
from ..replay.limits import (
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from ..replay.preparation import PreparedReplayBoundary
from ..replay.projection import HSMEvaluationRequest
from ..solver.capacities import RuntimeShape, license_contribution_count
from ..solver.knowledge import solve_knowledge_frame
from ..solver.plan_compilation import knowledge_frame_id
from ..solver.vocabulary import KnowledgeFrameKind
from ..solver.work import (
    KnowledgeWorkCounts,
    empty_knowledge_work_counts,
)
from .profile_projection import project_profiled_action
from .profile_result import ModeledSelfBeliefs
from .profile_semantic import ProfileSemanticResult, empty_profile_semantic_result
from .profiler_declared_notes import project_declared_card_notes
from .profiler_work import include_knowledge_work

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_RANK_ZERO_IDENTITY_MASK = sum(1 << identity for identity in range(0, 25, 5))
_FRAME_KIND_COUNT = len(KnowledgeFrameKind)
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.uint8)
_LICENSE_CONTRIBUTION_COUNT = license_contribution_count(MAX_HAND_SIZE)
_MAX_PLAY_PREREQUISITES = MAX_HAND_SIZE
_FOCUS_IDENTITY_LANES = 5
_PHYSICAL_SEMANTIC_VARIANT_COUNT = MAX_PLAYERS + 1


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
) -> tuple[ProfileSemanticResult, PreparedHistory, ModeledSelfBeliefs]:
    """Project compiled knowledge through the concrete profiler collector.

    Args:
        boundary: Prepared replay and actor-relative physical evidence.
        request: Target/evidence coordinate being evaluated.
        compilation: Chronological Knowledge compilation for the request.
        history: Accepted action plans and their chronological Source ownership.
        shape: Private proof-derived topology and solver bounds.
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
            request.legal_action_mask[action_index],
            project,
            lambda active: active,
            current,
        )

    aggregate = lax.fori_loop(
        0,
        request.legal_action_mask.size,
        project_candidate,
        result,
    )
    projected = include_knowledge_work(
        aggregate.replace(mistaken_actions=fixed_point.mistaken_actions),
        mistaken_work,
    )
    modeled_self_beliefs, modeled_work = _project_modeled_self_beliefs(
        boundary,
        request,
        compilation,
        prepared_current.history,
    )
    projected = include_knowledge_work(projected, modeled_work)
    return projected, prepared_current.history, modeled_self_beliefs


def _project_modeled_self_beliefs(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    history: PreparedHistory,
) -> tuple[ModeledSelfBeliefs, KnowledgeWorkCounts]:
    """Project every player's modeled self-beliefs within one outer perspective.

    Current-action counterfactual meanings are deliberately excluded. The
    projection retains exact Candidate Identity Masks and accepted historical
    annotations, while adding its Knowledge Frame and matching work to the
    result's same-run diagnostics.
    """

    projection = boundary.replay
    player_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
    player_valid = player_axis < projection.num_players
    hand_card_ids = projection.hand_card_ids[request.target_boundary]
    hand_valid = (hand_card_ids >= 0) & player_valid[:, None]
    current_frame_ids = knowledge_frame_id(
        jnp.broadcast_to(request.target_boundary, player_axis.shape),
        player_axis,
        projection.num_players,
        KnowledgeFrameKind.CURRENT_ACTOR,
    )

    def solve_player(coordinate):
        """Solve one valid player's current Knowledge Frame and work counts."""

        valid, frame_id, cards, cards_valid = coordinate

        def solve(_):
            """Project exact hand domains and matching work for one player."""

            solution = solve_knowledge_frame(
                compilation.plan,
                frame_id,
                compilation.solver_state,
            )
            masks = jnp.where(
                cards_valid,
                solution.identity_domains[jnp.maximum(cards, 0)],
                jnp.uint32(0),
            )
            work = jnp.asarray(
                (
                    solution.matching_requests,
                    solution.complete_matching_traversals,
                    solution.exact_reused_results,
                    solution.supported_edges,
                    solution.avoided_duplicate_work,
                ),
                dtype=jnp.int32,
            )
            return masks, work

        return lax.cond(
            valid,
            solve,
            lambda _: (
                jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.uint32),
                jnp.zeros((5,), dtype=jnp.int32),
            ),
            operand=None,
        )

    candidate_masks, per_player_work = lax.map(
        solve_player,
        (player_valid, current_frame_ids, hand_card_ids, hand_valid),
    )
    seed_notes = empty_profile_semantic_result(
        generation_id=projection.generation_id,
        request=request,
    ).card_notes

    def annotate_player(coordinate):
        """Project canonical historical Plan outputs onto one hand."""

        _player, cards_valid, cards, masks = coordinate
        notes = seed_notes.replace(
            valid=cards_valid,
            stable_card_id=jnp.where(cards_valid, cards, jnp.int8(-1)),
            candidate_identity_mask=masks,
        )
        return project_declared_card_notes(
            history.plan,
            notes,
            target_boundary=request.target_boundary,
            disabled_sources=history.disabled_sources,
        )

    notes = lax.map(
        annotate_player,
        (player_axis, hand_valid, hand_card_ids, candidate_masks),
    )
    work_totals = jnp.sum(per_player_work, axis=0, dtype=jnp.int32)
    frame_solves = jnp.sum(player_valid, dtype=jnp.int32)
    extra_work = empty_knowledge_work_counts().replace(
        frame_solve_requests=frame_solves,
        frame_cache_misses=frame_solves,
        matching_requests=work_totals[0],
        complete_matching_traversals=work_totals[1],
        exact_matching_reused_results=work_totals[2],
        supported_identity_edges=work_totals[3],
        matching_avoided_duplicate_work=work_totals[4],
    )
    return (
        ModeledSelfBeliefs(
            player_valid=player_valid,
            card_notes=notes,
        ),
        extra_work,
    )
