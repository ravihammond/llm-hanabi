"""Project exact chronological knowledge into workflow-owned semantic rows."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp
from jax import lax

from ..history.chronology import resolve_mistaken_actions
from ..replay.limits import (
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    MAX_TRANSITIONS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from ..replay.preparation import PreparedReplayBoundary
from ..replay.projection import HSMEvaluationRequest
from ..rules.clues.licenses import clue_action_license_capacity
from ..solver.capacities import license_contribution_count
from .profile_result import ModeledSelfBeliefs
from .semantic import HSMResult, empty_hsm_result

if TYPE_CHECKING:
    from ..solver.capacities import RuntimeShape
    from .chronological_knowledge import (
        ChronologicalKnowledgeCompilation,
        CompiledMultiRootSemantics,
    )

from ..solver.knowledge import solve_knowledge_frame
from ..solver.vocabulary import KnowledgeFrameKind
from ..solver.cache import (
    DEFAULT_COMPLETED_STATE_CAPACITY,
    DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
)
from ..solver.work import (
    empty_knowledge_work_counts,
)

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_RANK_ZERO_IDENTITY_MASK = sum(1 << identity for identity in range(0, 25, 5))
_FRAME_KIND_COUNT = len(KnowledgeFrameKind)
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.uint8)
_LICENSE_CONTRIBUTION_COUNT = license_contribution_count(MAX_HAND_SIZE)
_MAX_PLAY_PREREQUISITES = MAX_HAND_SIZE
_MAX_HISTORICAL_FOCUS_LANES = 5
_PHYSICAL_SEMANTIC_VARIANT_COUNT = MAX_PLAYERS + 1
from ..solver.knowledge_plan import knowledge_frame_id
from .declared_notes import project_declared_card_notes
from .chronological_knowledge import finalize_current_semantics
from .program_result import solve_compiled_action_plan
from .work import (
    _include_mistaken_action_knowledge_work,
    merge_knowledge_work_diagnostics,
)


def project_base_knowledge(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    semantic_actor: jnp.ndarray,
) -> HSMResult:
    """Prepare the literal result template for canonical Program projection.

    Args:
        boundary: Prepared replay and actor-relative physical evidence.
        request: Target/evidence boundaries and selected observer perspective.
        compilation: Transient program and observer-facing hand projection.
        semantic_actor: Roster Player whose convention meaning is projected.

    Returns:
        Literal hand coordinates and capacity diagnostics. Convention notes,
        relationships, and action meaning are projected only from the solved
        canonical Program.
    """

    archive = boundary.replay
    result = empty_hsm_result(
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


def _project_compiled_knowledge(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    multi_root: CompiledMultiRootSemantics,
    *,
    catalogue_actions: bool = False,
    selected_action_id: jnp.ndarray | None = None,
    merge_cache_capacity: int = DEFAULT_COMPLETED_STATE_CAPACITY,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
    knowledge_queries_enabled: bool = True,
    historical_license_row_capacity: int | None = None,
    historical_physical_predicate_width: int | None = None,
    historical_physical_predicate_set_capacity: int | None = None,
    mistaken_iteration_bound: int = MAX_TRANSITIONS,
    selected_license_capacity: int | None = None,
    selected_physical_predicate_width: int | None = None,
) -> tuple[HSMResult, CompiledMultiRootSemantics]:
    """Project compiled knowledge through one statically selected executable.

    Args:
        boundary: Prepared replay and actor-relative physical evidence.
        request: Target/evidence coordinate being evaluated.
        compilation: Chronological Knowledge compilation for the request.
        multi_root: Multi-root semantic program and bounded root structures.
        catalogue_actions: Whether to retain all current legal actions.
        selected_action_id: Optional Canonical Action ID for projection mode.
        merge_cache_capacity: Request-local completed-state rows.
        knowledge_cache_capacity: Request-local exact-knowledge cache rows.
        knowledge_queries_enabled: Whether exact Knowledge Queries are present.
        historical_license_row_capacity: Static Action License rows per history root.
        historical_physical_predicate_width: Physical predicates per history license.
        historical_physical_predicate_set_capacity: Historical predicate-set rows.
        mistaken_iteration_bound: Static maximum number of Mistaken Action
            passes for this request's target history class.
        selected_license_capacity: Static selected-action license rows retained
            for one semantic root.
        selected_physical_predicate_width: Static physical predicate slots
            retained per selected-action license.

    Returns:
        Exact hierarchy-resolved result and the canonical program finalized
        from the resolved disabled-Source mask.
    """

    projection = boundary.replay
    seed_result = empty_hsm_result(
        generation_id=projection.generation_id,
        request=request,
    )
    (
        mistaken_actions,
        mistaken_work,
        historical_semantics_within_capacity,
    ) = resolve_mistaken_actions(
        request,
        multi_root.program,
        multi_root.historical_dependencies,
        seed_result.mistaken_actions,
        iteration_bound=mistaken_iteration_bound,
        knowledge_cache_capacity=knowledge_cache_capacity,
        knowledge_queries_enabled=knowledge_queries_enabled,
        license_row_capacity=historical_license_row_capacity,
        physical_predicate_width=historical_physical_predicate_width,
        physical_predicate_set_capacity=(historical_physical_predicate_set_capacity),
    )
    finalized_multi_root = finalize_current_semantics(
        boundary,
        compilation,
        request,
        multi_root,
        mistaken_actions.valid,
        selected_action_id=selected_action_id,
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
                & historical_semantics_within_capacity
            )
        )
    )
    aggregate = solve_compiled_action_plan(
        finalized_multi_root.program,
        boundary,
        request,
        result,
        catalogue_actions=catalogue_actions,
        disabled_source_transitions=mistaken_actions.valid,
        selected_action_id=selected_action_id,
        selected_license_capacity=selected_license_capacity,
        selected_physical_predicate_width=selected_physical_predicate_width,
        merge_cache_capacity=merge_cache_capacity,
        knowledge_cache_capacity=knowledge_cache_capacity,
        knowledge_queries_enabled=knowledge_queries_enabled,
        within_capacity=finalized_multi_root.within_capacity,
    )
    projected = _include_mistaken_action_knowledge_work(
        aggregate.replace(mistaken_actions=mistaken_actions),
        mistaken_work,
    )
    return projected, finalized_multi_root


def project_compiled_knowledge(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    multi_root: CompiledMultiRootSemantics,
    selected_action_id: jnp.ndarray,
    shape: RuntimeShape,
) -> HSMResult:
    """Project one selected action through its sole exact classifier.

    Args:
        boundary: Prepared replay and actor-relative physical evidence.
        request: Selected-action evaluation coordinate and legal-action mask.
        compilation: Chronological knowledge shared by semantic roots.
        multi_root: Compiled historical and current semantic roots.
        selected_action_id: Authority-legal Canonical Action ID to solve.
        shape: Static topology and solver capacities for this executable.

    Returns:
        Exact result whose selected final rows are hierarchy-resolved.
    """

    selected_license_capacity = clue_action_license_capacity(
        shape.topology.num_players,
        shape.topology.hand_size,
    )
    result, _finalized_multi_root = _project_compiled_knowledge(
        boundary,
        request,
        compilation,
        multi_root,
        selected_action_id=selected_action_id,
        merge_cache_capacity=shape.caches.merges,
        knowledge_cache_capacity=shape.caches.knowledge_queries,
        knowledge_queries_enabled=False,
        historical_license_row_capacity=selected_license_capacity,
        historical_physical_predicate_width=shape.topology.hand_size,
        mistaken_iteration_bound=shape.history.target_bound,
        selected_license_capacity=selected_license_capacity,
        selected_physical_predicate_width=shape.topology.hand_size,
    )
    assert isinstance(result, HSMResult)
    return result


def project_profiled_catalogue_knowledge(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    multi_root: CompiledMultiRootSemantics,
    shape: RuntimeShape,
) -> tuple[HSMResult, CompiledMultiRootSemantics]:
    """Project all actions and return their finalized canonical program.

    Args:
        boundary: Prepared observer-relative replay and physical evidence.
        request: Catalogue boundary, observer, and legal action coordinates.
        compilation: Shared literal chronological knowledge.
        multi_root: Historical-only semantics used by the Mistaken fixed point.
        shape: Static topology and solver capacities.

    Returns:
        Hierarchy-resolved catalogue result and the same canonical program with
        current rows derived after Source retraction.
    """

    selected_license_capacity = clue_action_license_capacity(
        shape.topology.num_players,
        shape.topology.hand_size,
    )
    result, finalized_multi_root = _project_compiled_knowledge(
        boundary,
        request,
        compilation,
        multi_root,
        catalogue_actions=True,
        selected_action_id=None,
        merge_cache_capacity=shape.caches.merges,
        knowledge_cache_capacity=shape.caches.knowledge_queries,
        knowledge_queries_enabled=False,
        historical_license_row_capacity=selected_license_capacity,
        historical_physical_predicate_width=shape.topology.hand_size,
        mistaken_iteration_bound=shape.history.target_bound,
    )
    assert isinstance(result, HSMResult)
    return result, finalized_multi_root


def project_modeled_self_beliefs(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    multi_root: CompiledMultiRootSemantics,
    result: HSMResult,
) -> tuple[HSMResult, ModeledSelfBeliefs]:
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
                compilation.program,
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
    seed_notes = empty_hsm_result(
        generation_id=projection.generation_id,
        request=request,
    ).card_notes
    def annotate_player(coordinate):
        """Project canonical historical Program outputs onto one hand."""

        _player, cards_valid, cards, masks = coordinate
        notes = seed_notes.replace(
            valid=cards_valid,
            stable_card_id=jnp.where(cards_valid, cards, jnp.int8(-1)),
            candidate_identity_mask=masks,
        )
        return project_declared_card_notes(
            multi_root.program,
            notes,
            target_boundary=request.target_boundary,
            disabled_source_transitions=result.mistaken_actions.valid,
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
        result.replace(
            solver_diagnostics=merge_knowledge_work_diagnostics(
                result.solver_diagnostics,
                extra_work,
            )
        ),
        ModeledSelfBeliefs(
            player_valid=player_valid,
            card_notes=notes,
        ),
    )
