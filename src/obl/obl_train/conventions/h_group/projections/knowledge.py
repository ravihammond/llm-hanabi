"""Project exact chronological knowledge into workflow-owned semantic rows."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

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
from ..solver.capacities import (
    license_contribution_count,
    selected_action_license_count,
)
from .profile_result import ModeledSelfBeliefs
from .semantic import HSMResult, empty_hsm_result

if TYPE_CHECKING:
    from ..solver.capacities import RuntimeShape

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
from ..history.card_notes import project_historical_card_notes
from ..history.semantic_tape import compile_historical_semantic_tape
from ..rules.clues.counterfactual import compile_counterfactual_clue_interpretation
from ..rules.clues.notes import project_compiled_focused_clue_notes
from ..rules.relationships.historical import (
    project_historical_connections_at_boundary,
    project_obligation_notes,
)
from ..rules.relationships.projection import HistoricalSemanticTape
from ..solver.knowledge_plan import (
    apply_evidence_grounding,
    knowledge_frame_id,
)
from .action_semantics import aggregate_projected_action_semantics
from ..solver.row_packing import append_valid_rows
from .work import (
    _include_mistaken_action_knowledge_work,
    merge_knowledge_work_diagnostics,
)


class ProjectedBaseKnowledge(NamedTuple):
    """Boundary result paired with relationship-owned historical replay."""

    result: HSMResult
    historical_replay: HistoricalSemanticReplay


def _project_historical_relationships(
    boundary,
    request,
    result,
    disabled_source_transitions,
    *,
    transition_capacity,
):
    """Compile history once, then materialize relationship-owned rows."""

    tape = compile_historical_semantic_tape(
        boundary,
        request.target_boundary,
        disabled_source_transitions,
        transition_capacity=transition_capacity,
    )
    return project_historical_connections_at_boundary(
        tape,
        request.target_boundary,
        result,
    )


def _append_historical_semantics(
    candidate_result: HSMResult,
    historical_result: HSMResult,
) -> HSMResult:
    """Keep current candidate rows first and append surviving history once."""

    connections = append_valid_rows(
        candidate_result.play_connections,
        historical_result.play_connections,
    )
    obligations = append_valid_rows(
        candidate_result.obligations,
        historical_result.obligations,
    )
    # Count before fixed-axis truncation so an over-capacity append cannot look
    # valid merely because the destination carrier is already full.
    connection_count = candidate_result.capacity_diagnostics.connection_count.astype(
        jnp.int32
    ) + historical_result.capacity_diagnostics.connection_count.astype(jnp.int32)
    obligation_count = candidate_result.capacity_diagnostics.obligation_count.astype(
        jnp.int32
    ) + historical_result.capacity_diagnostics.obligation_count.astype(jnp.int32)
    capacity = candidate_result.capacity_diagnostics.replace(
        within_proven_capacity=(
            candidate_result.capacity_diagnostics.within_proven_capacity
            & historical_result.capacity_diagnostics.within_proven_capacity
            & (connection_count <= connections.valid.size)
            & (obligation_count <= obligations.valid.size)
        ),
        connection_count=connection_count.astype(jnp.int8),
        obligation_count=obligation_count.astype(jnp.int8),
    )
    return candidate_result.replace(
        card_notes=historical_result.card_notes,
        play_connections=connections,
        obligations=obligations,
        capacity_diagnostics=capacity,
    )


def project_base_knowledge(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    disabled_source_transitions: jnp.ndarray,
    semantic_actor: jnp.ndarray,
    *,
    historical_semantic_tape: HistoricalSemanticTape | None = None,
) -> ProjectedBaseKnowledge:
    """Project one coordinate after applying shared Mistaken Actions.

    Args:
        boundary: Prepared replay and actor-relative physical evidence.
        request: Target/evidence boundaries and selected observer perspective.
        compilation: Transient program and observer-facing hand projection.
        disabled_source_transitions: Historical actions whose convention-derived
            semantics have been disabled by universal violation proofs.
        semantic_actor: Roster Player whose convention meaning is projected.
        historical_semantic_tape: Optional chronology compiled through the
            outer target boundary and reused by exact semantic roots.

    Returns:
        The projected pre-solver result.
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
    result = result.replace(
        card_notes=card_notes,
        action_classification=classification,
        capacity_diagnostics=capacity,
    )
    action_axis = jnp.arange(request.legal_action_mask.size, dtype=jnp.int32)
    hand_size = archive.hand_size.astype(jnp.int32)
    legal_clue = request.legal_action_mask & (
        (action_axis >= 2 * hand_size) & (action_axis < request.noop_action_id)
    )
    transition_capacity = max(compilation.roots.valid.shape[0] - 1, 1)
    historical_replay = (
        _project_historical_relationships(
            boundary,
            request,
            result,
            disabled_source_transitions,
            transition_capacity=transition_capacity,
        )
        if historical_semantic_tape is None
        else project_historical_connections_at_boundary(
            historical_semantic_tape,
            request.target_boundary,
            result,
        )
    )
    historical_result = historical_replay.result
    historical_card_notes = project_historical_card_notes(
        boundary,
        request,
        historical_result.card_notes,
        disabled_source_transitions,
        semantic_actor,
        historical_replay,
    )
    historical_result = historical_result.replace(card_notes=historical_card_notes)
    result = result.replace(card_notes=historical_card_notes)
    result = lax.cond(
        jnp.any(legal_clue),
        lambda current: compile_counterfactual_clue_interpretation(
            boundary,
            request,
            current,
            historical_replay,
        ),
        lambda current: current,
        result,
    )
    result = _append_historical_semantics(
        result,
        historical_result,
    )
    result = project_obligation_notes(archive, request, result, semantic_actor)
    result = apply_evidence_grounding(archive, request, result)
    return ProjectedBaseKnowledge(
        result=result,
        historical_replay=historical_replay,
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
    early_game: jnp.ndarray,
) -> HSMResult:
    """Project compiled knowledge through one statically selected executable.

    Args:
        boundary: Prepared replay and actor-relative physical evidence.
        request: Target/evidence coordinate being evaluated.
        compilation: Chronological Knowledge compilation for the request.
        multi_root: Multi-root semantic program and bounded root structures.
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
        early_game: Scalar chronological Early Game fact compiled into current
            Action Licenses before exact solving.

    Returns:
        Exact result with authoritative hierarchy-resolved action rows.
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
    semantic_actor = projection.current_player[request.target_boundary]
    base = project_base_knowledge(
        boundary,
        request,
        compilation,
        mistaken_actions.valid,
        semantic_actor,
    )
    result = base.result
    historical_replay = base.historical_replay
    result = result.replace(
        capacity_diagnostics=result.capacity_diagnostics.replace(
            within_proven_capacity=(
                result.capacity_diagnostics.within_proven_capacity
                & historical_semantics_within_capacity
            )
        )
    )
    aggregate = aggregate_projected_action_semantics(
        multi_root,
        boundary,
        request,
        result,
        historical_replay,
        catalogue_actions=catalogue_actions,
        disabled_source_transitions=mistaken_actions.valid,
        selected_action_id=selected_action_id,
        selected_license_capacity=selected_license_capacity,
        selected_physical_predicate_width=selected_physical_predicate_width,
        merge_cache_capacity=merge_cache_capacity,
        knowledge_cache_capacity=knowledge_cache_capacity,
        knowledge_queries_enabled=knowledge_queries_enabled,
        candidate_identity_masks=compilation.candidate_identity_masks,
        early_game=early_game,
    )
    projected = _include_mistaken_action_knowledge_work(
        aggregate.replace(mistaken_actions=mistaken_actions),
        mistaken_work,
    )
    return projected


def project_compiled_knowledge(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    multi_root: CompiledMultiRootSemantics,
    selected_action_id: jnp.ndarray,
    early_game: jnp.ndarray,
    shape: RuntimeShape,
) -> HSMResult:
    """Project one selected action through its sole exact classifier.

    Args:
        boundary: Prepared replay and actor-relative physical evidence.
        request: Selected-action evaluation coordinate and legal-action mask.
        compilation: Chronological knowledge shared by semantic roots.
        multi_root: Compiled historical and current semantic roots.
        selected_action_id: Authority-legal Canonical Action ID to solve.
        early_game: Scalar chronological Early Game fact.
        shape: Static topology and solver capacities for this executable.

    Returns:
        Exact result whose selected final rows are hierarchy-resolved.
    """

    selected_license_capacity = selected_action_license_count(
        shape.topology.num_players,
        shape.topology.hand_size,
    )
    result = _project_compiled_knowledge(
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
        early_game=early_game,
    )
    assert isinstance(result, HSMResult)
    return result


def project_profiled_catalogue_knowledge(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    multi_root: CompiledMultiRootSemantics,
    early_game: jnp.ndarray,
    shape: RuntimeShape,
) -> HSMResult:
    """Project all actions once without retaining correlated worlds."""

    selected_license_capacity = selected_action_license_count(
        shape.topology.num_players,
        shape.topology.hand_size,
    )
    result = _project_compiled_knowledge(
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
        early_game=early_game,
    )
    assert isinstance(result, HSMResult)
    return result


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
    historical_replay = _project_historical_relationships(
        boundary,
        request,
        empty_hsm_result(
            generation_id=projection.generation_id,
            request=request,
        ),
        result.mistaken_actions.valid,
        transition_capacity=max(compilation.roots.valid.shape[0] - 1, 1),
    )

    def annotate_player(coordinate):
        """Project one player's historical Card Notes and obligations."""

        player, cards_valid, cards, masks = coordinate
        notes = seed_notes.replace(
            valid=cards_valid,
            stable_card_id=jnp.where(cards_valid, cards, jnp.int8(-1)),
            candidate_identity_mask=masks,
        )
        historical = historical_replay.result.replace(card_notes=notes)
        notes = project_historical_card_notes(
            boundary,
            request,
            historical.card_notes,
            result.mistaken_actions.valid,
            player,
            historical_replay,
        )
        notes = project_compiled_focused_clue_notes(
            notes,
            target_boundary=request.target_boundary,
            root_valid=multi_root.roots.valid,
            root_boundary=multi_root.roots.root_boundary,
            focused_meaning_valid=multi_root.root_focused_meaning_valid,
            focused_meaning_card_id=(
                multi_root.root_focused_meaning_physical_card_id
            ),
            focused_meaning_identity_mask=(
                multi_root.root_focused_meaning_identity_mask
            ),
            guarded_two_save_valid=multi_root.clue_physical_semantics.two_save_valid,
            guarded_focus_card_id=multi_root.clue_physical_semantics.focus_card_id,
            guarded_focus_identity_mask=(
                multi_root.clue_physical_semantics.focus_identity_mask
            ),
            disabled_source_transitions=result.mistaken_actions.valid,
        )
        historical = historical.replace(card_notes=notes)
        return project_obligation_notes(
            projection,
            request,
            historical,
            player,
        ).card_notes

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
