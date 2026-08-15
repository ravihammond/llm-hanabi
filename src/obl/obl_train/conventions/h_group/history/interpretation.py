"""Compile observer-relative chronological knowledge into exact solver input.

This owner binds prepared actor hands, chronological Sources, knowledge frames,
physical predicates, and accepted action-local plans while preserving Stable
Card IDs and target/evidence Replay Boundary separation.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
from flax import struct
from jax import lax

from ..replay.limits import (
    MAX_ACTIONS,
    MAX_HAND_SIZE,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from ..replay.preparation import PreparedReplayBoundary
from ..replay.projection import HSMEvaluationRequest
from ..rules.clues.action_plan import compile_clue_action_plan
from ..rules.play_discard.early_game import is_early_game
from ..rules.play_discard.plan import append_play_discard_action_plan
from ..solver.knowledge import solve_knowledge_frame, solve_knowledge_queries
from ..solver.plan import ActionLocalPlan
from ..solver.plan_compilation import compile_action_local_plan, knowledge_frame_id
from ..solver.state import SolverState, initialize_solver_state
from ..solver.vocabulary import KnowledgeFrameKind
from .source_graph import compile_source_graph, install_clue_sources
from .source_types import ChronologicalSourceGraph, SourceGraphView
from .source_view import source_graph_view

if TYPE_CHECKING:
    from ..solver.capacities import RuntimeShape

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_RANK_ZERO_IDENTITY_MASK = sum(1 << identity for identity in range(0, 25, 5))
_FRAME_KIND_COUNT = len(KnowledgeFrameKind)
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.uint8)


@struct.dataclass
class ChronologicalKnowledgeCompilation:
    """Transient guarded plan and current observer knowledge projection.

    Attributes:
        plan: Literal chronological constraint plan before conventions.
        actor_candidate_identity_masks: Exact historical-actor knowledge on
            the represented pre-action Replay Boundary axis.
        solver_state: Exact knowledge state shared by every semantic root.
        hand_valid: Validity on the current actor's ``MAX_HAND_SIZE`` axis.
        hand_card_ids: Stable Card IDs, with ``-1`` in invalid hand slots.
        candidate_identity_masks: Observer-legal Identity masks per hand slot;
            invalid slots carry zero.
    """

    plan: ActionLocalPlan
    actor_candidate_identity_masks: jnp.ndarray
    solver_state: SolverState
    hand_valid: jnp.ndarray
    hand_card_ids: jnp.ndarray
    candidate_identity_masks: jnp.ndarray


@struct.dataclass
class HistoricalActionRoots:
    """Canonical accepted actions evaluated by historical trust reduction.

    Attributes:
        observer: Observer whose evidence bounds compatible physical worlds.
        valid: Structurally valid accepted-action roots.
        pre_action_boundary: Exact Replay Boundary preceding each action.
        historical_actor: Actor whose convention meaning each root evaluates.
        action_id: Accepted Canonical Action ID at each root.
    """

    observer: jnp.ndarray
    valid: jnp.ndarray
    pre_action_boundary: jnp.ndarray
    historical_actor: jnp.ndarray
    action_id: jnp.ndarray


@struct.dataclass
class PreparedHistory:
    """Accepted action plans and their chronological Source ownership.

    Attributes:
        plan: Shared guarded exact plan.
        historical_roots: Canonical accepted actions used by the fixed point.
        source_graph: Immutable chronological Source dependency graph.
        source_by_transition: Canonical Source row for each historical
            transition, or ``-1`` where the transition is not a clue Source.
        disabled_sources: Completed disabled-Source set, initially empty.
        within_capacity: Whether every clue-owned canonical row fit.
    """

    plan: ActionLocalPlan
    historical_roots: HistoricalActionRoots
    source_graph: ChronologicalSourceGraph
    source_by_transition: jnp.ndarray
    disabled_sources: jnp.ndarray
    within_capacity: jnp.ndarray


@struct.dataclass
class PreparedCurrentAction:
    """Once-prepared Source state shared by current candidate compilations.

    Attributes:
        history: Accepted action plan after Mistaken Action resolution.
        source_view: Resolved chronological Sources and relationships at the
            inspected Replay Boundary.
        early_game: Shared chronological Early Game state at that boundary.
    """

    history: PreparedHistory
    source_view: SourceGraphView
    early_game: jnp.ndarray


def _map_valid_prefix(
    valid: jnp.ndarray,
    empty_value: Any,
    map_row: Callable[[jnp.ndarray], Any],
) -> Any:
    """Map a runtime-valid root prefix into fixed-capacity storage."""

    output = jax.tree.map(
        lambda value: jnp.broadcast_to(value, (valid.shape[0],) + value.shape),
        empty_value,
    )

    def store_row(row: jnp.ndarray, current: Any) -> Any:
        mapped = map_row(row)
        return jax.tree.map(
            lambda values, value: values.at[row].set(value), current, mapped
        )

    return lax.fori_loop(0, jnp.sum(valid, dtype=jnp.int32), store_row, output)


def _action_local_boundary(
    boundary: PreparedReplayBoundary,
    root_boundary: jnp.ndarray,
) -> PreparedReplayBoundary:
    """Select one pre-action actor row through the shared boundary interface."""

    actors = boundary.actors
    return boundary.replace(
        active=(actors.valid[root_boundary] & ~boundary.replay.terminal[root_boundary]),
        actor=actors.actor[root_boundary],
        hand_card_ids=actors.hand_card_ids[root_boundary],
        literal_gotten=actors.literal_gotten[root_boundary],
        playable_identity_membership=(
            actors.playable_identity_membership[root_boundary]
        ),
        trash_identity_membership=actors.trash_identity_membership[root_boundary],
        candidate_identity_masks=actors.candidate_identity_masks[root_boundary],
        cell_valid=actors.hand_valid[root_boundary],
        remaining_identity_counts=actors.remaining_identity_counts[root_boundary],
    )


def compile_chronological_knowledge(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    shape: RuntimeShape,
    *,
    knowledge_queries_enabled: bool = True,
) -> ChronologicalKnowledgeCompilation:
    """Compile chronological knowledge for one observer-relative boundary.

    Literal/Grounded rows, actor-relative frames, and exact pre-action candidate
    masks are constructed here. Convention-derived plans are appended later.
    """

    archive = boundary.replay
    semantic_actor = boundary.actor
    hand_card_ids = boundary.hand_card_ids
    hand_valid = boundary.actors.hand_valid[request.target_boundary]
    plan = compile_action_local_plan(
        archive,
        request,
        shape,
    )
    current_frame_id = knowledge_frame_id(
        request.target_boundary,
        semantic_actor,
        archive.num_players,
        KnowledgeFrameKind.CURRENT_ACTOR,
    )
    solver_state = initialize_solver_state(plan)
    if knowledge_queries_enabled:
        solver_state = lax.cond(
            plan.knowledge_queries.count > 0,
            lambda state: solve_knowledge_queries(plan, state),
            lambda state: state,
            solver_state,
        )
    solution = solve_knowledge_frame(plan, current_frame_id, solver_state)
    safe_hand_card_ids = jnp.maximum(hand_card_ids, 0)
    candidate_masks = solution.identity_domains[safe_hand_card_ids]
    candidate_masks = jnp.where(
        hand_valid, candidate_masks, jnp.asarray(0, dtype=jnp.uint32)
    )

    def project_root_hand(
        coordinate: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray],
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Project one root actor's hand and exact Candidate Identity Masks.

        Args:
            coordinate: Tuple of root validity, scalar Replay Boundary, and
                scalar actor Seat ID. Invalid roots are structural padding.

        Returns:
            Hand validity, Stable Card IDs, and Candidate Identity Masks, each
            on the fixed ``MAX_HAND_SIZE`` HSM-Hand-Slot axis. Invalid slots
            carry false, ``-1``, and zero respectively.

        Notes:
            The current root reuses the already solved current Knowledge Frame.
            Historical roots solve their actor-relative frame independently;
            neither path reads Physical Card Identity from archive truth.
        """

        root_valid, root_boundary, root_actor = coordinate

        def project_valid(_: None) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
            """Project one valid root from current or historical knowledge."""

            root_hand_card_ids = boundary.actors.hand_card_ids[root_boundary]
            root_hand_valid = boundary.actors.hand_valid[root_boundary]
            same_as_current = (root_boundary == request.target_boundary) & (
                root_actor == semantic_actor
            )

            def reuse_current(
                _: None,
            ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
                """Reuse the already solved target actor's hand projection."""

                return hand_valid, hand_card_ids, candidate_masks

            def solve_historical(
                _: None,
            ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
                """Solve one historical actor frame without reading hidden truth."""

                root_frame_id = knowledge_frame_id(
                    root_boundary,
                    root_actor,
                    archive.num_players,
                    KnowledgeFrameKind.CURRENT_ACTOR,
                )
                root_solution = solve_knowledge_frame(
                    plan,
                    root_frame_id,
                    solver_state,
                )
                safe_root_cards = jnp.maximum(root_hand_card_ids, 0)
                root_candidate_masks = root_solution.identity_domains[safe_root_cards]
                return (
                    root_hand_valid,
                    root_hand_card_ids,
                    jnp.where(
                        root_hand_valid,
                        root_candidate_masks,
                        jnp.asarray(0, dtype=jnp.uint32),
                    ),
                )

            return lax.cond(
                same_as_current,
                reuse_current,
                solve_historical,
                operand=None,
            )

        def project_invalid(
            _: None,
        ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
            """Return canonical hand padding for an invalid root row."""

            return (
                jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.bool_),
                jnp.full((MAX_HAND_SIZE,), -1, dtype=jnp.int8),
                jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.uint32),
            )

        return lax.cond(
            root_valid,
            project_valid,
            project_invalid,
            operand=None,
        )

    # A scalar map is intentional. Batching the branch with ``vmap`` executes
    # copy-feasibility matching for all padded MAX_BOUNDARIES rows, even though
    # only the valid root prefix can contribute semantic history.
    represented_boundary = jnp.arange(shape.history.target_bound + 1, dtype=jnp.int16)
    represented_valid = represented_boundary <= request.target_boundary
    represented_actor = boundary.actors.actor[represented_boundary]
    _, _, actor_candidate_masks = _map_valid_prefix(
        represented_valid,
        (
            jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.bool_),
            jnp.full((MAX_HAND_SIZE,), -1, dtype=jnp.int8),
            jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.uint32),
        ),
        lambda root_id: project_root_hand(
            (
                represented_valid[root_id],
                represented_boundary[root_id],
                represented_actor[root_id],
            )
        ),
    )
    return ChronologicalKnowledgeCompilation(
        plan=plan,
        actor_candidate_identity_masks=actor_candidate_masks,
        solver_state=solver_state,
        hand_valid=hand_valid,
        hand_card_ids=hand_card_ids,
        candidate_identity_masks=candidate_masks,
    )


def interpret_accepted_actions(
    boundary: PreparedReplayBoundary,
    compilation: ChronologicalKnowledgeCompilation,
    request: HSMEvaluationRequest,
) -> PreparedHistory:
    """Emit only accepted actions into the canonical pre-fixed-point plan.

    Current legal actions are appended after the Mistaken fixed point resolves
    retractable convention Sources.
    """

    projection = boundary.replay
    represented_count = compilation.actor_candidate_identity_masks.shape[0]
    accepted_capacity = max(represented_count - 1, 1)
    accepted_boundary = jnp.arange(accepted_capacity, dtype=jnp.int16)
    accepted_valid = accepted_boundary < request.target_boundary
    accepted_actor = projection.current_player[accepted_boundary]
    accepted_action_id = projection.transition_action_id[accepted_boundary]
    action_axis = jnp.arange(MAX_ACTIONS, dtype=jnp.int16)
    historical_legal = accepted_valid[:, None] & (
        action_axis[None, :] == accepted_action_id[:, None]
    )
    accepted_legal_action_mask = historical_legal
    root_count = accepted_capacity
    source_transition_count = accepted_capacity

    plan, source_by_transition, sources_within_capacity = install_clue_sources(
        compilation.plan,
        projection,
        request.target_boundary,
        transition_capacity=source_transition_count,
    )
    source_graph = compile_source_graph(
        boundary,
        request.target_boundary,
        jnp.zeros_like(plan.sources.valid),
        source_by_transition,
        transition_capacity=source_transition_count,
    )

    def emit_root(carry, root_id):
        """Append one root's clue plan while preserving a contiguous slice."""

        current_plan, all_within_capacity = carry
        root_boundary = accepted_boundary[root_id]
        root_actor = accepted_actor[root_id]
        root_valid = (
            accepted_valid[root_id]
            & (root_actor >= 0)
            & jnp.any(accepted_legal_action_mask[root_id])
        )

        def emit_valid(_: None):
            root_request = request.replace(
                target_boundary=root_boundary,
                legal_action_mask=accepted_legal_action_mask[root_id],
            )
            action_boundary = _action_local_boundary(boundary, root_boundary)
            source_view = source_graph_view(
                source_graph,
                root_boundary,
            )
            emitted_plan, within_capacity = compile_clue_action_plan(
                action_boundary,
                root_request,
                current_plan,
                root_actor,
                source_view.target,
                source_view.chronology.already_gotten_before[root_boundary],
                source_view.chronology.effective_identity_mask_before[root_boundary],
                source_by_transition,
                accepted_action_id[root_id],
            )
            emitted_plan, play_discard_fit = append_play_discard_action_plan(
                emitted_plan,
                action_boundary,
                root_request,
                source_view.relationships,
                compilation.actor_candidate_identity_masks[root_id],
                is_early_game(
                    boundary,
                    root_boundary,
                    compilation.actor_candidate_identity_masks,
                ),
                action_id=accepted_action_id[root_id],
            )
            return (
                emitted_plan,
                all_within_capacity
                & source_view.relationships.within_capacity
                & within_capacity
                & play_discard_fit,
            )

        def emit_invalid(_: None):
            return (
                current_plan,
                all_within_capacity,
            )

        emitted_plan, within_capacity = lax.cond(
            root_valid,
            emit_valid,
            emit_invalid,
            operand=None,
        )
        return (emitted_plan, within_capacity), None

    (plan, within_capacity), _ = lax.scan(
        emit_root,
        (plan, sources_within_capacity),
        jnp.arange(root_count, dtype=jnp.int32),
    )
    return PreparedHistory(
        plan=plan,
        historical_roots=HistoricalActionRoots(
            observer=request.perspective_player,
            valid=accepted_valid,
            pre_action_boundary=accepted_boundary,
            historical_actor=accepted_actor,
            action_id=accepted_action_id,
        ),
        source_graph=source_graph,
        source_by_transition=source_by_transition,
        disabled_sources=jnp.zeros_like(plan.sources.valid),
        within_capacity=within_capacity,
    )


def prepare_current_action(
    boundary: PreparedReplayBoundary,
    compilation: ChronologicalKnowledgeCompilation,
    request: HSMEvaluationRequest,
    history: PreparedHistory,
    disabled_sources: jnp.ndarray,
) -> PreparedCurrentAction:
    """Prepare current chronological Source state exactly once per boundary.

    Args:
        boundary: Prepared observer-relative replay and physical evidence.
        compilation: Literal chronological knowledge and current hand domains.
        request: Current target boundary, observer, and legal action catalogue.
        history: Accepted action plans and canonical Sources.
        disabled_sources: Completed canonical Source-row set from the fixed
            point.
    Returns:
        Shared resolved Source state from which each action-local candidate is
        independently compiled.
    """

    transition_capacity = history.historical_roots.valid.size
    source_graph = compile_source_graph(
        boundary,
        request.target_boundary,
        disabled_sources,
        history.source_by_transition,
        transition_capacity=transition_capacity,
    )
    current_source_view = source_graph_view(
        source_graph,
        request.target_boundary,
    )
    return PreparedCurrentAction(
        history=history.replace(
            source_graph=source_graph,
            disabled_sources=disabled_sources,
        ),
        source_view=current_source_view,
        early_game=is_early_game(
            boundary,
            request.target_boundary,
            compilation.actor_candidate_identity_masks,
        ),
    )


def compile_current_action_plan(
    boundary: PreparedReplayBoundary,
    compilation: ChronologicalKnowledgeCompilation,
    request: HSMEvaluationRequest,
    prepared: PreparedCurrentAction,
    action_id: jnp.ndarray,
) -> PreparedHistory:
    """Compile one current candidate over once-prepared historical state."""

    def append_current_clue(plan: ActionLocalPlan):
        """Append the sole current candidate's clue meaning, when applicable."""

        emitted, within_capacity = compile_clue_action_plan(
            boundary,
            request,
            plan,
            boundary.actor,
            prepared.source_view.target,
            prepared.source_view.chronology.already_gotten_before[
                request.target_boundary
            ],
            prepared.source_view.chronology.effective_identity_mask_before[
                request.target_boundary
            ],
            prepared.history.source_by_transition,
            action_id,
        )
        return emitted, within_capacity

    plan, clue_within_capacity = append_current_clue(prepared.history.plan)
    plan, play_discard_within_capacity = append_play_discard_action_plan(
        plan,
        boundary,
        request,
        prepared.source_view.relationships,
        compilation.candidate_identity_masks,
        prepared.early_game,
        action_id=action_id,
    )
    return prepared.history.replace(
        plan=plan,
        within_capacity=(
            prepared.history.within_capacity
            & prepared.source_view.relationships.within_capacity
            & clue_within_capacity
            & play_discard_within_capacity
        ),
    )
