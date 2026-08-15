"""Compile observer-relative chronological knowledge into exact solver input.

This owner binds prepared actor hands, historical Sources, knowledge frames,
physical predicates, and multi-root semantic programs while preserving Stable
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
    MAX_PLAYERS,
    MAX_TRANSITIONS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from ..replay.preparation import PreparedReplayBoundary
from ..replay.projection import HSMEvaluationRequest
from ..replay.state import ActionKind
from ..history.chronology import HistoricalSourceDependencies

if TYPE_CHECKING:
    from ..solver.capacities import RuntimeShape

from ..solver.knowledge import solve_knowledge_frame, solve_knowledge_queries
from ..solver.vocabulary import KnowledgeFrameKind
from ..solver.state import initialize_solver_state

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_RANK_ZERO_IDENTITY_MASK = sum(1 << identity for identity in range(0, 25, 5))
_FRAME_KIND_COUNT = len(KnowledgeFrameKind)
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.uint8)
from ..rules.clues.action_plan import compile_clue_action_plan
from ..rules.relationships.replay import replay_relationships_at_boundary
from ..solver.knowledge_plan import (
    CompiledSemanticRootIndex,
    compile_guarded_program,
    knowledge_frame_id,
)
from ..solver.executable import GuardedTemporalConstraintProgram
from ..rules.clues.history import compile_historical_semantic_tape, install_clue_sources
from ..rules.play_discard.plan import append_current_play_discard_plan
from ..solver.state import SolverState


@struct.dataclass
class ChronologicalKnowledgeCompilation:
    """Transient guarded program and current observer knowledge projection.

    Attributes:
        program: Literal chronological constraint program before conventions.
        roots: Fixed-capacity historical/current semantic-root coordinates.
        solver_state: Exact knowledge state shared by every semantic root.
        hand_valid: Validity on the current actor's ``MAX_HAND_SIZE`` axis.
        hand_card_ids: Stable Card IDs, with ``-1`` in invalid hand slots.
        candidate_identity_masks: Observer-legal Identity masks per hand slot;
            invalid slots carry zero.
    """

    program: GuardedTemporalConstraintProgram
    roots: CompiledSemanticRootIndex
    solver_state: SolverState
    hand_valid: jnp.ndarray
    hand_card_ids: jnp.ndarray
    candidate_identity_masks: jnp.ndarray


@struct.dataclass
class CompiledMultiRootSemantics:
    """One compiler-owned semantic program shared by every replay root.

    Attributes:
        program: Shared guarded exact program.
        roots: Boundary, actor, and action coordinates for compiled roots.
        historical_dependencies: Chronological Source relation used by the
            Mistaken Action fixed point.
        source_by_transition: Canonical Source row for each historical
            transition, or ``-1`` where the transition is not a clue Source.
        early_game: Scalar current-root Early Game classification input.
        within_capacity: Whether every clue-owned canonical row fit.
    """

    program: GuardedTemporalConstraintProgram
    roots: CompiledSemanticRootIndex
    historical_dependencies: HistoricalSourceDependencies
    source_by_transition: jnp.ndarray
    early_game: jnp.ndarray
    within_capacity: jnp.ndarray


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

    return lax.fori_loop(
        0, jnp.sum(valid, dtype=jnp.int32), store_row, output
    )


def compile_chronological_knowledge(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    shape: RuntimeShape,
    *,
    knowledge_queries_enabled: bool = True,
) -> ChronologicalKnowledgeCompilation:
    """Compile the selected archive prefix into its observer-facing projection.

    This compiler milestone projects physical hand structure and literal clue
    knowledge. Convention interpretation and exact solving populate the
    remaining result axes in later phases.

    Args:
        boundary: Canonical literal/grounded plan for the evaluation coordinate.
        request: Target/evidence boundaries and selected observer perspective.
        shape: Proof-derived capacities for this topology and output mode.
        knowledge_queries_enabled: Whether the static program shape can contain
            exact Knowledge Query rows.

    Returns:
        The transient guarded program and current observer projection.
    """

    return _compile_chronological_knowledge(
        boundary,
        request,
        shape,
        knowledge_queries_enabled=knowledge_queries_enabled,
    )


def _compile_chronological_knowledge(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    shape: RuntimeShape,
    *,
    knowledge_queries_enabled: bool,
) -> ChronologicalKnowledgeCompilation:
    """Compile chronological knowledge for one observer-relative boundary."""

    archive = boundary.replay
    semantic_actor = boundary.actor
    hand_card_ids = boundary.hand_card_ids
    hand_valid = boundary.actors.hand_valid[request.target_boundary]
    program, roots = compile_guarded_program(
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
    solver_state = initialize_solver_state(program)
    if knowledge_queries_enabled:
        solver_state = lax.cond(
            program.knowledge_queries.count > 0,
            lambda state: solve_knowledge_queries(program, state),
            lambda state: state,
            solver_state,
        )
    solution = solve_knowledge_frame(program, current_frame_id, solver_state)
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
                    program,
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
    root_hand_valid, root_hand_card_ids, root_candidate_masks = _map_valid_prefix(
        roots.valid,
        (
            jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.bool_),
            jnp.full((MAX_HAND_SIZE,), -1, dtype=jnp.int8),
            jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.uint32),
        ),
        lambda root_id: project_root_hand(
            (
                roots.valid[root_id],
                roots.root_boundary[root_id],
                roots.historical_actor[root_id],
            )
        ),
    )
    roots = roots.replace(
        hand_valid=root_hand_valid,
        hand_card_ids=root_hand_card_ids,
        candidate_identity_masks=root_candidate_masks,
    )
    return ChronologicalKnowledgeCompilation(
        program=program,
        roots=roots,
        solver_state=solver_state,
        hand_valid=hand_valid,
        hand_card_ids=hand_card_ids,
        candidate_identity_masks=candidate_masks,
    )


def compile_multi_root_semantics(
    boundary: PreparedReplayBoundary,
    compilation: ChronologicalKnowledgeCompilation,
    request: HSMEvaluationRequest,
    early_game: jnp.ndarray,
    *,
    selected_action_id: jnp.ndarray | None = None,
) -> CompiledMultiRootSemantics:
    """Build the fixed root/action/source index for semantic row compilation.

    This phase emits only each historical root's accepted Canonical Action so
    the Mistaken fixed point has no current-root derived inputs. Current legal
    actions are appended later by :func:`finalize_current_semantics` from the
    resolved disabled-Source mask; ``selected_action_id`` selects the eventual
    width-one training slice.
    """

    return _compile_multi_root_semantics(
        boundary,
        compilation,
        request,
        early_game,
        selected_action_id=selected_action_id,
    )


def _compile_multi_root_semantics(
    boundary: PreparedReplayBoundary,
    compilation: ChronologicalKnowledgeCompilation,
    request: HSMEvaluationRequest,
    early_game: jnp.ndarray,
    *,
    selected_action_id: jnp.ndarray | None,
) -> CompiledMultiRootSemantics:
    """Emit historical clue roots into the canonical pre-fixed-point program."""

    projection = boundary.replay
    roots = compilation.roots
    action_axis = jnp.arange(MAX_ACTIONS, dtype=jnp.int16)
    historical_root = roots.valid & (roots.root_boundary < request.target_boundary)
    historical_legal = historical_root[:, None] & (
        action_axis[None, :] == roots.accepted_action_id[:, None]
    )
    root_legal_action_mask = historical_legal
    root_count = roots.valid.size
    source_transition_count = max(root_count - 1, 1)
    transition_axis = jnp.arange(source_transition_count, dtype=jnp.int16)
    root_source_transition_mask = roots.valid[:, None] & (
        transition_axis[None, :] < roots.root_boundary[:, None]
    )

    program, source_by_transition, sources_within_capacity = install_clue_sources(
        compilation.program,
        projection,
        request.target_boundary,
        transition_capacity=source_transition_count,
    )
    historical_tape, historical_clue_contexts = compile_historical_semantic_tape(
        boundary,
        request.target_boundary,
        jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_),
        transition_capacity=source_transition_count,
    )

    def emit_root(carry, root_id):
        """Append one root's clue plan while preserving a contiguous slice."""

        current_program, all_within_capacity = carry
        root_boundary = roots.root_boundary[root_id]
        root_actor = roots.historical_actor[root_id]
        root_valid = (
            roots.valid[root_id]
            & historical_root[root_id]
            & (root_actor >= 0)
            & jnp.any(root_legal_action_mask[root_id])
        )

        def emit_valid(_: None):
            root_request = request.replace(
                target_boundary=root_boundary,
                legal_action_mask=root_legal_action_mask[root_id],
            )
            historical_replay = replay_relationships_at_boundary(
                historical_tape,
                root_boundary,
            )
            emitted_program, within_capacity = compile_clue_action_plan(
                boundary,
                root_request,
                current_program,
                root_actor,
                historical_replay,
                historical_clue_contexts,
                source_by_transition,
                retained_action_id=roots.accepted_action_id[root_id],
            )
            return (
                emitted_program,
                all_within_capacity
                & historical_replay.relationships.within_capacity
                & within_capacity,
            )

        def emit_invalid(_: None):
            return (
                current_program,
                all_within_capacity,
            )

        emitted_program, within_capacity = lax.cond(
            root_valid,
            emit_valid,
            emit_invalid,
            operand=None,
        )
        return (emitted_program, within_capacity), None

    (program, within_capacity), _ = lax.scan(
        emit_root,
        (program, sources_within_capacity),
        jnp.arange(root_count, dtype=jnp.int32),
    )
    return CompiledMultiRootSemantics(
        program=program,
        roots=roots,
        historical_dependencies=HistoricalSourceDependencies(
            outer_observer=roots.outer_observer,
            root_valid=roots.valid,
            root_boundary=roots.root_boundary,
            root_actor=roots.historical_actor,
            accepted_action_id=roots.accepted_action_id,
            root_legal_action_mask=root_legal_action_mask,
            root_source_transition_mask=root_source_transition_mask,
        ),
        source_by_transition=source_by_transition,
        early_game=early_game,
        within_capacity=within_capacity,
    )


def finalize_current_semantics(
    boundary: PreparedReplayBoundary,
    compilation: ChronologicalKnowledgeCompilation,
    request: HSMEvaluationRequest,
    multi_root: CompiledMultiRootSemantics,
    disabled_source_transitions: jnp.ndarray,
    *,
    selected_action_id: jnp.ndarray | None,
) -> CompiledMultiRootSemantics:
    """Append current semantics from the resolved canonical Source lifecycle.

    Args:
        boundary: Prepared observer-relative replay and physical evidence.
        compilation: Literal chronological knowledge and current hand domains.
        request: Current target boundary, observer, and legal action catalogue.
        multi_root: Historical-only semantic program and canonical Sources.
        disabled_source_transitions: ``[MAX_TRANSITIONS]`` Mistaken mask from
            the historical fixed point.
        selected_action_id: Optional single action retained by training; the
            profiler passes ``None`` to retain every legal candidate.

    Returns:
        The same canonical program with current clue, relationship, and
        Play/Discard rows appended from a masked tape. Historical rows retain
        their original Source IDs and stable relationship identities.
    """

    transition_capacity = multi_root.historical_dependencies.root_source_transition_mask.shape[1]
    historical_tape, historical_clue_contexts = compile_historical_semantic_tape(
        boundary,
        request.target_boundary,
        disabled_source_transitions,
        transition_capacity=transition_capacity,
    )
    current_replay = replay_relationships_at_boundary(
        historical_tape,
        request.target_boundary,
    )
    roots = multi_root.roots
    current_root = roots.valid & (roots.root_boundary == request.target_boundary)
    current_root_valid = jnp.any(current_root)
    current_root_index = jnp.argmax(current_root).astype(jnp.int32)

    def append_current_clue(program: GuardedTemporalConstraintProgram):
        """Append the sole valid current root's legal clue meanings."""

        emitted, within_capacity = compile_clue_action_plan(
            boundary,
            request,
            program,
            roots.historical_actor[current_root_index],
            current_replay,
            historical_clue_contexts,
            multi_root.source_by_transition,
            retained_action_id=selected_action_id,
        )
        return emitted, within_capacity

    program, clue_within_capacity = lax.cond(
        current_root_valid,
        append_current_clue,
        lambda program: (program, jnp.asarray(True)),
        multi_root.program,
    )
    program, play_discard_within_capacity = append_current_play_discard_plan(
        program,
        boundary,
        request,
        current_replay,
        compilation.candidate_identity_masks,
        multi_root.early_game,
        retained_action_id=selected_action_id,
    )
    return multi_root.replace(
        program=program,
        within_capacity=(
            multi_root.within_capacity
            & current_replay.relationships.within_capacity
            & clue_within_capacity
            & play_discard_within_capacity
        ),
    )
