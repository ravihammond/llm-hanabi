"""Compile observer-relative chronological knowledge into exact solver input.

This owner binds prepared actor hands, historical Sources, knowledge frames,
physical predicates, and multi-root semantic programs while preserving Stable
Card IDs and target/evidence Replay Boundary separation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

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
from ..rules.meaning import NUM_CLASSIFIERS, NUM_FOCUSED_MEANINGS
from ..solver.capacities import license_contribution_count
from ..history.chronology import HistoricalSourceDependencies

if TYPE_CHECKING:
    from ..solver.capacities import RuntimeShape

from ..solver.physical_predicates import (
    PhysicalPredicateSetOpportunities,
    pack_physical_predicate_sets,
)
from ..solver.knowledge import solve_knowledge_frame, solve_knowledge_queries
from ..solver.vocabulary import KnowledgeFrameKind
from ..solver.state import initialize_solver_state

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_RANK_ZERO_IDENTITY_MASK = sum(1 << identity for identity in range(0, 25, 5))
_FRAME_KIND_COUNT = len(KnowledgeFrameKind)
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.uint8)
_LICENSE_CONTRIBUTION_COUNT = license_contribution_count(MAX_HAND_SIZE)
_MAX_PLAY_PREREQUISITES = MAX_HAND_SIZE
_MAX_HISTORICAL_FOCUS_LANES = 5
_PHYSICAL_SEMANTIC_VARIANT_COUNT = MAX_PLAYERS + 1
from .knowledge import project_base_knowledge
from ..rules.clues.physical import (
    empty_clue_physical_semantic_opportunities,
    empty_guarded_clue_license_opportunities,
)
from ..rules.clues.licenses import compile_clue_action_license_opportunities
from ..rules.relationships.license_packing import pack_action_license_opportunities
from ..rules.relationships.projection import map_valid_prefix
from ..solver.knowledge_plan import (
    CompiledCluePhysicalSemantics,
    CompiledSemanticRootIndex,
    compile_guarded_program,
    knowledge_frame_id,
)
from ..solver.executable import GuardedTemporalConstraintProgram
from ..solver.license_opportunities import (
    CORRELATED_DUPLICATE_PREDICATE_COUNT,
    ROOT_PHYSICAL_SEMANTIC_SET_COUNT,
    ActionLicenseOpportunities,
    CorrelatedGoodTouchDuplicateOpportunities,
    RootActionLicenseOpportunities,
)
from ..history.semantic_tape import compile_historical_semantic_tape
from ..solver.state import SolverState


@struct.dataclass
class ChronologicalKnowledgeCompilation:
    """Transient guarded program and current observer knowledge projection."""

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
        root_focused_meaning_action_id: Action owning each focused meaning.
        root_focused_meaning_valid: Validity of each focused meaning.
        root_focused_meaning_physical_card_id: Optional physical subject card.
        root_focused_meaning_identity_mask: Activating physical domain.
        clue_physical_semantics: Packed guarded clue predicate references.
        physical_semantics_within_capacity: Whether all predicates fit.
    """

    program: GuardedTemporalConstraintProgram
    roots: CompiledSemanticRootIndex
    historical_dependencies: HistoricalSourceDependencies
    root_focused_meaning_action_id: jnp.ndarray
    root_focused_meaning_valid: jnp.ndarray
    root_focused_meaning_physical_card_id: jnp.ndarray
    root_focused_meaning_identity_mask: jnp.ndarray
    clue_physical_semantics: CompiledCluePhysicalSemantics
    physical_semantics_within_capacity: jnp.ndarray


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
    root_hand_valid, root_hand_card_ids, root_candidate_masks = map_valid_prefix(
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
    *,
    selected_action_id: jnp.ndarray | None = None,
    selected_license_capacity: int | None = None,
) -> CompiledMultiRootSemantics:
    """Build the fixed root/action/source index for semantic row compilation.

    Base semantics stage one independent Counterfactual Post-Clue Projection
    for each authority-provided legal action. Historical roots expose exactly
    their accepted Canonical Action. When ``selected_action_id`` is supplied,
    only that current-root action is packed into the exact-solver license table;
    sibling candidate meanings are not part of its relevance slice.
    """

    return _compile_multi_root_semantics(
        boundary,
        compilation,
        request,
        selected_action_id=selected_action_id,
        selected_license_capacity=selected_license_capacity,
    )


def _compile_multi_root_semantics(
    boundary: PreparedReplayBoundary,
    compilation: ChronologicalKnowledgeCompilation,
    request: HSMEvaluationRequest,
    *,
    selected_action_id: jnp.ndarray | None,
    selected_license_capacity: int | None,
) -> CompiledMultiRootSemantics:
    """Compile semantic rows for one static history class.

    Args:
        selected_action_id: Optional runtime action used only to compact
            current-root licenses. It never narrows base legal-action semantics.
        selected_license_capacity: Static proof bound for every license row
            belonging to one retained action.
    """
    projection = boundary.replay
    roots = compilation.roots
    action_axis = jnp.arange(MAX_ACTIONS, dtype=jnp.int16)
    historical_root = roots.valid & (roots.root_boundary < request.target_boundary)
    current_root = roots.valid & (roots.root_boundary == request.target_boundary)
    historical_legal = historical_root[:, None] & (
        action_axis[None, :] == roots.accepted_action_id[:, None]
    )
    current_legal = current_root[:, None] & request.legal_action_mask[None, :]
    root_legal_action_mask = historical_legal | current_legal
    root_count = roots.valid.shape[0]
    source_transition_count = max(root_count - 1, 1)
    transition_axis = jnp.arange(source_transition_count, dtype=jnp.int16)
    root_source_transition_mask = roots.valid[:, None] & (
        transition_axis[None, :] < roots.root_boundary[:, None]
    )
    opportunity_shape = (
        _LICENSE_CONTRIBUTION_COUNT,
        NUM_CLASSIFIERS,
        1 if selected_action_id is not None else MAX_ACTIONS,
    )
    focused_meaning_shape = (opportunity_shape[-1], NUM_FOCUSED_MEANINGS)
    duplicate_shape = (CORRELATED_DUPLICATE_PREDICATE_COUNT, opportunity_shape[-1])
    empty_ordinary_opportunities = ActionLicenseOpportunities(
        valid=jnp.zeros(opportunity_shape, dtype=jnp.bool_),
        positive=jnp.zeros(opportunity_shape, dtype=jnp.bool_),
        kind=jnp.zeros(opportunity_shape, dtype=jnp.uint8),
        decision_id=jnp.full(opportunity_shape, -1, dtype=jnp.int32),
        guard_id=jnp.full(opportunity_shape, -1, dtype=jnp.int32),
        source_transition_index=jnp.full(opportunity_shape, -1, dtype=jnp.int16),
        required_source_count=jnp.zeros(opportunity_shape, dtype=jnp.int32),
        required_source_transition_indices=jnp.full(
            opportunity_shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int16
        ),
        physical_predicate_count=jnp.zeros(opportunity_shape, dtype=jnp.int32),
        physical_card_ids=jnp.full(
            opportunity_shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int32
        ),
        physical_identity_masks=jnp.zeros(
            opportunity_shape + (MAX_HAND_SIZE,), dtype=jnp.uint32
        ),
        physical_predicate_set_count=jnp.zeros(opportunity_shape, dtype=jnp.int32),
        physical_predicate_set_handle=jnp.full(
            opportunity_shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int32
        ),
        physical_predicate_set_expected=jnp.ones(
            opportunity_shape + (MAX_HAND_SIZE,), dtype=jnp.bool_
        ),
        focused_meaning_valid=jnp.zeros(focused_meaning_shape, dtype=jnp.bool_),
        focused_meaning_physical_card_id=jnp.full(
            focused_meaning_shape, -1, dtype=jnp.int32
        ),
        focused_meaning_identity_mask=jnp.zeros(
            focused_meaning_shape, dtype=jnp.uint32
        ),
    )
    empty_opportunities = RootActionLicenseOpportunities(
        ordinary=empty_ordinary_opportunities,
        correlated_good_touch_duplicates=CorrelatedGoodTouchDuplicateOpportunities(
            valid=jnp.zeros(duplicate_shape, dtype=jnp.bool_),
            new_card_id=jnp.full(duplicate_shape, -1, dtype=jnp.int32),
            gotten_card_id=jnp.full(duplicate_shape, -1, dtype=jnp.int32),
            identity_mask=jnp.zeros(duplicate_shape, dtype=jnp.uint32),
        ),
        clue_physical_semantics=empty_clue_physical_semantic_opportunities(),
        guarded_clue_licenses=empty_guarded_clue_license_opportunities(),
    )
    disabled_none = jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_)
    historical_semantic_tape = compile_historical_semantic_tape(
        boundary,
        request.target_boundary,
        disabled_none,
        transition_capacity=source_transition_count,
    )

    def compile_root(root_id: jnp.ndarray) -> RootActionLicenseOpportunities:
        """Compile Action License opportunities for one valid semantic root."""

        root_boundary = roots.root_boundary[root_id]
        root_actor = roots.historical_actor[root_id]
        root_valid = (
            roots.valid[root_id]
            & (root_boundary <= request.target_boundary)
            & (root_actor >= 0)
            & jnp.any(root_legal_action_mask[root_id])
        )

        def compile_valid(_: None) -> RootActionLicenseOpportunities:
            """Compile one root from its prepared actor-relative hand evidence."""

            root_request = request.replace(
                target_boundary=root_boundary,
                legal_action_mask=root_legal_action_mask[root_id],
            )
            root_compilation = compilation.replace(
                hand_valid=roots.hand_valid[root_id],
                hand_card_ids=roots.hand_card_ids[root_id],
                candidate_identity_masks=roots.candidate_identity_masks[root_id],
            )
            retained_action_id = (
                jnp.where(
                    historical_root[root_id],
                    roots.accepted_action_id[root_id],
                    selected_action_id,
                )
                if selected_action_id is not None
                else None
            )
            base = project_base_knowledge(
                boundary,
                root_request,
                root_compilation,
                disabled_none,
                root_actor,
                historical_semantic_tape=historical_semantic_tape,
            )
            return compile_clue_action_license_opportunities(
                boundary,
                root_request,
                base.result,
                root_actor,
                base.historical_replay,
                retained_action_id=retained_action_id,
            )

        return lax.cond(
            root_valid, compile_valid, lambda _: empty_opportunities, operand=None
        )

    root_opportunities = map_valid_prefix(
        roots.valid, empty_opportunities, compile_root
    )
    ordinary_opportunities = root_opportunities.ordinary
    root_physical_opportunities = root_opportunities.clue_physical_semantics
    flat_physical_opportunities = PhysicalPredicateSetOpportunities(
        set_valid=root_physical_opportunities.set_opportunities.set_valid.reshape(-1),
        clauses=jax.tree.map(
            lambda value: value.reshape(
                (-1,) + value.shape[-2:]
                if value.ndim >= 4
                else (-1,) + value.shape[-1:]
            ),
            root_physical_opportunities.set_opportunities.clauses,
        ),
    )
    packed_physical_semantics = pack_physical_predicate_sets(
        compilation.program.physical_predicate_sets, flat_physical_opportunities
    )
    root_physical_predicate_set_ids = (
        packed_physical_semantics.opportunity_set_id.reshape(
            root_count, _MAX_HISTORICAL_FOCUS_LANES, _PHYSICAL_SEMANTIC_VARIANT_COUNT
        )
    )
    compiled_clue_physical_semantics = CompiledCluePhysicalSemantics(
        focus_identity_mask=root_physical_opportunities.focus_identity_mask,
        predicate_set_id=root_physical_predicate_set_ids,
        focus_card_id=root_physical_opportunities.focus_card_id,
        finesse_valid=root_physical_opportunities.finesse_valid,
        finesse_owner=root_physical_opportunities.finesse_owner,
        finesse_card_id=root_physical_opportunities.finesse_card_id,
        finesse_prerequisite_count=root_physical_opportunities.finesse_prerequisite_count,
        finesse_prerequisite_card_ids=root_physical_opportunities.finesse_prerequisite_card_ids,
        finesse_prerequisite_identity_masks=root_physical_opportunities.finesse_prerequisite_identity_masks,
        two_save_valid=root_physical_opportunities.two_save_valid,
        save_principle_valid=root_physical_opportunities.save_principle_valid,
    )
    source_capacity = compilation.program.sources.valid.size
    source_axis = jnp.arange(source_capacity, dtype=jnp.int32)
    source_transition_valid = (transition_axis < request.target_boundary) & (
        (
            projection.transition_action_kind[:source_transition_count]
            == int(ActionKind.REVEAL_COLOR)
        )
        | (
            projection.transition_action_kind[:source_transition_count]
            == int(ActionKind.REVEAL_RANK)
        )
    )
    source_count = jnp.sum(source_transition_valid, dtype=jnp.int32)
    source_transition_indices = jnp.nonzero(
        source_transition_valid, size=source_capacity, fill_value=0
    )[0]
    source_valid = source_axis < source_count
    sources = compilation.program.sources.replace(
        count=source_count,
        valid=source_valid,
        literal=jnp.zeros_like(compilation.program.sources.literal),
        source_transition_index=jnp.where(
            source_valid, source_transition_indices, 0
        ).astype(jnp.int16),
        available_from_boundary=jnp.where(
            source_valid, source_transition_indices + 1, 0
        ).astype(jnp.int16),
    )
    source_by_transition = (
        jnp.full((MAX_TRANSITIONS,), -1, dtype=jnp.int32)
        .at[jnp.where(source_valid, source_transition_indices, MAX_TRANSITIONS)]
        .set(source_axis, mode="drop")
    )
    license_capacity = compilation.program.action_licenses.valid.size
    if selected_action_id is not None:
        if selected_license_capacity is None:
            raise ValueError(
                "selected-action license compilation requires a valid row bound"
            )
        if selected_license_capacity <= 0:
            raise ValueError(
                "selected-action license compilation requires a valid row bound"
            )
    if selected_action_id is not None:
        retained_action_by_root = jnp.where(
            historical_root, roots.accepted_action_id, selected_action_id
        ).astype(jnp.int16)
        root_focused_meaning_action_id = retained_action_by_root[:, None]
        action_ids_by_root = retained_action_by_root[:, None]
    else:
        root_focused_meaning_action_id = jnp.broadcast_to(
            action_axis[None, :], (root_count, MAX_ACTIONS)
        )
        action_ids_by_root = jnp.broadcast_to(
            action_axis[None, :], (root_count, MAX_ACTIONS)
        )
    packed_licenses = pack_action_license_opportunities(
        root_opportunities,
        action_license_template=compilation.program.action_licenses,
        root_boundaries=roots.root_boundary,
        action_ids_by_root=action_ids_by_root,
        source_by_transition=source_by_transition,
        physical_predicate_set_ids_by_root=root_physical_predicate_set_ids.reshape(
            root_count, ROOT_PHYSICAL_SEMANTIC_SET_COUNT
        ),
    )
    roots = roots.replace(
        license_start=packed_licenses.root_start,
        license_count=packed_licenses.root_count,
    )
    program = compilation.program.replace(
        action_licenses=packed_licenses.table,
        sources=sources,
        physical_predicate_sets=packed_physical_semantics.table,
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
        root_focused_meaning_action_id=root_focused_meaning_action_id,
        root_focused_meaning_valid=ordinary_opportunities.focused_meaning_valid,
        root_focused_meaning_physical_card_id=ordinary_opportunities.focused_meaning_physical_card_id,
        root_focused_meaning_identity_mask=ordinary_opportunities.focused_meaning_identity_mask,
        clue_physical_semantics=compiled_clue_physical_semantics,
        physical_semantics_within_capacity=packed_physical_semantics.within_capacity,
    )
