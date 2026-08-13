"""Historical ownership for exact H-Group solving."""

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp
from jax import lax

from ..replay.limits import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_TRANSITIONS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from ..rules.meaning import NUM_CLASSIFIERS
from .hierarchy import reduce_hierarchy
from .executable import GuardedTemporalConstraintProgram
from .license_schema import ActionLicenseTable
from .predicate_schema import PhysicalPredicateSetTable
from .vocabulary import (
    KnowledgeFrameKind,
    LicenseKind,
)

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
from .cache import DEFAULT_KNOWLEDGE_CACHE_CAPACITY

_COPY_SLOT_IDENTITIES = jnp.asarray(
    [
        identity
        for identity, count in enumerate(STANDARD_IDENTITY_COPY_COUNTS)
        for _ in range(count)
    ],
    dtype=jnp.int8,
)

from .cache import KnowledgeWorkCache, empty_knowledge_work_cache
from .decisions import (
    _canonical_decision_keys,
    _derived_knowledge_query_decisions,
    _run_sequential_decision_search,
    _scoped_relevant_decisions,
)
from .knowledge import (
    _has_feasible_frame_candidate,
    _solve_knowledge_frame_cached,
    _solve_knowledge_queries_cached,
)
from .predicates import (
    _physical_predicate_conjunction_holds,
    _physical_predicate_set_conjunction_truth,
    _predicate_formula_gate_holds,
    _required_sources_are_active,
    _source_is_active,
    physical_predicate_set_truth,
    predicate_formula_truth,
)
from .results import (
    ExactSemanticProgram,
    MultiRootExactSummary,
    _MultiRootInterpretationAggregate,
)
from .semantic_cells import (
    _compact_referenced_physical_predicate_sets,
    _formula_referenced_physical_predicate_sets,
    _physical_predicate_set_semantic_atoms,
    _physical_semantic_partition,
    _referenced_physical_predicate_sets,
    _semantic_cell_for_card,
)
from .state import GuardStatus, SolverState, initialize_solver_state
from .work import (
    _saturating_sum_counts,
    knowledge_work_counts,
    pad_profile_decision_axis,
    saturating_add_count,
    saturating_add_with_overflow,
)


def _compile_root_license_semantic_program(
    licenses: ActionLicenseTable,
    predicate_sets: PhysicalPredicateSetTable,
    predicate_formulas: Any | None = None,
    *,
    root_boundary: jnp.ndarray,
    legal_action_mask: jnp.ndarray,
    license_start: jnp.ndarray,
    license_count: jnp.ndarray,
    license_row_capacity: int | None = None,
    physical_predicate_width: int | None = None,
    physical_predicate_set_capacity: int | None = None,
) -> ExactSemanticProgram:
    """Pack physical predicates that can change one root's legal-action facts."""

    source_capacity, source_predicate_width = licenses.physical_card_ids.shape
    license_row_capacity = (
        source_capacity if license_row_capacity is None else license_row_capacity
    )
    physical_predicate_width = (
        source_predicate_width
        if physical_predicate_width is None
        else physical_predicate_width
    )
    physical_predicate_set_capacity = (
        predicate_sets.valid.size
        if physical_predicate_set_capacity is None
        else physical_predicate_set_capacity
    )
    if not 0 < license_row_capacity <= source_capacity:
        raise ValueError("root Action License capacity is invalid")
    if not 0 < physical_predicate_width <= source_predicate_width:
        raise ValueError("root physical predicate width is invalid")
    if not 0 < physical_predicate_set_capacity <= predicate_sets.valid.size:
        raise ValueError("root physical predicate-set capacity is invalid")

    relative_row = jnp.arange(license_row_capacity, dtype=jnp.int32)
    absolute_row = license_start + relative_row
    absolute_in_range = (absolute_row >= 0) & (absolute_row < source_capacity)
    safe_row = jnp.clip(absolute_row, 0, source_capacity - 1)
    predicate_axis = jnp.arange(physical_predicate_width, dtype=jnp.int32)
    action_id = licenses.action_id[safe_row, None]
    safe_action = jnp.clip(action_id, 0, MAX_ACTIONS - 1)
    physical_card_ids = licenses.physical_card_ids[
        safe_row,
        :physical_predicate_width,
    ]
    physical_identity_masks = licenses.physical_identity_masks[
        safe_row,
        :physical_predicate_width,
    ]
    valid = (
        absolute_in_range[:, None]
        & (relative_row[:, None] < license_count)
        & licenses.valid[safe_row, None]
        & (licenses.root_boundary[safe_row, None] == root_boundary)
        & (action_id >= 0)
        & (action_id < MAX_ACTIONS)
        & legal_action_mask[safe_action]
        & (predicate_axis[None, :] < licenses.physical_predicate_count[safe_row, None])
        & (physical_card_ids >= 0)
        & (physical_identity_masks != 0)
    )
    license_row_valid = jnp.any(valid, axis=1) | (
        absolute_in_range
        & (relative_row < license_count)
        & licenses.valid[safe_row]
        & (licenses.root_boundary[safe_row] == root_boundary)
        & (licenses.action_id[safe_row] >= 0)
        & (licenses.action_id[safe_row] < MAX_ACTIONS)
        & legal_action_mask[jnp.clip(licenses.action_id[safe_row], 0, MAX_ACTIONS - 1)]
        & (
            (licenses.physical_predicate_set_count[safe_row] > 0)
            | (licenses.formula_id[safe_row] >= 0)
        )
    )
    referenced_sets = _referenced_physical_predicate_sets(
        predicate_sets,
        (
            (
                license_row_valid,
                licenses.physical_predicate_set_count[safe_row],
                licenses.physical_predicate_set_ids[safe_row],
            ),
        ),
    )
    if predicate_formulas is not None:
        referenced_sets |= _formula_referenced_physical_predicate_sets(
            predicate_sets,
            predicate_formulas,
            (
                (
                    license_row_valid,
                    licenses.formula_id[safe_row],
                ),
            ),
        )
    set_atom_valid, set_atom_cards, set_atom_masks, sets_within_capacity = (
        _physical_predicate_set_semantic_atoms(
            predicate_sets,
            referenced_sets,
            row_capacity=physical_predicate_set_capacity,
        )
    )
    valid = jnp.concatenate((valid.reshape(-1), set_atom_valid))
    capacity = valid.size
    count = jnp.sum(valid, dtype=jnp.int32)
    selected = jnp.nonzero(valid, size=capacity, fill_value=0)[0]
    axis = jnp.arange(capacity, dtype=jnp.int32)
    prefix_valid = axis < count
    cards = jnp.concatenate((physical_card_ids.reshape(-1), set_atom_cards))[selected]
    masks = jnp.concatenate((physical_identity_masks.reshape(-1), set_atom_masks))[
        selected
    ]
    return ExactSemanticProgram(
        count=count,
        physical_card_id=jnp.where(prefix_valid, cards, -1),
        identity_mask=jnp.where(prefix_valid, masks, jnp.uint32(0)),
        within_capacity=sets_within_capacity,
    )


def _root_license_ranges(
    licenses: ActionLicenseTable,
    root_boundary: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Resolve each packed root-tagged Action License slice once per solve."""

    def resolve(boundary):
        matching = licenses.valid & (licenses.root_boundary == boundary)
        count = jnp.sum(matching, dtype=jnp.int32)
        start = jnp.argmax(matching).astype(jnp.int32)
        return jnp.where(count > 0, start, 0), count

    return jax.vmap(resolve)(root_boundary)


def _active_row_ids(valid: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Pack fixed-capacity row IDs and return their runtime valid count."""

    return (
        jnp.nonzero(valid, size=valid.size, fill_value=0)[0],
        jnp.sum(valid, dtype=jnp.int32),
    )


def _fold_row_ids(
    row_ids: jnp.ndarray,
    row_count: jnp.ndarray,
    body: Callable[[jnp.ndarray, Any], Any],
    initial: Any,
) -> Any:
    """Apply ``body`` only to the runtime-valid prefix of packed row IDs."""

    return lax.fori_loop(
        0,
        row_count,
        lambda offset, state: body(row_ids[offset], state),
        initial,
    )


def _program_without_disabled_sources(
    program: GuardedTemporalConstraintProgram,
    disabled_source_transitions: jnp.ndarray,
) -> GuardedTemporalConstraintProgram:
    """Disable convention-derived Source rows while preserving literal history."""

    sources = program.sources
    transition = sources.source_transition_index.astype(jnp.int32)
    transition_in_range = (transition >= 0) & (transition < MAX_TRANSITIONS)
    safe_transition = jnp.clip(transition, 0, MAX_TRANSITIONS - 1)
    disabled = transition_in_range & disabled_source_transitions[safe_transition]
    return program.replace(
        sources=sources.replace(
            valid=sources.valid & (sources.literal | ~disabled),
        )
    )


def _resolve_multi_root_frames(
    program: GuardedTemporalConstraintProgram,
    *,
    outer_observer: jnp.ndarray,
    root_valid: jnp.ndarray,
    root_boundary: jnp.ndarray,
    root_actor: jnp.ndarray,
    root_legal_action_mask: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Resolve every root to the immutable outer observer's ONTIC frame."""

    frames = program.knowledge_frames

    def resolve(boundary: jnp.ndarray):
        matches = (
            frames.valid
            & (frames.kind == int(KnowledgeFrameKind.ONTIC))
            & (frames.boundary == boundary)
            & (frames.observer_player == outer_observer)
        )
        return jnp.any(matches), jnp.argmax(matches).astype(jnp.int32)

    frame_exists, frame_id = jax.vmap(resolve)(root_boundary)
    exact_root_valid = (
        root_valid
        & (root_boundary >= 0)
        & (root_actor >= 0)
        & jnp.any(root_legal_action_mask, axis=1)
        & frame_exists
    )
    return exact_root_valid, frame_id


def _multi_root_rule_violation(
    program: GuardedTemporalConstraintProgram,
    licenses: ActionLicenseTable,
    *,
    frame_id: jnp.ndarray,
    root_boundary: jnp.ndarray,
    legal_action_mask: jnp.ndarray,
    source_transition_mask: jnp.ndarray,
    disabled_source_transitions: jnp.ndarray,
    license_start: jnp.ndarray,
    license_count: jnp.ndarray,
    state: SolverState,
    physical_identity_domains: jnp.ndarray,
) -> jnp.ndarray:
    """Reduce one exact semantic cell to its root-local rule violations."""

    empty = jnp.zeros((NUM_CLASSIFIERS, MAX_ACTIONS), dtype=jnp.bool_)
    end = jnp.minimum(license_start + license_count, licenses.valid.size)
    transition_count = source_transition_mask.shape[0]
    predicate_set_truth = physical_predicate_set_truth(
        program.physical_predicate_sets,
        physical_identity_domains,
    )
    formula_truth = predicate_formula_truth(
        program,
        frame_id,
        state,
        physical_identity_domains,
        predicate_set_truth=predicate_set_truth,
    )

    def reduce_license(row_id, reducers):
        """Fold one root-local violation license into asserted/retracted masks.

        A row contributes only when every chronological Source, Decision,
        Guard, physical predicate, and formula gate is active for the exact
        semantic cell. Negative rows retract matching positive contributions
        without changing Literal or Grounded Facts.
        """

        asserted, retracted = reducers
        guard_id = licenses.guard_id[row_id]
        safe_guard = jnp.maximum(guard_id, 0)
        guard_active = (guard_id < 0) | (
            program.guards.valid[safe_guard]
            & (state.guard_status[safe_guard] == int(GuardStatus.TRUE))
        )
        decision_id = licenses.decision_id[row_id]
        safe_decision = jnp.maximum(decision_id, 0)
        decision_active = (decision_id < 0) | (
            program.decisions.valid[safe_decision]
            & (state.decision_domains[safe_decision] == jnp.uint32(2))
        )
        source_id = licenses.source_id[row_id]
        safe_source = jnp.maximum(source_id, 0)
        source_transition = program.sources.source_transition_index[safe_source].astype(
            jnp.int32
        )
        transition_in_range = (source_transition >= 0) & (
            source_transition < transition_count
        )
        safe_transition = jnp.clip(source_transition, 0, transition_count - 1)
        chronological_source = (
            transition_in_range
            & source_transition_mask[safe_transition]
            & ~disabled_source_transitions[safe_transition]
        )
        source_active = (source_id < 0) | (
            _source_is_active(program, state, source_id, frame_id)
            & (program.sources.literal[safe_source] | chronological_source)
        )
        required_source_ids = licenses.required_source_ids[row_id]
        required_source_count = licenses.required_source_count[row_id]
        required_slot = (
            jnp.arange(required_source_ids.shape[0], dtype=jnp.int32)
            < required_source_count
        )
        safe_required_source = jnp.clip(
            required_source_ids,
            0,
            program.sources.valid.shape[0] - 1,
        )
        required_transition = program.sources.source_transition_index[
            safe_required_source
        ].astype(jnp.int32)
        required_transition_in_range = (required_transition >= 0) & (
            required_transition < transition_count
        )
        safe_required_transition = jnp.clip(
            required_transition,
            0,
            transition_count - 1,
        )
        required_chronological_source = program.sources.literal[
            safe_required_source
        ] | (
            required_transition_in_range
            & source_transition_mask[safe_required_transition]
            & ~disabled_source_transitions[safe_required_transition]
        )
        required_sources_active = _required_sources_are_active(
            program,
            state,
            required_source_ids,
            required_source_count,
            frame_id,
        ) & jnp.all(~required_slot | required_chronological_source)
        physical_active = _physical_predicate_conjunction_holds(
            licenses.physical_predicate_count[row_id],
            licenses.physical_card_ids[row_id],
            licenses.physical_identity_masks[row_id],
            physical_identity_domains,
        )
        predicate_sets_active = _physical_predicate_set_conjunction_truth(
            program.physical_predicate_sets,
            licenses.physical_predicate_set_count[row_id],
            licenses.physical_predicate_set_ids[row_id],
            licenses.physical_predicate_set_expected[row_id],
            physical_identity_domains,
            predicate_set_truth,
        )[1]
        formula_active = _predicate_formula_gate_holds(
            formula_truth,
            licenses.formula_id[row_id],
            licenses.formula_expected[row_id],
        )
        action_id = licenses.action_id[row_id]
        classifier_id = licenses.classifier_id[row_id]
        safe_action = jnp.clip(action_id, 0, MAX_ACTIONS - 1)
        safe_classifier = jnp.clip(
            classifier_id,
            0,
            NUM_CLASSIFIERS - 1,
        )
        active = (
            licenses.valid[row_id]
            & (licenses.root_boundary[row_id] == root_boundary)
            & (action_id >= 0)
            & (action_id < MAX_ACTIONS)
            & legal_action_mask[safe_action]
            & (classifier_id >= 0)
            & (classifier_id < NUM_CLASSIFIERS)
            & guard_active
            & decision_active
            & source_active
            & required_sources_active
            & physical_active
            & predicate_sets_active
            & formula_active
            & (licenses.kind[row_id] == int(LicenseKind.VIOLATION))
        )
        asserted = asserted.at[safe_classifier, safe_action].max(
            active & licenses.positive[row_id]
        )
        retracted = retracted.at[safe_classifier, safe_action].max(
            active & ~licenses.positive[row_id]
        )
        return asserted, retracted

    asserted, retracted = lax.fori_loop(
        license_start,
        end,
        reduce_license,
        (empty, empty),
    )
    return jnp.any((asserted & ~retracted) & legal_action_mask[None, :], axis=1)


def _stream_multi_root_symbolic_cells(
    program: GuardedTemporalConstraintProgram,
    licenses: ActionLicenseTable,
    *,
    root_id: jnp.ndarray,
    frame_id: jnp.ndarray,
    root_boundary: jnp.ndarray,
    legal_action_mask: jnp.ndarray,
    source_transition_mask: jnp.ndarray,
    disabled_source_transitions: jnp.ndarray,
    license_start: jnp.ndarray,
    license_count: jnp.ndarray,
    semantic_program: ExactSemanticProgram,
    state: SolverState,
    aggregate: _MultiRootInterpretationAggregate,
    work: KnowledgeWorkCache,
    knowledge_queries_enabled: bool,
) -> tuple[_MultiRootInterpretationAggregate, KnowledgeWorkCache]:
    """Stream one root's exact symbolic physical cells into fused reducers."""

    solution, work = _solve_knowledge_frame_cached(
        program,
        frame_id,
        state,
        work,
    )
    semantic_axis = jnp.arange(
        semantic_program.physical_card_id.size,
        dtype=jnp.int32,
    )
    semantic_row_valid = semantic_axis < semantic_program.count
    safe_physical_cards = jnp.maximum(semantic_program.physical_card_id, 0)
    semantic_card = (
        jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
        .at[safe_physical_cards]
        .max(semantic_row_valid, mode="drop")
        & solution.card_valid
    )
    cards = jnp.nonzero(semantic_card, size=MAX_CARDS, fill_value=0)[0]
    card_count = jnp.sum(semantic_card, dtype=jnp.int32)
    assignment = jnp.full((MAX_CARDS,), -1, dtype=jnp.int8)
    physical_cursors = jnp.zeros((MAX_CARDS,), dtype=jnp.uint32)

    def retain_candidate(
        candidate: jnp.ndarray,
        current: tuple[_MultiRootInterpretationAggregate, KnowledgeWorkCache],
    ) -> tuple[_MultiRootInterpretationAggregate, KnowledgeWorkCache]:
        current_aggregate, current_work = current
        physical_identity_domains = _physical_semantic_partition(
            semantic_program,
            solution.identity_domains,
            candidate,
        )
        constrained, current_work = _solve_knowledge_frame_cached(
            program,
            frame_id,
            state,
            current_work,
            assumed_identity_domains=physical_identity_domains,
        )
        attempted, attempted_overflow = saturating_add_with_overflow(
            current_work.semantic_cells_attempted,
            jnp.int32(1),
        )
        verified = (
            state.consistent
            & constrained.satisfiable
            & _has_feasible_frame_candidate(
                program,
                frame_id,
                state,
                constrained,
            )
        )
        verified_count, verified_overflow = saturating_add_with_overflow(
            current_work.semantic_cells_verified,
            verified.astype(jnp.int32),
        )
        current_work = current_work.replace(
            semantic_cells_attempted=attempted,
            semantic_cells_verified=verified_count,
            semantic_cell_counter_overflow=(
                current_work.semantic_cell_counter_overflow
                | attempted_overflow
                | verified_overflow
            ),
        )
        rule_violation = _multi_root_rule_violation(
            program,
            licenses,
            frame_id=frame_id,
            root_boundary=root_boundary,
            legal_action_mask=legal_action_mask,
            source_transition_mask=source_transition_mask,
            disabled_source_transitions=disabled_source_transitions,
            license_start=license_start,
            license_count=license_count,
            state=state,
            physical_identity_domains=constrained.identity_domains,
        )
        final_violation = reduce_hierarchy(
            jnp.zeros_like(rule_violation),
            rule_violation,
        ).violation

        def retain(
            value: _MultiRootInterpretationAggregate,
        ) -> _MultiRootInterpretationAggregate:
            first = value.count[root_id] == 0
            return value.replace(
                count=value.count.at[root_id].set(
                    saturating_add_count(value.count[root_id], jnp.int32(1))
                ),
                universal_rule_violation=value.universal_rule_violation.at[root_id].set(
                    jnp.where(
                        first,
                        rule_violation,
                        value.universal_rule_violation[root_id] & rule_violation,
                    )
                ),
                universal_final_violation=value.universal_final_violation.at[
                    root_id
                ].set(
                    jnp.where(
                        first,
                        final_violation,
                        value.universal_final_violation[root_id] & final_violation,
                    )
                ),
            )

        current_aggregate = lax.cond(
            verified,
            retain,
            lambda value: value,
            current_aggregate,
        )
        return current_aggregate, current_work

    def physical_condition(search_state):
        _, _, _, _, done = search_state
        return ~done

    def physical_body(search_state):
        depth, current_assignment, current_cursors, current, _ = search_state

        def empty_semantic_frame(_):
            return (
                depth,
                current_assignment,
                current_cursors,
                retain_candidate(current_assignment, current),
                jnp.asarray(True),
            )

        def search_semantic_cards(_):
            card = cards[depth]
            identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
            bits = jnp.left_shift(
                jnp.uint32(1),
                identities.astype(jnp.uint32),
            )
            remaining = current_cursors[depth]
            eligible = (remaining & bits) != 0
            has_value = jnp.any(eligible)
            identity = jnp.argmax(eligible).astype(jnp.int8)
            cell = _semantic_cell_for_card(
                semantic_program,
                card_id=card,
                feasible_domain=solution.identity_domains[card],
                representative_identity=identity,
            )

            def choose(_):
                next_assignment = current_assignment.at[card].set(identity)
                next_cursors = current_cursors.at[depth].set(remaining & ~cell)
                leaf = depth + 1 == card_count
                next_current = lax.cond(
                    leaf,
                    lambda value: retain_candidate(next_assignment, value),
                    lambda value: value,
                    current,
                )
                next_depth = jnp.where(leaf, depth, depth + 1)
                next_cursors = lax.cond(
                    leaf,
                    lambda value: value,
                    lambda value: value.at[next_depth].set(
                        solution.identity_domains[cards[next_depth]]
                    ),
                    next_cursors,
                )
                return (
                    next_depth,
                    next_assignment,
                    next_cursors,
                    next_current,
                    jnp.asarray(False),
                )

            def backtrack(_):
                return (
                    jnp.maximum(depth - 1, 0),
                    current_assignment.at[card].set(-1),
                    current_cursors.at[depth].set(0),
                    current,
                    depth == 0,
                )

            return lax.cond(has_value, choose, backtrack, operand=None)

        return lax.cond(
            card_count == 0,
            empty_semantic_frame,
            search_semantic_cards,
            operand=None,
        )

    _, _, _, retained, _ = lax.while_loop(
        physical_condition,
        physical_body,
        (
            jnp.asarray(0, dtype=jnp.int32),
            assignment,
            physical_cursors.at[0].set(solution.identity_domains[cards[0]]),
            (aggregate, work),
            ~solution.satisfiable,
        ),
    )
    return retained


def _enumerate_multi_root_program(
    program: GuardedTemporalConstraintProgram,
    *,
    outer_observer: jnp.ndarray,
    root_valid: jnp.ndarray,
    root_boundary: jnp.ndarray,
    root_actor: jnp.ndarray,
    root_legal_action_mask: jnp.ndarray,
    root_source_transition_mask: jnp.ndarray,
    disabled_source_transitions: jnp.ndarray,
    reverse_values: bool,
    most_constrained_first: bool,
    enable_relevance_pruning: bool,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
    knowledge_queries_enabled: bool = True,
    license_row_capacity: int | None = None,
    physical_predicate_width: int | None = None,
    physical_predicate_set_capacity: int | None = None,
) -> MultiRootExactSummary:
    """Run one shared decision traversal for every exact semantic root.

    Args:
        program: One shared chronological guarded program.
        outer_observer: Immutable observer whose physical worlds are evaluated.
        root_valid: Compiler-owned valid semantic-root rows.
        root_boundary: Replay Boundary for each root.
        root_actor: Historical semantic actor for each root.
        root_legal_action_mask: Legal Canonical Actions for every root.
        root_source_transition_mask: Historical Sources available per root.
        disabled_source_transitions: Mistaken Action Sources disabled this pass.
        reverse_values: Whether finite values are enumerated in reverse.
        most_constrained_first: Whether narrower domains sort first.
        enable_relevance_pruning: Whether semantic don't-cares collapse.
        knowledge_cache_capacity: Rows in each request-local exact knowledge
            store. Zero disables reuse; fullness continues exact recomputation.
        knowledge_queries_enabled: Whether exact Knowledge Query rows are part
            of the static program shape.
        license_row_capacity: Static maximum Action License rows owned by one
            semantic root. ``None`` retains the generic full table.
        physical_predicate_width: Static physical predicate slots retained per
            Action License. ``None`` retains the generic full width.
        physical_predicate_set_capacity: Static physical-set rows addressable
            from one root. ``None`` retains the global table capacity.

    Returns:
        Per-root satisfiability, universal violations, and knowledge work.
    """

    licenses = program.action_licenses
    exact_root_valid, frame_ids = _resolve_multi_root_frames(
        program,
        outer_observer=outer_observer,
        root_valid=root_valid,
        root_boundary=root_boundary,
        root_actor=root_actor,
        root_legal_action_mask=root_legal_action_mask,
    )
    active_root_ids, active_root_count = _active_row_ids(exact_root_valid)
    frame_capacity = program.knowledge_frames.valid.size
    frame_in_range = (frame_ids >= 0) & (frame_ids < frame_capacity)
    safe_frame_ids = jnp.clip(frame_ids, 0, frame_capacity - 1)
    active_frames = (
        jnp.zeros_like(program.knowledge_frames.valid)
        .at[safe_frame_ids]
        .max(exact_root_valid & frame_in_range)
    )
    root_boundary_in_range = (root_boundary >= 0) & (root_boundary <= MAX_TRANSITIONS)
    safe_root_boundary = jnp.clip(root_boundary, 0, MAX_TRANSITIONS)
    active_root_boundaries = (
        jnp.zeros(
            (MAX_TRANSITIONS + 1,),
            dtype=jnp.bool_,
        )
        .at[safe_root_boundary]
        .max(exact_root_valid & root_boundary_in_range)
    )
    license_boundary = licenses.root_boundary.astype(jnp.int32)
    license_boundary_in_range = (license_boundary >= 0) & (
        license_boundary <= MAX_TRANSITIONS
    )
    safe_license_boundary = jnp.clip(license_boundary, 0, MAX_TRANSITIONS)
    active_licenses = (
        licenses.valid
        & license_boundary_in_range
        & active_root_boundaries[safe_license_boundary]
    )
    shared_predicate_set_capacity = (
        program.physical_predicate_sets.valid.size
        if physical_predicate_set_capacity is None
        else min(
            program.physical_predicate_sets.valid.size,
            root_valid.size * physical_predicate_set_capacity,
        )
    )
    program, shared_predicate_sets_within_capacity = (
        _compact_referenced_physical_predicate_sets(
            program,
            row_capacity=shared_predicate_set_capacity,
            license_row_requested=active_licenses,
            output_row_requested=jnp.zeros_like(program.output_contributions.valid),
            connection_row_requested=jnp.zeros_like(program.play_connections.valid),
        )
    )
    licenses = program.action_licenses
    license_start, license_count = _root_license_ranges(
        licenses,
        root_boundary,
    )
    semantic_programs = lax.map(
        lambda coordinate: _compile_root_license_semantic_program(
            licenses,
            program.physical_predicate_sets,
            program.predicate_formulas,
            root_boundary=coordinate[0],
            legal_action_mask=coordinate[1],
            license_start=coordinate[2],
            license_count=coordinate[3],
            license_row_capacity=license_row_capacity,
            physical_predicate_width=physical_predicate_width,
            physical_predicate_set_capacity=physical_predicate_set_capacity,
        ),
        (
            root_boundary,
            root_legal_action_mask,
            license_start,
            license_count,
        ),
    )
    root_semantics_within_capacity = semantic_programs.within_capacity
    semantic_working_sets_within_capacity = (
        shared_predicate_sets_within_capacity
        & jnp.all(~exact_root_valid | root_semantics_within_capacity)
    )
    exact_root_valid &= root_semantics_within_capacity
    active_root_ids, active_root_count = _active_row_ids(exact_root_valid)
    relevant = _scoped_relevant_decisions(
        program,
        active_frames=active_frames,
        active_licenses=active_licenses,
    )
    search_mask = (
        program.decisions.valid
        & (relevant | ~jnp.asarray(enable_relevance_pruning))
        & ~_derived_knowledge_query_decisions(program)
    )
    domain_width = lax.population_count(program.decisions.domain_mask).astype(jnp.int32)
    event_key, rule_key, card_key, kind_key, decision_key = _canonical_decision_keys(
        program
    )
    sentinel = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)

    def masked(key):
        return jnp.where(search_mask, key, sentinel)

    width_key = jnp.where(
        search_mask & jnp.asarray(most_constrained_first),
        domain_width,
        0,
    )
    decision_ids = jnp.lexsort(
        (
            masked(decision_key),
            masked(kind_key),
            masked(card_key),
            masked(rule_key),
            masked(event_key),
            masked(width_key),
        )
    )
    search_decision_count = jnp.sum(search_mask, dtype=jnp.int32)
    root = initialize_solver_state(program)
    empty = _MultiRootInterpretationAggregate(
        count=jnp.zeros_like(root_valid, dtype=jnp.int32),
        universal_rule_violation=jnp.zeros(
            root_valid.shape + (NUM_CLASSIFIERS,),
            dtype=jnp.bool_,
        ),
        universal_final_violation=jnp.zeros_like(root_valid),
    )

    def retain_leaf(
        state: SolverState,
        value: tuple[_MultiRootInterpretationAggregate, KnowledgeWorkCache],
    ) -> tuple[_MultiRootInterpretationAggregate, KnowledgeWorkCache]:
        aggregate, work = value
        if knowledge_queries_enabled:
            solved, work = lax.cond(
                program.knowledge_queries.count > 0,
                lambda current: _solve_knowledge_queries_cached(
                    program,
                    current[0],
                    current[1],
                ),
                lambda current: current,
                (state, work),
            )
        else:
            solved = state

        def retain_root(
            root_id: jnp.ndarray,
            current: tuple[_MultiRootInterpretationAggregate, KnowledgeWorkCache],
        ) -> tuple[_MultiRootInterpretationAggregate, KnowledgeWorkCache]:
            return lax.cond(
                exact_root_valid[root_id] & solved.consistent,
                lambda value: _stream_multi_root_symbolic_cells(
                    program,
                    licenses,
                    root_id=root_id,
                    frame_id=frame_ids[root_id],
                    root_boundary=root_boundary[root_id],
                    legal_action_mask=root_legal_action_mask[root_id],
                    source_transition_mask=root_source_transition_mask[root_id],
                    disabled_source_transitions=disabled_source_transitions,
                    license_start=license_start[root_id],
                    license_count=license_count[root_id],
                    semantic_program=ExactSemanticProgram(
                        count=semantic_programs.count[root_id],
                        physical_card_id=semantic_programs.physical_card_id[root_id],
                        identity_mask=semantic_programs.identity_mask[root_id],
                        within_capacity=semantic_programs.within_capacity[root_id],
                    ),
                    state=solved,
                    aggregate=value[0],
                    work=value[1],
                    knowledge_queries_enabled=knowledge_queries_enabled,
                ),
                lambda value: value,
                current,
            )

        return _fold_row_ids(
            active_root_ids,
            active_root_count,
            retain_root,
            (aggregate, work),
        )

    (aggregate, work), scheduler = _run_sequential_decision_search(
        program,
        root=root,
        decision_ids=decision_ids,
        search_decision_count=search_decision_count,
        aggregate=(
            empty,
            empty_knowledge_work_cache(
                program,
                capacity=knowledge_cache_capacity,
            ),
        ),
        retain_leaf=retain_leaf,
        reverse_values=reverse_values,
    )
    satisfiable = exact_root_valid & (aggregate.count > 0)
    work_counts = knowledge_work_counts(work).replace(
        decision_choice_attempts=scheduler.choice_attempt_count,
        immediately_inconsistent_choices=(
            scheduler.immediately_inconsistent_choice_count
        ),
        completed_residuals=scheduler.completed_branch_count,
        retained_interpretations=_saturating_sum_counts(aggregate.count),
        completed_state_reuses=scheduler.reused_residual_count,
        cache_misses=scheduler.cache_miss_count,
        cache_fallbacks=scheduler.cache_fallback_count,
        search_decision_mask=pad_profile_decision_axis(scheduler.search_decision_mask),
        per_decision_choice_attempts=pad_profile_decision_axis(
            scheduler.decision_choice_attempt_count
        ),
        per_decision_feasible_children=pad_profile_decision_axis(
            scheduler.decision_feasible_child_count
        ),
        per_decision_contradictory_children=pad_profile_decision_axis(
            scheduler.decision_contradictory_child_count
        ),
        per_decision_completed_residuals=pad_profile_decision_axis(
            scheduler.decision_completed_residual_count
        ),
        search_counter_overflow=(
            scheduler.counter_overflow | work.semantic_cell_counter_overflow
        ),
        per_decision_counter_overflow=pad_profile_decision_axis(
            scheduler.decision_counter_overflow
        ),
    )
    return MultiRootExactSummary(
        root_valid=exact_root_valid,
        satisfiable=satisfiable,
        universal_final_violation=(satisfiable & aggregate.universal_final_violation),
        universal_rule_violation_mask=(
            satisfiable[:, None] & aggregate.universal_rule_violation
        ),
        within_capacity=semantic_working_sets_within_capacity,
        knowledge_work=work_counts,
    )
