"""Solve one canonical action plan and project its supported public result.

Behavioral owners populate the guarded program before this module is called.
This module only selects the requested action-local rows, invokes an exact
solver, and reduces solver-supported output and relationship rows into the
fixed public projection schemas.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jax import lax

from ..replay.limits import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_TRANSITIONS,
)
from ..replay.preparation import PreparedReplayBoundary
from ..replay.projection import HSMEvaluationRequest
from ..rules.meaning import NUM_FOCUSED_MEANINGS
from ..rules.relationships.state import MAX_CONNECTIONS, MAX_OBLIGATIONS
from ..solver.action_licenses import compact_action_licenses
from ..solver.cache import (
    DEFAULT_COMPLETED_STATE_CAPACITY,
    DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
)
from ..solver.catalogue import (
    solve_exact_catalogue_program,
    solve_exact_selected_program,
)
from ..solver.executable import GuardedTemporalConstraintProgram
from ..solver.knowledge_plan import knowledge_frame_id
from ..solver.limits import MAX_DECISION_DIAGNOSTIC_ROWS
from ..solver.vocabulary import KnowledgeFrameKind, OutputKind
from .semantic import HSMResult
from .work import merge_knowledge_work_diagnostics, scheduler_knowledge_work_counts


def _pad_diagnostic_axis(
    values: jnp.ndarray, *, fill_value: int | bool = 0
) -> jnp.ndarray:
    """Pad a solver-shaped Decision axis to the public diagnostic capacity."""

    retained = min(values.shape[0], MAX_DECISION_DIAGNOSTIC_ROWS)
    padded = jnp.full(
        (MAX_DECISION_DIAGNOSTIC_ROWS,) + values.shape[1:],
        fill_value,
        dtype=values.dtype,
    )
    return padded.at[:retained].set(values[:retained])


def _disable_nonliteral_sources(
    program: GuardedTemporalConstraintProgram,
    request: HSMEvaluationRequest,
    disabled_source_transitions: jnp.ndarray,
) -> GuardedTemporalConstraintProgram:
    """Make retracted convention Sources unavailable at the target root."""

    sources = program.sources
    safe_transition = jnp.clip(
        sources.source_transition_index.astype(jnp.int32),
        0,
        MAX_TRANSITIONS - 1,
    )
    disabled = (
        sources.valid
        & ~sources.literal
        & (sources.source_transition_index >= 0)
        & disabled_source_transitions[safe_transition]
    )
    return program.replace(
        sources=sources.replace(
            available_from_boundary=jnp.where(
                disabled,
                request.target_boundary + jnp.int16(1),
                sources.available_from_boundary,
            ).astype(jnp.int16)
        )
    )


def _compact_target_action_licenses(
    program: GuardedTemporalConstraintProgram,
    request: HSMEvaluationRequest,
    *,
    catalogue_actions: bool,
    selected_action_id: jnp.ndarray | None,
    selected_license_capacity: int | None,
    selected_physical_predicate_width: int | None,
) -> tuple[GuardedTemporalConstraintProgram, jnp.ndarray]:
    """Retain only target-root licenses on the selected or catalogue axis."""

    licenses = program.action_licenses
    target_rows = licenses.valid & (
        licenses.root_boundary == request.target_boundary
    )
    if catalogue_actions:
        compact = compact_action_licenses(licenses, target_rows)
        return program.replace(action_licenses=compact), jnp.asarray(True)
    if selected_action_id is None:
        raise ValueError("selected aggregation requires one Canonical Action ID")
    if selected_license_capacity is None or selected_physical_predicate_width is None:
        raise ValueError("selected aggregation requires static license bounds")
    selected_rows = target_rows & (licenses.action_id == selected_action_id)
    raw_count = jnp.sum(selected_rows, dtype=jnp.int32)
    predicate_width_fits = jnp.all(
        ~selected_rows
        | (
            licenses.physical_predicate_count
            <= selected_physical_predicate_width
        )
    )
    compact = compact_action_licenses(
        licenses,
        selected_rows,
        capacity=selected_license_capacity,
        physical_predicate_width=selected_physical_predicate_width,
    )
    within_capacity = (
        (raw_count <= selected_license_capacity)
        & predicate_width_fits
        & (compact.count <= compact.valid.size)
    )
    return program.replace(action_licenses=compact), within_capacity


def _diagnostics_from_scheduler(
    result: HSMResult,
    exact: Any,
    *,
    represented_decision_count: jnp.ndarray,
    represented_query_count: jnp.ndarray,
    selected_invocation_count: jnp.ndarray,
) -> Any:
    """Project one exact scheduler into the bounded public diagnostics."""

    scheduler = exact.scheduler
    diagnostics = result.solver_diagnostics.replace(
        retained_interpretation_count=exact.retained_interpretation_count,
        decision_count=represented_decision_count,
        propagation_count=exact.propagation_count,
        exact_knowledge_query_count=represented_query_count,
        completed_branch_count=scheduler.completed_branch_count,
        reused_residual_count=scheduler.reused_residual_count,
        distinct_guard_reuse_count=scheduler.distinct_guard_reuse_count,
        cache_miss_count=scheduler.cache_miss_count,
        cache_fallback_count=scheduler.cache_fallback_count,
        selected_exact_solver_invocation_count=selected_invocation_count,
        decision_choice_attempt_count=scheduler.choice_attempt_count,
        immediately_inconsistent_choice_count=(
            scheduler.immediately_inconsistent_choice_count
        ),
        semantic_cell_attempt_count=scheduler.semantic_cell_attempt_count,
        semantic_cell_verified_count=scheduler.semantic_cell_verified_count,
        search_decision_mask=_pad_diagnostic_axis(
            scheduler.search_decision_mask
        ),
        per_decision_choice_attempt_count=_pad_diagnostic_axis(
            scheduler.decision_choice_attempt_count
        ),
        per_decision_feasible_child_count=_pad_diagnostic_axis(
            scheduler.decision_feasible_child_count
        ),
        per_decision_contradictory_child_count=_pad_diagnostic_axis(
            scheduler.decision_contradictory_child_count
        ),
        per_decision_completed_residual_count=_pad_diagnostic_axis(
            scheduler.decision_completed_residual_count
        ),
        search_counter_overflow=scheduler.counter_overflow,
        per_decision_counter_overflow=_pad_diagnostic_axis(
            scheduler.decision_counter_overflow
        ),
    )
    return merge_knowledge_work_diagnostics(
        diagnostics, scheduler_knowledge_work_counts(scheduler)
    )


def _project_selected_action(
    program: GuardedTemporalConstraintProgram,
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    result: HSMResult,
    selected_action_id: jnp.ndarray,
    *,
    merge_cache_capacity: int,
    knowledge_cache_capacity: int,
    knowledge_queries_enabled: bool,
    within_capacity: jnp.ndarray,
) -> HSMResult:
    """Solve and project the compact selected-action classification."""

    archive = boundary.replay
    frame_id = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        archive.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    exact = solve_exact_selected_program(
        program,
        frame_id=frame_id,
        selected_action_id=selected_action_id,
        merge_cache_capacity=merge_cache_capacity,
        knowledge_cache_capacity=knowledge_cache_capacity,
        knowledge_queries_enabled=knowledge_queries_enabled,
    )
    classification = result.action_classification
    safe_action = jnp.clip(selected_action_id.astype(jnp.int32), 0, MAX_ACTIONS - 1)
    rule_follow = jnp.zeros_like(classification.rule_follow_mask).at[
        :, safe_action
    ].set(exact.rule_follow_mask)
    rule_violation = jnp.zeros_like(classification.rule_violation_mask).at[
        :, safe_action
    ].set(exact.rule_violation_mask)
    final_follow = jnp.zeros_like(classification.final_follow_mask).at[
        safe_action
    ].set(exact.final_follow)
    final_violation = jnp.zeros_like(classification.final_violation_mask).at[
        safe_action
    ].set(exact.final_violation)
    classification = classification.replace(
        available=classification.available
        | (request.target_boundary < request.evidence_boundary),
        rule_follow_mask=rule_follow,
        rule_violation_mask=rule_violation,
        final_follow_mask=final_follow,
        final_violation_mask=final_violation,
        focused_meaning_mask=jnp.zeros_like(classification.focused_meaning_mask),
        semantic_evidence_mask=jnp.zeros_like(
            classification.semantic_evidence_mask
        ),
    )
    diagnostics = _diagnostics_from_scheduler(
        result,
        exact,
        represented_decision_count=exact.decision_count,
        represented_query_count=program.knowledge_queries.count,
        selected_invocation_count=jnp.asarray(1, dtype=jnp.int32),
    )
    mistaken = exact.satisfiable & exact.universal_final_violation
    transition_axis = jnp.arange(MAX_TRANSITIONS, dtype=jnp.int16)
    mistaken_row = transition_axis == request.target_boundary
    acting_player = archive.current_player[
        request.target_boundary.astype(jnp.int32)
    ]
    mistaken_actions = result.mistaken_actions.replace(
        count=jnp.where(mistaken, 1, 0).astype(jnp.int16),
        valid=mistaken & mistaken_row,
        transition_index=jnp.where(mistaken & mistaken_row, transition_axis, -1),
        historical_actor=jnp.where(
            mistaken & mistaken_row, acting_player, jnp.int8(-1)
        ),
        action_id=jnp.where(
            mistaken & mistaken_row,
            selected_action_id.astype(jnp.int8),
            jnp.int8(-1),
        ),
        rule_violation_mask=jnp.where(
            (mistaken & mistaken_row)[:, None],
            exact.universal_rule_violation_mask[None, :],
            False,
        ),
    )
    capacity = result.capacity_diagnostics.replace(
        within_proven_capacity=(
            result.capacity_diagnostics.within_proven_capacity & within_capacity
        )
    )
    return result.replace(
        action_classification=classification,
        mistaken_actions=mistaken_actions,
        solver_diagnostics=diagnostics,
        capacity_diagnostics=capacity,
    )


def _accumulate_output_masks(
    active: jnp.ndarray,
    kind: jnp.ndarray,
    target: jnp.ndarray,
    auxiliary: jnp.ndarray,
    identity_mask: jnp.ndarray,
    *,
    selected_kind: OutputKind,
    target_count: int,
    auxiliary_count: int,
) -> jnp.ndarray:
    """Bitwise-union supported identity contributions by reducer coordinate."""
    initial = jnp.zeros((target_count, auxiliary_count), dtype=jnp.uint32)

    def add_row(row: jnp.ndarray, masks: jnp.ndarray) -> jnp.ndarray:
        row_target = target[row].astype(jnp.int32)
        row_auxiliary = auxiliary[row].astype(jnp.int32)
        valid = (
            active[row]
            & (kind[row] == int(selected_kind))
            & (row_target >= 0)
            & (row_target < target_count)
            & (row_auxiliary >= 0)
            & (row_auxiliary < auxiliary_count)
        )
        safe_target = jnp.clip(row_target, 0, target_count - 1)
        safe_auxiliary = jnp.clip(row_auxiliary, 0, auxiliary_count - 1)
        updated = masks[safe_target, safe_auxiliary] | identity_mask[row]
        return masks.at[safe_target, safe_auxiliary].set(
            jnp.where(valid, updated, masks[safe_target, safe_auxiliary])
        )

    return lax.fori_loop(0, active.size, add_row, initial)


def _accumulate_output_flags(
    active: jnp.ndarray,
    kind: jnp.ndarray,
    target: jnp.ndarray,
    auxiliary: jnp.ndarray,
    *,
    selected_kind: OutputKind,
    target_count: int,
    auxiliary_count: int,
) -> jnp.ndarray:
    """Reduce supported Boolean output rows by their two public axes."""
    initial = jnp.zeros((target_count, auxiliary_count), dtype=jnp.bool_)

    def add_row(row: jnp.ndarray, flags: jnp.ndarray) -> jnp.ndarray:
        row_target = target[row].astype(jnp.int32)
        row_auxiliary = auxiliary[row].astype(jnp.int32)
        valid = (
            active[row]
            & (kind[row] == int(selected_kind))
            & (row_target >= 0)
            & (row_target < target_count)
            & (row_auxiliary >= 0)
            & (row_auxiliary < auxiliary_count)
        )
        safe_target = jnp.clip(row_target, 0, target_count - 1)
        safe_auxiliary = jnp.clip(row_auxiliary, 0, auxiliary_count - 1)
        return flags.at[safe_target, safe_auxiliary].set(
            flags[safe_target, safe_auxiliary] | valid
        )

    return lax.fori_loop(0, active.size, add_row, initial)


def _project_notes_and_action_outputs(
    program: GuardedTemporalConstraintProgram,
    request: HSMEvaluationRequest,
    result: HSMResult,
    exact: Any,
) -> tuple[Any, Any]:
    """Project card notes, focused meanings, and semantic evidence."""

    outputs = program.output_contributions
    active = exact.supported_output_active & outputs.valid
    masks = _accumulate_output_masks(
        active,
        outputs.kind,
        outputs.target_index,
        outputs.auxiliary_index,
        exact.supported_output_identity_mask,
        selected_kind=OutputKind.CARD_NOTE,
        target_count=MAX_HAND_SIZE,
        auxiliary_count=9,
    ).T
    card_by_slot = result.card_notes.stable_card_id
    physical_card = outputs.physical_card_id.astype(jnp.int32)
    physical_slot_match = (
        result.card_notes.valid[None, :]
        & (physical_card[:, None] == card_by_slot[None, :])
    )
    physical_slot = jnp.argmax(physical_slot_match, axis=1).astype(jnp.int32)
    focused_note_field = jnp.asarray((0, 3, 4, 5), dtype=jnp.int32)
    focused_note_valid = (
        active
        & (outputs.kind == int(OutputKind.FOCUSED_MEANING))
        & jnp.any(physical_slot_match, axis=1)
        & (outputs.auxiliary_index >= 0)
        & (outputs.auxiliary_index < NUM_FOCUSED_MEANINGS)
    )

    def add_focused_note(row: jnp.ndarray, note_masks: jnp.ndarray) -> jnp.ndarray:
        meaning = jnp.clip(
            outputs.auxiliary_index[row].astype(jnp.int32),
            0,
            NUM_FOCUSED_MEANINGS - 1,
        )
        field = focused_note_field[meaning]
        slot = physical_slot[row]
        updated = note_masks[field, slot] | exact.supported_output_identity_mask[row]
        return note_masks.at[field, slot].set(
            jnp.where(focused_note_valid[row], updated, note_masks[field, slot])
        )

    masks = lax.fori_loop(0, active.size, add_focused_note, masks)
    notes = result.card_notes.replace(
        play_identity_mask=masks[0],
        ready_play_identity_mask=masks[1],
        waiting_play_identity_mask=masks[2],
        five_save_identity_mask=masks[3],
        two_save_identity_mask=masks[4],
        critical_save_identity_mask=masks[5],
        prompt_identity_mask=masks[6],
        finesse_identity_mask=masks[7],
        good_touch_identity_mask=masks[8],
    )
    def add_clue_focus(row: jnp.ndarray, focus_slots: jnp.ndarray) -> jnp.ndarray:
        target = outputs.target_index[row].astype(jnp.int32)
        slot = outputs.auxiliary_index[row].astype(jnp.int8)
        valid = (
            active[row]
            & (outputs.kind[row] == int(OutputKind.CLUE_FOCUS))
            & (target >= 0)
            & (target < MAX_ACTIONS)
            & (slot >= 0)
            & (slot < MAX_HAND_SIZE)
        )
        safe_target = jnp.clip(target, 0, MAX_ACTIONS - 1)
        return focus_slots.at[safe_target].set(
            jnp.where(valid, slot, focus_slots[safe_target])
        )

    clue_focus_slot = lax.fori_loop(
        0,
        active.size,
        add_clue_focus,
        result.action_classification.clue_focus_slot,
    )
    classification = result.action_classification.replace(
        available=result.action_classification.available
        | (request.target_boundary < request.evidence_boundary),
        rule_follow_mask=exact.rule_follow_mask,
        rule_violation_mask=exact.rule_violation_mask,
        final_follow_mask=exact.final_follow_mask,
        final_violation_mask=exact.final_violation_mask,
        focused_meaning_mask=_accumulate_output_flags(
            active,
            outputs.kind,
            outputs.target_index,
            outputs.auxiliary_index,
            selected_kind=OutputKind.FOCUSED_MEANING,
            target_count=MAX_ACTIONS,
            auxiliary_count=result.action_classification.focused_meaning_mask.shape[1],
        ),
        semantic_evidence_mask=_accumulate_output_flags(
            active,
            outputs.kind,
            outputs.target_index,
            outputs.auxiliary_index,
            selected_kind=OutputKind.SEMANTIC_EVIDENCE,
            target_count=MAX_ACTIONS,
            auxiliary_count=(
                result.action_classification.semantic_evidence_mask.shape[1]
            ),
        ),
        clue_focus_slot=clue_focus_slot,
    )
    return notes, classification


def _canonical_connection_output_ids(
    program: GuardedTemporalConstraintProgram,
) -> jnp.ndarray:
    """Resolve output rows to their canonical Play Connection relation IDs."""

    outputs = program.output_contributions
    capacity = program.play_connections.valid.size
    explicit = outputs.connection_id.astype(jnp.int32)
    target = outputs.target_index.astype(jnp.int32)
    return jnp.where(
        (explicit >= 0) & (explicit < capacity),
        explicit,
        jnp.where((target >= 0) & (target < capacity), target, -1),
    )


def _first_relation_output_values(
    active: jnp.ndarray,
    relation_ids: jnp.ndarray,
    outputs: Any,
    *,
    selected_kind: OutputKind,
    relation_capacity: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Select deterministic transition and provenance metadata per relation."""
    initial = (
        jnp.full((relation_capacity,), -1, dtype=jnp.int16),
        jnp.full((relation_capacity,), -1, dtype=jnp.int32),
    )

    def add_row(
        row: jnp.ndarray,
        values: tuple[jnp.ndarray, jnp.ndarray],
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        transitions, provenance = values
        relation = relation_ids[row].astype(jnp.int32)
        valid = (
            active[row]
            & (outputs.kind[row] == int(selected_kind))
            & (relation >= 0)
            & (relation < relation_capacity)
        )
        safe_relation = jnp.clip(relation, 0, relation_capacity - 1)
        first = valid & (transitions[safe_relation] < 0)
        transitions = transitions.at[safe_relation].set(
            jnp.where(
                first,
                outputs.source_transition_index[row],
                transitions[safe_relation],
            )
        )
        provenance = provenance.at[safe_relation].set(
            jnp.where(
                first,
                outputs.application_provenance_id[row],
                provenance[safe_relation],
            )
        )
        return transitions, provenance

    return lax.fori_loop(0, active.size, add_row, initial)


def _source_metadata(
    program: GuardedTemporalConstraintProgram,
    source_ids: jnp.ndarray,
    fallback_transition: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Resolve relationship chronology from its canonical owning Source."""

    sources = program.sources
    safe_source = jnp.clip(source_ids.astype(jnp.int32), 0, sources.valid.size - 1)
    has_source = (
        (source_ids >= 0)
        & (source_ids < sources.valid.size)
        & sources.valid[safe_source]
    )
    transition = jnp.where(
        has_source,
        sources.source_transition_index[safe_source],
        fallback_transition,
    ).astype(jnp.int16)
    available = jnp.where(
        has_source,
        sources.available_from_boundary[safe_source],
        jnp.where(transition >= 0, transition + jnp.int16(1), -1),
    ).astype(jnp.int16)
    return transition, available


def _project_connections(
    program: GuardedTemporalConstraintProgram,
    result: HSMResult,
    exact: Any,
) -> tuple[Any, jnp.ndarray]:
    """Compact supported canonical Play Connection rows into public storage."""

    table = program.play_connections
    outputs = program.output_contributions
    active = exact.supported_output_active & outputs.valid
    relation_ids = _canonical_connection_output_ids(program)
    masks = _accumulate_output_masks(
        active,
        outputs.kind,
        relation_ids,
        outputs.auxiliary_index,
        exact.supported_output_identity_mask,
        selected_kind=OutputKind.PLAY_CONNECTION,
        target_count=table.valid.size,
        auxiliary_count=MAX_HAND_SIZE + 1,
    )
    supported = table.valid & (masks[:, 0] != 0)
    count = jnp.sum(supported, dtype=jnp.int32)
    packed = jnp.nonzero(supported, size=MAX_CONNECTIONS, fill_value=0)[0]
    public_axis = jnp.arange(MAX_CONNECTIONS, dtype=jnp.int32)
    valid = public_axis < count
    safe_packed = jnp.clip(packed, 0, table.valid.size - 1)
    prerequisite_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    prerequisite_id = (
        table.prerequisite_start[safe_packed, None] + prerequisite_axis[None, :]
    )
    safe_prerequisite = jnp.clip(
        prerequisite_id, 0, program.play_prerequisites.valid.size - 1
    )
    prerequisite_valid = (
        valid[:, None]
        & (prerequisite_axis[None, :] < table.prerequisite_count[safe_packed, None])
        & (prerequisite_id >= 0)
        & (prerequisite_id < program.play_prerequisites.valid.size)
        & program.play_prerequisites.valid[safe_prerequisite]
        & (
            program.play_prerequisites.connection_id[safe_prerequisite]
            == safe_packed[:, None]
        )
    )
    prerequisite_cards = jnp.where(
        prerequisite_valid,
        program.play_prerequisites.card_id[safe_prerequisite],
        -1,
    )
    public_prerequisite_cards = jnp.full(
        (MAX_CONNECTIONS, MAX_CARDS), -1, dtype=jnp.int8
    ).at[:, :MAX_HAND_SIZE].set(prerequisite_cards.astype(jnp.int8))
    public_prerequisite_masks = jnp.zeros(
        (MAX_CONNECTIONS, MAX_CARDS), dtype=jnp.uint32
    ).at[:, :MAX_HAND_SIZE].set(
        jnp.where(prerequisite_valid, masks[safe_packed, 1:], jnp.uint32(0))
    )
    fallback_transition, provenance = _first_relation_output_values(
        active,
        relation_ids,
        outputs,
        selected_kind=OutputKind.PLAY_CONNECTION,
        relation_capacity=table.valid.size,
    )
    transition, available = _source_metadata(
        program, table.source_id[safe_packed], fallback_transition[safe_packed]
    )
    connections = result.play_connections.replace(
        valid=valid,
        source_transition_index=jnp.where(valid, transition, -1),
        available_from_boundary=jnp.where(valid, available, -1),
        provenance_id=jnp.where(valid, provenance[safe_packed], -1).astype(jnp.int16),
        focus_card_id=jnp.where(valid, table.focus_card_id[safe_packed], -1).astype(
            jnp.int8
        ),
        focus_identity_mask=jnp.where(
            valid, masks[safe_packed, 0], jnp.uint32(0)
        ),
        prerequisite_count=jnp.where(
            valid, table.prerequisite_count[safe_packed], 0
        ).astype(jnp.int8),
        prerequisite_card_ids=public_prerequisite_cards,
        prerequisite_identity_masks=public_prerequisite_masks,
    )
    within_capacity = (count <= MAX_CONNECTIONS) & jnp.all(
        ~supported | (table.prerequisite_count <= MAX_HAND_SIZE)
    )
    return connections, within_capacity


def _canonical_obligation_output_ids(
    program: GuardedTemporalConstraintProgram,
) -> jnp.ndarray:
    """Resolve output rows to canonical obligation IDs, including old targets."""

    outputs = program.output_contributions
    table = program.obligations
    target = outputs.target_index.astype(jnp.int32)
    safe_target = jnp.clip(target, 0, table.valid.size - 1)
    target_matches = (
        (target >= 0)
        & (target < table.valid.size)
        & table.valid[safe_target]
        & (
            (outputs.connection_id < 0)
            | (table.connection_id[safe_target] == outputs.connection_id)
        )
    )
    connection_matches = table.valid[None, :] & (
        table.connection_id[None, :] == outputs.connection_id[:, None]
    )
    fallback_valid = jnp.any(connection_matches, axis=1)
    fallback = jnp.argmax(connection_matches, axis=1).astype(jnp.int32)
    return jnp.where(target_matches, target, jnp.where(fallback_valid, fallback, -1))


def _project_obligations(
    program: GuardedTemporalConstraintProgram,
    result: HSMResult,
    exact: Any,
) -> tuple[Any, jnp.ndarray]:
    """Compact supported canonical obligation and Witness rows for publication."""

    table = program.obligations
    outputs = program.output_contributions
    active = exact.supported_output_active & outputs.valid
    relation_ids = _canonical_obligation_output_ids(program)
    masks = _accumulate_output_masks(
        active,
        outputs.kind,
        relation_ids,
        outputs.auxiliary_index,
        exact.supported_output_identity_mask,
        selected_kind=OutputKind.OBLIGATION,
        target_count=table.valid.size,
        auxiliary_count=MAX_HAND_SIZE + 1,
    )
    supported = table.valid & (masks[:, 0] != 0)
    count = jnp.sum(supported, dtype=jnp.int32)
    packed = jnp.nonzero(supported, size=MAX_OBLIGATIONS, fill_value=0)[0]
    public_axis = jnp.arange(MAX_OBLIGATIONS, dtype=jnp.int32)
    valid = public_axis < count
    safe_packed = jnp.clip(packed, 0, table.valid.size - 1)
    connection_id = table.connection_id[safe_packed].astype(jnp.int32)
    safe_connection = jnp.clip(
        connection_id, 0, program.play_connections.valid.size - 1
    )
    connection_valid = (
        (connection_id >= 0)
        & (connection_id < program.play_connections.valid.size)
        & program.play_connections.valid[safe_connection]
    )
    witness_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    witness_id = table.witness_start[safe_packed, None] + witness_axis[None, :]
    safe_witness = jnp.clip(witness_id, 0, program.witnesses.valid.size - 1)
    witness_valid = (
        valid[:, None]
        & (witness_axis[None, :] < table.witness_count[safe_packed, None])
        & (witness_id >= 0)
        & (witness_id < program.witnesses.valid.size)
        & program.witnesses.valid[safe_witness]
        & (program.witnesses.connection_id[safe_witness] == connection_id[:, None])
    )
    candidate_cards = jnp.where(
        witness_valid, program.witnesses.card_id[safe_witness], -1
    ).astype(jnp.int8)
    candidate_masks = jnp.where(
        witness_valid, masks[safe_packed, 1:], jnp.uint32(0)
    )
    owner_decision = table.owner_decision_id[safe_packed].astype(jnp.int32)
    safe_owner_decision = jnp.clip(
        owner_decision, 0, program.decisions.valid.size - 1
    )
    owner_valid = (
        (owner_decision >= 0)
        & (owner_decision < program.decisions.valid.size)
        & program.decisions.valid[safe_owner_decision]
        & (program.decisions.domain_mask[safe_owner_decision] != 0)
    )
    owner = jnp.argmax(
        (
            program.decisions.domain_mask[safe_owner_decision, None]
            & jnp.left_shift(
                jnp.uint32(1), jnp.arange(32, dtype=jnp.uint32)[None, :]
            )
        )
        != 0,
        axis=1,
    ).astype(jnp.int8)
    progress_match = program.progress.valid[None, :] & (
        program.progress.progress_decision_id[None, :]
        == table.progress_decision_id[safe_packed, None]
    )
    progress_valid = jnp.any(progress_match, axis=1)
    progress_row = jnp.argmax(progress_match, axis=1).astype(jnp.int32)
    current_candidate = jnp.where(
        progress_valid,
        program.progress.satisfied_prefix[progress_row],
        -1,
    ).astype(jnp.int8)
    fallback_transition, _ = _first_relation_output_values(
        active,
        relation_ids,
        outputs,
        selected_kind=OutputKind.OBLIGATION,
        relation_capacity=table.valid.size,
    )
    transition, available = _source_metadata(
        program, table.source_id[safe_packed], fallback_transition[safe_packed]
    )
    obligations = result.obligations.replace(
        valid=valid,
        source_transition_index=jnp.where(valid, transition, -1),
        available_from_boundary=jnp.where(valid, available, -1),
        provenance_id=jnp.where(
            valid, table.provenance_id[safe_packed], -1
        ).astype(jnp.int16),
        kind=jnp.where(valid, table.kind[safe_packed], 0).astype(jnp.uint8),
        owner_player=jnp.where(valid & owner_valid, owner, -1).astype(jnp.int8),
        focus_card_id=jnp.where(
            valid & connection_valid,
            program.play_connections.focus_card_id[safe_connection],
            -1,
        ).astype(jnp.int8),
        focus_identity_mask=jnp.where(
            valid, masks[safe_packed, 0], jnp.uint32(0)
        ),
        candidate_count=jnp.where(valid, table.witness_count[safe_packed], 0).astype(
            jnp.int8
        ),
        current_candidate_index=jnp.where(valid, current_candidate, -1).astype(
            jnp.int8
        ),
        candidate_card_ids=candidate_cards,
        candidate_identity_masks=candidate_masks,
    )
    within_capacity = (count <= MAX_OBLIGATIONS) & jnp.all(
        ~supported | (table.witness_count <= MAX_HAND_SIZE)
    )
    return obligations, within_capacity


def _project_catalogue(
    program: GuardedTemporalConstraintProgram,
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    result: HSMResult,
    *,
    merge_cache_capacity: int,
    knowledge_cache_capacity: int,
    within_capacity: jnp.ndarray,
) -> HSMResult:
    """Solve a catalogue and project only exact-supported canonical outputs."""

    frame_id = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        boundary.replay.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    exact = solve_exact_catalogue_program(
        program,
        frame_id=frame_id,
        legal_action_mask=request.legal_action_mask,
        merge_cache_capacity=merge_cache_capacity,
        knowledge_cache_capacity=knowledge_cache_capacity,
    )
    notes, classification = _project_notes_and_action_outputs(
        program, request, result, exact
    )
    connections, connection_capacity = _project_connections(program, result, exact)
    obligations, obligation_capacity = _project_obligations(program, result, exact)
    diagnostics = _diagnostics_from_scheduler(
        result,
        exact,
        represented_decision_count=program.decisions.count,
        represented_query_count=program.knowledge_queries.count,
        selected_invocation_count=exact.action_local_solver_invocation_count,
    )
    output_capacity = program.output_contributions.valid.size
    relation_capacity = connection_capacity & obligation_capacity
    capacity = result.capacity_diagnostics.replace(
        within_proven_capacity=(
            result.capacity_diagnostics.within_proven_capacity
            & within_capacity
            & relation_capacity
            & (program.output_contributions.count <= output_capacity)
        ),
        connection_count=jnp.sum(connections.valid, dtype=jnp.int8),
        obligation_count=jnp.sum(obligations.valid, dtype=jnp.int8),
    )
    return result.replace(
        card_notes=notes,
        play_connections=connections,
        obligations=obligations,
        action_classification=classification,
        solver_diagnostics=diagnostics,
        capacity_diagnostics=capacity,
    )


def solve_compiled_action_plan(
    program: GuardedTemporalConstraintProgram,
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    result: HSMResult,
    *,
    disabled_source_transitions: jnp.ndarray,
    catalogue_actions: bool = False,
    selected_action_id: jnp.ndarray | None = None,
    selected_license_capacity: int | None = None,
    selected_physical_predicate_width: int | None = None,
    merge_cache_capacity: int = DEFAULT_COMPLETED_STATE_CAPACITY,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
    knowledge_queries_enabled: bool = True,
    within_capacity: jnp.ndarray,
) -> HSMResult:
    """Solve and project an already-emitted canonical action-local plan.

    Args:
        program: Complete guarded plan emitted by behavioral owners.
        boundary: Prepared observer replay supplying only execution coordinates.
        request: Target, evidence, authority, and legal-action coordinates.
        result: Fixed-shape result template carrying non-program base facts.
        disabled_source_transitions: Retracted nonliteral Source transitions.
        catalogue_actions: Whether to solve all authority-legal actions.
        selected_action_id: Required Canonical Action for a selected solve.
        selected_license_capacity: Static selected Action License bound.
        selected_physical_predicate_width: Static selected predicate width.
        merge_cache_capacity: Correctness-neutral completed-state cache bound.
        knowledge_cache_capacity: Correctness-neutral exact-knowledge cache bound.
        knowledge_queries_enabled: Whether selected exact Knowledge Queries run.
        within_capacity: Behavioral owners' cumulative structural capacity proof.

    Returns:
        Exact classification, supported semantic rows, relationships, and
        diagnostics projected into the supplied fixed-shape result template.
    """

    program = _disable_nonliteral_sources(
        program, request, disabled_source_transitions
    )
    program, licenses_fit = _compact_target_action_licenses(
        program,
        request,
        catalogue_actions=catalogue_actions,
        selected_action_id=selected_action_id,
        selected_license_capacity=selected_license_capacity,
        selected_physical_predicate_width=selected_physical_predicate_width,
    )
    within_capacity = within_capacity & licenses_fit
    if not catalogue_actions:
        if selected_action_id is None:
            raise ValueError("selected aggregation requires one Canonical Action ID")
        return _project_selected_action(
            program,
            boundary,
            request,
            result,
            selected_action_id,
            merge_cache_capacity=merge_cache_capacity,
            knowledge_cache_capacity=knowledge_cache_capacity,
            knowledge_queries_enabled=knowledge_queries_enabled,
            within_capacity=within_capacity,
        )
    return _project_catalogue(
        program,
        boundary,
        request,
        result,
        merge_cache_capacity=merge_cache_capacity,
        knowledge_cache_capacity=knowledge_cache_capacity,
        within_capacity=within_capacity,
    )
