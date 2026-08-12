"""Action Semantics ownership moved from the mature compiler."""

from __future__ import annotations


from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp


from ..replay.projection import (
    HSMEvaluationRequest,
    ObserverReplayProjection,
)


from ..replay.limits import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    MAX_TRANSITIONS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)


from ..rules.meaning import (
    NUM_FOCUSED_MEANINGS,
    Classifier,
    EvidenceFlag,
    FocusedMeaning,
    HSMApplicationMeaning,
    HSMApplicationRule,
    HSMApplicationSubjectKind,
)

from .semantic import (
    HSMResult,
    empty_hsm_result,
)

from .._runtime_shapes import license_contribution_count

if TYPE_CHECKING:
    from ._runtime_shapes import RuntimeShape
from ..program import (
    DecisionKind,
    KnowledgeFrameKind,
    OutputKind,
    ProgressState,
    WitnessKind,
)


from ..solver.work import (
    DEFAULT_COMPLETED_STATE_CAPACITY,
    DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
)


from ..solver.catalogue import (
    solve_exact_catalogue_program,
    solve_exact_selected_program,
)

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_RANK_ZERO_IDENTITY_MASK = sum(1 << identity for identity in range(0, 25, 5))
_FRAME_KIND_COUNT = len(KnowledgeFrameKind)
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.uint8)
_LICENSE_CONTRIBUTION_COUNT = license_contribution_count(MAX_HAND_SIZE)
_MAX_PLAY_PREREQUISITES = MAX_HAND_SIZE
_MAX_HISTORICAL_FOCUS_LANES = 5
_PHYSICAL_SEMANTIC_VARIANT_COUNT = MAX_PLAYERS + 1
from ..history.card_notes import project_observer_card_notes
from ..history.source_projection import empty_historical_semantic_timeline
from .work import (
    _merge_knowledge_work_diagnostics,
    _scheduler_knowledge_work_counts,
)
from ..solver.action_licenses import compact_action_licenses
from ..solver.license_opportunities import (
    ROOT_PHYSICAL_SEMANTIC_SET_COUNT,
    TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT,
)
from ..rules.relationships.conditional import (
    append_conditional_geometry_action_licenses,
    append_conditional_ready_focus_connections,
)
from ..rules.relationships.guarded import (
    append_guarded_finesse_relationships,
    conditional_effective_geometry,
    mask_invalid_projected_rows,
)
from ..rules.relationships.projection import (
    HistoricalSemanticReplay,
    historical_side_good_touch_identity_masks,
    pad_profile_decision_axis,
)
from ..solver.knowledge_plan import (
    CompiledMultiRootSemantics,
    knowledge_frame_id,
)
from ..solver.source_formulas import attach_source_linked_predicate_formulas


def _aggregate_projected_action_semantics(compiled: CompiledMultiRootSemantics, archive: ObserverReplayProjection, request: HSMEvaluationRequest, result: HSMResult, historical_replay: HistoricalSemanticReplay | None, *, disabled_source_transitions: jnp.ndarray, catalogue_actions: bool=False, selected_action_id: jnp.ndarray | None=None, selected_license_capacity: int | None=None, selected_physical_predicate_width: int | None=None, merge_cache_capacity: int=DEFAULT_COMPLETED_STATE_CAPACITY, knowledge_cache_capacity: int=DEFAULT_KNOWLEDGE_CACHE_CAPACITY, knowledge_queries_enabled: bool=True) -> HSMResult:
    """Run projected action meaning through the shared exact reducers.

    The chronological compiler has already solved physical and counterfactual
    frames. This compact program contains only the semantic contributions for
    the selected replay coordinate, so final reduction cannot enumerate
    hypothetical clue combinations a second time.
    """
    program = compiled.program
    represented_decision_count = program.decisions.count.astype(jnp.int32)
    represented_query_count = program.knowledge_queries.count
    acting_player = archive.current_player[request.target_boundary]
    exact_frame_id = knowledge_frame_id(request.target_boundary, request.perspective_player, archive.num_players, KnowledgeFrameKind.ONTIC)
    classification = result.action_classification
    target_root_matches = compiled.roots.valid & (compiled.roots.root_boundary == request.target_boundary)
    target_root_id = jnp.min(jnp.where(target_root_matches, jnp.arange(compiled.roots.valid.size, dtype=jnp.int32), compiled.roots.valid.size))
    safe_target_root_id = jnp.clip(target_root_id, 0, compiled.roots.valid.size - 1)
    focused_meaning_action_ids = compiled.root_focused_meaning_action_id[safe_target_root_id].astype(jnp.int32)
    safe_focused_meaning_action_ids = jnp.clip(focused_meaning_action_ids, 0, MAX_ACTIONS - 1)
    target_root_exists = target_root_id < compiled.roots.valid.size
    guarded_relationship_root = compiled.roots.valid & (compiled.roots.root_boundary <= request.target_boundary)
    result, guarded_result_references = append_guarded_finesse_relationships(result, compiled.clue_physical_semantics, guarded_relationship_root, compiled.roots.root_boundary)
    conditional_geometry = conditional_effective_geometry(archive, request, result, guarded_result_references, disabled_source_transitions)
    result, guarded_result_references = append_conditional_ready_focus_connections(archive, request, historical_replay, result, guarded_result_references, conditional_geometry)
    classification = result.action_classification
    focused_meaning_valid = jnp.zeros_like(classification.focused_meaning_mask).at[safe_focused_meaning_action_ids].max(compiled.root_focused_meaning_valid[safe_target_root_id] & target_root_exists, mode='drop')
    focused_meaning_physical_card_id = jnp.full(classification.focused_meaning_mask.shape, -1, dtype=jnp.int32).at[safe_focused_meaning_action_ids].set(compiled.root_focused_meaning_physical_card_id[safe_target_root_id], mode='drop')
    focused_meaning_identity_mask = jnp.zeros(classification.focused_meaning_mask.shape, dtype=jnp.uint32).at[safe_focused_meaning_action_ids].set(compiled.root_focused_meaning_identity_mask[safe_target_root_id], mode='drop')
    hindsight_target = request.target_boundary < request.evidence_boundary
    focused_meaning_source_transition = jnp.where(hindsight_target & focused_meaning_valid, request.target_boundary, jnp.asarray(-1, dtype=jnp.int16))
    focused_meaning_provenance_id = jnp.where(hindsight_target & focused_meaning_valid, request.target_boundary.astype(jnp.int32) * MAX_ACTIONS + jnp.arange(MAX_ACTIONS, dtype=jnp.int32)[:, None], -1)
    source_capacity = program.sources.valid.size
    source_axis = jnp.arange(source_capacity, dtype=jnp.int32)
    source_valid = program.sources.valid
    source_transition_indices = program.sources.source_transition_index
    safe_source_transitions = jnp.clip(source_transition_indices, 0, MAX_TRANSITIONS - 1)
    source_disabled = source_valid & ~program.sources.literal & (source_transition_indices >= 0) & disabled_source_transitions[safe_source_transitions]
    source_by_transition = jnp.full((MAX_TRANSITIONS,), -1, dtype=jnp.int32).at[jnp.where(source_valid, source_transition_indices, MAX_TRANSITIONS)].set(source_axis, mode='drop')
    program, conditional_classification, conditional_geometry_licenses_fit = append_conditional_geometry_action_licenses(program, archive, request, historical_replay, result, conditional_geometry, source_by_transition)
    result = result.replace(capacity_diagnostics=result.capacity_diagnostics.replace(within_proven_capacity=result.capacity_diagnostics.within_proven_capacity & conditional_geometry_licenses_fit))
    program, guarded_result_references, predicate_formulas_within_capacity = attach_source_linked_predicate_formulas(program, request, result, guarded_result_references, source_by_transition)
    decisions = program.decisions
    identity_decision_count = jnp.sum(decisions.valid & (decisions.kind == int(DecisionKind.IDENTITY)), dtype=jnp.int32)
    sources = program.sources.replace(available_from_boundary=jnp.where(source_disabled, request.target_boundary + jnp.int16(1), program.sources.available_from_boundary).astype(jnp.int16))
    target_license_rows = program.action_licenses.valid & (program.action_licenses.root_boundary == request.target_boundary)
    compact_selected_action = not catalogue_actions
    licenses = compact_action_licenses(program.action_licenses, target_license_rows, capacity=selected_license_capacity if compact_selected_action else None, physical_predicate_width=selected_physical_predicate_width if compact_selected_action else None)
    safe_connection_sources = jnp.clip(result.play_connections.source_transition_index, 0, MAX_TRANSITIONS - 1)
    connection_source_ids = jnp.where(result.play_connections.source_transition_index >= 0, source_by_transition[safe_connection_sources], -1)
    safe_obligation_sources = jnp.clip(result.obligations.source_transition_index, 0, MAX_TRANSITIONS - 1)
    obligation_source_ids = jnp.where(result.obligations.source_transition_index >= 0, source_by_transition[safe_obligation_sources], -1)
    roots = compiled.roots
    safe_connection_actions = jnp.clip(roots.accepted_action_id[safe_connection_sources].astype(jnp.int32), 0, MAX_ACTIONS - 1)
    historical_connection_guard_ids = roots.clue_guard_id[safe_connection_sources, safe_connection_actions]
    current_connection = result.play_connections.valid & (result.play_connections.source_transition_index == request.target_boundary)
    connection_guard_ids = jnp.where(current_connection, -1, jnp.where((result.play_connections.source_transition_index >= 0) & (result.play_connections.source_transition_index < request.target_boundary), historical_connection_guard_ids, -1))
    connection_guard_ids = jnp.where((guarded_result_references.connections.predicate_set_count > 0) | (guarded_result_references.connections.formula_id >= 0), -1, connection_guard_ids)
    safe_obligation_actions = jnp.clip(roots.accepted_action_id[safe_obligation_sources].astype(jnp.int32), 0, MAX_ACTIONS - 1)
    historical_obligation_guard_ids = roots.clue_guard_id[safe_obligation_sources, safe_obligation_actions]
    obligation_connection_match = result.obligations.valid[:, None] & result.play_connections.valid[None, :] & (result.obligations.source_transition_index[:, None] == result.play_connections.source_transition_index[None, :]) & (result.obligations.provenance_id[:, None] == result.play_connections.provenance_id[None, :]) & (result.obligations.focus_card_id[:, None] == result.play_connections.focus_card_id[None, :]) & (result.obligations.focus_identity_mask[:, None] == result.play_connections.focus_identity_mask[None, :])
    current_obligation = jnp.any(obligation_connection_match & current_connection[None, :], axis=1)
    matched_connection = jnp.argmax(obligation_connection_match, axis=1)
    current_obligation_guard_ids = connection_guard_ids[matched_connection]
    obligation_guard_ids = jnp.where(current_obligation, current_obligation_guard_ids, jnp.where((result.obligations.source_transition_index >= 0) & (result.obligations.source_transition_index < request.target_boundary), historical_obligation_guard_ids, -1))
    obligation_guard_ids = jnp.where((guarded_result_references.obligations.predicate_set_count > 0) | (guarded_result_references.obligations.formula_id >= 0), -1, obligation_guard_ids)
    action_guard_ids = jnp.full((MAX_ACTIONS,), -1, dtype=jnp.int32)
    connection_storage = program.play_connections
    prerequisite_storage = program.play_prerequisites
    result_prerequisite_width = result.play_connections.prerequisite_card_ids.shape[1]
    result_prerequisite_axis = jnp.arange(result_prerequisite_width, dtype=jnp.int32)
    declared_prerequisite_slot = result_prerequisite_axis[None, :] < result.play_connections.prerequisite_count[:, None]
    result_prerequisite_slot = declared_prerequisite_slot & (result.play_connections.prerequisite_card_ids >= 0) & (result.play_connections.prerequisite_card_ids < identity_decision_count) & (result.play_connections.prerequisite_identity_masks != 0)
    historical_connection_opportunity = result.play_connections.valid & (connection_source_ids >= 0) & ((result.play_connections.source_transition_index < request.target_boundary) | (connection_guard_ids >= 0) | (guarded_result_references.connections.predicate_set_count > 0) | (guarded_result_references.connections.formula_id >= 0)) & (result.play_connections.focus_card_id >= 0) & (result.play_connections.focus_card_id < identity_decision_count) & (result.play_connections.focus_identity_mask != 0) & (result.play_connections.prerequisite_count <= _MAX_PLAY_PREREQUISITES)
    typed_connection_count = jnp.sum(historical_connection_opportunity, dtype=jnp.int32)
    packed_result_connections = jnp.nonzero(historical_connection_opportunity, size=connection_storage.valid.size, fill_value=0)[0]
    typed_connection_axis = jnp.arange(connection_storage.valid.size, dtype=jnp.int32)
    preliminary_connection_valid = typed_connection_axis < typed_connection_count
    result_connection_to_typed = jnp.full((result.play_connections.valid.size,), -1, dtype=jnp.int32).at[jnp.where(preliminary_connection_valid, packed_result_connections, result.play_connections.valid.size)].set(jnp.where(preliminary_connection_valid, typed_connection_axis, -1), mode='drop')
    obligation_connection_match_count = jnp.sum(obligation_connection_match, axis=1, dtype=jnp.int32)
    matched_result_connection = jnp.argmax(obligation_connection_match, axis=1)
    result_obligation_to_typed = jnp.where(result.obligations.valid & (obligation_connection_match_count == 1), result_connection_to_typed[matched_result_connection], -1).astype(jnp.int32)
    historical_obligation = result.obligations.valid & (result.obligations.source_transition_index < request.target_boundary)
    historical_connection = result.play_connections.valid & (result.play_connections.source_transition_index < request.target_boundary)
    historical_connections_mapped = jnp.all(~historical_connection | (result_connection_to_typed >= 0))
    historical_obligations_mapped = jnp.all(~historical_obligation | (result_obligation_to_typed >= 0))
    prerequisite_opportunity = historical_connection_opportunity[:, None] & result_prerequisite_slot
    typed_prerequisite_count = jnp.sum(prerequisite_opportunity, dtype=jnp.int32)
    packed_result_prerequisites = jnp.nonzero(prerequisite_opportunity.reshape(-1), size=prerequisite_storage.valid.size, fill_value=0)[0]
    packed_prerequisite_connection = packed_result_prerequisites // result_prerequisite_width
    packed_prerequisite_order = packed_result_prerequisites % result_prerequisite_width
    typed_prerequisite_axis = jnp.arange(prerequisite_storage.valid.size, dtype=jnp.int32)
    preliminary_prerequisite_valid = typed_prerequisite_axis < typed_prerequisite_count
    decision_capacity = jnp.asarray(decisions.valid.size, dtype=jnp.int32)
    required_typed_decisions = represented_decision_count + typed_connection_count + typed_prerequisite_count
    typed_relations_within_capacity = (typed_connection_count <= connection_storage.valid.size) & (typed_prerequisite_count <= prerequisite_storage.valid.size) & (required_typed_decisions <= decision_capacity) & historical_connections_mapped & historical_obligations_mapped
    typed_connection_valid = preliminary_connection_valid & typed_relations_within_capacity
    typed_prerequisite_valid = preliminary_prerequisite_valid & typed_relations_within_capacity
    typed_connection_count = jnp.where(typed_relations_within_capacity, typed_connection_count, 0)
    typed_prerequisite_count = jnp.where(typed_relations_within_capacity, typed_prerequisite_count, 0)
    packed_connection_prerequisite_count = jnp.sum(result_prerequisite_slot, axis=1, dtype=jnp.int32)[packed_result_connections]
    connection_prerequisite_end = jnp.cumsum(packed_connection_prerequisite_count, dtype=jnp.int32)
    connection_prerequisite_start = connection_prerequisite_end - packed_connection_prerequisite_count
    progress_decision_ids = (represented_decision_count + typed_connection_axis).astype(jnp.int32)
    witness_decision_ids = (represented_decision_count + typed_connection_count + typed_prerequisite_axis).astype(jnp.int32)
    typed_connections = connection_storage.replace(count=typed_connection_count, valid=typed_connection_valid, source_id=jnp.where(typed_connection_valid, connection_source_ids[packed_result_connections], -1).astype(jnp.int32), focus_card_id=jnp.where(typed_connection_valid, result.play_connections.focus_card_id[packed_result_connections], -1).astype(jnp.int32), identity_decision_id=jnp.where(typed_connection_valid, result.play_connections.focus_card_id[packed_result_connections], -1).astype(jnp.int32), prerequisite_start=jnp.where(typed_connection_valid, connection_prerequisite_start, -1).astype(jnp.int32), prerequisite_count=jnp.where(typed_connection_valid, packed_connection_prerequisite_count, 0).astype(jnp.int32), progress_decision_id=jnp.where(typed_connection_valid, progress_decision_ids, -1).astype(jnp.int32), guard_id=jnp.where(typed_connection_valid, connection_guard_ids[packed_result_connections], -1).astype(jnp.int32), physical_predicate_set_count=jnp.where(typed_connection_valid, guarded_result_references.connections.predicate_set_count[packed_result_connections], 0).astype(jnp.int32), physical_predicate_set_ids=jnp.where(typed_connection_valid[:, None], guarded_result_references.connections.predicate_set_ids[packed_result_connections], -1).astype(jnp.int32), physical_predicate_set_expected=jnp.where(typed_connection_valid[:, None], guarded_result_references.connections.predicate_set_expected[packed_result_connections], True), formula_id=jnp.where(typed_connection_valid, guarded_result_references.connections.formula_id[packed_result_connections], -1).astype(jnp.int32), formula_expected=jnp.where(typed_connection_valid, guarded_result_references.connections.formula_expected[packed_result_connections], True), focus_identity_mask=jnp.where(typed_connection_valid, result.play_connections.focus_identity_mask[packed_result_connections], jnp.uint32(0)))
    typed_prerequisite_cards = result.play_connections.prerequisite_card_ids[packed_prerequisite_connection, packed_prerequisite_order]
    typed_prerequisites = prerequisite_storage.replace(count=typed_prerequisite_count, valid=typed_prerequisite_valid, connection_id=jnp.where(typed_prerequisite_valid, result_connection_to_typed[packed_prerequisite_connection], -1).astype(jnp.int32), order=jnp.where(typed_prerequisite_valid, packed_prerequisite_order, 0).astype(jnp.int32), card_id=jnp.where(typed_prerequisite_valid, typed_prerequisite_cards, -1).astype(jnp.int32), identity_decision_id=jnp.where(typed_prerequisite_valid, typed_prerequisite_cards, -1).astype(jnp.int32), witness_decision_id=jnp.where(typed_prerequisite_valid, witness_decision_ids, -1).astype(jnp.int32), guard_id=jnp.where(typed_prerequisite_valid, connection_guard_ids[packed_prerequisite_connection], -1).astype(jnp.int32), source_id=jnp.where(typed_prerequisite_valid, connection_source_ids[packed_prerequisite_connection], -1).astype(jnp.int32), kind=jnp.where(typed_prerequisite_valid, int(WitnessKind.PROMPT), 0).astype(jnp.uint8), identity_mask=jnp.where(typed_prerequisite_valid, result.play_connections.prerequisite_identity_masks[packed_prerequisite_connection, packed_prerequisite_order], jnp.uint32(0)))
    progress_state = jnp.where(packed_connection_prerequisite_count == 0, int(ProgressState.READY), int(ProgressState.WAITING)).astype(jnp.uint32)
    progress_rows = jnp.where(typed_connection_valid, progress_decision_ids, decision_capacity)
    decisions = decisions.replace(count=jnp.where(typed_relations_within_capacity, required_typed_decisions, represented_decision_count), valid=decisions.valid.at[progress_rows].set(typed_connection_valid, mode='drop'), kind=decisions.kind.at[progress_rows].set(jnp.where(typed_connection_valid, int(DecisionKind.PROGRESS), 0).astype(jnp.uint8), mode='drop'), domain_size=decisions.domain_size.at[progress_rows].set(jnp.where(typed_connection_valid, len(ProgressState), 0).astype(jnp.uint8), mode='drop'), domain_mask=decisions.domain_mask.at[progress_rows].set(jnp.where(typed_connection_valid, jnp.left_shift(jnp.uint32(1), progress_state), jnp.uint32(0)), mode='drop'))
    witness_rows = jnp.where(typed_prerequisite_valid, witness_decision_ids, decision_capacity)
    decisions = decisions.replace(valid=decisions.valid.at[witness_rows].set(typed_prerequisite_valid, mode='drop'), kind=decisions.kind.at[witness_rows].set(jnp.where(typed_prerequisite_valid, int(DecisionKind.WITNESS), 0).astype(jnp.uint8), mode='drop'), domain_size=decisions.domain_size.at[witness_rows].set(jnp.where(typed_prerequisite_valid, 2, 0).astype(jnp.uint8), mode='drop'), domain_mask=decisions.domain_mask.at[witness_rows].set(jnp.where(typed_prerequisite_valid, jnp.uint32(1), jnp.uint32(0)), mode='drop'))
    represented_decision_count = decisions.count
    program = program.replace(decisions=decisions, play_connections=typed_connections, play_prerequisites=typed_prerequisites)
    license_capacity = licenses.valid.shape[0]
    license_count = licenses.count
    if compact_selected_action:
        if selected_action_id is None:
            raise ValueError('selected aggregation requires one Canonical Action ID')
        selected_license_valid = licenses.valid & (licenses.action_id == selected_action_id)
        raw_selected_license_valid = target_license_rows & (compiled.program.action_licenses.action_id == selected_action_id)
        raw_selected_license_count = jnp.sum(raw_selected_license_valid, dtype=jnp.int32)
        if selected_license_capacity is None or selected_physical_predicate_width is None:
            raise ValueError('selected aggregation requires static license bounds')
        selected_licenses = compact_action_licenses(licenses, selected_license_valid, capacity=selected_license_capacity, physical_predicate_width=selected_physical_predicate_width)
        selected_license_count = selected_licenses.count
        exact_program = program.replace(decisions=decisions, action_licenses=selected_licenses, sources=sources)
        exact = solve_exact_selected_program(exact_program, frame_id=exact_frame_id, selected_action_id=selected_action_id, merge_cache_capacity=merge_cache_capacity, knowledge_cache_capacity=knowledge_cache_capacity, knowledge_queries_enabled=knowledge_queries_enabled)
        safe_selected_action = jnp.clip(selected_action_id, 0, MAX_ACTIONS - 1)
        selected_rule_follow = jnp.zeros_like(classification.rule_follow_mask).at[:, safe_selected_action].set(exact.rule_follow_mask)
        selected_rule_violation = jnp.zeros_like(classification.rule_violation_mask).at[:, safe_selected_action].set(exact.rule_violation_mask)
        selected_final_follow = jnp.zeros_like(classification.final_follow_mask).at[safe_selected_action].set(exact.final_follow)
        selected_final_violation = jnp.zeros_like(classification.final_violation_mask).at[safe_selected_action].set(exact.final_violation)
        selected_classification = classification.replace(available=classification.available | hindsight_target, rule_follow_mask=selected_rule_follow, rule_violation_mask=selected_rule_violation, final_follow_mask=selected_final_follow, final_violation_mask=selected_final_violation, focused_meaning_mask=jnp.zeros_like(classification.focused_meaning_mask), semantic_evidence_mask=jnp.zeros_like(classification.semantic_evidence_mask))
        solver_diagnostics = result.solver_diagnostics.replace(retained_interpretation_count=exact.retained_interpretation_count, decision_count=exact.decision_count, propagation_count=exact.propagation_count, exact_knowledge_query_count=represented_query_count, completed_branch_count=exact.scheduler.completed_branch_count, reused_residual_count=exact.scheduler.reused_residual_count, distinct_guard_reuse_count=exact.scheduler.distinct_guard_reuse_count, cache_miss_count=exact.scheduler.cache_miss_count, cache_fallback_count=exact.scheduler.cache_fallback_count, selected_exact_solver_invocation_count=jnp.asarray(1, dtype=jnp.int32), decision_choice_attempt_count=exact.scheduler.choice_attempt_count, immediately_inconsistent_choice_count=exact.scheduler.immediately_inconsistent_choice_count, semantic_cell_attempt_count=exact.scheduler.semantic_cell_attempt_count, semantic_cell_verified_count=exact.scheduler.semantic_cell_verified_count, search_decision_mask=pad_profile_decision_axis(exact.scheduler.search_decision_mask), per_decision_choice_attempt_count=pad_profile_decision_axis(exact.scheduler.decision_choice_attempt_count), per_decision_feasible_child_count=pad_profile_decision_axis(exact.scheduler.decision_feasible_child_count), per_decision_contradictory_child_count=pad_profile_decision_axis(exact.scheduler.decision_contradictory_child_count), per_decision_completed_residual_count=pad_profile_decision_axis(exact.scheduler.decision_completed_residual_count), search_counter_overflow=exact.scheduler.counter_overflow, per_decision_counter_overflow=pad_profile_decision_axis(exact.scheduler.decision_counter_overflow))
        solver_diagnostics = _merge_knowledge_work_diagnostics(solver_diagnostics, _scheduler_knowledge_work_counts(exact.scheduler))
        raw_selected_predicates_fit = jnp.all(~raw_selected_license_valid | (compiled.program.action_licenses.physical_predicate_count <= selected_physical_predicate_width))
        exact_capacity_proven = (raw_selected_license_count <= selected_license_capacity) & raw_selected_predicates_fit & (selected_license_count <= license_capacity) & typed_relations_within_capacity & predicate_formulas_within_capacity
        capacity_diagnostics = result.capacity_diagnostics.replace(within_proven_capacity=result.capacity_diagnostics.within_proven_capacity & exact_capacity_proven)
        mistaken = exact.satisfiable & exact.universal_final_violation
        transition_axis = jnp.arange(MAX_TRANSITIONS, dtype=jnp.int16)
        mistaken_row = transition_axis == request.target_boundary
        mistaken_actions = result.mistaken_actions.replace(count=jnp.where(mistaken, 1, 0).astype(jnp.int16), valid=mistaken & mistaken_row, transition_index=jnp.where(mistaken & mistaken_row, transition_axis, jnp.asarray(-1, dtype=jnp.int16)), historical_actor=jnp.where(mistaken & mistaken_row, acting_player, jnp.asarray(-1, dtype=jnp.int8)), action_id=jnp.where(mistaken & mistaken_row, selected_action_id, jnp.asarray(-1, dtype=jnp.int8)), rule_violation_mask=jnp.where((mistaken & mistaken_row)[:, None], exact.universal_rule_violation_mask[None, :], False))
        return result.replace(action_classification=selected_classification, mistaken_actions=mistaken_actions, solver_diagnostics=solver_diagnostics, capacity_diagnostics=capacity_diagnostics)
    historical_timeline = historical_replay.timeline if historical_replay is not None else empty_historical_semantic_timeline(archive)
    if historical_replay is not None:
        result = result.replace(card_notes=project_observer_card_notes(archive, request, result.card_notes, disabled_source_transitions, historical_replay))
    note_masks = jnp.stack((result.card_notes.play_identity_mask, result.card_notes.ready_play_identity_mask, result.card_notes.waiting_play_identity_mask, result.card_notes.five_save_identity_mask, result.card_notes.two_save_identity_mask, result.card_notes.critical_save_identity_mask, result.card_notes.prompt_identity_mask, result.card_notes.finesse_identity_mask, result.card_notes.good_touch_identity_mask))
    note_fields, note_slots = jnp.indices(note_masks.shape, dtype=jnp.int32)
    note_output_valid = result.card_notes.valid[None, :] & (note_masks != 0)
    safe_note_cards = jnp.clip(result.card_notes.stable_card_id, 0, MAX_CARDS - 1)
    side_good_touch_contributions = historical_side_good_touch_identity_masks(archive, request.target_boundary, result.card_notes, disabled_source_transitions, historical_timeline)
    historical_source_count = side_good_touch_contributions.shape[0]
    source_axis = jnp.arange(historical_source_count, dtype=jnp.int16)
    side_contribution_source_transition = jnp.min(jnp.where(side_good_touch_contributions != 0, source_axis[:, None], jnp.int16(historical_source_count)), axis=0)
    side_contribution_valid = side_contribution_source_transition < historical_source_count
    safe_side_source = jnp.clip(side_contribution_source_transition, 0, historical_source_count - 1)
    side_contribution_masks = jnp.take_along_axis(side_good_touch_contributions, safe_side_source[None, :], axis=0)[0]
    side_note_slots = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    side_contribution_cards = result.card_notes.stable_card_id
    side_contribution_source_ids = source_by_transition[safe_side_source]
    side_contribution_provenance_ids = safe_side_source.astype(jnp.int32) * MAX_CARDS + jnp.clip(side_contribution_cards, 0, MAX_CARDS - 1)
    note_source_transitions = jnp.full(note_masks.shape, -1, dtype=jnp.int16)
    note_source_ids = jnp.full(note_masks.shape, -1, dtype=jnp.int32)
    note_provenance_ids = jnp.full(note_masks.shape, -1, dtype=jnp.int32)
    note_physical_cards = jnp.broadcast_to(result.card_notes.stable_card_id[None, :], note_masks.shape)
    note_slot_by_card = jnp.full((MAX_CARDS,), MAX_HAND_SIZE, dtype=jnp.int32).at[jnp.where(result.card_notes.valid, safe_note_cards, MAX_CARDS)].set(jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32), mode='drop')
    focused_meaning_note_field = jnp.asarray((0, 3, 4, 5), dtype=jnp.int32)
    connection_rows, prerequisite_rows = jnp.indices(result.play_connections.prerequisite_identity_masks.shape, dtype=jnp.int32)
    connection_focus_valid = result.play_connections.valid & (result.play_connections.focus_identity_mask != 0)
    prerequisite_output_valid = result.play_connections.valid[:, None] & (prerequisite_rows < result.play_connections.prerequisite_count[:, None]) & (result.play_connections.prerequisite_identity_masks != 0)
    obligation_rows, candidate_rows = jnp.indices(result.obligations.candidate_identity_masks.shape, dtype=jnp.int32)
    obligation_focus_valid = result.obligations.valid & (result.obligations.focus_identity_mask != 0)
    candidate_output_valid = result.obligations.valid[:, None] & (candidate_rows < result.obligations.candidate_count[:, None]) & (result.obligations.candidate_identity_masks != 0)
    focused_actions, focused_fields = jnp.indices(classification.focused_meaning_mask.shape, dtype=jnp.int32)
    evidence_actions, evidence_fields = jnp.indices(classification.semantic_evidence_mask.shape, dtype=jnp.int32)
    target_guarded_semantics = jax.tree.map(lambda value: value[safe_target_root_id], compiled.clue_physical_semantics)
    guarded_set_valid = target_guarded_semantics.predicate_set_id.reshape(-1) >= 0
    guarded_set_axis = jnp.arange(ROOT_PHYSICAL_SEMANTIC_SET_COUNT, dtype=jnp.int32)
    guarded_lane = guarded_set_axis // _PHYSICAL_SEMANTIC_VARIANT_COUNT
    guarded_variant = guarded_set_axis % _PHYSICAL_SEMANTIC_VARIANT_COUNT
    guarded_finesse = jnp.concatenate((target_guarded_semantics.finesse_valid, jnp.zeros((_MAX_HISTORICAL_FOCUS_LANES, 1), dtype=jnp.bool_)), axis=1).reshape(-1)
    guarded_two_save = (guarded_variant == TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT) & jnp.repeat(target_guarded_semantics.two_save_valid, _PHYSICAL_SEMANTIC_VARIANT_COUNT)
    guarded_save_principle = target_guarded_semantics.save_principle_valid.reshape(-1)
    guarded_output_slot = jnp.arange(4, dtype=jnp.int32)
    guarded_output_valid = guarded_set_valid[:, None] & jnp.stack((guarded_finesse | guarded_two_save, guarded_finesse, guarded_finesse, guarded_save_principle), axis=1)
    guarded_action_id = archive.transition_action_id[request.target_boundary.astype(jnp.int32)].astype(jnp.int32)
    guarded_output_is_meaning = guarded_output_slot[None, :] == 0
    guarded_output_kind = jnp.where(guarded_output_is_meaning, int(OutputKind.FOCUSED_MEANING), int(OutputKind.SEMANTIC_EVIDENCE)).astype(jnp.uint8)
    guarded_output_auxiliary = jnp.where(guarded_output_is_meaning, jnp.where(guarded_finesse[:, None], int(FocusedMeaning.PLAY), int(FocusedMeaning.TWO_SAVE)), jnp.where(guarded_output_slot[None, :] == 1, int(EvidenceFlag.PLAY_WAITING), jnp.where(guarded_output_slot[None, :] == 2, int(EvidenceFlag.PLAY_FINESSE), int(EvidenceFlag.SAVE_PRINCIPLE_APPLIED)))).astype(jnp.int32)
    guarded_output_identity_mask = jnp.where(guarded_output_is_meaning, target_guarded_semantics.focus_identity_mask[guarded_lane, None], jnp.uint32(0))
    guarded_output_set_id = jnp.broadcast_to(target_guarded_semantics.predicate_set_id.reshape(-1)[:, None], guarded_output_valid.shape)
    guarded_connection_match = guarded_set_valid[:, None, None] & (guarded_result_references.connections.predicate_set_ids[None, :, :] == target_guarded_semantics.predicate_set_id.reshape(-1)[:, None, None]) & guarded_result_references.connections.predicate_set_expected[None, :, :] & (jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)[None, None, :] < guarded_result_references.connections.predicate_set_count[None, :, None]) & (result_connection_to_typed[None, :, None] >= 0)
    guarded_connection_match_count = jnp.sum(guarded_connection_match, axis=(1, 2), dtype=jnp.int32)
    guarded_typed_connection_id = jnp.max(jnp.where(guarded_connection_match, result_connection_to_typed[None, :, None], -1), axis=(1, 2))
    guarded_output_connection_id = jnp.broadcast_to(jnp.where(guarded_finesse & (guarded_connection_match_count == 1), guarded_typed_connection_id, -1)[:, None], guarded_output_valid.shape)
    output_valid_opportunities = jnp.concatenate((side_contribution_valid.reshape(-1), note_output_valid.reshape(-1), connection_focus_valid, prerequisite_output_valid.reshape(-1), obligation_focus_valid, candidate_output_valid.reshape(-1), focused_meaning_valid.reshape(-1), classification.semantic_evidence_mask.reshape(-1), guarded_output_valid.reshape(-1)))
    output_kind_opportunities = jnp.concatenate((jnp.full(side_contribution_masks.size, int(OutputKind.CARD_NOTE), dtype=jnp.uint8), jnp.full(note_masks.size, int(OutputKind.CARD_NOTE), dtype=jnp.uint8), jnp.full(result.play_connections.focus_identity_mask.size, int(OutputKind.PLAY_CONNECTION), dtype=jnp.uint8), jnp.full(result.play_connections.prerequisite_identity_masks.size, int(OutputKind.PLAY_CONNECTION), dtype=jnp.uint8), jnp.full(result.obligations.focus_identity_mask.size, int(OutputKind.OBLIGATION), dtype=jnp.uint8), jnp.full(result.obligations.candidate_identity_masks.size, int(OutputKind.OBLIGATION), dtype=jnp.uint8), jnp.full(classification.focused_meaning_mask.size, int(OutputKind.FOCUSED_MEANING), dtype=jnp.uint8), jnp.full(classification.semantic_evidence_mask.size, int(OutputKind.SEMANTIC_EVIDENCE), dtype=jnp.uint8), jnp.broadcast_to(guarded_output_kind, guarded_output_valid.shape).reshape(-1)))
    output_target_opportunities = jnp.concatenate((side_note_slots.reshape(-1), note_slots.reshape(-1), jnp.arange(result.play_connections.valid.size, dtype=jnp.int32), connection_rows.reshape(-1), jnp.arange(result.obligations.valid.size, dtype=jnp.int32), obligation_rows.reshape(-1), focused_actions.reshape(-1), evidence_actions.reshape(-1), jnp.full(guarded_output_valid.size, guarded_action_id, dtype=jnp.int32)))
    output_auxiliary_opportunities = jnp.concatenate((jnp.full(side_contribution_masks.size, 8, dtype=jnp.int32), note_fields.reshape(-1), jnp.zeros(result.play_connections.valid.size, dtype=jnp.int32), (prerequisite_rows + 1).reshape(-1), jnp.zeros(result.obligations.valid.size, dtype=jnp.int32), (candidate_rows + 1).reshape(-1), focused_fields.reshape(-1), evidence_fields.reshape(-1), guarded_output_auxiliary.reshape(-1)))
    output_mask_opportunities = jnp.concatenate((side_contribution_masks.reshape(-1), note_masks.reshape(-1), result.play_connections.focus_identity_mask, result.play_connections.prerequisite_identity_masks.reshape(-1), result.obligations.focus_identity_mask, result.obligations.candidate_identity_masks.reshape(-1), focused_meaning_identity_mask.reshape(-1), jnp.zeros(classification.semantic_evidence_mask.size, dtype=jnp.uint32), guarded_output_identity_mask.reshape(-1))).astype(jnp.uint32)
    output_source_transition_opportunities = jnp.concatenate((side_contribution_source_transition.astype(jnp.int16).reshape(-1), note_source_transitions.reshape(-1), result.play_connections.source_transition_index, jnp.broadcast_to(result.play_connections.source_transition_index[:, None], result.play_connections.prerequisite_identity_masks.shape).reshape(-1), result.obligations.source_transition_index, jnp.broadcast_to(result.obligations.source_transition_index[:, None], result.obligations.candidate_identity_masks.shape).reshape(-1), focused_meaning_source_transition.reshape(-1), jnp.full(classification.semantic_evidence_mask.size, -1, dtype=jnp.int16), jnp.full(guarded_output_valid.size, request.target_boundary, dtype=jnp.int16)))
    output_rule_opportunities = jnp.concatenate((jnp.full(side_contribution_masks.size, int(HSMApplicationRule.CARD_NOTE), dtype=jnp.int16), jnp.full(note_masks.size, int(HSMApplicationRule.CARD_NOTE), dtype=jnp.int16), jnp.full(result.play_connections.focus_identity_mask.size, int(HSMApplicationRule.PLAY_CONNECTION), dtype=jnp.int16), jnp.full(result.play_connections.prerequisite_identity_masks.size, int(HSMApplicationRule.PLAY_CONNECTION), dtype=jnp.int16), jnp.full(result.obligations.focus_identity_mask.size, int(HSMApplicationRule.CONNECTION_OBLIGATION), dtype=jnp.int16), jnp.full(result.obligations.candidate_identity_masks.size, int(HSMApplicationRule.CONNECTION_OBLIGATION), dtype=jnp.int16), jnp.full(classification.focused_meaning_mask.size, int(HSMApplicationRule.FOCUSED_ACTION_MEANING), dtype=jnp.int16), jnp.full(classification.semantic_evidence_mask.size, int(HSMApplicationRule.ACTION_SEMANTIC_EVIDENCE), dtype=jnp.int16), jnp.where(guarded_output_is_meaning, int(HSMApplicationRule.FOCUSED_ACTION_MEANING), int(HSMApplicationRule.ACTION_SEMANTIC_EVIDENCE)).astype(jnp.int16).repeat(ROOT_PHYSICAL_SEMANTIC_SET_COUNT, axis=0).reshape(-1)))
    output_meaning_opportunities = jnp.concatenate((jnp.full(side_contribution_masks.size, int(HSMApplicationMeaning.GOOD_TOUCH_NOTE), dtype=jnp.int16), (note_fields.reshape(-1) + int(HSMApplicationMeaning.PLAY_NOTE)).astype(jnp.int16), jnp.full(result.play_connections.focus_identity_mask.size, int(HSMApplicationMeaning.CONNECTION_FOCUS), dtype=jnp.int16), jnp.full(result.play_connections.prerequisite_identity_masks.size, int(HSMApplicationMeaning.CONNECTION_PREREQUISITE), dtype=jnp.int16), jnp.full(result.obligations.focus_identity_mask.size, int(HSMApplicationMeaning.OBLIGATION_FOCUS), dtype=jnp.int16), jnp.full(result.obligations.candidate_identity_masks.size, int(HSMApplicationMeaning.OBLIGATION_CANDIDATE), dtype=jnp.int16), (focused_fields.reshape(-1) + int(HSMApplicationMeaning.FOCUSED_PLAY)).astype(jnp.int16), (evidence_fields.reshape(-1) + int(HSMApplicationMeaning.EVIDENCE_TEMPO)).astype(jnp.int16), jnp.where(guarded_output_is_meaning, guarded_output_auxiliary + int(HSMApplicationMeaning.FOCUSED_PLAY), guarded_output_auxiliary + int(HSMApplicationMeaning.EVIDENCE_TEMPO)).astype(jnp.int16).reshape(-1)))
    output_subject_kind_opportunities = jnp.concatenate((jnp.full(side_contribution_masks.size, int(HSMApplicationSubjectKind.STABLE_CARD), dtype=jnp.uint8), jnp.full(note_masks.size, int(HSMApplicationSubjectKind.STABLE_CARD), dtype=jnp.uint8), jnp.full(result.play_connections.focus_identity_mask.size, int(HSMApplicationSubjectKind.STABLE_CARD), dtype=jnp.uint8), jnp.full(result.play_connections.prerequisite_identity_masks.size, int(HSMApplicationSubjectKind.STABLE_CARD), dtype=jnp.uint8), jnp.full(result.obligations.focus_identity_mask.size, int(HSMApplicationSubjectKind.STABLE_CARD), dtype=jnp.uint8), jnp.full(result.obligations.candidate_identity_masks.size, int(HSMApplicationSubjectKind.STABLE_CARD), dtype=jnp.uint8), jnp.full(classification.focused_meaning_mask.size, int(HSMApplicationSubjectKind.CANONICAL_ACTION), dtype=jnp.uint8), jnp.full(classification.semantic_evidence_mask.size, int(HSMApplicationSubjectKind.CANONICAL_ACTION), dtype=jnp.uint8), jnp.full(guarded_output_valid.size, int(HSMApplicationSubjectKind.CANONICAL_ACTION), dtype=jnp.uint8)))
    output_subject_opportunities = jnp.concatenate((side_contribution_cards.astype(jnp.int16).reshape(-1), result.card_notes.stable_card_id[note_slots].reshape(-1), result.play_connections.focus_card_id, result.play_connections.prerequisite_card_ids.reshape(-1), result.obligations.focus_card_id, result.obligations.candidate_card_ids.reshape(-1), focused_actions.astype(jnp.int16).reshape(-1), evidence_actions.astype(jnp.int16).reshape(-1), jnp.full(guarded_output_valid.size, guarded_action_id, dtype=jnp.int16)))
    output_physical_card_opportunities = jnp.concatenate((jnp.full(side_contribution_masks.size, -1, dtype=jnp.int16), note_physical_cards.reshape(-1), result.play_connections.focus_card_id, result.play_connections.prerequisite_card_ids.reshape(-1), result.obligations.focus_card_id, result.obligations.candidate_card_ids.reshape(-1), focused_meaning_physical_card_id.astype(jnp.int16).reshape(-1), jnp.full(classification.semantic_evidence_mask.size, -1, dtype=jnp.int16), jnp.broadcast_to(jnp.where(guarded_output_is_meaning, target_guarded_semantics.focus_card_id, -1), guarded_output_valid.shape).astype(jnp.int16).reshape(-1)))
    output_provenance_opportunities = jnp.concatenate((side_contribution_provenance_ids.reshape(-1), note_provenance_ids.reshape(-1), result.play_connections.provenance_id, jnp.broadcast_to(result.play_connections.provenance_id[:, None], result.play_connections.prerequisite_identity_masks.shape).reshape(-1), result.obligations.provenance_id, jnp.broadcast_to(result.obligations.provenance_id[:, None], result.obligations.candidate_identity_masks.shape).reshape(-1), focused_meaning_provenance_id.reshape(-1), jnp.full(classification.semantic_evidence_mask.size, -1, dtype=jnp.int32), jnp.full(guarded_output_valid.size, request.target_boundary.astype(jnp.int32) * MAX_ACTIONS + guarded_action_id, dtype=jnp.int32)))
    output_source_opportunities = jnp.concatenate((side_contribution_source_ids.reshape(-1), note_source_ids.reshape(-1), connection_source_ids, jnp.broadcast_to(connection_source_ids[:, None], result.play_connections.prerequisite_identity_masks.shape).reshape(-1), obligation_source_ids, jnp.broadcast_to(obligation_source_ids[:, None], result.obligations.candidate_identity_masks.shape).reshape(-1), jnp.full(classification.focused_meaning_mask.size, -1, dtype=jnp.int32), jnp.full(classification.semantic_evidence_mask.size, -1, dtype=jnp.int32), jnp.full(guarded_output_valid.size, -1, dtype=jnp.int32)))
    output_guard_opportunities = jnp.concatenate((jnp.full(side_contribution_masks.size, -1, dtype=jnp.int32), jnp.full(note_masks.size, -1, dtype=jnp.int32), connection_guard_ids, jnp.broadcast_to(connection_guard_ids[:, None], result.play_connections.prerequisite_identity_masks.shape).reshape(-1), obligation_guard_ids, jnp.broadcast_to(obligation_guard_ids[:, None], result.obligations.candidate_identity_masks.shape).reshape(-1), jnp.broadcast_to(action_guard_ids[:, None], classification.focused_meaning_mask.shape).reshape(-1), jnp.broadcast_to(action_guard_ids[:, None], classification.semantic_evidence_mask.shape).reshape(-1), jnp.full(guarded_output_valid.size, -1, dtype=jnp.int32)))
    output_connection_opportunities = jnp.concatenate((jnp.full(side_contribution_masks.size, -1, dtype=jnp.int32), jnp.full(note_masks.size, -1, dtype=jnp.int32), result_connection_to_typed, jnp.broadcast_to(result_connection_to_typed[:, None], result.play_connections.prerequisite_identity_masks.shape).reshape(-1), result_obligation_to_typed, jnp.broadcast_to(result_obligation_to_typed[:, None], result.obligations.candidate_identity_masks.shape).reshape(-1), jnp.full(classification.focused_meaning_mask.size, -1, dtype=jnp.int32), jnp.full(classification.semantic_evidence_mask.size, -1, dtype=jnp.int32), guarded_output_connection_id.reshape(-1)))
    output_predicate_set_count_opportunities = jnp.concatenate((jnp.zeros(side_contribution_masks.size, dtype=jnp.int32), jnp.zeros(note_masks.size, dtype=jnp.int32), guarded_result_references.connections.predicate_set_count, jnp.broadcast_to(guarded_result_references.connections.predicate_set_count[:, None], result.play_connections.prerequisite_identity_masks.shape).reshape(-1), guarded_result_references.obligations.predicate_set_count, jnp.broadcast_to(guarded_result_references.obligations.predicate_set_count[:, None], result.obligations.candidate_identity_masks.shape).reshape(-1), jnp.zeros(classification.focused_meaning_mask.size, dtype=jnp.int32), jnp.zeros(classification.semantic_evidence_mask.size, dtype=jnp.int32), guarded_output_valid.reshape(-1).astype(jnp.int32)))
    empty_output_predicate_sets = jnp.full((side_contribution_masks.size + note_masks.size, MAX_HAND_SIZE), -1, dtype=jnp.int32)
    guarded_output_predicate_sets = jnp.full((guarded_output_valid.size, MAX_HAND_SIZE), -1, dtype=jnp.int32).at[:, 0].set(guarded_output_set_id.reshape(-1))
    output_predicate_set_id_opportunities = jnp.concatenate((empty_output_predicate_sets, guarded_result_references.connections.predicate_set_ids, jnp.broadcast_to(guarded_result_references.connections.predicate_set_ids[:, None, :], result.play_connections.prerequisite_identity_masks.shape + (MAX_HAND_SIZE,)).reshape(-1, MAX_HAND_SIZE), guarded_result_references.obligations.predicate_set_ids, jnp.broadcast_to(guarded_result_references.obligations.predicate_set_ids[:, None, :], result.obligations.candidate_identity_masks.shape + (MAX_HAND_SIZE,)).reshape(-1, MAX_HAND_SIZE), jnp.full((classification.focused_meaning_mask.size + classification.semantic_evidence_mask.size, MAX_HAND_SIZE), -1, dtype=jnp.int32), guarded_output_predicate_sets))
    output_predicate_set_expected_opportunities = jnp.concatenate((jnp.ones(empty_output_predicate_sets.shape, dtype=jnp.bool_), guarded_result_references.connections.predicate_set_expected, jnp.broadcast_to(guarded_result_references.connections.predicate_set_expected[:, None, :], result.play_connections.prerequisite_identity_masks.shape + (MAX_HAND_SIZE,)).reshape(-1, MAX_HAND_SIZE), guarded_result_references.obligations.predicate_set_expected, jnp.broadcast_to(guarded_result_references.obligations.predicate_set_expected[:, None, :], result.obligations.candidate_identity_masks.shape + (MAX_HAND_SIZE,)).reshape(-1, MAX_HAND_SIZE), jnp.ones((classification.focused_meaning_mask.size + classification.semantic_evidence_mask.size + guarded_output_valid.size, MAX_HAND_SIZE), dtype=jnp.bool_)))
    output_formula_id_opportunities = jnp.concatenate((jnp.full(side_contribution_masks.size + note_masks.size, -1, dtype=jnp.int32), guarded_result_references.connections.formula_id, jnp.broadcast_to(guarded_result_references.connections.formula_id[:, None], result.play_connections.prerequisite_identity_masks.shape).reshape(-1), guarded_result_references.obligations.formula_id, jnp.broadcast_to(guarded_result_references.obligations.formula_id[:, None], result.obligations.candidate_identity_masks.shape).reshape(-1), jnp.full(classification.focused_meaning_mask.size + classification.semantic_evidence_mask.size + guarded_output_valid.size, -1, dtype=jnp.int32)))
    output_formula_expected_opportunities = jnp.concatenate((jnp.ones(side_contribution_masks.size + note_masks.size, dtype=jnp.bool_), guarded_result_references.connections.formula_expected, jnp.broadcast_to(guarded_result_references.connections.formula_expected[:, None], result.play_connections.prerequisite_identity_masks.shape).reshape(-1), guarded_result_references.obligations.formula_expected, jnp.broadcast_to(guarded_result_references.obligations.formula_expected[:, None], result.obligations.candidate_identity_masks.shape).reshape(-1), jnp.ones(classification.focused_meaning_mask.size + classification.semantic_evidence_mask.size + guarded_output_valid.size, dtype=jnp.bool_)))
    safe_output_source_transitions = jnp.clip(output_source_transition_opportunities, 0, MAX_TRANSITIONS - 1)
    output_historical_actor_opportunities = jnp.where(output_source_transition_opportunities >= 0, archive.transition_actor[safe_output_source_transitions], -1).astype(jnp.int8)
    output_capacity = program.output_contributions.valid.size
    output_count = jnp.sum(output_valid_opportunities, dtype=jnp.int32)
    packed_output_ids = jnp.nonzero(output_valid_opportunities, size=output_capacity, fill_value=0)[0]
    output_axis = jnp.arange(output_capacity, dtype=jnp.int32)
    output_valid = output_axis < output_count
    packed_output_connection_ids = output_connection_opportunities[packed_output_ids]
    packed_output_predicate_set_counts = output_predicate_set_count_opportunities[packed_output_ids]
    packed_output_predicate_set_ids = output_predicate_set_id_opportunities[packed_output_ids]
    packed_output_predicate_set_expected = output_predicate_set_expected_opportunities[packed_output_ids]
    packed_output_formula_ids = output_formula_id_opportunities[packed_output_ids]
    packed_output_formula_expected = output_formula_expected_opportunities[packed_output_ids]
    packed_output_kinds = output_kind_opportunities[packed_output_ids]
    packed_output_source_transitions = output_source_transition_opportunities[packed_output_ids]
    current_package_payload = (packed_output_source_transitions == request.target_boundary) & ((packed_output_kinds == int(OutputKind.PLAY_CONNECTION)) | (packed_output_kinds == int(OutputKind.OBLIGATION)))
    package_payload = current_package_payload | (packed_output_connection_ids >= 0)
    outputs = program.output_contributions.replace(count=output_count, valid=output_valid, positive=output_valid, kind=jnp.where(output_valid, output_kind_opportunities[packed_output_ids], 0).astype(jnp.uint8), target_index=jnp.where(output_valid, output_target_opportunities[packed_output_ids], -1), auxiliary_index=jnp.where(output_valid, output_auxiliary_opportunities[packed_output_ids], -1), identity_mask=jnp.where(output_valid, output_mask_opportunities[packed_output_ids], jnp.uint32(0)).astype(jnp.uint32), physical_card_id=jnp.where(output_valid & ~package_payload, output_physical_card_opportunities[packed_output_ids], -1).astype(jnp.int32), connection_id=jnp.where(output_valid, packed_output_connection_ids, -1).astype(jnp.int32), physical_predicate_set_count=jnp.where(output_valid, packed_output_predicate_set_counts, 0).astype(jnp.int32), physical_predicate_set_ids=jnp.where(output_valid[:, None], packed_output_predicate_set_ids, -1).astype(jnp.int32), physical_predicate_set_expected=jnp.where(output_valid[:, None], packed_output_predicate_set_expected, True), formula_id=jnp.where(output_valid, packed_output_formula_ids, -1).astype(jnp.int32), formula_expected=jnp.where(output_valid, packed_output_formula_expected, True), identity_decision_id=jnp.where(output_valid & ~package_payload & ~(hindsight_target & (output_source_transition_opportunities[packed_output_ids] == request.target_boundary)) & (output_physical_card_opportunities[packed_output_ids] >= 0) & (output_physical_card_opportunities[packed_output_ids] < identity_decision_count), output_physical_card_opportunities[packed_output_ids], -1).astype(jnp.int32), guard_id=jnp.where(output_valid, output_guard_opportunities[packed_output_ids], -1).astype(jnp.int32), source_id=jnp.where(output_valid, output_source_opportunities[packed_output_ids], -1), application_provenance_id=jnp.where(output_valid, output_provenance_opportunities[packed_output_ids], -1), source_transition_index=jnp.where(output_valid, output_source_transition_opportunities[packed_output_ids], -1).astype(jnp.int16), historical_actor=jnp.where(output_valid, output_historical_actor_opportunities[packed_output_ids], -1).astype(jnp.int8), outer_observer=jnp.where(output_valid, archive.perspective_player, -1).astype(jnp.int8), application_rule_id=jnp.where(output_valid, output_rule_opportunities[packed_output_ids], -1).astype(jnp.int16), application_meaning_id=jnp.where(output_valid, output_meaning_opportunities[packed_output_ids], -1).astype(jnp.int16), application_subject_kind=jnp.where(output_valid, output_subject_kind_opportunities[packed_output_ids], 0).astype(jnp.uint8), application_subject_id=jnp.where(output_valid, output_subject_opportunities[packed_output_ids], -1).astype(jnp.int16))
    exact_program = program.replace(decisions=decisions, action_licenses=licenses, sources=sources, output_contributions=outputs)
    exact_solver_arguments = {'frame_id': exact_frame_id, 'merge_cache_capacity': merge_cache_capacity, 'knowledge_cache_capacity': knowledge_cache_capacity}
    if catalogue_actions:
        exact_solver_arguments['legal_action_mask'] = request.legal_action_mask
    exact = solve_exact_catalogue_program(exact_program, **exact_solver_arguments)
    aggregate_output_active = exact.supported_output_active
    aggregate_output_identity_mask = exact.supported_output_identity_mask
    exact_output_kind = outputs.kind
    exact_output_target = jnp.maximum(outputs.target_index, 0)
    exact_output_auxiliary = jnp.maximum(outputs.auxiliary_index, 0)
    signature_padding = empty_hsm_result(generation_id=result.generation_id, request=request)

    def project_signature(rule_follow_mask, rule_violation_mask, final_follow_mask, final_violation_mask, signature_output_active, signature_output_identity_mask):
        """Project one compiler-declared signature into public semantic rows."""
        signature_output_active = signature_output_active & output_valid
        projected_classification = classification.replace(available=classification.available | (request.target_boundary < request.evidence_boundary), rule_follow_mask=rule_follow_mask, rule_violation_mask=rule_violation_mask, final_follow_mask=final_follow_mask, final_violation_mask=final_violation_mask)
        note_output = signature_output_active & (exact_output_kind == int(OutputKind.CARD_NOTE))
        projected_note_masks = jnp.zeros_like(note_masks).at[jnp.where(note_output, exact_output_auxiliary, note_masks.shape[0]), jnp.where(note_output, exact_output_target, note_masks.shape[1])].set(signature_output_identity_mask, mode='drop').astype(jnp.uint32)
        focused_note_output = signature_output_active & (exact_output_kind == int(OutputKind.FOCUSED_MEANING)) & (outputs.physical_card_id >= 0)
        focused_note_slot = note_slot_by_card[jnp.clip(outputs.physical_card_id, 0, MAX_CARDS - 1)]
        focused_note_valid = focused_note_output & (focused_note_slot < MAX_HAND_SIZE)
        projected_focused_note_masks = jnp.zeros_like(note_masks).at[jnp.where(focused_note_valid, focused_meaning_note_field[jnp.clip(exact_output_auxiliary, 0, NUM_FOCUSED_MEANINGS - 1)], note_masks.shape[0]), jnp.where(focused_note_valid, focused_note_slot, note_masks.shape[1])].set(signature_output_identity_mask, mode='drop')
        projected_note_masks |= projected_focused_note_masks
        notes = result.card_notes.replace(play_identity_mask=projected_note_masks[0], ready_play_identity_mask=projected_note_masks[1], waiting_play_identity_mask=projected_note_masks[2], five_save_identity_mask=projected_note_masks[3], two_save_identity_mask=projected_note_masks[4], critical_save_identity_mask=projected_note_masks[5], prompt_identity_mask=projected_note_masks[6], finesse_identity_mask=projected_note_masks[7], good_touch_identity_mask=projected_note_masks[8])
        connection_output = signature_output_active & (exact_output_kind == int(OutputKind.PLAY_CONNECTION))
        projected_connection_masks = jnp.zeros((result.play_connections.valid.size, result.play_connections.prerequisite_identity_masks.shape[1] + 1), dtype=jnp.uint32).at[jnp.where(connection_output, exact_output_target, result.play_connections.valid.size), jnp.where(connection_output, exact_output_auxiliary, result.play_connections.prerequisite_identity_masks.shape[1] + 1)].set(signature_output_identity_mask, mode='drop')
        connection_valid = result.play_connections.valid & (projected_connection_masks[:, 0] != 0)
        connections = result.play_connections.replace(valid=connection_valid, focus_identity_mask=projected_connection_masks[:, 0], prerequisite_identity_masks=projected_connection_masks[:, 1:])
        connections = mask_invalid_projected_rows(connections, signature_padding.play_connections, connection_valid)
        obligation_output = signature_output_active & (exact_output_kind == int(OutputKind.OBLIGATION))
        projected_obligation_masks = jnp.zeros((result.obligations.valid.size, result.obligations.candidate_identity_masks.shape[1] + 1), dtype=jnp.uint32).at[jnp.where(obligation_output, exact_output_target, result.obligations.valid.size), jnp.where(obligation_output, exact_output_auxiliary, result.obligations.candidate_identity_masks.shape[1] + 1)].set(signature_output_identity_mask, mode='drop')
        obligation_valid = result.obligations.valid & (projected_obligation_masks[:, 0] != 0)
        obligations = result.obligations.replace(valid=obligation_valid, focus_identity_mask=projected_obligation_masks[:, 0], candidate_identity_masks=projected_obligation_masks[:, 1:])
        obligations = mask_invalid_projected_rows(obligations, signature_padding.obligations, obligation_valid)
        focused_meanings = jnp.zeros_like(classification.focused_meaning_mask).at[exact_output_target, exact_output_auxiliary].max(signature_output_active & (exact_output_kind == int(OutputKind.FOCUSED_MEANING)), mode='drop')
        semantic_evidence = jnp.zeros_like(classification.semantic_evidence_mask).at[exact_output_target, exact_output_auxiliary].max(signature_output_active & (exact_output_kind == int(OutputKind.SEMANTIC_EVIDENCE)), mode='drop')
        semantic_evidence = semantic_evidence.at[:, int(EvidenceFlag.SAVE_PRINCIPLE_APPLIED)].set(rule_follow_mask[int(Classifier.SAVE_PRINCIPLE)])
        return (notes, connections, obligations, projected_classification.replace(focused_meaning_mask=focused_meanings, semantic_evidence_mask=semantic_evidence))
    notes, connections, obligations, exact_classification = project_signature(exact.rule_follow_mask, exact.rule_violation_mask, exact.final_follow_mask, exact.final_violation_mask, aggregate_output_active, aggregate_output_identity_mask)
    solver_diagnostics = result.solver_diagnostics.replace(retained_interpretation_count=exact.retained_interpretation_count, decision_count=represented_decision_count, propagation_count=exact.propagation_count, exact_knowledge_query_count=represented_query_count, completed_branch_count=exact.scheduler.completed_branch_count, reused_residual_count=exact.scheduler.reused_residual_count, distinct_guard_reuse_count=exact.scheduler.distinct_guard_reuse_count, cache_miss_count=exact.scheduler.cache_miss_count, cache_fallback_count=exact.scheduler.cache_fallback_count)
    solver_diagnostics = _merge_knowledge_work_diagnostics(solver_diagnostics, _scheduler_knowledge_work_counts(exact.scheduler))
    if catalogue_actions:
        solver_diagnostics = solver_diagnostics.replace(selected_exact_solver_invocation_count=exact.action_local_solver_invocation_count, decision_choice_attempt_count=exact.scheduler.choice_attempt_count, immediately_inconsistent_choice_count=exact.scheduler.immediately_inconsistent_choice_count, semantic_cell_attempt_count=exact.scheduler.semantic_cell_attempt_count, semantic_cell_verified_count=exact.scheduler.semantic_cell_verified_count, search_decision_mask=pad_profile_decision_axis(exact.scheduler.search_decision_mask), per_decision_choice_attempt_count=pad_profile_decision_axis(exact.scheduler.decision_choice_attempt_count), per_decision_feasible_child_count=pad_profile_decision_axis(exact.scheduler.decision_feasible_child_count), per_decision_contradictory_child_count=pad_profile_decision_axis(exact.scheduler.decision_contradictory_child_count), per_decision_completed_residual_count=pad_profile_decision_axis(exact.scheduler.decision_completed_residual_count), search_counter_overflow=exact.scheduler.counter_overflow, per_decision_counter_overflow=pad_profile_decision_axis(exact.scheduler.decision_counter_overflow))
    exact_capacity_proven = (license_count <= license_capacity) & (output_count <= output_capacity) & typed_relations_within_capacity & predicate_formulas_within_capacity
    capacity_diagnostics = result.capacity_diagnostics.replace(within_proven_capacity=result.capacity_diagnostics.within_proven_capacity & exact_capacity_proven)
    projected_result = result.replace(card_notes=notes, play_connections=connections, obligations=obligations, action_classification=exact_classification, solver_diagnostics=solver_diagnostics, capacity_diagnostics=capacity_diagnostics)
    return projected_result
