"""Chronological observer-knowledge tests through the public HSM operation."""

from __future__ import annotations

from dataclasses import replace
import inspect

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group import compiler as hsm_compiler
from obl.obl_train.conventions.h_group import manifests as h_group_manifests
from obl.obl_train.conventions.h_group import program as h_group_program
from obl.obl_train.conventions.h_group.archive import project_observer_replay
from obl.obl_train.conventions.h_group.contract import (
    MAX_ACTIONS,
    MAX_BOUNDARIES,
    MAX_CARDS,
    MAX_DIAGNOSTIC_OUTPUTS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    MAX_TRANSITIONS,
    NUM_CLASSIFIERS,
    NUM_FOCUSED_MEANINGS,
    NUM_IDENTITIES,
    ActionKind,
    BoundaryZeroGame,
    CanonicalTransition,
    Classifier,
    GroundedRepair,
    HSMEvaluationFailureCategory,
    HSMEvaluationPhase,
    HSMEvaluationRequest,
    HSMInvariantDefect,
    ObligationKind,
    empty_hsm_result,
)
from obl.obl_train.conventions.h_group.compiler import (
    CompiledMultiRootSemantics,
    compile_chronological_knowledge,
)
from obl.obl_train.conventions.h_group.outcomes import (
    empty_full_diagnostic_computation,
    full_diagnostic_outcome,
    require_full_diagnostic_success,
)
from obl.obl_train.conventions.h_group.solver import (
    MultiRootExactSummary,
    empty_knowledge_work_counts,
    empty_multi_root_exact_summary,
)

_public_evaluate_hsm = h_group.evaluate_hsm


def test_valid_prefix_map_preserves_padding_and_fixed_output_shape() -> None:
    """Runtime-active prefix work leaves compiler capacity padding untouched."""

    valid = jnp.asarray((True, True, False, False))
    empty = (
        jnp.asarray(-1, dtype=jnp.int16),
        jnp.zeros((2,), dtype=jnp.bool_),
    )

    values, masks = hsm_compiler._map_valid_prefix(
        valid,
        empty,
        lambda row: (
            row.astype(jnp.int16),
            jnp.asarray((True, row == 0)),
        ),
    )

    assert values.shape == (4,)
    assert masks.shape == (4, 2)
    assert values.tolist() == [0, 1, -1, -1]
    assert masks.tolist() == [
        [True, True],
        [True, False],
        [False, False],
        [False, False],
    ]


def test_active_row_map_scatter_preserves_sparse_coordinates() -> None:
    """Only active rows replace canonical padding at their original indices."""

    mapped = hsm_compiler._map_active_rows(
        jnp.asarray((False, True, False, True)),
        jnp.asarray(-1, dtype=jnp.int16),
        lambda row: (row * 10).astype(jnp.int16),
    )

    assert mapped.shape == (4,)
    assert mapped.tolist() == [-1, 10, -1, 30]


def test_append_valid_rows_packs_sparse_prefix_and_suffix_without_overwrite() -> None:
    """Sparse candidate rows stay ordered ahead of packed historical rows."""

    request = HSMEvaluationRequest(
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    padding = empty_hsm_result(
        generation_id=jnp.asarray(1, dtype=jnp.uint32),
        request=request,
    ).obligations
    prefix = padding.replace(
        valid=padding.valid.at[jnp.asarray((0, 2))].set(True),
        source_transition_index=padding.source_transition_index.at[
            jnp.asarray((0, 2))
        ].set(jnp.asarray((10, 20), dtype=jnp.int16)),
        focus_card_id=padding.focus_card_id.at[jnp.asarray((0, 2))].set(
            jnp.asarray((1, 2), dtype=jnp.int8)
        ),
    )
    suffix = padding.replace(
        valid=padding.valid.at[jnp.asarray((1, 3))].set(True),
        source_transition_index=padding.source_transition_index.at[
            jnp.asarray((1, 3))
        ].set(jnp.asarray((30, 40), dtype=jnp.int16)),
        focus_card_id=padding.focus_card_id.at[jnp.asarray((1, 3))].set(
            jnp.asarray((3, 4), dtype=jnp.int8)
        ),
    )

    appended = hsm_compiler._append_valid_rows(prefix, suffix)

    assert appended.valid[:5].tolist() == [True, True, True, True, False]
    assert appended.source_transition_index[:5].tolist() == [10, 20, 30, 40, -1]
    assert appended.focus_card_id[:5].tolist() == [1, 2, 3, 4, -1]


def test_semantic_compiler_accepts_only_observer_replay_projection() -> None:
    """Semantic compilation cannot receive the omniscient archive contract."""

    parameter = inspect.signature(compile_chronological_knowledge).parameters[
        "projection"
    ]

    assert parameter.annotation == "ObserverReplayProjection"
    assert not hasattr(h_group, "compile_convention_program")
    assert not hasattr(h_group, "ConventionProgram")


def test_observer_replay_projection_omits_omniscient_identity_sources() -> None:
    """The semantic input schema cannot carry archive secrets."""

    projection_fields = h_group.ObserverReplayProjection.__dataclass_fields__

    assert "card_identity_mask" in projection_fields
    assert "card_identity" not in projection_fields
    assert "draw_pile_identity" not in projection_fields


def test_terminal_boundary_timeline_retains_the_final_transition_touch() -> None:
    """The final transition contributes to the terminal Replay Boundary."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(181, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    request = HSMEvaluationRequest(
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    projection = project_observer_replay(archive, request)
    final_card_id = jnp.asarray(7, dtype=jnp.int32)
    projection = projection.replace(
        touched_card_mask=jnp.zeros_like(projection.touched_card_mask).at[
            MAX_TRANSITIONS - 1,
            final_card_id,
        ].set(True)
    )

    literal_gotten = hsm_compiler._literal_gotten_by_boundary(
        projection,
        MAX_TRANSITIONS,
    )

    assert literal_gotten.shape == (MAX_BOUNDARIES, MAX_CARDS)
    assert not bool(literal_gotten[MAX_TRANSITIONS - 1, final_card_id])
    assert bool(literal_gotten[MAX_TRANSITIONS, final_card_id])


def test_multi_root_contract_separates_compilation_and_exact_summary() -> None:
    """Historical roots share one program and one compact exact summary."""

    assert tuple(CompiledMultiRootSemantics.__dataclass_fields__) == (
        "program",
        "roots",
        "root_legal_action_mask",
        "root_source_transition_mask",
        "root_focused_meaning_action_id",
        "root_focused_meaning_valid",
        "root_focused_meaning_physical_card_id",
        "root_focused_meaning_identity_mask",
        "clue_physical_semantics",
        "physical_semantics_within_capacity",
    )
    assert "root_boundary" in hsm_compiler.ActionLicenseTable.__dataclass_fields__
    assert tuple(MultiRootExactSummary.__dataclass_fields__) == (
        "root_valid",
        "satisfiable",
        "universal_final_violation",
        "universal_rule_violation_mask",
        "within_capacity",
        "knowledge_work",
    )

    summary = empty_multi_root_exact_summary(
        jnp.ones((MAX_BOUNDARIES,), dtype=jnp.bool_)
    )
    assert summary.satisfiable.shape == (MAX_BOUNDARIES,)
    assert summary.universal_final_violation.shape == (MAX_BOUNDARIES,)
    assert summary.universal_rule_violation_mask.shape == (
        MAX_BOUNDARIES,
        NUM_CLASSIFIERS,
    )
    assert bool(summary.within_capacity)
    assert int(summary.knowledge_work.frame_solve_requests) == 0
    assert int(summary.knowledge_work.cardinality_propagation_passes) == 0


def test_historical_knowledge_work_is_included_in_public_diagnostics() -> None:
    """Mistaken Action passes contribute to the request's published work totals."""

    request = HSMEvaluationRequest(
        target_boundary=jnp.asarray(1, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.arange(MAX_ACTIONS, dtype=jnp.int16) < 21,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    result = empty_hsm_result(
        generation_id=jnp.asarray(180, dtype=jnp.uint32),
        request=request,
    )
    work = empty_knowledge_work_counts().replace(
        frame_solve_requests=jnp.asarray(5, dtype=jnp.int32),
        frame_cache_hits=jnp.asarray(2, dtype=jnp.int32),
        frame_cache_misses=jnp.asarray(3, dtype=jnp.int32),
        frame_cache_fallbacks=jnp.asarray(1, dtype=jnp.int32),
        query_cache_hits=jnp.asarray(7, dtype=jnp.int32),
        query_cache_misses=jnp.asarray(11, dtype=jnp.int32),
        query_cache_fallbacks=jnp.asarray(13, dtype=jnp.int32),
        cardinality_passes_avoided=jnp.asarray(17, dtype=jnp.int32),
        cardinality_propagation_passes=jnp.asarray(19, dtype=jnp.int32),
        matching_requests=jnp.asarray(23, dtype=jnp.int32),
        complete_matching_traversals=jnp.asarray(29, dtype=jnp.int32),
        exact_matching_reused_results=jnp.asarray(31, dtype=jnp.int32),
        supported_identity_edges=jnp.asarray(37, dtype=jnp.int32),
        matching_avoided_duplicate_work=jnp.asarray(41, dtype=jnp.int32),
        semantic_cells_attempted=jnp.asarray(43, dtype=jnp.int32),
        semantic_cells_verified=jnp.asarray(47, dtype=jnp.int32),
        mistaken_action_fixed_point_passes=jnp.asarray(2, dtype=jnp.int32),
        historical_multi_root_solver_invocations=jnp.asarray(
            2,
            dtype=jnp.int32,
        ),
        historical_roots_evaluated=jnp.asarray(5, dtype=jnp.int32),
        decision_choice_attempts=jnp.asarray(53, dtype=jnp.int32),
        immediately_inconsistent_choices=jnp.asarray(59, dtype=jnp.int32),
        completed_residuals=jnp.asarray(61, dtype=jnp.int32),
        retained_interpretations=jnp.asarray(67, dtype=jnp.int32),
        completed_state_reuses=jnp.asarray(71, dtype=jnp.int32),
        cache_misses=jnp.asarray(73, dtype=jnp.int32),
        cache_fallbacks=jnp.asarray(79, dtype=jnp.int32),
        parallel_lane_forks=jnp.asarray(83, dtype=jnp.int32),
        backpressure_descents=jnp.asarray(89, dtype=jnp.int32),
        peak_active_lanes=jnp.asarray(3, dtype=jnp.int32),
    )

    updated = hsm_compiler._include_mistaken_action_knowledge_work(result, work)
    diagnostics = updated.solver_diagnostics

    assert int(diagnostics.knowledge_frame_solve_request_count) == 5
    assert int(diagnostics.knowledge_frame_cache_hit_count) == 2
    assert int(diagnostics.knowledge_query_cache_fallback_count) == 13
    assert int(diagnostics.cardinality_pass_avoided_count) == 17
    assert int(diagnostics.cardinality_propagation_pass_count) == 19
    assert int(diagnostics.matching_request_count) == 23
    assert int(diagnostics.complete_matching_traversal_count) == 29
    assert int(diagnostics.exact_matching_reused_result_count) == 31
    assert int(diagnostics.supported_identity_edge_count) == 37
    assert int(diagnostics.matching_avoided_duplicate_work_count) == 41
    assert int(diagnostics.semantic_cell_attempt_count) == 43
    assert int(diagnostics.semantic_cell_verified_count) == 47
    assert int(diagnostics.mistaken_action_fixed_point_pass_count) == 2
    assert int(diagnostics.historical_multi_root_solver_invocation_count) == 2
    assert int(diagnostics.historical_root_evaluation_count) == 5
    assert int(diagnostics.decision_choice_attempt_count) == 53
    assert int(diagnostics.immediately_inconsistent_choice_count) == 59
    assert int(diagnostics.completed_branch_count) == 61
    assert int(diagnostics.retained_interpretation_count) == 68
    assert int(diagnostics.reused_residual_count) == 71
    assert int(diagnostics.cache_miss_count) == 73
    assert int(diagnostics.cache_fallback_count) == 79
    assert int(diagnostics.branch_create_count) == 83
    assert int(diagnostics.backpressure_count) == 89
    assert int(diagnostics.peak_active_lane_count) == 3


def test_internal_output_rows_compact_onto_the_public_application_axis() -> None:
    """Topology-sized internal padding never leaks into the public diagnosis schema."""

    internal_capacity = MAX_DIAGNOSTIC_OUTPUTS + 2
    table_rows = [1] * len(h_group_manifests.ProgramTable)
    table_rows[h_group_manifests.ProgramTable.OUTPUT_CONTRIBUTIONS] = internal_capacity
    manifest = replace(
        h_group_manifests.generate_capacity_manifest(2),
        compiler=h_group_manifests.CompilerCapacityManifest(
            table_rows=tuple(table_rows)
        ),
    )
    outputs = h_group_program.empty_constraint_program(manifest).output_contributions
    declared_rows = jnp.asarray([1, internal_capacity - 1], dtype=jnp.int32)
    outputs = outputs.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=outputs.valid.at[declared_rows].set(True),
        source_id=outputs.source_id.at[declared_rows].set(0),
        source_transition_index=outputs.source_transition_index.at[declared_rows].set(
            0
        ),
        application_rule_id=outputs.application_rule_id.at[declared_rows].set(1),
    )
    internal_active = jnp.zeros((2, internal_capacity), dtype=jnp.bool_)
    internal_active = (
        internal_active.at[0, declared_rows[0]]
        .set(True)
        .at[1, declared_rows[1]]
        .set(True)
    )

    rows, valid, active, overflow = hsm_compiler._compact_public_application_axis(
        outputs,
        internal_active,
        jnp.asarray([True, True]),
    )

    assert rows[:2].tolist() == declared_rows.tolist()
    assert valid.shape == (2, MAX_DIAGNOSTIC_OUTPUTS)
    assert active.shape == (2, MAX_DIAGNOSTIC_OUTPUTS)
    assert valid[0, :2].tolist() == [True, True]
    assert not bool(jnp.any(valid[0, 2:]))
    assert jnp.array_equal(valid[1], valid[0])
    assert active[0, :2].tolist() == [True, False]
    assert active[1, :2].tolist() == [False, True]
    assert not bool(overflow)


def test_public_application_compaction_reports_overflow_without_shape_drift() -> None:
    """Excess declarations retain the public shape and fail through typed capacity."""

    internal_capacity = MAX_DIAGNOSTIC_OUTPUTS + 1
    table_rows = [1] * len(h_group_manifests.ProgramTable)
    table_rows[h_group_manifests.ProgramTable.OUTPUT_CONTRIBUTIONS] = internal_capacity
    manifest = replace(
        h_group_manifests.generate_capacity_manifest(2),
        compiler=h_group_manifests.CompilerCapacityManifest(
            table_rows=tuple(table_rows)
        ),
    )
    outputs = h_group_program.empty_constraint_program(manifest).output_contributions
    outputs = outputs.replace(
        count=jnp.asarray(internal_capacity, dtype=jnp.int32),
        valid=jnp.ones((internal_capacity,), dtype=jnp.bool_),
        source_id=jnp.zeros((internal_capacity,), dtype=jnp.int32),
        source_transition_index=jnp.zeros((internal_capacity,), dtype=jnp.int16),
        application_rule_id=jnp.ones((internal_capacity,), dtype=jnp.int16),
    )

    _, valid, active, overflow = hsm_compiler._compact_public_application_axis(
        outputs,
        jnp.ones((1, internal_capacity), dtype=jnp.bool_),
        jnp.asarray([True]),
    )

    assert valid.shape == (1, MAX_DIAGNOSTIC_OUTPUTS)
    assert active.shape == (1, MAX_DIAGNOSTIC_OUTPUTS)
    assert bool(jnp.all(valid))
    assert bool(jnp.all(active))
    assert bool(overflow)

    request = HSMEvaluationRequest(
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.arange(MAX_ACTIONS, dtype=jnp.int16) < 21,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    result = empty_hsm_result(
        generation_id=jnp.asarray(1, dtype=jnp.uint32),
        request=request,
    )
    result = result.replace(
        solver_diagnostics=result.solver_diagnostics.replace(
            retained_interpretation_count=jnp.asarray(1, dtype=jnp.int32)
        )
    )
    computation = empty_full_diagnostic_computation(result)
    computation = computation.replace(
        diagnoses=computation.diagnoses.replace(
            count=jnp.asarray(1, dtype=jnp.int32),
            valid=computation.diagnoses.valid.at[0].set(True),
        ),
        capacity_exceeded=overflow,
    )
    outcome = full_diagnostic_outcome(computation, request)

    assert not bool(outcome.success_valid)
    assert bool(outcome.failure_valid)
    assert int(outcome.failure.category) == int(
        HSMEvaluationFailureCategory.STRUCTURAL_INVARIANT_FAILURE
    )
    assert int(outcome.failure.phase) == int(HSMEvaluationPhase.STRUCTURAL_VALIDATION)
    assert int(outcome.failure.invariant_failure.primary_defect) == int(
        HSMInvariantDefect.CAPACITY_EXCEEDED
    )


def test_projected_invalid_semantic_rows_use_complete_canonical_padding() -> None:
    """Projection clears every field owned by an invalid diagnosis carrier row."""

    request = HSMEvaluationRequest(
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.arange(MAX_ACTIONS, dtype=jnp.int16) < 21,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    padding = empty_hsm_result(
        generation_id=jnp.asarray(1, dtype=jnp.uint32),
        request=request,
    )
    dirty_connections = padding.play_connections.replace(
        source_transition_index=padding.play_connections.source_transition_index.at[
            0
        ].set(4),
        focus_card_id=padding.play_connections.focus_card_id.at[0].set(3),
        prerequisite_card_ids=padding.play_connections.prerequisite_card_ids.at[
            0, 0
        ].set(2),
    )
    dirty_obligations = padding.obligations.replace(
        source_transition_index=padding.obligations.source_transition_index.at[0].set(
            4
        ),
        owner_player=padding.obligations.owner_player.at[0].set(1),
        candidate_card_ids=padding.obligations.candidate_card_ids.at[0, 0].set(2),
    )

    connections = hsm_compiler._mask_invalid_projected_rows(
        dirty_connections,
        padding.play_connections,
        jnp.zeros_like(padding.play_connections.valid),
    )
    obligations = hsm_compiler._mask_invalid_projected_rows(
        dirty_obligations,
        padding.obligations,
        jnp.zeros_like(padding.obligations.valid),
    )

    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, connections, padding.play_connections)
    )
    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, obligations, padding.obligations)
    )


def _evaluate_hsm(*args, **kwargs) -> h_group.HSMResult:
    """Evaluate the public full-diagnostic test contract."""

    outcome = _public_evaluate_hsm(
        *args,
        output_mode=h_group.FullDiagnosticMode(),
        **kwargs,
    )
    return require_full_diagnostic_success(outcome, consumer="compiler test")


def _standard_deck() -> list[int]:
    deck: list[int] = []
    for color in range(5):
        for rank, copies in enumerate((3, 2, 2, 2, 1)):
            deck.extend([color * 5 + rank] * copies)
    return deck


def _boundary_zero_game(
    num_players: int = 2, *, dealt_identities: tuple[int, ...] | None = None
) -> BoundaryZeroGame:
    deck = _standard_deck()
    if dealt_identities is None:
        for destination, identity in ((3, 5), (4, 6)):
            source = deck.index(identity, 10)
            deck[destination], deck[source] = deck[source], deck[destination]
    else:
        for destination, identity in enumerate(dealt_identities):
            source = deck.index(identity, destination)
            deck[destination], deck[source] = deck[source], deck[destination]
    hand_identity = jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.uint8)
    hand_valid = jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.bool_)
    hand_size = 5 if num_players <= 3 else 4
    for player in range(num_players):
        for slot in range(hand_size):
            hand_identity = hand_identity.at[player, slot].set(
                deck[player * hand_size + slot]
            )
            hand_valid = hand_valid.at[player, slot].set(True)

    draw_identity = jnp.zeros((MAX_CARDS,), dtype=jnp.uint8)
    draw_valid = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
    dealt = num_players * hand_size
    for index, identity in enumerate(deck[dealt:]):
        draw_identity = draw_identity.at[index].set(identity)
        draw_valid = draw_valid.at[index].set(True)

    return BoundaryZeroGame(
        num_players=jnp.asarray(num_players, dtype=jnp.int8),
        hand_size=jnp.asarray(hand_size, dtype=jnp.int8),
        first_player=jnp.asarray(1, dtype=jnp.int8),
        initial_hand_valid=hand_valid,
        initial_hand_identity=hand_identity,
        draw_pile_valid=draw_valid,
        draw_pile_identity=draw_identity,
    )


def _two_direct_clue_projection() -> tuple[
    h_group.ObserverReplayProjection,
    HSMEvaluationRequest,
]:
    """Return two accepted direct clues under one later-evidence projection."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(74, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(
            dealt_identities=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
        ),
    )
    source_clues = (
        (0, ActionKind.REVEAL_COLOR, 0, True),
        # Every rank-1 identity is ready at boundary 1, so the hidden target
        # retains one lane-independent Direct Play meaning.
        (1, ActionKind.REVEAL_RANK, 0, False),
    )
    for target_player, action_kind, clue_value, clue_is_color in source_clues:
        archive = h_group.record_transition(
            implementation,
            archive,
            CanonicalTransition(
                action_kind=jnp.asarray(
                    action_kind,
                    dtype=jnp.uint8,
                ),
                card_id=jnp.asarray(-1, dtype=jnp.int8),
                target_player=jnp.asarray(target_player, dtype=jnp.int8),
                clue_value=jnp.asarray(clue_value, dtype=jnp.int8),
                clue_is_color=jnp.asarray(clue_is_color, dtype=jnp.bool_),
            ),
        )
    request = HSMEvaluationRequest(
        target_boundary=jnp.asarray(2, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(2, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    return project_observer_replay(archive, request), request


@pytest.mark.jax
def test_package_outputs_retain_one_compiler_declared_connection() -> None:
    """Historical payloads share one package; current payloads need no new guard."""

    projection, request = _two_direct_clue_projection()
    manifest = h_group_manifests.generate_capacity_manifest(
        2,
        target_boundary=2,
        evidence_boundary=2,
    )
    compilation = compile_chronological_knowledge(projection, request, manifest)
    compiled = hsm_compiler.compile_multi_root_semantics(
        projection,
        compilation,
        request,
    )
    result = empty_hsm_result(
        generation_id=projection.generation_id,
        request=request,
    )
    source_transitions = jnp.asarray(
        (0, int(request.target_boundary)),
        dtype=jnp.int16,
    )
    provenance_ids = jnp.asarray((10, 11), dtype=jnp.int16)
    focus_cards = jnp.asarray((5, 7), dtype=jnp.int8)
    prerequisite_cards = jnp.asarray((6, 8), dtype=jnp.int8)
    focus_masks = jnp.asarray((1, 4), dtype=jnp.uint32)
    prerequisite_masks = jnp.asarray((2, 8), dtype=jnp.uint32)
    connections = result.play_connections.replace(
        valid=result.play_connections.valid.at[:2].set(True),
        source_transition_index=(
            result.play_connections.source_transition_index.at[:2].set(
                source_transitions
            )
        ),
        available_from_boundary=(
            result.play_connections.available_from_boundary.at[:2].set(
                source_transitions + jnp.int16(1)
            )
        ),
        provenance_id=result.play_connections.provenance_id.at[:2].set(
            provenance_ids
        ),
        focus_card_id=result.play_connections.focus_card_id.at[:2].set(focus_cards),
        focus_identity_mask=result.play_connections.focus_identity_mask.at[:2].set(
            focus_masks
        ),
        prerequisite_count=result.play_connections.prerequisite_count.at[:2].set(1),
        prerequisite_card_ids=(
            result.play_connections.prerequisite_card_ids.at[:2, 0].set(
                prerequisite_cards
            )
        ),
        prerequisite_identity_masks=(
            result.play_connections.prerequisite_identity_masks.at[:2, 0].set(
                prerequisite_masks
            )
        ),
    )
    obligations = result.obligations.replace(
        valid=result.obligations.valid.at[:2].set(True),
        source_transition_index=result.obligations.source_transition_index.at[:2].set(
            source_transitions
        ),
        available_from_boundary=result.obligations.available_from_boundary.at[:2].set(
            source_transitions + jnp.int16(1)
        ),
        provenance_id=result.obligations.provenance_id.at[:2].set(provenance_ids),
        kind=result.obligations.kind.at[:2].set(int(ObligationKind.PROMPT)),
        owner_player=result.obligations.owner_player.at[:2].set(
            jnp.asarray((0, 1), dtype=jnp.int8)
        ),
        focus_card_id=result.obligations.focus_card_id.at[:2].set(focus_cards),
        focus_identity_mask=result.obligations.focus_identity_mask.at[:2].set(
            focus_masks
        ),
        candidate_count=result.obligations.candidate_count.at[:2].set(1),
        current_candidate_index=(
            result.obligations.current_candidate_index.at[:2].set(0)
        ),
        candidate_card_ids=result.obligations.candidate_card_ids.at[:2, 0].set(
            prerequisite_cards
        ),
        candidate_identity_masks=(
            result.obligations.candidate_identity_masks.at[:2, 0].set(
                prerequisite_masks
            )
        ),
    )
    result = result.replace(
        play_connections=connections,
        obligations=obligations,
    )

    captured: list[h_group_program.GuardedTemporalConstraintProgram] = []

    class ProgramCaptured(Exception):
        """Stop immediately after the compiler hands off its exact program."""

    def capture_program(exact_program, **_kwargs):
        captured.append(exact_program)
        raise ProgramCaptured

    with pytest.raises(ProgramCaptured):
        hsm_compiler._aggregate_projected_action_semantics(
            compiled,
            projection,
            request,
            result,
            None,
            materialize_diagnoses=True,
            disabled_source_transitions=jnp.zeros(
                (MAX_TRANSITIONS,),
                dtype=jnp.bool_,
            ),
            correctness_capacities=manifest.correctness,
            current_license_capacity=compiled.program.action_licenses.valid.size,
            current_physical_predicate_width=(
                compiled.program.action_licenses.physical_card_ids.shape[1]
            ),
            exact_solver=capture_program,
        )

    assert len(captured) == 1
    outputs = captured[0].output_contributions
    package_output = outputs.valid & (
        (outputs.kind == int(h_group_program.OutputKind.PLAY_CONNECTION))
        | (outputs.kind == int(h_group_program.OutputKind.OBLIGATION))
    )
    historical_output = package_output & (outputs.source_transition_index == 0)
    current_output = package_output & (
        outputs.source_transition_index == request.target_boundary
    )

    assert int(jnp.sum(historical_output)) == 4
    assert set(outputs.kind[historical_output].tolist()) == {
        int(h_group_program.OutputKind.PLAY_CONNECTION),
        int(h_group_program.OutputKind.OBLIGATION),
    }
    historical_connection_ids = set(outputs.connection_id[historical_output].tolist())
    assert len(historical_connection_ids) == 1
    assert next(iter(historical_connection_ids)) >= 0
    assert bool(jnp.all(outputs.physical_card_id[historical_output] == -1))

    assert int(jnp.sum(current_output)) == 4
    assert bool(jnp.all(outputs.connection_id[current_output] == -1))
    assert bool(jnp.all(outputs.physical_card_id[current_output] == -1))


@pytest.mark.jax
@pytest.mark.parametrize("earlier_boundary", (0, 1))
def test_historical_semantic_tape_matches_fresh_earlier_replay(
    earlier_boundary: int,
) -> None:
    """One outer tape selects the same semantics as a freshly replayed prefix."""

    projection, outer_request = _two_direct_clue_projection()
    disabled_sources = jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_)
    tape = hsm_compiler._compile_historical_semantic_tape(
        projection,
        outer_request.target_boundary,
        disabled_sources,
        transition_capacity=2,
    )
    boundary = jnp.asarray(earlier_boundary, dtype=jnp.int16)
    request = outer_request.replace(target_boundary=boundary)
    seed_result = empty_hsm_result(
        generation_id=projection.generation_id,
        request=request,
    )

    selected = hsm_compiler._project_historical_connections_at_boundary(
        tape,
        boundary,
        seed_result,
    )
    fresh = hsm_compiler._project_historical_connections(
        projection,
        request,
        seed_result,
        disabled_sources,
        transition_capacity=2,
    )

    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, selected.result, fresh.result)
    )
    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, selected.target, fresh.target)
    )
    assert jnp.array_equal(
        selected.ready_play_source_by_card,
        fresh.ready_play_source_by_card,
    )
    assert jax.tree_util.tree_all(
        jax.tree.map(
            lambda selected_value, fresh_value: jnp.array_equal(
                selected_value[:earlier_boundary],
                fresh_value[:earlier_boundary],
            ),
            selected.sources,
            fresh.sources,
        )
    )
    assert jnp.array_equal(
        selected.timeline.focus_card_id[:earlier_boundary],
        fresh.timeline.focus_card_id[:earlier_boundary],
    )
    assert jnp.array_equal(
        selected.timeline.already_gotten_before[: earlier_boundary + 1],
        fresh.timeline.already_gotten_before[: earlier_boundary + 1],
    )
    assert jnp.array_equal(
        selected.timeline.effective_identity_mask_before[: earlier_boundary + 1],
        fresh.timeline.effective_identity_mask_before[: earlier_boundary + 1],
    )


@pytest.mark.jax
def test_historical_semantic_tape_does_not_project_a_later_clue_backward() -> None:
    """A source compiled into the tape appears only after its own transition."""

    projection, outer_request = _two_direct_clue_projection()
    disabled_sources = jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_)
    tape = hsm_compiler._compile_historical_semantic_tape(
        projection,
        outer_request.target_boundary,
        disabled_sources,
        transition_capacity=2,
    )

    def project(boundary_value: int) -> hsm_compiler.HistoricalSemanticReplay:
        boundary = jnp.asarray(boundary_value, dtype=jnp.int16)
        request = outer_request.replace(target_boundary=boundary)
        return hsm_compiler._project_historical_connections_at_boundary(
            tape,
            boundary,
            empty_hsm_result(
                generation_id=projection.generation_id,
                request=request,
            ),
        )

    before_later_clue = project(1)
    after_later_clue = project(2)
    later_source = jnp.asarray(1, dtype=jnp.int16)
    before_connections = before_later_clue.result.play_connections
    after_connections = after_later_clue.result.play_connections

    assert not bool(jnp.any(before_later_clue.target.connection_supported[1]))
    assert bool(jnp.any(after_later_clue.target.connection_supported[1]))
    assert not bool(
        jnp.any(
            before_connections.valid
            & (before_connections.source_transition_index == later_source)
        )
    )
    assert bool(
        jnp.any(
            after_connections.valid
            & (after_connections.source_transition_index == later_source)
        )
    )


def test_action_license_packing_keeps_duplicate_pairs_in_their_root_slice() -> None:
    """Correlated Good Touch rows pack canonically inside their owning root."""

    ordinary_shape = (2, 1, NUM_CLASSIFIERS, 1)
    ordinary_valid = jnp.zeros(ordinary_shape, dtype=jnp.bool_)
    ordinary_valid = ordinary_valid.at[0, 0, int(Classifier.FOCUSED_CLUE), 0].set(
        True
    )
    ordinary_valid = ordinary_valid.at[1, 0, int(Classifier.SAVE_PRINCIPLE), 0].set(
        True
    )
    ordinary = hsm_compiler.ActionLicenseOpportunities(
        valid=ordinary_valid,
        positive=ordinary_valid,
        kind=jnp.zeros(ordinary_shape, dtype=jnp.uint8),
        decision_id=jnp.full(ordinary_shape, -1, dtype=jnp.int32),
        guard_id=jnp.full(ordinary_shape, -1, dtype=jnp.int32),
        source_transition_index=jnp.full(ordinary_shape, -1, dtype=jnp.int16),
        required_source_count=jnp.zeros(ordinary_shape, dtype=jnp.int32),
        required_source_transition_indices=jnp.full(
            ordinary_shape + (MAX_HAND_SIZE,),
            -1,
            dtype=jnp.int16,
        ),
        physical_predicate_count=jnp.zeros(ordinary_shape, dtype=jnp.int32),
        physical_card_ids=jnp.full(
            ordinary_shape + (MAX_HAND_SIZE,),
            -1,
            dtype=jnp.int32,
        ),
        physical_identity_masks=jnp.zeros(
            ordinary_shape + (MAX_HAND_SIZE,),
            dtype=jnp.uint32,
        ),
        focused_meaning_valid=jnp.zeros(
            (2, 1, NUM_FOCUSED_MEANINGS),
            dtype=jnp.bool_,
        ),
        focused_meaning_physical_card_id=jnp.full(
            (2, 1, NUM_FOCUSED_MEANINGS),
            -1,
            dtype=jnp.int32,
        ),
        focused_meaning_identity_mask=jnp.zeros(
            (2, 1, NUM_FOCUSED_MEANINGS),
            dtype=jnp.uint32,
        ),
    )
    duplicate_shape = (2, 1, 1)
    opportunities = hsm_compiler.RootActionLicenseOpportunities(
        ordinary=ordinary,
        correlated_good_touch_duplicates=(
            hsm_compiler.CorrelatedGoodTouchDuplicateOpportunities(
                valid=jnp.zeros(duplicate_shape, dtype=jnp.bool_).at[0, 0, 0].set(
                    True
                ),
                new_card_id=jnp.full(duplicate_shape, -1, dtype=jnp.int32).at[
                    0, 0, 0
                ].set(3),
                gotten_card_id=jnp.full(duplicate_shape, -1, dtype=jnp.int32).at[
                    0, 0, 0
                ].set(7),
                identity_mask=jnp.zeros(duplicate_shape, dtype=jnp.uint32).at[
                    0, 0, 0
                ].set(jnp.uint32(1 << 5)),
            )
        ),
    )
    license_template = h_group_program.empty_constraint_program(
        h_group_manifests.generate_fixed_selected_action_manifest(2)
    ).action_licenses

    packed = hsm_compiler._pack_action_license_opportunities(
        opportunities,
        action_license_template=license_template,
        root_boundaries=jnp.asarray((4, 9), dtype=jnp.int16),
        action_ids_by_root=jnp.asarray(((11,), (12,)), dtype=jnp.int16),
        source_by_transition=jnp.full(
            (MAX_TRANSITIONS,),
            -1,
            dtype=jnp.int32,
        ),
    )

    assert packed.root_start.tolist() == [0, 2]
    assert packed.root_count.tolist() == [2, 1]
    assert packed.table.root_boundary[:3].tolist() == [4, 4, 9]
    assert packed.table.action_id[:3].tolist() == [11, 11, 12]
    duplicate_row = 1
    assert int(packed.table.classifier_id[duplicate_row]) == int(
        Classifier.GOOD_TOUCH
    )
    assert int(packed.table.kind[duplicate_row]) == int(
        h_group_program.LicenseKind.VIOLATION
    )
    assert bool(packed.table.positive[duplicate_row])
    assert int(packed.table.physical_predicate_count[duplicate_row]) == 2
    assert packed.table.physical_card_ids[duplicate_row].tolist() == [
        3,
        7,
        -1,
        -1,
        -1,
    ]
    assert packed.table.physical_identity_masks[duplicate_row].tolist() == [
        1 << 5,
        1 << 5,
        0,
        0,
        0,
    ]
    assert int(packed.table.count) == 3
    assert packed.table.valid[:5].tolist() == [True, True, True, False, False]
    assert not bool(jnp.any(packed.table.valid[3:]))
    assert not bool(jnp.any(packed.table.positive[3:]))
    assert bool(jnp.all(packed.table.root_boundary[3:] == -1))
    assert bool(jnp.all(packed.table.action_id[3:] == -1))
    assert bool(jnp.all(packed.table.classifier_id[3:] == -1))
    assert bool(jnp.all(packed.table.decision_id[3:] == -1))
    assert bool(jnp.all(packed.table.guard_id[3:] == -1))
    assert bool(jnp.all(packed.table.source_id[3:] == -1))
    assert not bool(jnp.any(packed.table.required_source_count[3:]))
    assert bool(jnp.all(packed.table.required_source_ids[3:] == -1))
    assert not bool(jnp.any(packed.table.physical_predicate_count[3:]))
    assert bool(jnp.all(packed.table.physical_card_ids[3:] == -1))
    assert not bool(jnp.any(packed.table.physical_identity_masks[3:]))
    assert not bool(jnp.any(packed.table.kind[3:]))


@pytest.mark.jax
def test_selected_action_license_opportunities_are_constructed_at_width_one() -> None:
    """Selected licenses equal one dense column without staging the dense carrier."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(73, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    archive = h_group.record_transition(
        implementation,
        archive,
        CanonicalTransition(
            action_kind=jnp.asarray(ActionKind.REVEAL_COLOR, dtype=jnp.uint8),
            card_id=jnp.asarray(-1, dtype=jnp.int8),
            target_player=jnp.asarray(0, dtype=jnp.int8),
            clue_value=jnp.asarray(0, dtype=jnp.int8),
            clue_is_color=jnp.asarray(True, dtype=jnp.bool_),
        ),
    )
    request = HSMEvaluationRequest(
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.arange(MAX_ACTIONS, dtype=jnp.int16) < 21,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    projection = project_observer_replay(archive, request)
    result = empty_hsm_result(
        generation_id=projection.generation_id,
        request=request,
    )
    acting_player = projection.transition_actor[0]
    retained_action_id = jnp.asarray(10, dtype=jnp.int8)
    historical_replay = hsm_compiler._project_historical_connections(
        projection,
        request,
        result,
        jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_),
        transition_capacity=1,
    )

    dense = hsm_compiler._compile_action_license_opportunities(
        projection,
        request,
        result,
        acting_player,
        historical_replay,
    )
    selected = hsm_compiler._compile_action_license_opportunities(
        projection,
        request,
        result,
        acting_player,
        historical_replay,
        retained_action_id=retained_action_id,
    )
    ordinary = dense.ordinary
    duplicate_pairs = dense.correlated_good_touch_duplicates
    expected = dense.replace(
        ordinary=ordinary.replace(
            valid=ordinary.valid[:, :, 10:11],
            positive=ordinary.positive[:, :, 10:11],
            kind=ordinary.kind[:, :, 10:11],
            decision_id=ordinary.decision_id[:, :, 10:11],
            guard_id=ordinary.guard_id[:, :, 10:11],
            source_transition_index=ordinary.source_transition_index[:, :, 10:11],
            required_source_count=ordinary.required_source_count[:, :, 10:11],
            required_source_transition_indices=(
                ordinary.required_source_transition_indices[:, :, 10:11]
            ),
            physical_predicate_count=(
                ordinary.physical_predicate_count[:, :, 10:11]
            ),
            physical_card_ids=ordinary.physical_card_ids[:, :, 10:11],
            physical_identity_masks=ordinary.physical_identity_masks[:, :, 10:11],
            focused_meaning_valid=ordinary.focused_meaning_valid[10:11],
            focused_meaning_physical_card_id=(
                ordinary.focused_meaning_physical_card_id[10:11]
            ),
            focused_meaning_identity_mask=(
                ordinary.focused_meaning_identity_mask[10:11]
            ),
        ),
        correlated_good_touch_duplicates=duplicate_pairs.replace(
            valid=duplicate_pairs.valid[:, 10:11],
            new_card_id=duplicate_pairs.new_card_id[:, 10:11],
            gotten_card_id=duplicate_pairs.gotten_card_id[:, 10:11],
            identity_mask=duplicate_pairs.identity_mask[:, 10:11],
        ),
    )

    assert ordinary.valid.shape == (
        MAX_HAND_SIZE + 2,
        NUM_CLASSIFIERS,
        MAX_ACTIONS,
    )
    assert selected.ordinary.valid.shape == (
        MAX_HAND_SIZE + 2,
        NUM_CLASSIFIERS,
        1,
    )
    assert jax.tree_util.tree_all(jax.tree.map(jnp.array_equal, selected, expected))

    traced = jax.make_jaxpr(
        lambda replay, evaluation, projected, actor, history, action: (
            hsm_compiler._compile_action_license_opportunities(
                replay,
                evaluation,
                projected,
                actor,
                history,
                retained_action_id=action,
            )
        )
    )(
        projection,
        request,
        result,
        acting_player,
        historical_replay,
        retained_action_id,
    )
    forbidden_dense_shapes = {
        (MAX_HAND_SIZE + 2, NUM_CLASSIFIERS, MAX_ACTIONS),
        (MAX_HAND_SIZE + 2, NUM_CLASSIFIERS, MAX_ACTIONS, MAX_HAND_SIZE),
        (hsm_compiler._CORRELATED_DUPLICATE_PREDICATE_COUNT, MAX_ACTIONS),
        (
            hsm_compiler._CORRELATED_DUPLICATE_PREDICATE_COUNT,
            MAX_ACTIONS,
            MAX_HAND_SIZE,
        ),
    }
    pending = [traced]
    while pending:
        closed = pending.pop()
        for equation in closed.jaxpr.eqns:
            for variable in (*equation.invars, *equation.outvars):
                shape = getattr(getattr(variable, "aval", None), "shape", ())
                assert shape not in forbidden_dense_shapes
            for value in equation.params.values():
                if isinstance(value, jax.core.ClosedJaxpr):
                    pending.append(value)
                elif isinstance(value, (tuple, list)):
                    pending.extend(
                        item for item in value if isinstance(item, jax.core.ClosedJaxpr)
                    )


def _evaluate(
    implementation: h_group.ArchiveReplaySpine,
    archive: h_group.HSMArchiveState,
    *,
    target_boundary: int,
    evidence_boundary: int | None = None,
    perspective_player: int = 0,
    action_count: int = 21,
) -> h_group.HSMResult:
    if evidence_boundary is None:
        evidence_boundary = target_boundary
    return _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(target_boundary, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(evidence_boundary, dtype=jnp.int16),
        perspective_player=jnp.asarray(perspective_player, dtype=jnp.int8),
        action_count=jnp.asarray(action_count, dtype=jnp.int8),
        noop_action_id=jnp.asarray(action_count - 1, dtype=jnp.int8),
        legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )


@pytest.mark.jax
def test_chronological_compiler_does_not_batch_copy_solver_over_padded_roots() -> None:
    """Only valid semantic roots may allocate exact copy-matching scratch."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(23, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    request = HSMEvaluationRequest(
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.arange(MAX_ACTIONS, dtype=jnp.int16) < 21,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    projection = project_observer_replay(archive, request)
    manifest = h_group_manifests.generate_capacity_manifest(2)
    traced = jax.make_jaxpr(
        compile_chronological_knowledge,
        static_argnums=2,
    )(projection, request, manifest)

    forbidden_scratch_shapes = {
        (MAX_BOUNDARIES, MAX_CARDS, MAX_CARDS),
        (MAX_BOUNDARIES, MAX_CARDS, NUM_IDENTITIES),
        (MAX_BOUNDARIES, NUM_IDENTITIES, MAX_CARDS),
    }
    pending = [traced]
    while pending:
        closed = pending.pop()
        for equation in closed.jaxpr.eqns:
            for variable in (*equation.invars, *equation.outvars):
                shape = getattr(getattr(variable, "aval", None), "shape", ())
                assert shape not in forbidden_scratch_shapes
            for value in equation.params.values():
                if isinstance(value, jax.core.ClosedJaxpr):
                    pending.append(value)
                elif isinstance(value, (tuple, list)):
                    pending.extend(
                        item for item in value if isinstance(item, jax.core.ClosedJaxpr)
                    )


def test_public_result_reports_the_exact_aggregate_it_projects() -> None:
    """Unified evaluation publishes diagnostics from its exact solve."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )

    result = _evaluate(implementation, archive, target_boundary=0)

    assert int(result.solver_diagnostics.retained_interpretation_count) > 0
    assert int(result.solver_diagnostics.decision_count) > 0


@pytest.mark.jax
def test_profiled_catalogue_reports_action_local_boundary_zero_search() -> None:
    """One public catalogue combines independent per-action exact work."""

    implementation = h_group.ArchiveReplaySpine(
        selected_action_num_players=2,
    )
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(18, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    legal_action_mask = jnp.arange(MAX_ACTIONS, dtype=jnp.int16) < 20
    request = HSMEvaluationRequest(
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=legal_action_mask,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    computation = implementation.evaluate_hsm_profiled_catalogue(
        archive,
        request,
    )
    telemetry = computation.telemetry

    assert bool(computation.success_valid)
    assert int(telemetry.search.exact_solver_invocations) == 20
    assert int(telemetry.search.retained_interpretations) == 20
    assert int(telemetry.search.decision_choice_attempts) == 0
    assert int(telemetry.program.historical_roots) == 0
    assert int(telemetry.search.mistaken_action_fixed_point_passes) == 0
    assert int(telemetry.search.historical_multi_root_solver_invocations) == 0
    assert int(telemetry.search.historical_roots_evaluated) == 0

    identity_decisions = telemetry.decisions.valid & (
        telemetry.decisions.kind == int(h_group_program.DecisionKind.IDENTITY)
    )
    assert bool(jnp.any(identity_decisions))
    assert not bool(jnp.any(telemetry.decisions.relevant & identity_decisions))
    assert not bool(jnp.any(telemetry.decisions.choice_attempts[identity_decisions]))
    valid_note_masks = telemetry.card_notes.candidate_identity_mask[
        telemetry.card_notes.valid
    ]
    assert bool(jnp.all(valid_note_masks != 0))
    assert bool(jnp.all(jax.lax.population_count(valid_note_masks) > 1))
    modeled = telemetry.modeled_self_beliefs
    assert modeled.player_valid.tolist() == [True, True, False, False, False]
    assert modeled.card_notes.valid[:2].tolist() == [[True] * 5, [True] * 5]
    assert not bool(jnp.any(modeled.card_notes.valid[2:]))
    assert bool(
        jnp.array_equal(
            modeled.card_notes.stable_card_id[:2],
            archive.hand_card_ids[0, :2],
        )
    )
    assert bool(
        jnp.all(modeled.card_notes.candidate_identity_mask[:2] != 0)
    )
    assert bool(
        jnp.all(
            jax.lax.population_count(
                modeled.card_notes.candidate_identity_mask[:2]
            )
            > 1
        )
    )
    assert bool(
        jnp.array_equal(
            telemetry.card_notes.candidate_identity_mask,
            modeled.card_notes.candidate_identity_mask[1],
        )
    )
    assert int(telemetry.independent_outer_perspective_evaluations) == 1
    assert int(telemetry.search.knowledge_frame_solves) >= 2


@pytest.mark.jax
def test_profiled_catalogue_retains_historical_annotations_for_each_modeled_hand() -> None:
    """Accepted clues annotate the targeted player's modeled self-beliefs."""

    implementation = h_group.ArchiveReplaySpine(selected_action_num_players=2)
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(19, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    archive = h_group.record_transition(
        implementation,
        archive,
        CanonicalTransition(
            action_kind=jnp.asarray(ActionKind.REVEAL_COLOR, dtype=jnp.uint8),
            card_id=jnp.asarray(-1, dtype=jnp.int8),
            target_player=jnp.asarray(0, dtype=jnp.int8),
            clue_value=jnp.asarray(0, dtype=jnp.int8),
            clue_is_color=jnp.asarray(True, dtype=jnp.bool_),
        ),
    )
    request = HSMEvaluationRequest(
        target_boundary=jnp.asarray(1, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.arange(MAX_ACTIONS, dtype=jnp.int16) < 20,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    computation = implementation.evaluate_hsm_profiled_catalogue(archive, request)
    modeled = computation.telemetry.modeled_self_beliefs.card_notes
    targeted_annotations = (
        modeled.play_identity_mask[0]
        | modeled.five_save_identity_mask[0]
        | modeled.two_save_identity_mask[0]
        | modeled.critical_save_identity_mask[0]
        | modeled.good_touch_identity_mask[0]
    )

    assert bool(computation.success_valid)
    assert bool(jnp.any(targeted_annotations != 0))
    assert int(computation.telemetry.independent_outer_perspective_evaluations) == 1


def test_evaluation_rejects_an_exceeded_reachable_bound_before_compilation() -> None:
    """An impossible superset history cannot enter the normal manifest path."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    archive = archive.replace(
        transition_count=jnp.asarray(90, dtype=jnp.int16),
        boundary_valid=archive.boundary_valid.at[90].set(True),
    )

    outcome = _public_evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(90, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(90, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
        output_mode=h_group.FullDiagnosticMode(),
    )

    assert not bool(outcome.success_valid)
    assert int(outcome.failure.category) == int(
        h_group.HSMEvaluationFailureCategory.STRUCTURAL_INVARIANT_FAILURE
    )
    assert int(outcome.failure.invariant_failure.primary_defect) == int(
        h_group.HSMInvariantDefect.CAPACITY_EXCEEDED
    )

    compiled = jax.jit(
        lambda boundary: _public_evaluate_hsm(
            implementation,
            archive,
            target_boundary=boundary,
            evidence_boundary=boundary,
            perspective_player=jnp.asarray(0, dtype=jnp.int8),
            action_count=jnp.asarray(21, dtype=jnp.int8),
            noop_action_id=jnp.asarray(20, dtype=jnp.int8),
            legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
            semantic_profile=h_group.semantic_profile_from_config({}),
            output_mode=h_group.FullDiagnosticMode(),
        )
    )(jnp.asarray(90, dtype=jnp.int16))
    assert int(compiled.failure.category) == int(outcome.failure.category)
    assert int(compiled.failure.invariant_failure.primary_defect) == int(
        outcome.failure.invariant_failure.primary_defect
    )


def test_manifest_mismatch_is_a_typed_preflight_failure_under_jit() -> None:
    """A request cannot raise or enter semantics with the wrong topology shape."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )

    def evaluate(action_count):
        return _public_evaluate_hsm(
            implementation,
            archive,
            target_boundary=jnp.asarray(0, dtype=jnp.int16),
            evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
            perspective_player=jnp.asarray(0, dtype=jnp.int8),
            action_count=action_count,
            noop_action_id=(action_count - 1).astype(jnp.int8),
            legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
            semantic_profile=h_group.semantic_profile_from_config({}),
            output_mode=h_group.FullDiagnosticMode(),
        )

    eager = evaluate(jnp.asarray(22, dtype=jnp.int8))
    compiled = jax.jit(evaluate)(jnp.asarray(22, dtype=jnp.int8))

    for outcome in (eager, compiled):
        assert not bool(outcome.success_valid)
        assert int(outcome.failure.topology_id) == 2
        assert bool(jnp.any(outcome.failure.capacity_manifest_id))
        assert int(outcome.failure.invariant_failure.primary_defect) == int(
            h_group.HSMInvariantDefect.CAPACITY_MANIFEST_MISMATCH
        )


def test_literal_clue_compiles_complete_positive_and_negative_self_knowledge() -> None:
    """A recipient knows both which cards match a clue and which cards do not."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    archive = h_group.record_transition(
        implementation,
        archive,
        CanonicalTransition(
            action_kind=jnp.asarray(ActionKind.REVEAL_COLOR, dtype=jnp.uint8),
            card_id=jnp.asarray(-1, dtype=jnp.int8),
            target_player=jnp.asarray(0, dtype=jnp.int8),
            clue_value=jnp.asarray(0, dtype=jnp.int8),
            clue_is_color=jnp.asarray(True, dtype=jnp.bool_),
        ),
    )

    result = _evaluate(implementation, archive, target_boundary=1)

    color_zero = sum(1 << identity for identity in range(5))
    not_color_zero = ((1 << NUM_IDENTITIES) - 1) ^ color_zero
    assert result.card_notes.valid.tolist() == [True] * 5
    assert result.card_notes.stable_card_id.tolist() == [0, 1, 2, 3, 4]
    assert result.card_notes.candidate_identity_mask.tolist() == [
        3,
        3,
        3,
        not_color_zero,
        not_color_zero,
    ]
    assert bool(result.action_classification.available)


@pytest.mark.parametrize("num_players", (2, 3, 4, 5))
def test_boundary_zero_projection_supports_every_standard_topology(
    num_players: int,
) -> None:
    """The same fixed-shape compiler covers every supported player count."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(num_players),
    )
    hand_size = 5 if num_players <= 3 else 4
    action_count = 2 * hand_size + 10 * (num_players - 1) + 1

    result = _evaluate(
        implementation,
        archive,
        target_boundary=0,
        action_count=action_count,
    )

    game = _boundary_zero_game(num_players)
    visible_counts = [0] * NUM_IDENTITIES
    for player in range(1, num_players):
        for identity in game.initial_hand_identity[player, :hand_size].tolist():
            visible_counts[int(identity)] += 1
    copy_counts = (3, 2, 2, 2, 1) * 5
    feasible = sum(
        1 << identity
        for identity, copy_count in enumerate(copy_counts)
        if visible_counts[identity] < copy_count
    )
    assert result.card_notes.valid.tolist() == [True] * hand_size + [False] * (
        MAX_HAND_SIZE - hand_size
    )
    assert result.card_notes.candidate_identity_mask.tolist() == [
        *([feasible] * hand_size),
        *([0] * (MAX_HAND_SIZE - hand_size)),
    ]


def test_visible_copy_exhaustion_removes_impossible_hidden_identities() -> None:
    """An actor excludes identities whose complete deck supply is visible."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )

    result = _evaluate(implementation, archive, target_boundary=0)

    exhausted = (1 << 2) | (1 << 3) | (1 << 4)
    feasible = ((1 << NUM_IDENTITIES) - 1) ^ exhausted
    assert result.card_notes.candidate_identity_mask.tolist() == [feasible] * 5


def test_copy_knowledge_is_actor_relative_at_the_same_boundary() -> None:
    """Each actor solves against the different physical cards they can see."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )

    player_zero = _evaluate(
        implementation, archive, target_boundary=0, perspective_player=0
    )
    player_one = _evaluate(
        implementation, archive, target_boundary=0, perspective_player=1
    )

    full = (1 << NUM_IDENTITIES) - 1
    assert (
        player_zero.card_notes.candidate_identity_mask.tolist()
        == [full ^ ((1 << 2) | (1 << 3) | (1 << 4))] * 5
    )
    assert player_one.card_notes.candidate_identity_mask.tolist() == [full ^ 1] * 5


def test_rank_clue_and_copy_exhaustion_produce_actor_relative_knowledge() -> None:
    """Public history can make an identity known to one actor but only possible to another."""

    game = _boundary_zero_game(dealt_identities=(4, 0, 0, 0, 1, 9, 14, 19, 24, 1))
    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=game,
    )
    archive = h_group.record_transition(
        implementation,
        archive,
        CanonicalTransition(
            action_kind=jnp.asarray(ActionKind.REVEAL_RANK, dtype=jnp.uint8),
            card_id=jnp.asarray(-1, dtype=jnp.int8),
            target_player=jnp.asarray(0, dtype=jnp.int8),
            clue_value=jnp.asarray(4, dtype=jnp.int8),
            clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
        ),
    )

    recipient = _evaluate(
        implementation, archive, target_boundary=1, perspective_player=0
    )
    other_actor = _evaluate(
        implementation, archive, target_boundary=1, perspective_player=1
    )
    rank_five_mask = sum(1 << identity for identity in range(4, NUM_IDENTITIES, 5))

    assert int(recipient.card_notes.candidate_identity_mask[0]) == 1 << 4
    assert int(other_actor.card_notes.candidate_identity_mask[0]) & rank_five_mask
    assert int(other_actor.card_notes.candidate_identity_mask[0]) != 1 << 4


def test_real_chronological_compilation_runs_under_jit() -> None:
    """The canonical evaluation path uses only fixed-shape JAX operations."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    archive = h_group.record_transition(
        implementation,
        archive,
        CanonicalTransition(
            action_kind=jnp.asarray(ActionKind.REVEAL_COLOR, dtype=jnp.uint8),
            card_id=jnp.asarray(-1, dtype=jnp.int8),
            target_player=jnp.asarray(0, dtype=jnp.int8),
            clue_value=jnp.asarray(0, dtype=jnp.int8),
            clue_is_color=jnp.asarray(True, dtype=jnp.bool_),
        ),
    )
    compiled = jax.jit(
        lambda state: _evaluate(
            implementation,
            state,
            target_boundary=1,
            perspective_player=0,
        )
    )

    result = compiled(archive)

    assert result.card_notes.candidate_identity_mask.tolist() == [
        3,
        3,
        3,
        33_554_400,
        33_554_400,
    ]


def test_terminal_boundary_has_no_pre_action_classification_frame() -> None:
    """A completed archive has no actor-owned decision to classify."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    for _ in range(3):
        boundary = int(archive.transition_count)
        actor = int(archive.current_player[boundary])
        card_id = next(
            int(candidate)
            for candidate in archive.hand_card_ids[boundary, actor].tolist()
            if int(archive.card_identity[candidate]) % 5 != 0
        )
        archive = h_group.record_transition(
            implementation,
            archive,
            CanonicalTransition(
                action_kind=jnp.asarray(ActionKind.PLAY, dtype=jnp.uint8),
                card_id=jnp.asarray(card_id, dtype=jnp.int8),
                target_player=jnp.asarray(-1, dtype=jnp.int8),
                clue_value=jnp.asarray(-1, dtype=jnp.int8),
                clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
            ),
        )

    result = _evaluate(
        implementation,
        archive,
        target_boundary=3,
        perspective_player=0,
    )

    assert bool(archive.terminal[3])
    assert not bool(result.action_classification.available)


def test_selected_prefix_and_card_birth_gate_literal_clue_knowledge() -> None:
    """Future clues and clues before a card's draw cannot alter its knowledge."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    archive = h_group.record_transition(
        implementation,
        archive,
        CanonicalTransition(
            action_kind=jnp.asarray(ActionKind.REVEAL_COLOR, dtype=jnp.uint8),
            card_id=jnp.asarray(-1, dtype=jnp.int8),
            target_player=jnp.asarray(0, dtype=jnp.int8),
            clue_value=jnp.asarray(0, dtype=jnp.int8),
            clue_is_color=jnp.asarray(True, dtype=jnp.bool_),
        ),
    )
    archive = h_group.record_transition(
        implementation,
        archive,
        CanonicalTransition(
            action_kind=jnp.asarray(ActionKind.DISCARD, dtype=jnp.uint8),
            card_id=jnp.asarray(3, dtype=jnp.int8),
            target_player=jnp.asarray(-1, dtype=jnp.int8),
            clue_value=jnp.asarray(-1, dtype=jnp.int8),
            clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
        ),
    )

    before_clue = _evaluate(implementation, archive, target_boundary=0)
    after_draw = _evaluate(implementation, archive, target_boundary=2)

    feasible_at_boundary_zero = ((1 << NUM_IDENTITIES) - 1) ^ (
        (1 << 2) | (1 << 3) | (1 << 4)
    )
    assert (
        before_clue.card_notes.candidate_identity_mask.tolist()
        == [feasible_at_boundary_zero] * 5
    )
    assert after_draw.card_notes.stable_card_id.tolist() == [0, 1, 2, 4, 10]
    color_zero = sum(1 << identity for identity in range(5))
    assert int(after_draw.card_notes.candidate_identity_mask[-1]) & ~color_zero


def test_hindsight_repair_does_not_become_historical_actor_knowledge() -> None:
    """Later ontic evidence cannot narrow the recipient's frozen clue belief."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    archive = h_group.record_transition(
        implementation,
        archive,
        CanonicalTransition(
            action_kind=jnp.asarray(ActionKind.REVEAL_COLOR, dtype=jnp.uint8),
            card_id=jnp.asarray(-1, dtype=jnp.int8),
            target_player=jnp.asarray(0, dtype=jnp.int8),
            clue_value=jnp.asarray(0, dtype=jnp.int8),
            clue_is_color=jnp.asarray(True, dtype=jnp.bool_),
        ),
    )
    archive = h_group.admit_grounded_repair(
        implementation,
        archive,
        GroundedRepair(
            generation_id=jnp.asarray(17, dtype=jnp.uint32),
            available_from_boundary=jnp.asarray(1, dtype=jnp.int16),
            card_id=jnp.asarray(0, dtype=jnp.int8),
            allowed_identity_mask=jnp.asarray(1, dtype=jnp.uint32),
            excluded_identity_mask=jnp.asarray(0, dtype=jnp.uint32),
        ),
    )

    result = _evaluate(
        implementation,
        archive,
        target_boundary=1,
        evidence_boundary=1,
    )

    assert int(result.card_notes.candidate_identity_mask[0]) == 3


def test_hidden_self_identity_substitution_preserves_actor_projection() -> None:
    """Opaque hidden truth cannot change an observation-equivalent result."""

    implementation = h_group.ArchiveReplaySpine()
    left_game = _boundary_zero_game()
    right_game = left_game.replace(
        initial_hand_identity=left_game.initial_hand_identity.at[0, 0]
        .set(left_game.initial_hand_identity[0, 3])
        .at[0, 3]
        .set(left_game.initial_hand_identity[0, 0])
    )

    left = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=left_game,
    )
    right = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=right_game,
    )

    left_result = _evaluate(implementation, left, target_boundary=0)
    right_result = _evaluate(implementation, right, target_boundary=0)

    h_group.assert_hsm_results_equal(left_result, right_result)


def test_deck_valid_secret_substitution_preserves_literal_clue_result() -> None:
    """Literal-equivalent hidden identities cannot change semantic replay."""

    implementation = h_group.ArchiveReplaySpine()
    left_game = _boundary_zero_game()
    hidden_identity = left_game.initial_hand_identity[0, 4]
    substitute_identity = hidden_identity + 1
    unseen_draw_index = left_game.draw_pile_identity.tolist().index(
        int(substitute_identity)
    )
    right_game = left_game.replace(
        initial_hand_identity=left_game.initial_hand_identity.at[0, 4].set(
            substitute_identity
        ),
        draw_pile_identity=left_game.draw_pile_identity.at[unseen_draw_index].set(
            hidden_identity
        ),
    )

    def clue_result(game: BoundaryZeroGame) -> h_group.HSMResult:
        archive = h_group.initialize_archive(
            implementation,
            generation_id=jnp.asarray(17, dtype=jnp.uint32),
            boundary_zero_game=game,
        )
        archive = h_group.record_transition(
            implementation,
            archive,
            CanonicalTransition(
                action_kind=jnp.asarray(ActionKind.REVEAL_COLOR, dtype=jnp.uint8),
                card_id=jnp.asarray(-1, dtype=jnp.int8),
                target_player=jnp.asarray(0, dtype=jnp.int8),
                clue_value=jnp.asarray(1, dtype=jnp.int8),
                clue_is_color=jnp.asarray(True, dtype=jnp.bool_),
            ),
        )
        return _evaluate(
            implementation,
            archive,
            target_boundary=1,
            evidence_boundary=1,
            perspective_player=0,
        )

    left_result = clue_result(left_game)
    right_result = clue_result(right_game)

    h_group.assert_hsm_results_equal(left_result, right_result)


def test_hindsight_evidence_does_not_create_decisions_for_future_cards() -> None:
    """Future-born cards constrain feasibility without target semantic output."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    archive = h_group.record_transition(
        implementation,
        archive,
        CanonicalTransition(
            action_kind=jnp.asarray(ActionKind.PLAY, dtype=jnp.uint8),
            card_id=jnp.asarray(5, dtype=jnp.int8),
            target_player=jnp.asarray(-1, dtype=jnp.int8),
            clue_value=jnp.asarray(-1, dtype=jnp.int8),
            clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
        ),
    )

    result = _evaluate(
        implementation,
        archive,
        target_boundary=0,
        evidence_boundary=1,
    )

    assert int(result.capacity_diagnostics.card_count) == 10
    assert 10 not in result.card_notes.stable_card_id.tolist()
    assert int(result.solver_diagnostics.decision_count) == 11


def test_target_projection_card_count_is_temporally_monotone() -> None:
    """Public target projections count cards only once they are born."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(17, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    archive = h_group.record_transition(
        implementation,
        archive,
        CanonicalTransition(
            action_kind=jnp.asarray(ActionKind.PLAY, dtype=jnp.uint8),
            card_id=jnp.asarray(5, dtype=jnp.int8),
            target_player=jnp.asarray(-1, dtype=jnp.int8),
            clue_value=jnp.asarray(-1, dtype=jnp.int8),
            clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
        ),
    )

    before_draw = _evaluate(
        implementation,
        archive,
        target_boundary=0,
        evidence_boundary=1,
    )
    after_draw = _evaluate(
        implementation,
        archive,
        target_boundary=1,
        evidence_boundary=1,
    )

    assert int(before_draw.capacity_diagnostics.card_count) == 10
    assert int(after_draw.capacity_diagnostics.card_count) == 11
