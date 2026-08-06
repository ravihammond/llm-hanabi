"""Selected-action pure JAX and retained full-diagnostic stage behavior."""

from __future__ import annotations

from dataclasses import fields
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group import compiler as h_group_compiler
from obl.obl_train.conventions.h_group import contract as h_group_contract
from obl.obl_train.conventions.h_group import manifests as h_group_manifests
from obl.obl_train.conventions.h_group import outcomes as h_group_outcomes
from obl.obl_train.conventions.h_group import pipeline as pipeline_module
from obl.obl_train.conventions.h_group import program as h_group_program
from obl.obl_train.conventions.h_group import solver as h_group_solver
from obl.obl_train.conventions.h_group.contract import (
    ActionKind,
    CanonicalTransition,
    HSMInvariantDefect,
    MAX_ACTIONS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    MAX_TRANSITIONS,
    NUM_CLASSIFIERS,
    empty_hsm_result,
)
from obl.obl_train.conventions.h_group.pipeline import (
    HSMExecutionPhase,
    HSMExecutionStage,
    HSMStageEvent,
    HSMStageExecutor,
    SELECTED_ACTION_HSM_SCOPE,
)


def _standard_deck_order() -> list[tuple[int, int]]:
    return [
        (color, rank)
        for color in range(5)
        for rank, copies in enumerate((3, 2, 2, 2, 1))
        for _ in range(copies)
    ]


class _RecordingStageExecutor:
    """Return prepared stage outputs while recording every host dispatch."""

    def __init__(self, *outputs: Any) -> None:
        self.calls: list[tuple[HSMExecutionStage, Any, tuple[Any, ...], Any]] = []
        self._outputs = iter(outputs)

    def execute(
        self,
        stage: HSMExecutionStage,
        operation: Any,
        *arguments: Any,
        capacity_manifest: Any,
    ) -> Any:
        self.calls.append((stage, operation, arguments, capacity_manifest))
        return next(self._outputs)


class _RejectingStageExecutor:
    """Fail if selected-action production reaches the diagnostic executor."""

    def execute(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise AssertionError("selected action reached the host stage executor")


def _boundary_zero_archive(
    *,
    executor: Any | None = None,
    generation_id: int = 176,
) -> tuple[h_group.ArchiveReplaySpine, h_group.HSMArchiveState]:
    implementation = h_group.ArchiveReplaySpine(
        stage_executor=executor or _RejectingStageExecutor(),
        selected_action_num_players=2,
    )
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(generation_id, dtype=jnp.uint32),
        boundary_zero_game=h_group.boundary_zero_from_deck_order(
            _standard_deck_order(),
            num_players=2,
        ),
    )
    return implementation, archive


def _record_play_transition(
    implementation: h_group.ArchiveReplaySpine,
    archive: h_group.HSMArchiveState,
) -> h_group.HSMArchiveState:
    card_id = archive.hand_card_ids[0, int(archive.current_player[0]), 0]
    return h_group.record_transition(
        implementation,
        archive,
        CanonicalTransition(
            action_kind=jnp.asarray(ActionKind.PLAY, dtype=jnp.uint8),
            card_id=card_id,
            target_player=jnp.asarray(-1, dtype=jnp.int8),
            clue_value=jnp.asarray(-1, dtype=jnp.int8),
            clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
        ),
    )


def _selected_request(boundary: jax.Array) -> h_group.HSMEvaluationRequest:
    return h_group.HSMEvaluationRequest(
        target_boundary=boundary,
        evidence_boundary=boundary,
        perspective_player=jnp.mod(boundary, 2).astype(jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=(
            jnp.arange(MAX_ACTIONS, dtype=jnp.int16) < jnp.asarray(20, dtype=jnp.int16)
        ),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )


def _tiny_exact_diagnostic_computation(
    request: h_group.HSMEvaluationRequest,
) -> Any:
    """Build a small compact carrier for host-publication seam tests."""

    result = empty_hsm_result(
        generation_id=jnp.asarray(176, dtype=jnp.uint32),
        request=request,
    )

    def add_diagnosis_axis(tree: Any) -> Any:
        return jax.tree.map(
            lambda value: jnp.broadcast_to(value, (2,) + value.shape),
            tree,
        )

    application_valid = jnp.asarray(
        ((True, True, False), (True, False, False)),
        dtype=jnp.bool_,
    )
    application_applicable = jnp.asarray(
        ((True, False, False), (False, False, False)),
        dtype=jnp.bool_,
    )
    application_axis = jnp.arange(3, dtype=jnp.int16)
    application_indices = jnp.broadcast_to(application_axis, (2, 3))
    applications = h_group_contract.ConventionApplications(
        count=jnp.asarray((2, 1), dtype=jnp.int16),
        valid=application_valid,
        applicable=application_applicable,
        source_transition_index=application_indices,
        historical_actor=application_indices.astype(jnp.int8),
        outer_observer=application_indices.astype(jnp.int8),
        rule_id=application_indices,
        meaning_id=application_indices,
        subject_kind=application_indices.astype(jnp.uint8),
        subject_id=application_indices,
        provenance_id=application_indices.astype(jnp.int32),
    )
    clauses = h_group_contract.HSMExactPhysicalGuardClauses(
        count=jnp.asarray((1, 2), dtype=jnp.int32),
        valid=jnp.asarray(((True, False), (True, True)), dtype=jnp.bool_),
        identity_domain_mask=jnp.asarray(
            (
                ((1, 0), (2, 4)),
                ((0, 8), (16, 0)),
            ),
            dtype=jnp.uint32,
        ),
    )
    diagnoses = h_group_contract.HSMExactDiagnoses(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=jnp.asarray((True, True), dtype=jnp.bool_),
        convention_applications=applications,
        physical_guard_clauses=clauses,
        card_notes=add_diagnosis_axis(result.card_notes),
        play_connections=add_diagnosis_axis(result.play_connections),
        obligations=add_diagnosis_axis(result.obligations),
        action_classification=add_diagnosis_axis(result.action_classification),
    )
    return h_group_contract.HSMExactFullDiagnosticComputation(
        result=result,
        diagnoses=diagnoses,
        consensus=h_group_contract.HSMConsensusProjection(
            card_notes=result.card_notes,
            play_connections=result.play_connections,
            obligations=result.obligations,
            action_classification=result.action_classification,
        ),
        capacity_exceeded=jnp.asarray(False),
    )


def _jaxpr_primitive_names(value: Any) -> set[str]:
    """Recursively collect primitive names without stringifying a huge JAXPR."""

    names: set[str] = set()

    def visit(candidate: Any) -> None:
        if isinstance(candidate, jax.core.ClosedJaxpr):
            visit(candidate.jaxpr)
        elif isinstance(candidate, jax.core.Jaxpr):
            for equation in candidate.eqns:
                names.add(equation.primitive.name)
                visit(equation.params)
        elif isinstance(candidate, dict):
            for nested in candidate.values():
                visit(nested)
        elif isinstance(candidate, (tuple, list)):
            for nested in candidate:
                visit(nested)

    visit(value)
    return names


def _jaxpr_equation_count(value: Any) -> int:
    """Count equations recursively without materializing the giant JAXPR text."""

    count = 0

    def visit(candidate: Any) -> None:
        nonlocal count
        if isinstance(candidate, jax.core.ClosedJaxpr):
            visit(candidate.jaxpr)
        elif isinstance(candidate, jax.core.Jaxpr):
            count += len(candidate.eqns)
            for equation in candidate.eqns:
                visit(equation.params)
        elif isinstance(candidate, dict):
            for nested in candidate.values():
                visit(nested)
        elif isinstance(candidate, (tuple, list)):
            for nested in candidate:
                visit(nested)

    visit(value)
    return count


def _jaxpr_named_scopes(value: Any) -> set[str]:
    """Recursively collect equation name stacks for profiler-scope coverage."""

    scopes: set[str] = set()

    def visit(candidate: Any) -> None:
        if isinstance(candidate, jax.core.ClosedJaxpr):
            visit(candidate.jaxpr)
        elif isinstance(candidate, jax.core.Jaxpr):
            for equation in candidate.eqns:
                scopes.add(str(equation.source_info.name_stack))
                visit(equation.params)
        elif isinstance(candidate, dict):
            for nested in candidate.values():
                visit(nested)
        elif isinstance(candidate, (tuple, list)):
            for nested in candidate:
                visit(nested)

    visit(value)
    return scopes


def test_full_diagnostic_manifest_still_specializes_short_history() -> None:
    """Live diagnostics retain their independently reviewed short layout."""

    specialized = h_group_manifests.generate_capacity_manifest(
        2,
        output_mode=h_group_manifests.OutputMode.FULL_DIAGNOSTIC,
        target_boundary=1,
        evidence_boundary=2,
    )
    general = h_group_manifests.generate_capacity_manifest(
        2,
        output_mode=h_group_manifests.OutputMode.FULL_DIAGNOSTIC,
    )

    assert specialized.history.target_bound == 1
    assert specialized.history.evidence_bound == 2
    assert specialized.topology.max_transitions == 2
    assert specialized.manifest_id != general.manifest_id


def test_full_diagnostic_manifest_specializes_reviewed_boundary_nine() -> None:
    """The reviewed short-history family includes Replay Boundary nine."""

    manifest = h_group_manifests.generate_capacity_manifest(
        3,
        output_mode=h_group_manifests.OutputMode.FULL_DIAGNOSTIC,
        target_boundary=9,
        evidence_boundary=9,
    )

    assert manifest.history == h_group_manifests.StaticHistoryClass(
        target_bound=9,
        evidence_bound=9,
        specialized=True,
    )
    assert manifest.topology.max_transitions == 9
    assert manifest.topology.max_boundaries == 10
    assert manifest.compiler.table_rows[h_group_manifests.ProgramTable.SOURCES] == 9
    assert (
        manifest.compiler.table_rows[h_group_manifests.ProgramTable.ACTION_LICENSES]
        == 3_970
    )


def test_full_diagnostic_manifest_uses_general_capacity_after_reviewed_cutoff() -> (
    None
):
    """Replay Boundary ten retains the topology-wide executable contract."""

    manifest = h_group_manifests.generate_capacity_manifest(
        3,
        output_mode=h_group_manifests.OutputMode.FULL_DIAGNOSTIC,
        target_boundary=10,
        evidence_boundary=10,
    )

    assert manifest.history == h_group_manifests.StaticHistoryClass(
        target_bound=80,
        evidence_bound=80,
        specialized=False,
    )
    assert manifest.topology.max_transitions == 80
    assert manifest.topology.max_boundaries == 81


def test_selected_action_manifest_is_fixed_across_replay_boundaries() -> None:
    """Replay Boundary is runtime data for one selected-action executable."""

    general = h_group_manifests.generate_capacity_manifest(
        2,
        output_mode=h_group_manifests.OutputMode.SELECTED_ACTION,
    )
    boundary_zero = h_group_manifests.generate_capacity_manifest(
        2,
        output_mode=h_group_manifests.OutputMode.SELECTED_ACTION,
        target_boundary=0,
        evidence_boundary=0,
    )
    boundary_one = h_group_manifests.generate_capacity_manifest(
        2,
        output_mode=h_group_manifests.OutputMode.SELECTED_ACTION,
        target_boundary=1,
        evidence_boundary=1,
    )

    assert boundary_zero == general
    assert boundary_one == general
    assert not general.history.specialized


def test_fixed_selected_manifest_models_only_selected_output_work() -> None:
    """Fixed history does not require full-diagnostic all-action storage."""

    manifest = h_group_manifests.generate_fixed_selected_action_manifest(2)
    rows = manifest.compiler.table_rows
    inactive_selected_tables = (
        h_group_manifests.ProgramTable.KNOWLEDGE_QUERIES,
        h_group_manifests.ProgramTable.FOCUSED_INTERPRETATIONS,
        h_group_manifests.ProgramTable.WITNESSES,
        h_group_manifests.ProgramTable.OBLIGATIONS,
        h_group_manifests.ProgramTable.PROGRESS,
        h_group_manifests.ProgramTable.EVIDENCE_AVAILABILITY,
        h_group_manifests.ProgramTable.PROVENANCE,
        h_group_manifests.ProgramTable.OUTPUT_CONTRIBUTIONS,
    )
    fixed_bytes = sum(
        (
            manifest.program_bytes.total,
            manifest.solver_bytes.total,
            manifest.correctness_bytes.total,
            manifest.cache_bytes.total,
        )
    )
    license_bound = (
        manifest.topology.max_boundaries
        * h_group_manifests.selected_action_license_count(
            manifest.topology.num_players,
            manifest.topology.hand_size,
        )
    )

    assert all(rows[table] <= MAX_HAND_SIZE for table in inactive_selected_tables)
    assert rows[h_group_manifests.ProgramTable.ACTION_LICENSES] <= license_bound
    assert fixed_bytes < 6 * 1024**2


def test_selected_license_working_sets_use_the_manifest_root_bound() -> None:
    """Selected exact work does not retain the all-boundary license carrier."""

    manifest = h_group_manifests.generate_fixed_selected_action_manifest(2)
    program = h_group_program.empty_constraint_program(manifest)
    licenses = program.action_licenses
    source_rows = slice(10, 13)
    licenses = licenses.replace(
        count=jnp.asarray(3, dtype=jnp.int32),
        valid=licenses.valid.at[source_rows].set(True),
        root_boundary=licenses.root_boundary.at[source_rows].set(0),
        action_id=licenses.action_id.at[source_rows].set(5),
        physical_predicate_count=licenses.physical_predicate_count.at[source_rows].set(
            1
        ),
        physical_card_ids=licenses.physical_card_ids.at[source_rows, 0].set(
            jnp.arange(3, dtype=jnp.int32)
        ),
        physical_identity_masks=licenses.physical_identity_masks.at[source_rows, 0].set(
            jnp.uint32(1)
        ),
    )
    root_license_capacity = h_group_manifests.selected_action_license_count(
        manifest.topology.num_players,
        manifest.topology.hand_size,
    )
    root_predicate_set_capacity = (
        h_group_manifests.guarded_clue_physical_predicate_set_count(
            manifest.topology.num_players
        )
    )
    selected_rows = licenses.valid & (licenses.action_id == 5)

    selected = h_group_compiler._compact_action_licenses(
        licenses,
        selected_rows,
        capacity=root_license_capacity,
        physical_predicate_width=manifest.topology.hand_size,
    )
    semantic = h_group_solver._compile_root_license_semantic_program(
        licenses,
        program.physical_predicate_sets,
        root_boundary=jnp.asarray(0, dtype=jnp.int16),
        legal_action_mask=jnp.arange(MAX_ACTIONS) == 5,
        license_start=jnp.asarray(10, dtype=jnp.int32),
        license_count=jnp.asarray(3, dtype=jnp.int32),
        license_row_capacity=root_license_capacity,
        physical_predicate_width=manifest.topology.hand_size,
        physical_predicate_set_capacity=root_predicate_set_capacity,
    )

    assert selected.valid.shape == (root_license_capacity,)
    assert selected.physical_card_ids.shape == (
        root_license_capacity,
        manifest.topology.hand_size,
    )
    assert int(selected.count) == 3
    assert semantic.physical_card_id.shape == (
        root_license_capacity * manifest.topology.hand_size
        + root_predicate_set_capacity
        * h_group_contract.MAX_PHYSICAL_PREDICATE_CLAUSES
        * h_group_contract.MAX_PHYSICAL_PREDICATE_ATOMS,
    )
    assert int(semantic.count) == 3
    assert bool(semantic.within_capacity)


def test_selected_opportunity_carrier_has_one_action_column() -> None:
    """Selected compilation keeps full base semantics but one license action."""

    request = _selected_request(jnp.asarray(0, dtype=jnp.int16))
    result = empty_hsm_result(
        generation_id=jnp.asarray(1, dtype=jnp.uint32),
        request=request,
    )
    opportunities = (
        h_group_compiler._compile_boundary_zero_action_license_opportunities(
            result,
            retained_action_id=jnp.asarray(5, dtype=jnp.int8),
        )
    )

    assert opportunities.ordinary.valid.shape == (
        MAX_HAND_SIZE + 2,
        NUM_CLASSIFIERS,
        1,
    )
    assert opportunities.correlated_good_touch_duplicates.valid.shape == (
        h_group_manifests.correlated_duplicate_predicate_count(
            MAX_PLAYERS,
            MAX_HAND_SIZE,
        ),
        1,
    )


def test_exact_multi_root_fold_visits_only_runtime_active_rows() -> None:
    """Fixed root storage does not force work for every padded root slot."""

    def retain(row_id, state):
        row_sum, visit_count = state
        return row_sum + row_id, visit_count + 1

    row_sum, visit_count = h_group_solver._fold_active_rows(
        jnp.asarray((False, True, False, True, False)),
        retain,
        (jnp.asarray(0), jnp.asarray(0)),
    )

    assert int(row_sum) == 4
    assert int(visit_count) == 2


def _minimal_compiled_multi_root(
    program: h_group_program.GuardedTemporalConstraintProgram,
    roots: h_group_compiler.CompiledSemanticRootIndex,
) -> h_group_compiler.CompiledMultiRootSemantics:
    """Build unused guarded carriers for Mistaken-Action unit tests."""

    root_count = roots.valid.size
    empty = h_group_compiler._empty_clue_physical_semantic_opportunities()
    clue_semantics = h_group_compiler.CompiledCluePhysicalSemantics(
        focus_identity_mask=empty.focus_identity_mask,
        predicate_set_id=jnp.full(
            (5, MAX_PLAYERS + 1),
            -1,
            dtype=jnp.int32,
        ),
        focus_card_id=empty.focus_card_id,
        finesse_valid=empty.finesse_valid,
        finesse_owner=empty.finesse_owner,
        finesse_card_id=empty.finesse_card_id,
        finesse_prerequisite_count=empty.finesse_prerequisite_count,
        finesse_prerequisite_card_ids=empty.finesse_prerequisite_card_ids,
        finesse_prerequisite_identity_masks=(
            empty.finesse_prerequisite_identity_masks
        ),
        two_save_valid=empty.two_save_valid,
        save_principle_valid=empty.save_principle_valid,
    )
    batched_clue_semantics = jax.tree.map(
        lambda value: jnp.broadcast_to(value, (root_count,) + value.shape),
        clue_semantics,
    )
    return h_group_compiler.CompiledMultiRootSemantics(
        program=program,
        roots=roots,
        root_legal_action_mask=jnp.zeros(
            (root_count, MAX_ACTIONS),
            dtype=jnp.bool_,
        ),
        root_source_transition_mask=jnp.zeros(
            (root_count, MAX_TRANSITIONS),
            dtype=jnp.bool_,
        ),
        root_focused_meaning_action_id=jnp.full(
            (root_count, MAX_ACTIONS),
            -1,
            dtype=jnp.int16,
        ),
        root_focused_meaning_valid=jnp.zeros(
            (root_count, MAX_ACTIONS),
            dtype=jnp.bool_,
        ),
        root_focused_meaning_physical_card_id=jnp.full(
            (root_count, MAX_ACTIONS),
            -1,
            dtype=jnp.int32,
        ),
        root_focused_meaning_identity_mask=jnp.zeros(
            (root_count, MAX_ACTIONS),
            dtype=jnp.uint32,
        ),
        clue_physical_semantics=batched_clue_semantics,
        physical_semantics_within_capacity=jnp.asarray(True, dtype=jnp.bool_),
    )


def test_mistaken_fixed_point_skips_history_without_violation_licenses() -> None:
    """A historical Follow-only action cannot become a Mistaken Action."""

    manifest = h_group_manifests.generate_fixed_selected_action_manifest(2)
    program = h_group_program.empty_constraint_program(manifest)
    licenses = program.action_licenses.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.action_licenses.valid.at[0].set(True),
        positive=program.action_licenses.positive.at[0].set(True),
        root_boundary=program.action_licenses.root_boundary.at[0].set(0),
        action_id=program.action_licenses.action_id.at[0].set(5),
        kind=program.action_licenses.kind.at[0].set(
            int(h_group_program.LicenseKind.FOLLOW)
        ),
    )
    roots = h_group_compiler.CompiledSemanticRootIndex(
        valid=jnp.asarray((True, True)),
        outer_observer=jnp.asarray(0, dtype=jnp.int8),
        root_boundary=jnp.asarray((0, 1), dtype=jnp.int16),
        historical_actor=jnp.asarray((0, 1), dtype=jnp.int8),
        accepted_action_id=jnp.asarray((5, -1), dtype=jnp.int8),
        clue_guard_id=jnp.full((2, MAX_ACTIONS), -1, dtype=jnp.int32),
        license_start=jnp.asarray((0, 1), dtype=jnp.int32),
        license_count=jnp.asarray((1, 0), dtype=jnp.int32),
        hand_valid=jnp.zeros((2, MAX_HAND_SIZE), dtype=jnp.bool_),
        hand_card_ids=jnp.full((2, MAX_HAND_SIZE), -1, dtype=jnp.int8),
        candidate_identity_masks=jnp.zeros(
            (2, MAX_HAND_SIZE),
            dtype=jnp.uint32,
        ),
    )
    compiled = _minimal_compiled_multi_root(
        program.replace(action_licenses=licenses),
        roots,
    )
    initial = empty_hsm_result(
        generation_id=jnp.asarray(1, dtype=jnp.uint32),
        request=_selected_request(jnp.asarray(1, dtype=jnp.int16)),
    ).mistaken_actions

    def exact_solver(*args, **kwargs):
        del args, kwargs
        work = h_group_solver.empty_knowledge_work_counts().replace(
            matching_requests=jnp.asarray(1, dtype=jnp.int32)
        )
        return h_group_solver.MultiRootExactSummary(
            root_valid=roots.valid,
            satisfiable=roots.valid,
            universal_final_violation=roots.valid,
            universal_rule_violation_mask=jnp.ones(
                (2, NUM_CLASSIFIERS),
                dtype=jnp.bool_,
            ),
            within_capacity=jnp.asarray(True, dtype=jnp.bool_),
            knowledge_work=work,
        )

    resolved, work, within_capacity = h_group_compiler._resolve_mistaken_actions(
        _selected_request(jnp.asarray(1, dtype=jnp.int16)),
        compiled,
        initial,
        exact_solver=exact_solver,
    )

    assert not bool(jnp.any(resolved.valid))
    assert bool(within_capacity)
    assert int(work.matching_requests) == 0


def test_mistaken_fixed_point_counts_actual_passes_and_historical_roots() -> None:
    """Historical invocation telemetry follows executed fixed-point passes."""

    manifest = h_group_manifests.generate_fixed_selected_action_manifest(2)
    program = h_group_program.empty_constraint_program(manifest)
    licenses = program.action_licenses.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.action_licenses.valid.at[0].set(True),
        positive=program.action_licenses.positive.at[0].set(True),
        root_boundary=program.action_licenses.root_boundary.at[0].set(0),
        action_id=program.action_licenses.action_id.at[0].set(5),
        kind=program.action_licenses.kind.at[0].set(
            int(h_group_program.LicenseKind.VIOLATION)
        ),
    )
    roots = h_group_compiler.CompiledSemanticRootIndex(
        valid=jnp.asarray((True, True)),
        outer_observer=jnp.asarray(0, dtype=jnp.int8),
        root_boundary=jnp.asarray((0, 1), dtype=jnp.int16),
        historical_actor=jnp.asarray((0, 1), dtype=jnp.int8),
        accepted_action_id=jnp.asarray((5, -1), dtype=jnp.int8),
        clue_guard_id=jnp.full((2, MAX_ACTIONS), -1, dtype=jnp.int32),
        license_start=jnp.asarray((0, 1), dtype=jnp.int32),
        license_count=jnp.asarray((1, 0), dtype=jnp.int32),
        hand_valid=jnp.zeros((2, MAX_HAND_SIZE), dtype=jnp.bool_),
        hand_card_ids=jnp.full((2, MAX_HAND_SIZE), -1, dtype=jnp.int8),
        candidate_identity_masks=jnp.zeros(
            (2, MAX_HAND_SIZE),
            dtype=jnp.uint32,
        ),
    )
    compiled = _minimal_compiled_multi_root(
        program.replace(action_licenses=licenses),
        roots,
    )
    request = _selected_request(jnp.asarray(1, dtype=jnp.int16))
    initial = empty_hsm_result(
        generation_id=jnp.asarray(2, dtype=jnp.uint32),
        request=request,
    ).mistaken_actions

    def exact_solver(*args, **kwargs):
        del args, kwargs
        return h_group_solver.MultiRootExactSummary(
            root_valid=jnp.asarray((True, False)),
            satisfiable=jnp.asarray((True, False)),
            universal_final_violation=jnp.asarray((False, False)),
            universal_rule_violation_mask=jnp.zeros(
                (2, NUM_CLASSIFIERS),
                dtype=jnp.bool_,
            ),
            within_capacity=jnp.asarray(True, dtype=jnp.bool_),
            knowledge_work=h_group_solver.empty_knowledge_work_counts(),
        )

    _, work, within_capacity = h_group_compiler._resolve_mistaken_actions(
        request,
        compiled,
        initial,
        exact_solver=exact_solver,
    )

    assert int(work.mistaken_action_fixed_point_passes) == 1
    assert int(work.historical_multi_root_solver_invocations) == 1
    assert int(work.historical_roots_evaluated) == 1
    assert bool(within_capacity)


@pytest.mark.parametrize(
    ("num_players", "guards", "action_licenses", "sources"),
    (
        (2, 99, 14_715, 89),
        (3, 100, 21_318, 80),
        (4, 109, 18_967, 79),
        (5, 112, 19_934, 72),
    ),
)
def test_fixed_selected_manifest_proves_each_supported_topology(
    num_players: int,
    guards: int,
    action_licenses: int,
    sources: int,
) -> None:
    """Per-topology proof bounds match the selected compiler's packed rows."""

    rows = h_group_manifests.generate_fixed_selected_action_manifest(
        num_players
    ).compiler.table_rows

    assert rows[h_group_manifests.ProgramTable.GUARDS] == guards
    assert rows[h_group_manifests.ProgramTable.ACTION_LICENSES] == action_licenses
    assert rows[h_group_manifests.ProgramTable.SOURCES] == sources


def test_good_touch_duplicate_licenses_have_a_dedicated_capacity_domain() -> None:
    """Correlated duplicate clauses do not cross-product every classifier."""

    hand_size = 5

    assert h_group_manifests.license_contribution_count(hand_size) == 7
    assert h_group_manifests.correlated_duplicate_predicate_count(3, hand_size) == 125
    assert h_group_manifests.selected_action_license_count(3, hand_size) == (
        NUM_CLASSIFIERS * 7
        + 125
        + h_group_manifests.guarded_clue_action_license_count(3)
        + h_group_manifests.conditional_geometry_action_license_count(hand_size)
    )


def test_historical_multi_root_solver_scans_one_action_license_domain() -> None:
    """Each historical root scans only its single selected action's licenses."""

    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    sentinel = object()

    def recording_solver(*args: Any, **kwargs: Any) -> object:
        calls.append((args, kwargs))
        return sentinel

    solver = h_group_compiler._bounded_historical_multi_root_solver(
        recording_solver,
        num_players=2,
        hand_size=MAX_HAND_SIZE,
    )

    result = solver("program", root_valid="roots")

    assert result is sentinel
    assert calls == [
        (
            ("program",),
            {
                "root_valid": "roots",
                "license_row_capacity": 158,
                "physical_predicate_width": MAX_HAND_SIZE,
                "physical_predicate_set_capacity": 15,
            },
        )
    ]


@pytest.mark.parametrize(
    ("legal_action_ids", "expected_capacity"),
    (
        ((), 1),
        ((5,), 63),
        ((10,), 248),
        ((5, 10, 20, 48), 311),
    ),
)
def test_current_root_license_capacity_uses_only_legal_semantic_actions(
    legal_action_ids: tuple[int, ...],
    expected_capacity: int,
) -> None:
    """The host bound covers plays and clues but excludes NOOP and padding."""

    legal_action_mask = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[
        jnp.asarray(legal_action_ids, dtype=jnp.int32)
    ].set(True)

    capacity = pipeline_module._current_root_action_license_capacity(
        legal_action_mask,
        noop_action_id=20,
        num_players=2,
        hand_size=MAX_HAND_SIZE,
    )

    assert capacity == expected_capacity


def test_exact_stage_binding_compacts_current_root_without_truncation() -> None:
    """The host proof bound reaches the production target-root compactor."""

    manifest = h_group_manifests.generate_capacity_manifest(
        2,
        output_mode=h_group_manifests.OutputMode.FULL_DIAGNOSTIC,
        target_boundary=1,
        evidence_boundary=1,
    )
    request = _selected_request(jnp.asarray(1, dtype=jnp.int16)).replace(
        legal_action_mask=(jnp.arange(MAX_ACTIONS, dtype=jnp.int32) == 10),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
    )
    licenses = h_group_program.empty_constraint_program(manifest).action_licenses
    source_rows = slice(10, 13)
    licenses = licenses.replace(
        count=jnp.asarray(3, dtype=jnp.int32),
        valid=licenses.valid.at[source_rows].set(True),
        root_boundary=licenses.root_boundary.at[source_rows].set(1),
        action_id=licenses.action_id.at[source_rows].set(10),
        physical_predicate_count=licenses.physical_predicate_count.at[
            source_rows
        ].set(1),
        physical_card_ids=licenses.physical_card_ids.at[source_rows, 0].set(
            jnp.arange(3, dtype=jnp.int32)
        ),
        physical_identity_masks=licenses.physical_identity_masks.at[
            source_rows, 0
        ].set(jnp.uint32(1)),
    )
    target_rows = licenses.valid & (licenses.root_boundary == 1)
    calls: list[tuple[int, int, int]] = []

    def exact_operation(
        current_licenses: h_group_program.ActionLicenseTable,
        selected_rows: jax.Array,
        *,
        current_license_capacity: int,
        current_physical_predicate_width: int,
        current_physical_predicate_set_capacity: int,
        capacity_manifest: h_group_manifests.CapacityManifest,
    ) -> tuple[h_group_program.ActionLicenseTable, jax.Array]:
        assert capacity_manifest is manifest
        calls.append(
            (
                current_license_capacity,
                current_physical_predicate_width,
                current_physical_predicate_set_capacity,
            )
        )
        return h_group_compiler._compact_current_root_action_licenses(
            current_licenses,
            selected_rows,
            capacity=current_license_capacity,
            physical_predicate_width=current_physical_predicate_width,
        )

    bound_operation = pipeline_module._bind_full_diagnostic_exact_operation(
        exact_operation,
        request=request,
        capacity_manifest=manifest,
    )
    compacted, within_capacity = bound_operation(
        licenses,
        target_rows,
        capacity_manifest=manifest,
    )

    assert calls == [(248, MAX_HAND_SIZE, 65)]
    assert compacted.valid.shape == (248,)
    assert compacted.physical_card_ids.shape == (248, MAX_HAND_SIZE)
    assert int(compacted.count) == 3
    assert bool(within_capacity)


def test_host_materializes_physical_guard_cartesian_from_compact_exact_data() -> None:
    """The exact carrier omits public Cartesian rows reconstructed on host."""

    request = _selected_request(jnp.asarray(0, dtype=jnp.int16))
    exact = _tiny_exact_diagnostic_computation(request)

    assert all(
        getattr(leaf, "shape", None) != (2, 2, 3)
        for leaf in jax.tree.leaves(exact)
    )

    materialized = h_group_outcomes.materialize_full_diagnostic_computation(
        exact,
        request,
    )
    guard = materialized.diagnoses.physical_guard

    assert guard.application_valid.tolist() == [
        [[True, True, False], [False, False, False]],
        [[True, False, False], [True, False, False]],
    ]
    assert guard.application_applicable.tolist() == [
        [[True, False, False], [False, False, False]],
        [[False, False, False], [False, False, False]],
    ]
    assert guard.card_valid.tolist() == [
        [[True, False], [False, False]],
        [[False, True], [True, False]],
    ]
    assert guard.identity_domain_mask.tolist() == [
        [[1, 0], [0, 0]],
        [[0, 8], [16, 0]],
    ]
    assert guard.physical_feasibility_proven.tolist() == [
        [True, False],
        [True, True],
    ]
    assert guard.evidence_boundary.tolist() == [[0, -1], [0, 0]]
    profile_id = int(request.semantic_profile.profile_id)
    assert guard.semantic_profile_id.tolist() == [
        [profile_id, 0],
        [profile_id, profile_id],
    ]
    assert materialized.diagnoses.convention_applications is (
        exact.diagnoses.convention_applications
    )


def test_full_diagnostic_publication_occurs_after_the_exact_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fourth executable returns compact data before host publication."""

    projection = object()
    chronological = object()
    multi_root = object()
    exact = object()
    published = object()
    publication_calls: list[tuple[Any, Any, Any]] = []

    def publish_exact(
        computation: Any,
        request: Any,
        *,
        capacity_manifest: Any,
    ) -> Any:
        publication_calls.append((computation, request, capacity_manifest))
        return published

    monkeypatch.setattr(
        pipeline_module,
        "_publish_full_diagnostic_exact_computation",
        publish_exact,
        raising=False,
    )
    executor = _RecordingStageExecutor(
        projection,
        (chronological, jnp.asarray(0, dtype=jnp.uint8)),
        (multi_root, jnp.asarray(0, dtype=jnp.uint8)),
        exact,
    )
    implementation, archive = _boundary_zero_archive(executor=executor)

    result = h_group.evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
        output_mode=h_group.FullDiagnosticMode(),
    )

    assert result is published
    assert len(publication_calls) == 1
    assert publication_calls[0][0] is exact
    assert publication_calls[0][2] is executor.calls[-1][3]
    assert [call[0] for call in executor.calls] == list(HSMExecutionStage)


def test_full_diagnostic_uses_the_retained_four_stage_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The live-diagnostic API remains host staged under its existing ADR."""

    projection = object()
    chronological = object()
    multi_root = object()
    exact = object()
    outcome = object()
    monkeypatch.setattr(
        pipeline_module,
        "_publish_full_diagnostic_exact_computation",
        lambda *args, **kwargs: outcome,
    )
    executor = _RecordingStageExecutor(
        projection,
        (chronological, jnp.asarray(0, dtype=jnp.uint8)),
        (multi_root, jnp.asarray(0, dtype=jnp.uint8)),
        exact,
    )
    implementation, archive = _boundary_zero_archive(executor=executor)

    result = h_group.evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
        output_mode=h_group.FullDiagnosticMode(),
    )

    assert result is outcome
    assert [call[0] for call in executor.calls] == list(HSMExecutionStage)
    operations = [call[1] for call in executor.calls]
    assert operations[:3] == [
        pipeline_module._project_observer_replay,
        pipeline_module._compile_boundary_zero_chronological_knowledge,
        pipeline_module._compile_boundary_zero_semantics,
    ]
    assert isinstance(operations[3], partial)
    assert (
        operations[3].func
        is pipeline_module._solve_and_project_boundary_zero_full_diagnostic
    )
    assert operations[3].keywords == {
        "current_license_capacity": 1760,
        "current_physical_predicate_width": MAX_HAND_SIZE,
    }


def test_selected_action_bypasses_the_host_stage_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Eager and traced selected actions share the pure composition seam."""

    expected = object()
    calls = []

    def evaluate_pure(
        archive,
        request,
        selected_action_id,
        *,
        capacity_manifest,
    ):
        calls.append((archive, request, selected_action_id, capacity_manifest))
        return expected

    monkeypatch.setattr(
        pipeline_module,
        "evaluate_selected_action_jax",
        evaluate_pure,
    )
    implementation, archive = _boundary_zero_archive()

    result = implementation.evaluate_hsm(
        archive,
        _selected_request(jnp.asarray(0, dtype=jnp.int16)),
        output_mode=h_group.SelectedActionMode(),
        selected_action_id=jnp.asarray(5, dtype=jnp.int8),
    )

    assert result is expected
    assert len(calls) == 1
    assert calls[0][3] == h_group_manifests.generate_fixed_selected_action_manifest(2)


def test_compiled_selected_action_stays_inside_the_jax_program() -> None:
    """Selected-action evaluation contains no callback or host dispatch."""

    implementation, archive = _boundary_zero_archive()

    def evaluate_selected(current_archive, replay_boundary):
        return implementation.evaluate_hsm(
            current_archive,
            _selected_request(replay_boundary),
            output_mode=h_group.SelectedActionMode(),
            selected_action_id=jnp.asarray(5, dtype=jnp.int8),
        )

    traced = jax.make_jaxpr(evaluate_selected)(
        archive,
        jnp.asarray(0, dtype=jnp.int16),
    )
    primitive_names = _jaxpr_primitive_names(traced)
    scopes = _jaxpr_named_scopes(traced)

    assert "pure_callback" not in primitive_names
    assert "io_callback" not in primitive_names
    assert any(SELECTED_ACTION_HSM_SCOPE in scope for scope in scopes)
    # The selected manifest has no Knowledge Query rows. Statically omitting
    # that unreachable solver keeps the unified executable practical to compile.
    assert _jaxpr_equation_count(traced) < 90_000


@pytest.mark.jax
def test_one_selected_executable_accepts_boundary_zero_and_one() -> None:
    """The same compiled callable advances across the first two turns."""

    implementation, boundary_zero_archive = _boundary_zero_archive()
    boundary_one_archive = _record_play_transition(
        implementation,
        boundary_zero_archive,
    )

    def evaluate_selected(current_archive, replay_boundary):
        return implementation.evaluate_hsm(
            current_archive,
            _selected_request(replay_boundary),
            output_mode=h_group.SelectedActionMode(),
            selected_action_id=jnp.asarray(5, dtype=jnp.int8),
        )

    compiled = (
        jax.jit(evaluate_selected)
        .lower(
            boundary_zero_archive,
            jnp.asarray(0, dtype=jnp.int16),
        )
        .compile()
    )
    boundary_zero = compiled(
        boundary_zero_archive,
        jnp.asarray(0, dtype=jnp.int16),
    )
    boundary_one = compiled(
        boundary_one_archive,
        jnp.asarray(1, dtype=jnp.int16),
    )
    jax.block_until_ready((boundary_zero, boundary_one))

    assert bool(boundary_zero.success_valid)
    assert bool(boundary_one.success_valid)
    assert int(boundary_zero.success.target_boundary) == 0
    assert int(boundary_one.success.target_boundary) == 1


@pytest.mark.jax
@pytest.mark.parametrize("replay_boundary", (0, 1))
def test_fixed_selected_action_matches_full_diagnostic_projection(
    replay_boundary: int,
) -> None:
    """Compact selected output preserves the public diagnostic classification."""

    implementation, archive = _boundary_zero_archive(
        executor=HSMStageExecutor(),
        generation_id=180,
    )
    if replay_boundary == 1:
        archive = _record_play_transition(implementation, archive)
    request = _selected_request(jnp.asarray(replay_boundary, dtype=jnp.int16))
    selected_action_id = jnp.asarray(5, dtype=jnp.int8)
    arguments = {
        "target_boundary": request.target_boundary,
        "evidence_boundary": request.evidence_boundary,
        "perspective_player": request.perspective_player,
        "action_count": request.action_count,
        "noop_action_id": request.noop_action_id,
        "legal_action_mask": request.legal_action_mask,
        "semantic_profile": request.semantic_profile,
    }

    full = h_group.evaluate_full_diagnostic(
        implementation,
        archive,
        **arguments,
    )
    selected = h_group.evaluate_selected_action(
        implementation,
        archive,
        selected_action_id=selected_action_id,
        **arguments,
    )

    assert bool(full.success_valid)
    assert bool(selected.success_valid)
    result = full.success.result
    classification = result.action_classification
    selected_projection = selected.success
    assert jax.tree_util.tree_all(
        jax.tree.map(
            jnp.array_equal,
            (
                selected_projection.generation_id,
                selected_projection.target_boundary,
                selected_projection.evidence_boundary,
                selected_projection.perspective_player,
                selected_projection.semantic_program_id,
                selected_projection.semantic_profile_id,
            ),
            (
                result.generation_id,
                result.target_boundary,
                result.evidence_boundary,
                result.perspective_player,
                result.semantic_program_id,
                result.semantic_profile_id,
            ),
        )
    )
    assert int(selected_projection.selected_action_id) == int(selected_action_id)
    assert jax.tree_util.tree_all(
        jax.tree.map(
            jnp.array_equal,
            selected_projection.mistaken_actions,
            result.mistaken_actions,
        )
    )
    assert bool(selected_projection.final_follow) == bool(
        classification.final_follow_mask[selected_action_id]
    )
    assert bool(selected_projection.final_violation) == bool(
        classification.final_violation_mask[selected_action_id]
    )
    assert jnp.array_equal(
        selected_projection.rule_follow_mask,
        classification.rule_follow_mask[:, selected_action_id],
    )
    assert jnp.array_equal(
        selected_projection.rule_violation_mask,
        classification.rule_violation_mask[:, selected_action_id],
    )


@pytest.mark.jax
def test_copy_exhaustion_failure_matches_across_public_output_modes() -> None:
    """Compact selected output preserves typed privacy-safe failure provenance."""

    implementation, archive = _boundary_zero_archive(
        executor=HSMStageExecutor(),
        generation_id=182,
    )
    visible_cards = archive.hand_card_ids[0, 1, :2]
    contradictory_archive = archive.replace(
        card_identity=archive.card_identity.at[visible_cards].set(
            jnp.asarray(4, dtype=jnp.int8)
        )
    )
    request = _selected_request(jnp.asarray(0, dtype=jnp.int16))
    arguments = {
        "target_boundary": request.target_boundary,
        "evidence_boundary": request.evidence_boundary,
        "perspective_player": request.perspective_player,
        "action_count": request.action_count,
        "noop_action_id": request.noop_action_id,
        "legal_action_mask": request.legal_action_mask,
        "semantic_profile": request.semantic_profile,
    }

    full = h_group.evaluate_full_diagnostic(
        implementation,
        contradictory_archive,
        **arguments,
    )
    selected = h_group.evaluate_selected_action(
        implementation,
        contradictory_archive,
        selected_action_id=jnp.asarray(0, dtype=jnp.int8),
        **arguments,
    )

    for outcome in (full, selected):
        assert not bool(outcome.success_valid)
        assert bool(outcome.failure_valid)
        assert int(outcome.failure.category) == int(
            h_group.HSMEvaluationFailureCategory.SEMANTIC_PROGRAM_UNSATISFIABLE
        )
        assert int(outcome.failure.phase) == int(
            h_group.HSMEvaluationPhase.EXACT_SOLVING
        )
        assert not hasattr(outcome.failure.unsatisfiable_core, "identity")
        assert not hasattr(outcome.failure.unsatisfiable_core, "identity_mask")

    # Output modes intentionally own distinct capacity-manifest identities.
    # Every other public failure and provenance field must agree.
    for failure_field in fields(type(full.failure)):
        if failure_field.name == "capacity_manifest_id":
            continue
        assert jax.tree_util.tree_all(
            jax.tree.map(
                jnp.array_equal,
                getattr(full.failure, failure_field.name),
                getattr(selected.failure, failure_field.name),
            )
        )


def test_full_diagnostic_rejects_one_outer_jax_executable() -> None:
    """The retained diagnostic lifecycle cannot masquerade as production."""

    implementation, archive = _boundary_zero_archive(executor=_RecordingStageExecutor())

    with pytest.raises(TypeError, match="four host-orchestrated stage executables"):
        jax.jit(
            lambda current_archive: implementation.evaluate_hsm(
                current_archive,
                _selected_request(jnp.asarray(0, dtype=jnp.int16)),
                output_mode=h_group.FullDiagnosticMode(),
                selected_action_id=None,
            )
        ).lower(archive)


def test_each_diagnostic_stage_owns_its_existing_host_lifecycle() -> None:
    """Four-stage lifecycle instrumentation remains diagnostic-only."""

    events: list[HSMStageEvent] = []
    executor = HSMStageExecutor(observer=events.append)
    value = jnp.asarray(0, dtype=jnp.int32)
    manifest = h_group_manifests.generate_capacity_manifest(
        2,
        output_mode=h_group_manifests.OutputMode.FULL_DIAGNOSTIC,
        target_boundary=0,
        evidence_boundary=0,
    )

    for stage in HSMExecutionStage:
        value = executor.execute(
            stage,
            lambda current, *, capacity_manifest: current + 1,
            value,
            capacity_manifest=manifest,
        )

    assert int(value) == 4
    assert events == [
        HSMStageEvent(stage=stage, phase=phase)
        for stage in HSMExecutionStage
        for phase in HSMExecutionPhase
    ]


def test_selected_preflight_failure_uses_selected_schema_without_stages() -> None:
    """Invalid runtime coordinates return one typed selected-action failure."""

    implementation, archive = _boundary_zero_archive()
    outcome = implementation.evaluate_hsm(
        archive,
        _selected_request(jnp.asarray(1, dtype=jnp.int16)),
        output_mode=h_group.SelectedActionMode(),
        selected_action_id=jnp.asarray(5, dtype=jnp.int8),
    )

    assert not bool(outcome.success_valid)
    assert bool(outcome.failure_valid)
    assert int(outcome.failure.invariant_failure.primary_defect) == int(
        HSMInvariantDefect.EVALUATION_COORDINATE_INVALID
    )
    assert {field.name for field in fields(type(outcome.success))}.isdisjoint(
        {"diagnoses", "consensus", "result"}
    )
