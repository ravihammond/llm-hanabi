"""Shared four-stage HSM execution behavior."""

from __future__ import annotations

import ast
from dataclasses import fields
import inspect
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group import archive as archive_module
from obl.obl_train.conventions.h_group import compiler as compiler_module
from obl.obl_train.conventions.h_group import manifests as h_group_manifests
from obl.obl_train.conventions.h_group import pipeline as pipeline_module
from obl.obl_train.conventions.h_group import program as h_group_program
from obl.obl_train.conventions.h_group.contract import (
    ActionKind,
    CanonicalTransition,
    HSMEvaluationFailureCategory,
    HSMEvaluationPhase,
    HSMInvariantDefect,
    MAX_ACTIONS,
    NUM_IDENTITIES,
    empty_hsm_result,
)
from obl.obl_train.conventions.h_group.pipeline import (
    HSMExecutionPhase,
    HSMExecutionStage,
    HSMStageEvent,
    HSMStageExecutor,
)
from obl.obl_train.conventions.h_group.profile_instrumentation import (
    InstrumentedArchiveReplaySpine,
)
from obl.obl_train.conventions.h_group.outcomes import (
    selected_action_outcome,
    structural_preflight_failure_outcome,
)
from obl.obl_train.conventions.h_group.program import CompiledProgramInvariantDefect

_SUPPORTED_TOPOLOGY_ACTION_COUNTS = ((2, 21), (3, 31), (4, 39), (5, 49))


def _called_function_names(function: Any) -> set[str]:
    """Return direct function names called by one Python function."""

    tree = ast.parse(inspect.getsource(function))
    return {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }


def _called_names(nodes: list[ast.stmt]) -> set[str]:
    """Return direct function names called beneath AST statements."""

    return {
        node.func.id
        for statement in nodes
        for node in ast.walk(statement)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }


def _standard_deck_order() -> list[tuple[int, int]]:
    deck: list[tuple[int, int]] = []
    for color in range(5):
        for rank, copies in enumerate((3, 2, 2, 2, 1)):
            deck.extend([(color, rank)] * copies)
    return deck


def _force_general_capacity_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the public operation retain its complete topology history bounds."""

    generated_manifest = h_group_manifests.generate_capacity_manifest

    def generate_general_manifest(num_players: int, **kwargs: Any) -> Any:
        kwargs.pop("target_boundary", None)
        kwargs.pop("evidence_boundary", None)
        return generated_manifest(num_players, **kwargs)

    monkeypatch.setattr(
        h_group_manifests,
        "generate_capacity_manifest",
        generate_general_manifest,
    )


class _RecordingStageExecutor:
    """Return prepared outputs while recording complete stage calls."""

    def __init__(self, *outputs: Any) -> None:
        self.calls: list[tuple[HSMExecutionStage, Any, tuple[Any, ...], Any]] = []
        self._outputs = iter(outputs)

    @property
    def stages(self) -> list[HSMExecutionStage]:
        """Return stages in execution order."""

        return [stage for stage, _, _, _ in self.calls]

    def execute(
        self,
        stage: HSMExecutionStage,
        operation: Any,
        *arguments: Any,
        capacity_manifest: Any = None,
    ) -> Any:
        """Record one stage call and return its prepared output."""

        self.calls.append((stage, operation, arguments, capacity_manifest))
        return next(self._outputs)


class _MalformedChronologicalExecutor:
    """Reject chronological output after recording the public request."""

    def __init__(self) -> None:
        self.stages: list[HSMExecutionStage] = []
        self.request = None
        self.capacity_manifest = None

    def execute(self, stage, operation, *arguments, capacity_manifest):
        """Return one malformed chronological stage result."""

        del operation
        self.capacity_manifest = capacity_manifest
        self.stages.append(stage)
        if stage is HSMExecutionStage.OBSERVER_REPLAY_PROJECTION:
            self.request = arguments[1]
            return object()
        return (
            object(),
            jnp.asarray(
                int(CompiledProgramInvariantDefect.MALFORMED_COMPILED_STRUCTURE),
                dtype=jnp.uint8,
            ),
        )


class _BoundaryZeroGeneralStageExecutor(HSMStageExecutor):
    """Run Boundary-0 requests through the retained general stage operations."""

    def execute(
        self,
        stage: HSMExecutionStage,
        operation: Any,
        *arguments: Any,
        capacity_manifest: Any,
    ) -> Any:
        """Substitute the general operation while retaining the public pipeline."""

        general_operation = {
            pipeline_module._compile_boundary_zero_chronological_knowledge: (
                pipeline_module._compile_chronological_knowledge
            ),
            pipeline_module._compile_boundary_zero_semantics: (
                pipeline_module._compile_multi_root_semantics
            ),
            pipeline_module._solve_and_project_boundary_zero_full_diagnostic: (
                pipeline_module._solve_and_project_full_diagnostic
            ),
            pipeline_module._solve_and_project_boundary_zero_selected_action: (
                pipeline_module._solve_and_project_selected_action
            ),
        }.get(operation, operation)
        return super().execute(
            stage,
            general_operation,
            *arguments,
            capacity_manifest=capacity_manifest,
        )


def _boundary_zero_archive(
    executor: Any,
    *,
    generation_id: int,
    num_players: int = 2,
):
    """Build a standard archive with one supplied executor."""

    implementation = h_group.ArchiveReplaySpine(stage_executor=executor)
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(generation_id, dtype=jnp.uint32),
        boundary_zero_game=h_group.boundary_zero_from_deck_order(
            _standard_deck_order(),
            num_players=num_players,
        ),
    )
    return implementation, archive


def _record_play_transition(implementation: Any, archive: Any) -> Any:
    """Record the acting player's oldest card through the public archive seam."""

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


def test_capacity_manifest_specializes_nonzero_short_history_coordinates() -> None:
    """A short Hindsight request owns target- and evidence-relevant bounds."""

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
    assert specialized.topology.max_boundaries == 3
    assert specialized.compiler.table_rows[
        h_group_manifests.ProgramTable.SOURCES
    ] < general.compiler.table_rows[h_group_manifests.ProgramTable.SOURCES]
    assert specialized.manifest_id != general.manifest_id


@pytest.mark.parametrize(
    "output_mode",
    (h_group.FullDiagnosticMode(), h_group.SelectedActionMode()),
    ids=("full-diagnostic", "selected-action"),
)
def test_public_operation_automatically_selects_nonzero_short_history(
    output_mode: h_group.FullDiagnosticMode | h_group.SelectedActionMode,
) -> None:
    """Both public output modes stage one internally selected short-history class."""

    outcome = object()
    executor = _RecordingStageExecutor(
        object(),
        (object(), jnp.asarray(0, dtype=jnp.uint8)),
        (object(), jnp.asarray(0, dtype=jnp.uint8)),
        outcome,
    )
    implementation, archive = _boundary_zero_archive(executor, generation_id=179)
    archive = _record_play_transition(implementation, archive)
    arguments = {
        "target_boundary": jnp.asarray(1, dtype=jnp.int16),
        "evidence_boundary": jnp.asarray(1, dtype=jnp.int16),
        "perspective_player": jnp.asarray(1, dtype=jnp.int8),
        "action_count": jnp.asarray(21, dtype=jnp.int8),
        "noop_action_id": jnp.asarray(20, dtype=jnp.int8),
        "legal_action_mask": jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        "semantic_profile": h_group.semantic_profile_from_config({}),
        "output_mode": output_mode,
    }
    if isinstance(output_mode, h_group.SelectedActionMode):
        arguments["selected_action_id"] = jnp.asarray(0, dtype=jnp.int8)

    result = h_group.evaluate_hsm(implementation, archive, **arguments)

    assert result is outcome
    assert [call[1] for call in executor.calls] == [
        pipeline_module._project_observer_replay,
        pipeline_module._compile_chronological_knowledge,
        pipeline_module._compile_multi_root_semantics,
        (
            pipeline_module._solve_and_project_full_diagnostic
            if isinstance(output_mode, h_group.FullDiagnosticMode)
            else pipeline_module._solve_and_project_selected_action
        ),
    ]
    manifests = [call[3] for call in executor.calls]
    assert all(manifest.history.target_bound == 1 for manifest in manifests)
    assert all(manifest.history.evidence_bound == 1 for manifest in manifests)
    assert all(manifest.topology.max_transitions == 1 for manifest in manifests)


def test_boundary_zero_compiler_uses_static_current_boundary_builders() -> None:
    """Boundary 0 omits capacity-wide history builders from its static branch."""

    calls = _called_function_names(compiler_module._compile_guarded_program)

    assert "_compile_boundary_zero_knowledge_frames" in calls
    assert "_compile_boundary_zero_copy_cardinalities" in calls


def test_short_history_compiler_omits_maximum_history_iteration_axes() -> None:
    """Static short paths expose bounded history structures and loop inputs."""

    manifest = h_group_manifests.generate_capacity_manifest(
        2,
        output_mode=h_group_manifests.OutputMode.FULL_DIAGNOSTIC,
        target_boundary=1,
        evidence_boundary=2,
    )
    general = h_group_manifests.generate_capacity_manifest(
        2,
        output_mode=h_group_manifests.OutputMode.FULL_DIAGNOSTIC,
    )
    chronological = ast.parse(
        inspect.getsource(compiler_module._compile_guarded_program)
    )
    semantics = ast.parse(
        inspect.getsource(compiler_module._compile_multi_root_semantics)
    )
    mistaken = ast.parse(
        inspect.getsource(compiler_module._resolve_mistaken_actions)
    )
    chronological_names = {
        node.id for node in ast.walk(chronological) if isinstance(node, ast.Name)
    }
    semantic_names = {
        node.id for node in ast.walk(semantics) if isinstance(node, ast.Name)
    }
    mistaken_names = {
        node.id for node in ast.walk(mistaken) if isinstance(node, ast.Name)
    }

    assert manifest.topology.max_transitions == 2
    assert manifest.topology.max_boundaries == 3
    assert manifest.history.target_bound + 1 == 2
    assert (
        manifest.compiler.table_rows[h_group_manifests.ProgramTable.SOURCES]
        < general.compiler.table_rows[h_group_manifests.ProgramTable.SOURCES]
    )
    assert "MAX_BOUNDARIES" not in chronological_names
    assert "transition_work_count" in chronological_names
    assert "MAX_BOUNDARIES" not in semantic_names
    assert "source_transition_count" in semantic_names
    assert "iteration_bound" in mistaken_names


def test_boundary_zero_static_builders_emit_only_current_rows() -> None:
    """Boundary-0 builders retain fixed tables without padded valid history."""

    manifest = h_group_manifests.generate_capacity_manifest(
        2,
        output_mode=h_group_manifests.OutputMode.SELECTED_ACTION,
    )
    program = h_group_program.empty_constraint_program(manifest)
    frames = compiler_module._compile_boundary_zero_knowledge_frames(
        program,
        manifest,
    )
    implementation, archive = _boundary_zero_archive(
        _RecordingStageExecutor(),
        generation_id=178,
    )
    request = h_group.HSMEvaluationRequest(
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    projection = archive_module.project_observer_replay(archive, request)
    cardinalities = compiler_module._compile_boundary_zero_copy_cardinalities(
        program,
        projection,
        request,
    )

    assert int(frames.count) == 2 * compiler_module._FRAME_KIND_COUNT
    assert int(jnp.sum(frames.valid)) == int(frames.count)
    assert not bool(jnp.any(frames.valid[int(frames.count) :]))
    assert int(cardinalities.count) == NUM_IDENTITIES
    assert int(jnp.sum(cardinalities.valid)) == NUM_IDENTITIES
    assert not bool(jnp.any(cardinalities.valid[NUM_IDENTITIES:]))


def test_boundary_zero_projection_statically_omits_mistaken_action_resolution() -> None:
    """Boundary 0 excludes the Mistaken Action loop with a Python-static branch."""

    tree = ast.parse(inspect.getsource(compiler_module._project_compiled_knowledge))
    boundary_branch = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "boundary_zero"
    )

    assert "_resolve_mistaken_actions" not in _called_names(boundary_branch.body)
    assert "_resolve_mistaken_actions" in _called_names(boundary_branch.orelse)


def test_each_shared_stage_is_lowered_compiled_dispatched_and_synchronized() -> None:
    """Every canonical stage owns one complete executable lifecycle."""

    events: list[HSMStageEvent] = []
    executor = HSMStageExecutor(observer=events.append)
    value = jnp.asarray(0, dtype=jnp.int32)
    manifest = h_group_manifests.generate_capacity_manifest(2)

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


@pytest.mark.parametrize(
    ("num_players", "action_count"),
    _SUPPORTED_TOPOLOGY_ACTION_COUNTS,
)
def test_public_full_diagnostic_passes_complete_data_through_four_stages(
    num_players: int,
    action_count: int,
) -> None:
    """The public operation owns the one canonical four-stage composition."""

    projection = object()
    chronological = object()
    multi_root = object()
    outcome = object()

    executor = _RecordingStageExecutor(
        projection,
        (chronological, jnp.asarray(0, dtype=jnp.uint8)),
        (multi_root, jnp.asarray(0, dtype=jnp.uint8)),
        outcome,
    )
    implementation, archive = _boundary_zero_archive(
        executor,
        generation_id=175,
        num_players=num_players,
    )

    result = h_group.evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(action_count, dtype=jnp.int8),
        noop_action_id=jnp.asarray(action_count - 1, dtype=jnp.int8),
        legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
        output_mode=h_group.FullDiagnosticMode(),
    )

    assert result is outcome
    assert [call[0] for call in executor.calls] == list(HSMExecutionStage)
    assert [call[1] for call in executor.calls] == [
        pipeline_module._project_observer_replay,
        pipeline_module._compile_boundary_zero_chronological_knowledge,
        pipeline_module._compile_boundary_zero_semantics,
        pipeline_module._solve_and_project_boundary_zero_full_diagnostic,
    ]
    request = executor.calls[0][2][1]
    assert executor.calls[0][2] == (archive, request)
    assert executor.calls[1][2] == (projection, request)
    assert executor.calls[2][2] == (projection, chronological, request)
    assert executor.calls[3][2] == (
        projection,
        request,
        chronological,
        multi_root,
    )
    manifests = [call[3] for call in executor.calls]
    expected = h_group_manifests.generate_capacity_manifest(
        num_players,
        output_mode=h_group_manifests.OutputMode.FULL_DIAGNOSTIC,
        target_boundary=0,
        evidence_boundary=0,
    )
    assert all(manifest == expected for manifest in manifests)
    program = h_group_program.empty_constraint_program(manifests[0])
    assert program.knowledge_queries.valid.shape == (
        expected.compiler.table_rows[h_group_manifests.ProgramTable.KNOWLEDGE_QUERIES],
    )
    general = h_group_manifests.generate_capacity_manifest(
        num_players,
        output_mode=h_group_manifests.OutputMode.FULL_DIAGNOSTIC,
    )
    assert program.knowledge_queries.valid.shape[0] < general.compiler.table_rows[
        h_group_manifests.ProgramTable.KNOWLEDGE_QUERIES
    ]


@pytest.mark.parametrize(
    ("num_players", "action_count"),
    _SUPPORTED_TOPOLOGY_ACTION_COUNTS,
)
def test_public_selected_action_uses_the_shared_stage_executor(
    monkeypatch: pytest.MonkeyPatch,
    num_players: int,
    action_count: int,
) -> None:
    """The public selected-action operation has no monolithic semantic route."""

    outcome = object()

    def reject_monolithic_projection(*args, **kwargs):
        del args, kwargs
        raise AssertionError("obsolete monolithic selected-action route was used")

    executor = _RecordingStageExecutor(
        object(),
        (object(), jnp.asarray(0, dtype=jnp.uint8)),
        (object(), jnp.asarray(0, dtype=jnp.uint8)),
        outcome,
    )
    implementation, archive = _boundary_zero_archive(
        executor,
        generation_id=176,
        num_players=num_players,
    )
    monkeypatch.setattr(
        archive_module,
        "project_observer_replay",
        reject_monolithic_projection,
    )

    result = h_group.evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(action_count, dtype=jnp.int8),
        noop_action_id=jnp.asarray(action_count - 1, dtype=jnp.int8),
        legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
        output_mode=h_group.SelectedActionMode(),
        selected_action_id=jnp.asarray(5, dtype=jnp.int8),
    )

    assert result is outcome
    assert executor.stages == list(HSMExecutionStage)
    assert [call[1] for call in executor.calls] == [
        pipeline_module._project_observer_replay,
        pipeline_module._compile_boundary_zero_chronological_knowledge,
        pipeline_module._compile_boundary_zero_semantics,
        pipeline_module._solve_and_project_boundary_zero_selected_action,
    ]
    expected = h_group_manifests.generate_capacity_manifest(
        num_players,
        output_mode=h_group_manifests.OutputMode.SELECTED_ACTION,
        target_boundary=0,
        evidence_boundary=0,
    )
    assert all(call[3] == expected for call in executor.calls)


def test_compiled_selected_action_dispatches_the_shared_host_stages() -> None:
    """Compiled training reaches staged HSM evaluation without a monolith."""

    profile = h_group.semantic_profile_from_config({})
    request = h_group.HSMEvaluationRequest(
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=profile,
    )
    selected_action_id = jnp.asarray(5, dtype=jnp.int8)
    result = empty_hsm_result(
        generation_id=jnp.asarray(176, dtype=jnp.uint32),
        request=request,
    )
    result = result.replace(
        action_classification=result.action_classification.replace(
            available=jnp.asarray(True, dtype=jnp.bool_),
        ),
        solver_diagnostics=result.solver_diagnostics.replace(
            retained_interpretation_count=jnp.asarray(1, dtype=jnp.int32),
        ),
    )
    selected_outcome = selected_action_outcome(
        result,
        request,
        selected_action_id,
    )

    executor = _RecordingStageExecutor(
        object(),
        (object(), jnp.asarray(0, dtype=jnp.uint8)),
        (object(), jnp.asarray(0, dtype=jnp.uint8)),
        selected_outcome,
    )
    implementation, archive = _boundary_zero_archive(executor, generation_id=176)

    outcome = jax.jit(
        lambda current_archive: implementation.evaluate_hsm(
            current_archive,
            request,
            output_mode=h_group.SelectedActionMode(),
            selected_action_id=selected_action_id,
        )
    )(archive)

    assert bool(outcome.success_valid)
    assert int(outcome.success.selected_action_id) == 5
    assert executor.stages == list(HSMExecutionStage)


@pytest.mark.jax
@pytest.mark.parametrize(
    ("num_players", "action_count"),
    _SUPPORTED_TOPOLOGY_ACTION_COUNTS,
)
@pytest.mark.parametrize(
    "output_mode",
    (h_group.FullDiagnosticMode(), h_group.SelectedActionMode()),
    ids=("full-diagnostic", "selected-action"),
)
def test_owner_boundary_zero_specialization_matches_general_public_outcome(
    num_players: int,
    action_count: int,
    output_mode: h_group.FullDiagnosticMode | h_group.SelectedActionMode,
) -> None:
    """Specialized and general Boundary-0 paths publish identical outcomes.

    This owner-run scenario executes the real canonical HSM and is deliberately
    excluded from fast implementation validation.
    """

    specialized = h_group.ArchiveReplaySpine(stage_executor=HSMStageExecutor())
    general = h_group.ArchiveReplaySpine(
        stage_executor=_BoundaryZeroGeneralStageExecutor()
    )
    archive = h_group.initialize_archive(
        specialized,
        generation_id=jnp.asarray(178, dtype=jnp.uint32),
        boundary_zero_game=h_group.boundary_zero_from_deck_order(
            _standard_deck_order(),
            num_players=num_players,
        ),
    )
    arguments = {
        "target_boundary": jnp.asarray(0, dtype=jnp.int16),
        "evidence_boundary": jnp.asarray(0, dtype=jnp.int16),
        "perspective_player": jnp.asarray(0, dtype=jnp.int8),
        "action_count": jnp.asarray(action_count, dtype=jnp.int8),
        "noop_action_id": jnp.asarray(action_count - 1, dtype=jnp.int8),
        "legal_action_mask": jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        "semantic_profile": h_group.semantic_profile_from_config({}),
        "output_mode": output_mode,
    }
    if isinstance(output_mode, h_group.SelectedActionMode):
        arguments["selected_action_id"] = jnp.asarray(0, dtype=jnp.int8)

    specialized_outcome = h_group.evaluate_hsm(specialized, archive, **arguments)
    general_outcome = h_group.evaluate_hsm(general, archive, **arguments)

    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, specialized_outcome, general_outcome)
    )


@pytest.mark.jax
@pytest.mark.parametrize(
    ("target_boundary", "evidence_boundary"),
    ((1, 1), (1, 2)),
    ids=("historical", "hindsight"),
)
@pytest.mark.parametrize(
    "output_mode",
    (h_group.FullDiagnosticMode(), h_group.SelectedActionMode()),
    ids=("full-diagnostic", "selected-action"),
)
def test_owner_nonzero_short_history_matches_general_public_outcome(
    monkeypatch: pytest.MonkeyPatch,
    target_boundary: int,
    evidence_boundary: int,
    output_mode: h_group.FullDiagnosticMode | h_group.SelectedActionMode,
) -> None:
    """Nonzero short-history classes preserve the complete public success payload.

    This owner-run scenario executes the real canonical HSM and is deliberately
    excluded from fast implementation validation.
    """

    implementation = h_group.ArchiveReplaySpine(stage_executor=HSMStageExecutor())
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(179, dtype=jnp.uint32),
        boundary_zero_game=h_group.boundary_zero_from_deck_order(
            _standard_deck_order(),
            num_players=2,
        ),
    )
    archive = _record_play_transition(implementation, archive)
    archive = _record_play_transition(implementation, archive)
    arguments = {
        "target_boundary": jnp.asarray(target_boundary, dtype=jnp.int16),
        "evidence_boundary": jnp.asarray(evidence_boundary, dtype=jnp.int16),
        "perspective_player": jnp.asarray(1, dtype=jnp.int8),
        "action_count": jnp.asarray(21, dtype=jnp.int8),
        "noop_action_id": jnp.asarray(20, dtype=jnp.int8),
        "legal_action_mask": jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        "semantic_profile": h_group.semantic_profile_from_config({}),
        "output_mode": output_mode,
    }
    if isinstance(output_mode, h_group.SelectedActionMode):
        arguments["selected_action_id"] = jnp.asarray(0, dtype=jnp.int8)

    specialized_outcome = h_group.evaluate_hsm(implementation, archive, **arguments)
    _force_general_capacity_manifest(monkeypatch)
    general_outcome = h_group.evaluate_hsm(implementation, archive, **arguments)

    assert bool(specialized_outcome.success_valid)
    assert bool(general_outcome.success_valid)
    assert jax.tree_util.tree_all(
        jax.tree.map(
            jnp.array_equal,
            specialized_outcome.success,
            general_outcome.success,
        )
    )


@pytest.mark.jax
def test_owner_exact_knowledge_reuse_preserves_hindsight_public_modes() -> None:
    """Cached hindsight preserves public full/selected semantics.

    This owner-run scenario covers a historical actor distinct from the outer
    observer and is deliberately excluded from fast implementation validation.
    """

    implementation = h_group.ArchiveReplaySpine(stage_executor=HSMStageExecutor())
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(180, dtype=jnp.uint32),
        boundary_zero_game=h_group.boundary_zero_from_deck_order(
            _standard_deck_order(),
            num_players=2,
        ),
    )
    archive = _record_play_transition(implementation, archive)
    archive = _record_play_transition(implementation, archive)
    selected_action_id = jnp.asarray(0, dtype=jnp.int8)
    arguments = {
        "target_boundary": jnp.asarray(1, dtype=jnp.int16),
        "evidence_boundary": jnp.asarray(2, dtype=jnp.int16),
        "perspective_player": jnp.asarray(1, dtype=jnp.int8),
        "action_count": jnp.asarray(21, dtype=jnp.int8),
        "noop_action_id": jnp.asarray(20, dtype=jnp.int8),
        "legal_action_mask": jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        "semantic_profile": h_group.semantic_profile_from_config({}),
    }

    full = h_group.evaluate_hsm(
        implementation,
        archive,
        output_mode=h_group.FullDiagnosticMode(),
        **arguments,
    )
    selected = h_group.evaluate_hsm(
        implementation,
        archive,
        output_mode=h_group.SelectedActionMode(),
        selected_action_id=selected_action_id,
        **arguments,
    )

    assert bool(full.success_valid)
    assert bool(selected.success_valid)
    classification = full.success.result.action_classification
    assert bool(selected.success.final_follow) == bool(
        classification.final_follow_mask[selected_action_id]
    )
    assert bool(selected.success.final_violation) == bool(
        classification.final_violation_mask[selected_action_id]
    )
    diagnostics = full.success.result.solver_diagnostics
    assert int(diagnostics.knowledge_frame_cache_hit_count) > 0
    assert int(diagnostics.knowledge_frame_solve_request_count) == (
        int(diagnostics.knowledge_frame_cache_hit_count)
        + int(diagnostics.knowledge_frame_cache_miss_count)
    )


@pytest.mark.jax
def test_owner_copy_exhaustion_preserves_public_failure_and_private_core() -> None:
    """Copy contradiction publishes the same privacy-safe failure in both modes.

    This owner-run scenario executes the real canonical HSM and is deliberately
    excluded from fast implementation validation.
    """

    implementation = h_group.ArchiveReplaySpine(stage_executor=HSMStageExecutor())
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(182, dtype=jnp.uint32),
        boundary_zero_game=h_group.boundary_zero_from_deck_order(
            _standard_deck_order(),
            num_players=2,
        ),
    )
    visible_cards = archive.hand_card_ids[0, 1, :2]
    # Bypass archive admission deliberately: two visible cards with a one-copy
    # identity isolate downstream copy-feasibility failure publication.
    contradictory_archive = archive.replace(
        card_identity=archive.card_identity.at[visible_cards].set(
            jnp.asarray(4, dtype=jnp.int8)
        )
    )
    arguments = {
        "target_boundary": jnp.asarray(0, dtype=jnp.int16),
        "evidence_boundary": jnp.asarray(0, dtype=jnp.int16),
        "perspective_player": jnp.asarray(0, dtype=jnp.int8),
        "action_count": jnp.asarray(21, dtype=jnp.int8),
        "noop_action_id": jnp.asarray(20, dtype=jnp.int8),
        "legal_action_mask": jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        "semantic_profile": h_group.semantic_profile_from_config({}),
    }

    full = h_group.evaluate_hsm(
        implementation,
        contradictory_archive,
        output_mode=h_group.FullDiagnosticMode(),
        **arguments,
    )
    selected = h_group.evaluate_hsm(
        implementation,
        contradictory_archive,
        output_mode=h_group.SelectedActionMode(),
        selected_action_id=jnp.asarray(0, dtype=jnp.int8),
        **arguments,
    )

    for outcome in (full, selected):
        assert not bool(outcome.success_valid)
        assert bool(outcome.failure_valid)
        assert int(outcome.failure.category) == int(
            HSMEvaluationFailureCategory.SEMANTIC_PROGRAM_UNSATISFIABLE
        )
        assert int(outcome.failure.phase) == int(HSMEvaluationPhase.EXACT_SOLVING)
        assert not hasattr(outcome.failure.unsatisfiable_core, "identity")
        assert not hasattr(outcome.failure.unsatisfiable_core, "identity_mask")
    assert jax.tree_util.tree_all(
        jax.tree.map(
            jnp.array_equal,
            full.failure.unsatisfiable_core,
            selected.failure.unsatisfiable_core,
        )
    )


@pytest.mark.parametrize(
    "output_mode",
    (h_group.FullDiagnosticMode(), h_group.SelectedActionMode()),
    ids=("full-diagnostic", "selected-action"),
)
def test_nonzero_short_history_matches_general_typed_stage_failure(
    monkeypatch: pytest.MonkeyPatch,
    output_mode: h_group.FullDiagnosticMode | h_group.SelectedActionMode,
) -> None:
    """Specialized and general capacities preserve typed failure provenance."""

    specialized_executor = _MalformedChronologicalExecutor()
    specialized, archive = _boundary_zero_archive(
        specialized_executor,
        generation_id=179,
    )
    archive = _record_play_transition(specialized, archive)
    general_executor = _MalformedChronologicalExecutor()
    general = h_group.ArchiveReplaySpine(stage_executor=general_executor)
    arguments = {
        "target_boundary": jnp.asarray(1, dtype=jnp.int16),
        "evidence_boundary": jnp.asarray(1, dtype=jnp.int16),
        "perspective_player": jnp.asarray(1, dtype=jnp.int8),
        "action_count": jnp.asarray(21, dtype=jnp.int8),
        "noop_action_id": jnp.asarray(20, dtype=jnp.int8),
        "legal_action_mask": jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        "semantic_profile": h_group.semantic_profile_from_config({}),
        "output_mode": output_mode,
    }
    if isinstance(output_mode, h_group.SelectedActionMode):
        arguments["selected_action_id"] = jnp.asarray(0, dtype=jnp.int8)

    specialized_outcome = h_group.evaluate_hsm(specialized, archive, **arguments)
    _force_general_capacity_manifest(monkeypatch)
    general_outcome = h_group.evaluate_hsm(general, archive, **arguments)
    specialized_failure = specialized_outcome.failure
    general_failure = general_outcome.failure
    digest_padding = jnp.zeros_like(specialized_failure.capacity_manifest_id)

    assert bool(specialized_outcome.failure_valid)
    assert bool(general_outcome.failure_valid)
    assert not jnp.array_equal(
        specialized_failure.capacity_manifest_id,
        general_failure.capacity_manifest_id,
    )
    assert jax.tree_util.tree_all(
        jax.tree.map(
            jnp.array_equal,
            specialized_failure.replace(capacity_manifest_id=digest_padding),
            general_failure.replace(capacity_manifest_id=digest_padding),
        )
    )


def test_profiler_instruments_the_shared_backend_without_semantic_composition() -> None:
    """Profiling cannot own an alternate implementation of HSM meaning."""

    assert "evaluate_hsm" not in InstrumentedArchiveReplaySpine.__dict__


def test_profiler_reports_short_history_work_from_shared_stage_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Work counters observe retained roots and Sources instead of capacities."""

    outputs: list[Any] = []

    def execute(self, stage, operation, *arguments, capacity_manifest):
        del operation, arguments
        if not outputs:
            program = h_group_program.empty_constraint_program(capacity_manifest)
            program = program.replace(
                sources=program.sources.replace(
                    count=jnp.asarray(1, dtype=jnp.int32),
                )
            )
            roots = SimpleNamespace(
                valid=jnp.asarray((True, True), dtype=jnp.bool_),
                accepted_action_id=jnp.asarray((0, -1), dtype=jnp.int8),
            )
            outputs.extend(
                (
                    object(),
                    (object(), jnp.asarray(0, dtype=jnp.uint8)),
                    (
                        SimpleNamespace(program=program, roots=roots),
                        jnp.asarray(0, dtype=jnp.uint8),
                    ),
                    SimpleNamespace(success_valid=jnp.asarray(False)),
                )
            )
        output = outputs.pop(0)
        self._result_observer(stage, output)
        return output

    monkeypatch.setattr(HSMStageExecutor, "execute", execute)
    implementation = InstrumentedArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(179, dtype=jnp.uint32),
        boundary_zero_game=h_group.boundary_zero_from_deck_order(
            _standard_deck_order(),
            num_players=2,
        ),
    )
    archive = _record_play_transition(implementation, archive)

    h_group.evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(1, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
        output_mode=h_group.FullDiagnosticMode(),
    )
    work = implementation.work_measurements

    assert work.history_roots is not None
    assert work.history_roots.value == 1
    assert work.convention_sources is not None
    assert work.convention_sources.value == 1
    assert work.mistaken_action_pass_bound is not None
    assert work.mistaken_action_pass_bound.value == 1


def test_invalid_stage_output_returns_only_the_canonical_structural_failure() -> None:
    """A malformed intermediate cannot reach solving or publish partial meaning."""

    executor = _MalformedChronologicalExecutor()
    implementation, archive = _boundary_zero_archive(executor, generation_id=175)

    outcome = h_group.evaluate_hsm(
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

    assert executor.stages == [
        HSMExecutionStage.OBSERVER_REPLAY_PROJECTION,
        HSMExecutionStage.CHRONOLOGICAL_KNOWLEDGE_COMPILATION,
    ]
    assert not bool(outcome.success_valid)
    assert bool(outcome.failure_valid)
    assert int(outcome.failure.invariant_failure.primary_defect) == int(
        HSMInvariantDefect.MALFORMED_COMPILED_STRUCTURE
    )
    assert int(outcome.success.diagnoses.count) == 0
    expected = structural_preflight_failure_outcome(
        generation_id=archive.generation_id,
        request=executor.request,
        output_mode=h_group.FullDiagnosticMode(),
        selected_action_id=None,
        defect=jnp.asarray(
            int(HSMInvariantDefect.MALFORMED_COMPILED_STRUCTURE),
            dtype=jnp.uint8,
        ),
        topology_id=archive.num_players,
        capacity_manifest=h_group_manifests.generate_capacity_manifest(
            2,
            output_mode=h_group_manifests.OutputMode.FULL_DIAGNOSTIC,
            target_boundary=0,
            evidence_boundary=0,
        ),
    )
    actual_leaves = jax.tree_util.tree_leaves(outcome)
    expected_leaves = jax.tree_util.tree_leaves(expected)
    assert len(actual_leaves) == len(expected_leaves)
    assert all(
        bool(jnp.array_equal(actual, canonical))
        for actual, canonical in zip(actual_leaves, expected_leaves, strict=True)
    )


def test_nonzero_short_history_failure_keeps_specialized_capacity_identity() -> None:
    """A typed stage failure names the exact automatic history class."""

    executor = _MalformedChronologicalExecutor()
    implementation, archive = _boundary_zero_archive(executor, generation_id=179)
    archive = _record_play_transition(implementation, archive)

    outcome = h_group.evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(1, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
        output_mode=h_group.FullDiagnosticMode(),
    )

    assert bool(outcome.failure_valid)
    assert executor.capacity_manifest.history.target_bound == 1
    assert executor.capacity_manifest.history.evidence_bound == 1
    expected_digest = bytes.fromhex(
        executor.capacity_manifest.manifest_id.rsplit(":", 1)[-1]
    )
    assert bytes(outcome.failure.capacity_manifest_id.tolist()) == expected_digest
    assert int(outcome.success.diagnoses.count) == 0


def test_public_output_modes_share_typed_stage_failure_provenance() -> None:
    """Both output modes publish the same typed stage-failure provenance."""

    full_executor = _MalformedChronologicalExecutor()
    selected_executor = _MalformedChronologicalExecutor()
    full_implementation, archive = _boundary_zero_archive(
        full_executor,
        generation_id=176,
    )
    selected_implementation = h_group.ArchiveReplaySpine(
        stage_executor=selected_executor
    )
    selected_action_id = jnp.asarray(5, dtype=jnp.int8)
    arguments = {
        "target_boundary": jnp.asarray(0, dtype=jnp.int16),
        "evidence_boundary": jnp.asarray(0, dtype=jnp.int16),
        "perspective_player": jnp.asarray(0, dtype=jnp.int8),
        "action_count": jnp.asarray(21, dtype=jnp.int8),
        "noop_action_id": jnp.asarray(20, dtype=jnp.int8),
        "legal_action_mask": jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        "semantic_profile": h_group.semantic_profile_from_config({}),
    }

    full = h_group.evaluate_hsm(
        full_implementation,
        archive,
        **arguments,
        output_mode=h_group.FullDiagnosticMode(),
    )
    selected = h_group.evaluate_hsm(
        selected_implementation,
        archive,
        **arguments,
        output_mode=h_group.SelectedActionMode(),
        selected_action_id=selected_action_id,
    )

    expected_stages = [
        HSMExecutionStage.OBSERVER_REPLAY_PROJECTION,
        HSMExecutionStage.CHRONOLOGICAL_KNOWLEDGE_COMPILATION,
    ]
    assert full_executor.stages == expected_stages
    assert selected_executor.stages == expected_stages
    assert isinstance(selected, h_group.HSMSelectedActionOutcome)
    assert not bool(full.success_valid)
    assert bool(full.failure_valid)
    assert not bool(selected.success_valid)
    assert bool(selected.failure_valid)
    assert int(selected.failure.invariant_failure.primary_defect) == int(
        HSMInvariantDefect.MALFORMED_COMPILED_STRUCTURE
    )
    assert not bool(selected.success.final_follow)
    assert not bool(selected.success.final_violation)
    assert {field.name for field in fields(type(selected.success))}.isdisjoint(
        {"diagnoses", "consensus", "result"}
    )
    # Capacity manifests are output-mode-specific; all other typed failure and
    # provenance fields must remain identical across the two public schemas.
    assert not jnp.array_equal(
        full.failure.capacity_manifest_id,
        selected.failure.capacity_manifest_id,
    )
    for failure_field in fields(type(full.failure)):
        if failure_field.name == "capacity_manifest_id":
            continue
        full_value = getattr(full.failure, failure_field.name)
        selected_value = getattr(selected.failure, failure_field.name)
        assert jax.tree_util.tree_all(
            jax.tree.map(jnp.array_equal, full_value, selected_value)
        )
