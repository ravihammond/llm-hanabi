"""Shared four-stage HSM execution behavior."""

from __future__ import annotations

from dataclasses import fields

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group import archive as archive_module
from obl.obl_train.conventions.h_group.contract import (
    MAX_ACTIONS,
    HSMInvariantDefect,
    empty_hsm_result,
)
from obl.obl_train.conventions.h_group.pipeline import (
    HSMExecutionPhase,
    HSMExecutionStage,
    HSMStageEvent,
    HSMStageExecutor,
    evaluate_hsm_staged,
)
from obl.obl_train.conventions.h_group.profile_instrumentation import (
    InstrumentedArchiveReplaySpine,
)
from obl.obl_train.conventions.h_group.outcomes import (
    selected_action_outcome,
    structural_preflight_failure_outcome,
)
from obl.obl_train.conventions.h_group.program import CompiledProgramInvariantDefect


def _standard_deck_order() -> list[tuple[int, int]]:
    deck: list[tuple[int, int]] = []
    for color in range(5):
        for rank, copies in enumerate((3, 2, 2, 2, 1)):
            deck.extend([(color, rank)] * copies)
    return deck


def test_each_shared_stage_is_lowered_compiled_dispatched_and_synchronized() -> None:
    """Every canonical stage owns one complete executable lifecycle."""

    events: list[HSMStageEvent] = []
    executor = HSMStageExecutor(observer=events.append)
    value = jnp.asarray(0, dtype=jnp.int32)

    for stage in HSMExecutionStage:
        value = executor.execute(stage, lambda current: current + 1, value)

    assert int(value) == 4
    assert events == [
        HSMStageEvent(stage=stage, phase=phase)
        for stage in HSMExecutionStage
        for phase in HSMExecutionPhase
    ]


def test_public_full_diagnostic_passes_complete_data_through_four_stages() -> None:
    """The public operation owns the one canonical four-stage composition."""

    projection = object()
    chronological = object()
    multi_root = object()
    outcome = object()

    class _RecordingExecutor:
        def __init__(self) -> None:
            self.calls = []
            self.outputs = iter(
                (
                    projection,
                    (chronological, jnp.asarray(0, dtype=jnp.uint8)),
                    (multi_root, jnp.asarray(0, dtype=jnp.uint8)),
                    outcome,
                )
            )

        def execute(self, stage, operation, *arguments):
            self.calls.append((stage, operation, arguments))
            return next(self.outputs)

    executor = _RecordingExecutor()
    implementation = h_group.ArchiveReplaySpine(stage_executor=executor)
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(175, dtype=jnp.uint32),
        boundary_zero_game=h_group.boundary_zero_from_deck_order(
            _standard_deck_order(),
            num_players=2,
        ),
    )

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


def test_selected_action_passes_complete_data_through_four_shared_stages() -> None:
    """Selected-action output uses the canonical staged HSM composition."""

    projection = object()
    chronological = object()
    multi_root = object()
    outcome = object()
    selected_action_id = jnp.asarray(5, dtype=jnp.int8)

    class _RecordingExecutor:
        def __init__(self) -> None:
            self.calls = []
            self.outputs = iter(
                (
                    projection,
                    (chronological, jnp.asarray(0, dtype=jnp.uint8)),
                    (multi_root, jnp.asarray(0, dtype=jnp.uint8)),
                    outcome,
                )
            )

        def execute(self, stage, operation, *arguments):
            self.calls.append((stage, operation, arguments))
            return next(self.outputs)

    executor = _RecordingExecutor()
    implementation = h_group.ArchiveReplaySpine(stage_executor=executor)
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(176, dtype=jnp.uint32),
        boundary_zero_game=h_group.boundary_zero_from_deck_order(
            _standard_deck_order(),
            num_players=2,
        ),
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

    result = evaluate_hsm_staged(
        archive,
        request,
        output_mode=h_group.SelectedActionMode(),
        selected_action_id=selected_action_id,
        executor=executor,
    )

    assert result is outcome
    assert [call[0] for call in executor.calls] == list(HSMExecutionStage)
    assert executor.calls[0][2] == (archive, request)
    assert executor.calls[1][2] == (projection, request)
    assert executor.calls[2][2] == (projection, chronological, request)
    assert executor.calls[3][2] == (
        projection,
        request,
        chronological,
        multi_root,
        selected_action_id,
    )


def test_public_selected_action_uses_the_shared_stage_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The public selected-action operation has no monolithic semantic route."""

    outcome = object()

    class _RecordingExecutor:
        def __init__(self) -> None:
            self.stages = []
            self.outputs = iter(
                (
                    object(),
                    (object(), jnp.asarray(0, dtype=jnp.uint8)),
                    (object(), jnp.asarray(0, dtype=jnp.uint8)),
                    outcome,
                )
            )

        def execute(self, stage, operation, *arguments):
            del operation, arguments
            self.stages.append(stage)
            return next(self.outputs)

    def reject_monolithic_projection(*args, **kwargs):
        del args, kwargs
        raise AssertionError("obsolete monolithic selected-action route was used")

    executor = _RecordingExecutor()
    implementation = h_group.ArchiveReplaySpine(stage_executor=executor)
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(176, dtype=jnp.uint32),
        boundary_zero_game=h_group.boundary_zero_from_deck_order(
            _standard_deck_order(),
            num_players=2,
        ),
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
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
        output_mode=h_group.SelectedActionMode(),
        selected_action_id=jnp.asarray(5, dtype=jnp.int8),
    )

    assert result is outcome
    assert executor.stages == list(HSMExecutionStage)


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

    class _RecordingExecutor:
        def __init__(self) -> None:
            self.stages = []
            self.outputs = iter(
                (
                    object(),
                    (object(), jnp.asarray(0, dtype=jnp.uint8)),
                    (object(), jnp.asarray(0, dtype=jnp.uint8)),
                    selected_outcome,
                )
            )

        def execute(self, stage, operation, *arguments):
            del operation, arguments
            self.stages.append(stage)
            return next(self.outputs)

    executor = _RecordingExecutor()
    implementation = h_group.ArchiveReplaySpine(stage_executor=executor)
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(176, dtype=jnp.uint32),
        boundary_zero_game=h_group.boundary_zero_from_deck_order(
            _standard_deck_order(),
            num_players=2,
        ),
    )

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


def test_profiler_instruments_the_shared_backend_without_semantic_composition() -> None:
    """Profiling cannot own an alternate implementation of HSM meaning."""

    assert "evaluate_hsm" not in InstrumentedArchiveReplaySpine.__dict__


def test_invalid_stage_output_returns_only_the_canonical_structural_failure() -> None:
    """A malformed intermediate cannot reach solving or publish partial meaning."""

    class _MalformedChronologicalExecutor:
        def __init__(self) -> None:
            self.stages = []
            self.request = None

        def execute(self, stage, operation, *arguments):
            del operation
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

    executor = _MalformedChronologicalExecutor()
    implementation = h_group.ArchiveReplaySpine(stage_executor=executor)
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(175, dtype=jnp.uint32),
        boundary_zero_game=h_group.boundary_zero_from_deck_order(
            _standard_deck_order(),
            num_players=2,
        ),
    )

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
    )
    actual_leaves = jax.tree_util.tree_leaves(outcome)
    expected_leaves = jax.tree_util.tree_leaves(expected)
    assert len(actual_leaves) == len(expected_leaves)
    assert all(
        bool(jnp.array_equal(actual, canonical))
        for actual, canonical in zip(actual_leaves, expected_leaves, strict=True)
    )


def test_invalid_stage_output_preserves_selected_action_failure_schema() -> None:
    """Selected mode publishes one typed failure and no diagnostic payload."""

    class _MalformedChronologicalExecutor:
        def __init__(self) -> None:
            self.stages = []
            self.request = None

        def execute(self, stage, operation, *arguments):
            del operation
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

    executor = _MalformedChronologicalExecutor()
    implementation = h_group.ArchiveReplaySpine(stage_executor=executor)
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(176, dtype=jnp.uint32),
        boundary_zero_game=h_group.boundary_zero_from_deck_order(
            _standard_deck_order(),
            num_players=2,
        ),
    )
    selected_action_id = jnp.asarray(5, dtype=jnp.int8)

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
        output_mode=h_group.SelectedActionMode(),
        selected_action_id=selected_action_id,
    )

    assert executor.stages == [
        HSMExecutionStage.OBSERVER_REPLAY_PROJECTION,
        HSMExecutionStage.CHRONOLOGICAL_KNOWLEDGE_COMPILATION,
    ]
    assert isinstance(outcome, h_group.HSMSelectedActionOutcome)
    assert not bool(outcome.success_valid)
    assert bool(outcome.failure_valid)
    assert int(outcome.failure.invariant_failure.primary_defect) == int(
        HSMInvariantDefect.MALFORMED_COMPILED_STRUCTURE
    )
    assert not bool(outcome.success.final_follow)
    assert not bool(outcome.success.final_violation)
    assert {field.name for field in fields(type(outcome.success))}.isdisjoint(
        {"diagnoses", "consensus", "result"}
    )
    expected = structural_preflight_failure_outcome(
        generation_id=archive.generation_id,
        request=executor.request,
        output_mode=h_group.SelectedActionMode(),
        selected_action_id=selected_action_id,
        defect=jnp.asarray(
            int(HSMInvariantDefect.MALFORMED_COMPILED_STRUCTURE),
            dtype=jnp.uint8,
        ),
        topology_id=archive.num_players,
    )
    actual_leaves = jax.tree_util.tree_leaves(outcome)
    expected_leaves = jax.tree_util.tree_leaves(expected)
    assert len(actual_leaves) == len(expected_leaves)
    assert all(
        bool(jnp.array_equal(actual, canonical))
        for actual, canonical in zip(actual_leaves, expected_leaves, strict=True)
    )
