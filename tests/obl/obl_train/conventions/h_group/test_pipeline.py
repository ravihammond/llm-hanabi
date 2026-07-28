"""Shared four-stage HSM execution behavior."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group.contract import MAX_ACTIONS
from obl.obl_train.conventions.h_group.contract import HSMInvariantDefect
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
