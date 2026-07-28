"""Shared executable lifecycle for canonical HSM evaluation stages."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any, Callable, Protocol

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from .archive import HSMArchiveState, ObserverReplayProjection
    from .compiler import (
        ChronologicalKnowledgeCompilation,
        CompiledMultiRootSemantics,
    )
    from .contract import (
        FullDiagnosticMode,
        HSMEvaluationRequest,
        HSMFullDiagnosticOutcome,
        HSMSelectedActionOutcome,
        SelectedActionMode,
    )
    from .manifests import CapacityManifest


class HSMExecutionStage(str, Enum):
    """Resource-attributable stages of one canonical HSM evaluation."""

    OBSERVER_REPLAY_PROJECTION = "observer_replay_projection"
    CHRONOLOGICAL_KNOWLEDGE_COMPILATION = "chronological_knowledge_compilation"
    MULTI_ROOT_SEMANTIC_COMPILATION = "multi_root_semantic_compilation"
    EXACT_SOLVING_RESULT_PROJECTION = "exact_solving_result_projection"


class HSMExecutionPhase(str, Enum):
    """Executable lifecycle phases repeated independently for every stage."""

    LOWERING = "lowering"
    COMPILATION = "compilation"
    EVALUATION = "evaluation"
    SYNCHRONIZATION = "synchronization"


@dataclass(frozen=True)
class HSMStageEvent:
    """One observable transition in a shared HSM stage lifecycle.

    Attributes:
        stage: Shared HSM stage that is active.
        phase: Executable lifecycle phase that has just started.
    """

    stage: HSMExecutionStage
    phase: HSMExecutionPhase


@dataclass(frozen=True)
class HSMStageTiming:
    """Host-observed executable lifecycle durations for one shared stage.

    Attributes:
        stage: Shared HSM stage measured by this row.
        lowering_seconds: Host time spent lowering the stage.
        compilation_seconds: Host time spent compiling the lowered stage.
        evaluation_seconds: Host time spent dispatching the executable.
        synchronization_seconds: Host time awaiting complete stage output.
    """

    stage: HSMExecutionStage
    lowering_seconds: float
    compilation_seconds: float
    evaluation_seconds: float
    synchronization_seconds: float


class HSMStageExecutor:
    """Build and run one non-cached executable for each requested stage."""

    def __init__(
        self,
        *,
        observer: Callable[[HSMStageEvent], None] | None = None,
        result_observer: Callable[[HSMExecutionStage, Any], None] | None = None,
        request_observer: Callable[[], None] | None = None,
        clock_ns: Callable[[], int] = perf_counter_ns,
    ) -> None:
        """Initialize one non-caching shared-stage executor.

        Args:
            observer: Optional lifecycle-event observer.
            result_observer: Optional observer of synchronized stage output.
            request_observer: Optional observer called before each request.
            clock_ns: Monotonic nanosecond clock used for host timings.
        """

        self._observer = observer or (lambda event: None)
        self._result_observer = result_observer or (lambda stage, result: None)
        self._request_observer = request_observer or (lambda: None)
        self._clock_ns = clock_ns
        self.timings: list[HSMStageTiming] = []

    def begin_request(self) -> None:
        """Release measurements retained from the preceding HSM request."""

        self.timings.clear()
        self._request_observer()

    def _publish(
        self,
        stage: HSMExecutionStage,
        phase: HSMExecutionPhase,
    ) -> None:
        self._observer(HSMStageEvent(stage=stage, phase=phase))

    def execute(
        self,
        stage: HSMExecutionStage,
        operation: Callable[..., Any],
        *arguments: Any,
        capacity_manifest: CapacityManifest,
    ) -> Any:
        """Lower, compile, dispatch, and synchronize one stage exactly once.

        Args:
            stage: Shared HSM stage being executed.
            operation: JAX operation implementing the stage.
            *arguments: Complete typed inputs to the stage.
            capacity_manifest: Static topology and output-mode capacity identity.

        Returns:
            The synchronized typed stage output.
        """

        compiled_operation = jax.jit(
            operation,
            static_argnames=("capacity_manifest",),
        )
        self._publish(stage, HSMExecutionPhase.LOWERING)
        lowering_started = self._clock_ns()
        lowered = compiled_operation.lower(
            *arguments,
            capacity_manifest=capacity_manifest,
        )
        lowering_finished = self._clock_ns()
        self._publish(stage, HSMExecutionPhase.COMPILATION)
        executable = lowered.compile()
        compilation_finished = self._clock_ns()
        # Lowering/compiler wrappers can retain substantial host graphs.
        del lowered, compiled_operation
        self._publish(stage, HSMExecutionPhase.EVALUATION)
        result = executable(*arguments)
        evaluation_finished = self._clock_ns()
        self._publish(stage, HSMExecutionPhase.SYNCHRONIZATION)
        jax.block_until_ready(result)
        synchronized = self._clock_ns()
        self._result_observer(stage, result)
        del executable
        self.timings.append(
            HSMStageTiming(
                stage=stage,
                lowering_seconds=(lowering_finished - lowering_started) / 1e9,
                compilation_seconds=(compilation_finished - lowering_finished) / 1e9,
                evaluation_seconds=(evaluation_finished - compilation_finished) / 1e9,
                synchronization_seconds=(synchronized - evaluation_finished) / 1e9,
            )
        )
        return result


class HSMStageExecution(Protocol):
    """Execution boundary consumed by the canonical stage composition."""

    def execute(
        self,
        stage: HSMExecutionStage,
        operation: Callable[..., Any],
        *arguments: Any,
        capacity_manifest: CapacityManifest,
    ) -> Any:
        """Execute one named stage and return its synchronized typed output.

        Args:
            stage: Shared HSM stage being executed.
            operation: Operation implementing the stage.
            *arguments: Complete typed inputs to the stage.
            capacity_manifest: Static topology and output-mode capacity identity.

        Returns:
            The synchronized typed stage output.
        """


def _project_observer_replay(
    archive: HSMArchiveState,
    request: HSMEvaluationRequest,
    *,
    capacity_manifest: CapacityManifest,
) -> ObserverReplayProjection:
    from .archive import project_observer_replay

    del capacity_manifest
    with jax.named_scope(HSMExecutionStage.OBSERVER_REPLAY_PROJECTION.value):
        return project_observer_replay(archive, request)


def _compile_chronological_knowledge(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    *,
    capacity_manifest: CapacityManifest,
) -> tuple[ChronologicalKnowledgeCompilation, jnp.ndarray]:
    """Compile chronological knowledge and its structural defect."""

    from .compiler import (
        compile_chronological_knowledge,
        compiled_program_invariant_defect,
    )

    with jax.named_scope(HSMExecutionStage.CHRONOLOGICAL_KNOWLEDGE_COMPILATION.value):
        compilation = compile_chronological_knowledge(
            projection,
            request,
            capacity_manifest,
        )
        return compilation, compiled_program_invariant_defect(compilation)


def _compile_boundary_zero_chronological_knowledge(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    *,
    capacity_manifest: CapacityManifest,
) -> tuple[ChronologicalKnowledgeCompilation, jnp.ndarray]:
    """Compile current-root knowledge and its structural defect at Boundary 0."""

    from .compiler import (
        compile_boundary_zero_chronological_knowledge,
        compiled_program_invariant_defect,
    )

    with jax.named_scope(HSMExecutionStage.CHRONOLOGICAL_KNOWLEDGE_COMPILATION.value):
        compilation = compile_boundary_zero_chronological_knowledge(
            projection,
            request,
            capacity_manifest,
        )
        return compilation, compiled_program_invariant_defect(compilation)


def _compile_multi_root_semantics(
    projection: ObserverReplayProjection,
    compilation: ChronologicalKnowledgeCompilation,
    request: HSMEvaluationRequest,
    *,
    capacity_manifest: CapacityManifest,
) -> tuple[CompiledMultiRootSemantics, jnp.ndarray]:
    """Compile multi-root semantics and its structural defect."""

    from .compiler import (
        compile_multi_root_semantics,
        compiled_program_invariant_defect,
    )

    with jax.named_scope(HSMExecutionStage.MULTI_ROOT_SEMANTIC_COMPILATION.value):
        del capacity_manifest
        multi_root = compile_multi_root_semantics(projection, compilation, request)
        return multi_root, compiled_program_invariant_defect(multi_root)


def _compile_boundary_zero_semantics(
    projection: ObserverReplayProjection,
    compilation: ChronologicalKnowledgeCompilation,
    request: HSMEvaluationRequest,
    *,
    capacity_manifest: CapacityManifest,
) -> tuple[CompiledMultiRootSemantics, jnp.ndarray]:
    """Compile Boundary-0 current-root semantics and its structural defect."""

    from .compiler import (
        compile_boundary_zero_semantics,
        compiled_program_invariant_defect,
    )

    with jax.named_scope(HSMExecutionStage.MULTI_ROOT_SEMANTIC_COMPILATION.value):
        del capacity_manifest
        multi_root = compile_boundary_zero_semantics(
            projection,
            compilation,
            request,
        )
        return multi_root, compiled_program_invariant_defect(multi_root)


def _solve_and_project_full_diagnostic(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    multi_root: CompiledMultiRootSemantics,
    *,
    capacity_manifest: CapacityManifest,
) -> HSMFullDiagnosticOutcome:
    """Solve and publish exact full diagnostics."""

    from .compiler import project_compiled_full_diagnostic
    from .outcomes import full_diagnostic_outcome

    with jax.named_scope(HSMExecutionStage.EXACT_SOLVING_RESULT_PROJECTION.value):
        computation = project_compiled_full_diagnostic(
            projection,
            request,
            compilation,
            multi_root,
            capacity_manifest,
        )
        return full_diagnostic_outcome(
            computation,
            request,
            capacity_manifest=capacity_manifest,
        )


def _solve_and_project_boundary_zero_full_diagnostic(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    multi_root: CompiledMultiRootSemantics,
    *,
    capacity_manifest: CapacityManifest,
) -> HSMFullDiagnosticOutcome:
    """Solve and publish exact Boundary-0 full diagnostics."""

    from .compiler import project_boundary_zero_full_diagnostic
    from .outcomes import full_diagnostic_outcome

    with jax.named_scope(HSMExecutionStage.EXACT_SOLVING_RESULT_PROJECTION.value):
        computation = project_boundary_zero_full_diagnostic(
            projection,
            request,
            compilation,
            multi_root,
            capacity_manifest,
        )
        return full_diagnostic_outcome(
            computation,
            request,
            capacity_manifest=capacity_manifest,
        )


def _solve_and_project_selected_action(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    multi_root: CompiledMultiRootSemantics,
    selected_action_id: jnp.ndarray,
    *,
    capacity_manifest: CapacityManifest,
) -> HSMSelectedActionOutcome:
    """Solve and publish one exact selected-action projection."""

    from .compiler import project_compiled_knowledge
    from .outcomes import selected_action_outcome

    with jax.named_scope(HSMExecutionStage.EXACT_SOLVING_RESULT_PROJECTION.value):
        result = project_compiled_knowledge(
            projection,
            request,
            compilation,
            multi_root,
            selected_action_id,
            capacity_manifest,
        )
        return selected_action_outcome(
            result,
            request,
            selected_action_id,
            capacity_manifest=capacity_manifest,
        )


def _solve_and_project_boundary_zero_selected_action(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    multi_root: CompiledMultiRootSemantics,
    selected_action_id: jnp.ndarray,
    *,
    capacity_manifest: CapacityManifest,
) -> HSMSelectedActionOutcome:
    """Solve and publish one exact Boundary-0 selected-action projection."""

    from .compiler import project_boundary_zero_knowledge
    from .outcomes import selected_action_outcome

    with jax.named_scope(HSMExecutionStage.EXACT_SOLVING_RESULT_PROJECTION.value):
        result = project_boundary_zero_knowledge(
            projection,
            request,
            compilation,
            multi_root,
            selected_action_id,
            capacity_manifest,
        )
        return selected_action_outcome(
            result,
            request,
            selected_action_id,
            capacity_manifest=capacity_manifest,
        )


def evaluate_hsm_staged(
    archive: HSMArchiveState,
    request: HSMEvaluationRequest,
    *,
    output_mode: FullDiagnosticMode | SelectedActionMode,
    selected_action_id: jnp.ndarray | None,
    executor: HSMStageExecution,
    capacity_manifest: CapacityManifest,
) -> HSMFullDiagnosticOutcome | HSMSelectedActionOutcome:
    """Evaluate one static output mode through the canonical four-stage HSM.

    Args:
        archive: HSM Archive State selected for evaluation.
        request: Complete observer-relative evaluation coordinate.
        output_mode: Static full-diagnostic or selected-action output contract.
        selected_action_id: Canonical Action ID required by selected-action mode.
        executor: Lifecycle boundary used to run each shared stage.
        capacity_manifest: Automatically selected static capacity identity.

    Returns:
        Mode-specific complete success or canonical typed failure.

    Raises:
        ValueError: If mode arguments disagree or the Capacity Manifest does
            not match the request's topology and output mode.
        TypeError: If ``output_mode`` is not a static HSM mode marker.
    """

    from .contract import (
        FullDiagnosticMode,
        HSMInvariantDefect,
        SelectedActionMode,
    )
    from .manifests import OutputMode
    from .outcomes import structural_preflight_failure_outcome
    from .program import CompiledProgramInvariantDefect

    if isinstance(output_mode, FullDiagnosticMode):
        if selected_action_id is not None:
            raise ValueError(
                "full-diagnostic mode does not accept a selected action ID"
            )
        manifest_output_mode = OutputMode.FULL_DIAGNOSTIC
    elif isinstance(output_mode, SelectedActionMode):
        if selected_action_id is None:
            raise ValueError("selected-action mode requires a selected action ID")
        manifest_output_mode = OutputMode.SELECTED_ACTION
    else:
        raise TypeError("output mode must be a static HSM mode marker")
    if (
        capacity_manifest.topology.num_players != int(archive.num_players)
        or capacity_manifest.output_mode is not manifest_output_mode
    ):
        raise ValueError("capacity manifest does not match the canonical HSM request")

    begin_request = getattr(executor, "begin_request", None)
    if begin_request is not None:
        begin_request()
    boundary_zero = int(request.target_boundary) == 0
    chronological_operation = (
        _compile_boundary_zero_chronological_knowledge
        if boundary_zero
        else _compile_chronological_knowledge
    )
    semantic_operation = (
        _compile_boundary_zero_semantics
        if boundary_zero
        else _compile_multi_root_semantics
    )
    projection = executor.execute(
        HSMExecutionStage.OBSERVER_REPLAY_PROJECTION,
        _project_observer_replay,
        archive,
        request,
        capacity_manifest=capacity_manifest,
    )
    compilation, chronological_defect = executor.execute(
        HSMExecutionStage.CHRONOLOGICAL_KNOWLEDGE_COMPILATION,
        chronological_operation,
        projection,
        request,
        capacity_manifest=capacity_manifest,
    )
    if int(chronological_defect) != int(CompiledProgramInvariantDefect.VALID):
        defect = chronological_defect
    else:
        multi_root, multi_root_defect = executor.execute(
            HSMExecutionStage.MULTI_ROOT_SEMANTIC_COMPILATION,
            semantic_operation,
            projection,
            compilation,
            request,
            capacity_manifest=capacity_manifest,
        )
        if int(multi_root_defect) == int(CompiledProgramInvariantDefect.VALID):
            if isinstance(output_mode, FullDiagnosticMode):
                solve_operation = (
                    _solve_and_project_boundary_zero_full_diagnostic
                    if boundary_zero
                    else _solve_and_project_full_diagnostic
                )
                return executor.execute(
                    HSMExecutionStage.EXACT_SOLVING_RESULT_PROJECTION,
                    solve_operation,
                    projection,
                    request,
                    compilation,
                    multi_root,
                    capacity_manifest=capacity_manifest,
                )
            assert selected_action_id is not None
            solve_operation = (
                _solve_and_project_boundary_zero_selected_action
                if boundary_zero
                else _solve_and_project_selected_action
            )
            return executor.execute(
                HSMExecutionStage.EXACT_SOLVING_RESULT_PROJECTION,
                solve_operation,
                projection,
                request,
                compilation,
                multi_root,
                selected_action_id,
                capacity_manifest=capacity_manifest,
            )
        defect = multi_root_defect

    published_defect = (
        HSMInvariantDefect.QUERY_DEPENDENCY_CYCLE
        if int(defect) == int(CompiledProgramInvariantDefect.QUERY_DEPENDENCY_CYCLE)
        else HSMInvariantDefect.MALFORMED_COMPILED_STRUCTURE
    )
    return structural_preflight_failure_outcome(
        generation_id=archive.generation_id,
        request=request,
        output_mode=output_mode,
        selected_action_id=selected_action_id,
        defect=jnp.asarray(int(published_defect), dtype=jnp.uint8),
        topology_id=archive.num_players,
        capacity_manifest=capacity_manifest,
    )
