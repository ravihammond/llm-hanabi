"""Pure selected composition and retained full-diagnostic stage execution."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import partial
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any, Callable, Protocol

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from .archive import HSMArchiveState, ObserverReplayProjection
    from ._shared_core.boundary import BoundaryPlan
    from .compiler import (
        ChronologicalKnowledgeCompilation,
        CompiledMultiRootSemantics,
    )
    from .contract import (
        FullDiagnosticMode,
        HSMEvaluationRequest,
        HSMExactFullDiagnosticComputation,
        HSMFullDiagnosticOutcome,
        HSMProfiledCatalogueComputation,
        HSMProfiledSelectedActionComputation,
        HSMSelectedActionOutcome,
        SelectedActionMode,
    )
    from .manifests import CapacityManifest


class HSMNamedRegion(str, Enum):
    """Compiler-visible semantic regions shared by both execution models."""

    OBSERVER_REPLAY_PROJECTION = "observer_replay_projection"
    CHRONOLOGICAL_KNOWLEDGE_COMPILATION = "chronological_knowledge_compilation"
    MULTI_ROOT_SEMANTIC_COMPILATION = "multi_root_semantic_compilation"
    EXACT_SOLVING_RESULT_PROJECTION = "exact_solving_result_projection"


class HSMExecutionStage(str, Enum):
    """Host-observable full-diagnostic executable stages."""

    OBSERVER_REPLAY_PROJECTION = HSMNamedRegion.OBSERVER_REPLAY_PROJECTION.value
    CHRONOLOGICAL_KNOWLEDGE_COMPILATION = (
        HSMNamedRegion.CHRONOLOGICAL_KNOWLEDGE_COMPILATION.value
    )
    MULTI_ROOT_SEMANTIC_COMPILATION = (
        HSMNamedRegion.MULTI_ROOT_SEMANTIC_COMPILATION.value
    )
    EXACT_SOLVING_RESULT_PROJECTION = (
        HSMNamedRegion.EXACT_SOLVING_RESULT_PROJECTION.value
    )


class HSMExecutionPhase(str, Enum):
    """Executable lifecycle phases repeated independently for every stage."""

    LOWERING = "lowering"
    COMPILATION = "compilation"
    EVALUATION = "evaluation"
    SYNCHRONIZATION = "synchronization"


SELECTED_ACTION_HSM_SCOPE = "selected_action_hsm"
PROFILE_CATALOGUE_HSM_SCOPE = "profile_catalogue_hsm"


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
    with jax.named_scope(HSMNamedRegion.OBSERVER_REPLAY_PROJECTION.value):
        return project_observer_replay(archive, request)


def _prepare_boundary(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    *,
    capacity_manifest: CapacityManifest,
) -> BoundaryPlan:
    """Prepare literal and grounded semantics once for either workflow."""

    from ._shared_core.boundary import prepare_boundary

    del capacity_manifest
    with jax.named_scope(HSMNamedRegion.OBSERVER_REPLAY_PROJECTION.value):
        return prepare_boundary(projection, request)


def _compile_chronological_knowledge(
    boundary: BoundaryPlan,
    request: HSMEvaluationRequest,
    *,
    capacity_manifest: CapacityManifest,
    knowledge_queries_enabled: bool = True,
) -> tuple[ChronologicalKnowledgeCompilation, jnp.ndarray]:
    """Compile chronological knowledge and its structural defect."""

    from .compiler import (
        compile_chronological_knowledge,
        compiled_program_invariant_defect,
    )

    with jax.named_scope(HSMNamedRegion.CHRONOLOGICAL_KNOWLEDGE_COMPILATION.value):
        compilation = compile_chronological_knowledge(
            boundary,
            request,
            capacity_manifest,
            knowledge_queries_enabled=knowledge_queries_enabled,
        )
        return compilation, compiled_program_invariant_defect(compilation)


def _compile_boundary_zero_chronological_knowledge(
    boundary: BoundaryPlan,
    request: HSMEvaluationRequest,
    *,
    capacity_manifest: CapacityManifest,
) -> tuple[ChronologicalKnowledgeCompilation, jnp.ndarray]:
    """Compile Boundary 0 from the workflow's once-prepared boundary."""

    from .compiler import (
        compile_boundary_zero_chronological_knowledge,
        compiled_program_invariant_defect,
    )

    with jax.named_scope(HSMNamedRegion.CHRONOLOGICAL_KNOWLEDGE_COMPILATION.value):
        compilation = compile_boundary_zero_chronological_knowledge(
            boundary,
            request,
            capacity_manifest,
        )
        return compilation, compiled_program_invariant_defect(compilation)


def _compile_multi_root_semantics(
    boundary: BoundaryPlan,
    compilation: ChronologicalKnowledgeCompilation,
    request: HSMEvaluationRequest,
    selected_action_id: jnp.ndarray | None = None,
    *,
    capacity_manifest: CapacityManifest,
) -> tuple[CompiledMultiRootSemantics, jnp.ndarray]:
    """Compile multi-root semantics and its structural defect.

    ``selected_action_id`` limits current-root license materialization. Base
    semantic construction retains fixed-shape, independently indexed
    counterfactual projections for every authority-legal action.
    """

    from .compiler import (
        compile_multi_root_semantics,
        compiled_program_invariant_defect,
    )
    from .manifests import selected_action_license_count

    with jax.named_scope(HSMNamedRegion.MULTI_ROOT_SEMANTIC_COMPILATION.value):
        multi_root = compile_multi_root_semantics(
            boundary,
            compilation,
            request,
            selected_action_id=selected_action_id,
            selected_license_capacity=(
                selected_action_license_count(
                    capacity_manifest.topology.num_players,
                    capacity_manifest.topology.hand_size,
                )
                if selected_action_id is not None
                else None
            ),
        )
        return multi_root, compiled_program_invariant_defect(multi_root)


def _compile_boundary_zero_semantics(
    boundary: BoundaryPlan,
    compilation: ChronologicalKnowledgeCompilation,
    request: HSMEvaluationRequest,
    *,
    capacity_manifest: CapacityManifest,
) -> tuple[CompiledMultiRootSemantics, jnp.ndarray]:
    """Compile Boundary-0 semantics from the once-prepared boundary."""

    from .compiler import (
        compile_boundary_zero_semantics,
        compiled_program_invariant_defect,
    )

    with jax.named_scope(HSMNamedRegion.MULTI_ROOT_SEMANTIC_COMPILATION.value):
        del capacity_manifest
        multi_root = compile_boundary_zero_semantics(
            boundary,
            compilation,
            request,
        )
        return multi_root, compiled_program_invariant_defect(multi_root)


def _current_root_action_license_capacity(
    legal_action_mask: jax.Array,
    *,
    noop_action_id: int,
    num_players: int,
    hand_size: int,
) -> int:
    """Return the request-local exact license bound for the current root."""

    from .contract import MAX_ACTIONS, NUM_CLASSIFIERS
    from .manifests import (
        conditional_geometry_action_license_count,
        correlated_duplicate_predicate_count,
        guarded_clue_action_license_count,
        license_contribution_count,
    )

    legal_action_mask = jnp.asarray(legal_action_mask, dtype=jnp.bool_)
    if legal_action_mask.shape != (MAX_ACTIONS,):
        raise ValueError("legal action mask must match the fixed action axis")
    if not 0 <= noop_action_id <= MAX_ACTIONS:
        raise ValueError("NOOP action ID is outside the fixed action axis")

    action_axis = jnp.arange(MAX_ACTIONS, dtype=jnp.int32)
    semantic_legal = legal_action_mask & (action_axis < noop_action_id)
    clue_legal = semantic_legal & (action_axis >= 2 * hand_size)
    legal_action_count = int(jnp.sum(semantic_legal, dtype=jnp.int32))
    legal_clue_count = int(jnp.sum(clue_legal, dtype=jnp.int32))
    return max(
        1,
        legal_action_count
        * NUM_CLASSIFIERS
        * license_contribution_count(hand_size)
        + legal_clue_count
        * correlated_duplicate_predicate_count(num_players, hand_size)
        + legal_clue_count * guarded_clue_action_license_count(num_players)
        + legal_clue_count
        * conditional_geometry_action_license_count(hand_size),
    )


def _bind_full_diagnostic_exact_operation(
    operation: Callable[..., Any],
    *,
    request: HSMEvaluationRequest,
    capacity_manifest: CapacityManifest,
) -> Callable[..., Any]:
    """Bind request-local current-root proof bounds to the exact stage."""

    hand_size = capacity_manifest.topology.hand_size
    from .contract import MAX_ACTIONS
    from .manifests import (
        ProgramTable,
        full_diagnostic_physical_predicate_set_count,
    )

    action_axis = jnp.arange(MAX_ACTIONS, dtype=jnp.int32)
    legal_clue_count = int(
        jnp.sum(
            request.legal_action_mask
            & (action_axis >= 2 * hand_size)
            & (action_axis < request.noop_action_id),
            dtype=jnp.int32,
        )
    )
    predicate_set_capacity = min(
        capacity_manifest.compiler.table_rows[
            ProgramTable.PHYSICAL_PREDICATE_SETS
        ],
        full_diagnostic_physical_predicate_set_count(
            capacity_manifest.topology.num_players,
            legal_clue_count,
        ),
    )
    return partial(
        operation,
        current_license_capacity=_current_root_action_license_capacity(
            request.legal_action_mask,
            noop_action_id=int(request.noop_action_id),
            num_players=capacity_manifest.topology.num_players,
            hand_size=hand_size,
        ),
        current_physical_predicate_width=hand_size,
        current_physical_predicate_set_capacity=predicate_set_capacity,
    )


def _solve_and_project_full_diagnostic(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    multi_root: CompiledMultiRootSemantics,
    *,
    current_license_capacity: int,
    current_physical_predicate_width: int,
    current_physical_predicate_set_capacity: int,
    capacity_manifest: CapacityManifest,
) -> HSMExactFullDiagnosticComputation:
    """Solve and publish exact full diagnostics."""

    from .compiler import project_compiled_full_diagnostic

    with jax.named_scope(HSMNamedRegion.EXACT_SOLVING_RESULT_PROJECTION.value):
        return project_compiled_full_diagnostic(
            projection,
            request,
            compilation,
            multi_root,
            capacity_manifest,
            current_license_capacity=current_license_capacity,
            current_physical_predicate_width=(
                current_physical_predicate_width
            ),
            current_physical_predicate_set_capacity=(
                current_physical_predicate_set_capacity
            ),
        )


def _solve_and_project_boundary_zero_full_diagnostic(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    multi_root: CompiledMultiRootSemantics,
    *,
    current_license_capacity: int,
    current_physical_predicate_width: int,
    current_physical_predicate_set_capacity: int,
    capacity_manifest: CapacityManifest,
) -> HSMExactFullDiagnosticComputation:
    """Solve and publish exact Boundary-0 full diagnostics."""

    from .compiler import project_boundary_zero_full_diagnostic

    with jax.named_scope(HSMNamedRegion.EXACT_SOLVING_RESULT_PROJECTION.value):
        return project_boundary_zero_full_diagnostic(
            projection,
            request,
            compilation,
            multi_root,
            capacity_manifest,
            current_license_capacity=current_license_capacity,
            current_physical_predicate_width=(
                current_physical_predicate_width
            ),
            current_physical_predicate_set_capacity=(
                current_physical_predicate_set_capacity
            ),
        )


def _publish_full_diagnostic_exact_computation(
    computation: HSMExactFullDiagnosticComputation,
    request: HSMEvaluationRequest,
    *,
    capacity_manifest: CapacityManifest,
) -> HSMFullDiagnosticOutcome:
    """Expand and publish synchronized exact data outside the executable.

    Args:
        computation: Compact synchronized result from the fourth stage.
        request: Evaluation coordinate that produced the exact result.
        capacity_manifest: Static capacity identity for failure publication.

    Returns:
        Unchanged public full-diagnostic outcome.
    """

    from .outcomes import (
        full_diagnostic_outcome,
        materialize_full_diagnostic_computation,
    )

    return full_diagnostic_outcome(
        materialize_full_diagnostic_computation(computation, request),
        request,
        capacity_manifest=capacity_manifest,
    )


def _solve_and_project_selected_action(
    boundary: BoundaryPlan,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    multi_root: CompiledMultiRootSemantics,
    selected_action_id: jnp.ndarray,
    *,
    capacity_manifest: CapacityManifest,
    profile_all_actions: bool = False,
) -> HSMProfiledSelectedActionComputation:
    """Solve once and retain both compact outcome and profiler sidecar."""

    from .compiler import (
        project_compiled_knowledge,
        project_profiled_catalogue_knowledge,
    )
    from ._shared_core.analyzer import (
        project_profiler_catalogue,
        project_selected_action,
    )
    from .contract import HSMProfiledSelectedActionComputation
    from .outcomes import selected_action_outcome

    with jax.named_scope(HSMNamedRegion.EXACT_SOLVING_RESULT_PROJECTION.value):
        result = (
            project_profiled_catalogue_knowledge(
                boundary.replay,
                request,
                compilation,
                multi_root,
                capacity_manifest,
            )
            if profile_all_actions
            else project_compiled_knowledge(
                boundary.replay,
                request,
                compilation,
                multi_root,
                selected_action_id,
                capacity_manifest,
            )
        )
        hierarchy_worlds_visited = None
        if profile_all_actions:
            catalogue = project_profiler_catalogue(
                boundary,
                request,
                result.action_classification,
            )
            classification = catalogue.classification
            hierarchy_worlds_visited = (
                catalogue.training_worlds_visited,
                catalogue.profiler_worlds_visited,
            )
        else:
            classification = project_selected_action(
                boundary,
                request,
                selected_action_id,
                result.action_classification,
            )
        result = result.replace(action_classification=classification)
        outcome = selected_action_outcome(
            result,
            request,
            selected_action_id,
            capacity_manifest=capacity_manifest,
        )
        telemetry = _profile_telemetry_from_result(
            result,
            request,
            multi_root,
            boundary.replay,
            success_valid=outcome.success_valid,
            failure=outcome.failure,
            hierarchy_worlds_visited=hierarchy_worlds_visited,
        )
        return HSMProfiledSelectedActionComputation(
            outcome=outcome,
            telemetry=telemetry,
        )


def _solve_and_project_profiled_catalogue(
    boundary: BoundaryPlan,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    multi_root: CompiledMultiRootSemantics,
    *,
    capacity_manifest: CapacityManifest,
) -> HSMProfiledCatalogueComputation:
    """Solve and retain the complete profiler catalogue without a selection."""

    from .compiler import (
        project_modeled_self_beliefs,
        project_profiled_catalogue_knowledge,
    )
    from ._shared_core.analyzer import project_profiler_catalogue
    from .contract import HSMProfiledCatalogueComputation
    from .outcomes import profiled_catalogue_status

    with jax.named_scope(HSMNamedRegion.EXACT_SOLVING_RESULT_PROJECTION.value):
        result = project_profiled_catalogue_knowledge(
            boundary.replay,
            request,
            compilation,
            multi_root,
            capacity_manifest,
        )
        catalogue = project_profiler_catalogue(
            boundary,
            request,
            result.action_classification,
        )
        result = result.replace(action_classification=catalogue.classification)
        result, modeled_self_beliefs = project_modeled_self_beliefs(
            boundary.replay,
            request,
            compilation,
            result,
        )
        success_valid, failure = profiled_catalogue_status(
            result,
            request,
            capacity_manifest=capacity_manifest,
        )
        telemetry = _profile_telemetry_from_result(
            result,
            request,
            multi_root,
            boundary.replay,
            modeled_self_beliefs,
            success_valid=success_valid,
            failure=failure,
            hierarchy_worlds_visited=(
                catalogue.training_worlds_visited,
                catalogue.profiler_worlds_visited,
            ),
        )
        return HSMProfiledCatalogueComputation(
            success_valid=success_valid,
            failure_valid=~success_valid,
            failure=failure,
            telemetry=telemetry,
        )


def _profile_telemetry_from_result(
    result: Any,
    request: Any,
    multi_root: Any,
    projection: Any,
    modeled_self_beliefs: Any | None = None,
    *,
    success_valid: jnp.ndarray,
    failure: Any,
    hierarchy_worlds_visited: tuple[jnp.ndarray, jnp.ndarray] | None = None,
) -> Any:
    """Project bounded profiler telemetry from the already-computed HSM Result."""

    from .contract import (
        HSM_PROFILE_COUNTER_COUNT,
        MAX_HSM_PROFILE_DECISIONS,
        HSMProfileCounter,
        empty_hsm_profile_telemetry,
    )
    from .program import KnowledgeFrameKind
    from .solver import profile_decision_coordinates

    telemetry = empty_hsm_profile_telemetry()
    if hierarchy_worlds_visited is None:
        hierarchy_worlds_visited = (
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
        )
    if modeled_self_beliefs is None:
        modeled_self_beliefs = telemetry.modeled_self_beliefs
    program = multi_root.program
    roots = multi_root.roots
    historical_roots = roots.valid & (roots.root_boundary < request.target_boundary)
    current_roots = roots.valid & (roots.root_boundary == request.target_boundary)
    represented_decisions = jnp.sum(program.decisions.valid, dtype=jnp.int32)
    relevant_decisions = jnp.sum(
        result.solver_diagnostics.search_decision_mask,
        dtype=jnp.int32,
    )
    frame_is_historical_actor = (
        program.knowledge_frames.valid
        & (
            program.knowledge_frames.kind
            == jnp.asarray(int(KnowledgeFrameKind.CURRENT_ACTOR), dtype=jnp.uint8)
        )
        & (program.knowledge_frames.boundary < request.target_boundary)
    )
    diagnostics = result.solver_diagnostics
    search_values = (
        diagnostics.selected_exact_solver_invocation_count.astype(jnp.int32),
        diagnostics.mistaken_action_fixed_point_pass_count.astype(jnp.int32),
        diagnostics.historical_multi_root_solver_invocation_count.astype(jnp.int32),
        diagnostics.historical_root_evaluation_count.astype(jnp.int32),
        diagnostics.decision_choice_attempt_count.astype(jnp.int32),
        diagnostics.immediately_inconsistent_choice_count.astype(jnp.int32),
        diagnostics.completed_branch_count.astype(jnp.int32),
        diagnostics.retained_interpretation_count.astype(jnp.int32),
        diagnostics.semantic_cell_attempt_count.astype(jnp.int32),
        diagnostics.semantic_cell_verified_count.astype(jnp.int32),
        diagnostics.knowledge_frame_solve_request_count.astype(jnp.int32),
        diagnostics.cardinality_propagation_pass_count.astype(jnp.int32),
        diagnostics.cardinality_pass_avoided_count.astype(jnp.int32),
        diagnostics.matching_request_count.astype(jnp.int32),
        diagnostics.complete_matching_traversal_count.astype(jnp.int32),
        diagnostics.reused_residual_count.astype(jnp.int32),
        diagnostics.cache_miss_count.astype(jnp.int32),
        diagnostics.cache_fallback_count.astype(jnp.int32),
        diagnostics.branch_create_count.astype(jnp.int32),
        diagnostics.backpressure_count.astype(jnp.int32),
        diagnostics.peak_active_lane_count.astype(jnp.int32),
    )
    if len(search_values) != HSM_PROFILE_COUNTER_COUNT:
        raise AssertionError("profile counter schema is out of sync")
    counter_limit = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
    counter_overflow = jnp.stack(
        tuple(value == counter_limit for value in search_values)
    )
    exact_search_overflow_coordinates = jnp.asarray(
        (
            int(HSMProfileCounter.DECISION_CHOICE_ATTEMPTS),
            int(HSMProfileCounter.IMMEDIATELY_INCONSISTENT_CHOICES),
            int(HSMProfileCounter.COMPLETED_RESIDUALS),
            int(HSMProfileCounter.SEMANTIC_CELLS_ATTEMPTED),
            int(HSMProfileCounter.SEMANTIC_CELLS_VERIFIED),
        ),
        dtype=jnp.int32,
    )
    counter_overflow = counter_overflow.at[exact_search_overflow_coordinates].max(
        diagnostics.search_counter_overflow
    )
    decision_capacity = min(
        program.decisions.valid.shape[0],
        MAX_HSM_PROFILE_DECISIONS,
    )
    decision_card, decision_source, decision_root, decision_rule = (
        profile_decision_coordinates(program)
    )
    ledger = telemetry.decisions
    ledger = ledger.replace(
        valid=ledger.valid.at[:decision_capacity].set(
            program.decisions.valid[:decision_capacity]
        ),
        decision_index=ledger.decision_index.at[:decision_capacity].set(
            jnp.arange(decision_capacity, dtype=jnp.int16)
        ),
        kind=ledger.kind.at[:decision_capacity].set(
            program.decisions.kind[:decision_capacity]
        ),
        card_id=ledger.card_id.at[:decision_capacity].set(
            decision_card[:decision_capacity].astype(jnp.int8)
        ),
        source_id=ledger.source_id.at[:decision_capacity].set(
            decision_source[:decision_capacity]
        ),
        root_boundary=ledger.root_boundary.at[:decision_capacity].set(
            decision_root[:decision_capacity]
        ),
        rule_id=ledger.rule_id.at[:decision_capacity].set(
            decision_rule[:decision_capacity]
        ),
        domain_width=ledger.domain_width.at[:decision_capacity].set(
            jax.lax.population_count(
                program.decisions.domain_mask[:decision_capacity]
            ).astype(jnp.uint8)
        ),
        relevant=ledger.relevant.at[:decision_capacity].set(
            diagnostics.search_decision_mask[:decision_capacity]
        ),
        choice_attempts=ledger.choice_attempts.at[:decision_capacity].set(
            diagnostics.per_decision_choice_attempt_count[:decision_capacity]
        ),
        feasible_children=ledger.feasible_children.at[:decision_capacity].set(
            diagnostics.per_decision_feasible_child_count[:decision_capacity]
        ),
        contradictory_children=ledger.contradictory_children.at[:decision_capacity].set(
            diagnostics.per_decision_contradictory_child_count[:decision_capacity]
        ),
        completed_residuals=ledger.completed_residuals.at[:decision_capacity].set(
            diagnostics.per_decision_completed_residual_count[:decision_capacity]
        ),
        counter_overflow=ledger.counter_overflow.at[:decision_capacity].set(
            diagnostics.per_decision_counter_overflow[:decision_capacity]
        ),
        truncated=program.decisions.count > MAX_HSM_PROFILE_DECISIONS,
    )
    search = telemetry.search.replace(
        exact_solver_invocations=search_values[
            int(HSMProfileCounter.EXACT_SOLVER_INVOCATIONS)
        ],
        mistaken_action_fixed_point_passes=search_values[
            int(HSMProfileCounter.MISTAKEN_ACTION_FIXED_POINT_PASSES)
        ],
        historical_multi_root_solver_invocations=search_values[
            int(HSMProfileCounter.HISTORICAL_MULTI_ROOT_SOLVER_INVOCATIONS)
        ],
        historical_roots_evaluated=search_values[
            int(HSMProfileCounter.HISTORICAL_ROOTS_EVALUATED)
        ],
        decision_choice_attempts=search_values[
            int(HSMProfileCounter.DECISION_CHOICE_ATTEMPTS)
        ],
        immediately_inconsistent_choices=search_values[
            int(HSMProfileCounter.IMMEDIATELY_INCONSISTENT_CHOICES)
        ],
        completed_residuals=search_values[int(HSMProfileCounter.COMPLETED_RESIDUALS)],
        retained_interpretations=search_values[
            int(HSMProfileCounter.RETAINED_INTERPRETATIONS)
        ],
        semantic_cells_attempted=search_values[
            int(HSMProfileCounter.SEMANTIC_CELLS_ATTEMPTED)
        ],
        semantic_cells_verified=search_values[
            int(HSMProfileCounter.SEMANTIC_CELLS_VERIFIED)
        ],
        knowledge_frame_solves=search_values[
            int(HSMProfileCounter.KNOWLEDGE_FRAME_SOLVES)
        ],
        cardinality_passes_executed=search_values[
            int(HSMProfileCounter.CARDINALITY_PASSES_EXECUTED)
        ],
        cardinality_passes_avoided=search_values[
            int(HSMProfileCounter.CARDINALITY_PASSES_AVOIDED)
        ],
        matching_requests=search_values[int(HSMProfileCounter.MATCHING_REQUESTS)],
        matching_traversals=search_values[int(HSMProfileCounter.MATCHING_TRAVERSALS)],
        completed_state_reuses=search_values[
            int(HSMProfileCounter.COMPLETED_STATE_REUSES)
        ],
        cache_misses=search_values[int(HSMProfileCounter.CACHE_MISSES)],
        cache_fallbacks=search_values[int(HSMProfileCounter.CACHE_FALLBACKS)],
        parallel_lane_forks=search_values[int(HSMProfileCounter.PARALLEL_LANE_FORKS)],
        backpressure_descents=search_values[
            int(HSMProfileCounter.BACKPRESSURE_DESCENTS)
        ],
        peak_active_lanes=search_values[int(HSMProfileCounter.PEAK_ACTIVE_LANES)],
        counter_overflow=counter_overflow,
    )
    licenses = program.action_licenses
    current_license = (
        licenses.valid
        & (licenses.root_boundary == request.target_boundary)
        & (licenses.classifier_id >= 0)
        & (licenses.action_id >= 0)
    )
    rule_candidate_mask = (
        jnp.zeros_like(telemetry.rule_candidate_mask)
        .at[
            jnp.maximum(licenses.classifier_id, 0),
            jnp.maximum(licenses.action_id, 0),
        ]
        .max(current_license, mode="drop")
    )
    boundary = request.target_boundary
    game_state = telemetry.game_state.replace(
        first_player=projection.current_player[0],
        current_player=projection.current_player[boundary],
        information_tokens=projection.information_tokens[boundary],
        life_tokens=projection.life_tokens[boundary],
        fireworks=projection.fireworks[boundary],
        discard_counts=projection.discard_counts[boundary],
        cards_remaining=(
            jnp.asarray(50, dtype=jnp.int16)
            - jnp.sum(
                (projection.card_birth_boundary >= 0)
                & (projection.card_birth_boundary <= boundary),
                dtype=jnp.int16,
            )
        ).astype(jnp.int8),
        final_turns_remaining=projection.final_turns_remaining[boundary],
        terminal=projection.terminal[boundary],
    )
    return telemetry.replace(
        semantic_result_valid=success_valid,
        failure_category=failure.category,
        failure_phase=failure.phase,
        outer_observer_seat=request.perspective_player,
        historical_actor_frames=jnp.sum(
            frame_is_historical_actor,
            dtype=jnp.int16,
        ),
        independent_outer_perspective_evaluations=jnp.asarray(1, dtype=jnp.int8),
        training_hierarchy_worlds_visited=hierarchy_worlds_visited[0],
        profiler_hierarchy_worlds_visited=hierarchy_worlds_visited[1],
        program=telemetry.program.replace(
            historical_roots=jnp.sum(historical_roots, dtype=jnp.int32),
            current_roots=jnp.sum(current_roots, dtype=jnp.int32),
            rule_candidates=jnp.sum(
                program.action_licenses.valid,
                dtype=jnp.int32,
            ),
            connections=jnp.sum(program.play_connections.valid, dtype=jnp.int32),
            obligations=jnp.sum(program.obligations.valid, dtype=jnp.int32),
            represented_decisions=represented_decisions,
            relevant_search_decisions=relevant_decisions,
            pruned_decisions=jnp.maximum(
                represented_decisions - relevant_decisions,
                0,
            ),
        ),
        search=search,
        decisions=ledger,
        game_state=game_state,
        legal_action_mask=request.legal_action_mask,
        action_classification=result.action_classification,
        rule_candidate_mask=rule_candidate_mask,
        mistaken_actions=result.mistaken_actions,
        card_notes=result.card_notes,
        modeled_self_beliefs=modeled_self_beliefs,
        capacity_diagnostics=result.capacity_diagnostics,
    )


def evaluate_profiled_catalogue_jax(
    archive: HSMArchiveState,
    request: HSMEvaluationRequest,
    *,
    capacity_manifest: CapacityManifest,
) -> HSMProfiledCatalogueComputation:
    """Compose one fixed-capacity all-action profiler evaluation as pure JAX."""

    from .contract import (
        HSMInvariantDefect,
        HSMProfiledCatalogueComputation,
        empty_hsm_profile_telemetry,
    )
    from .outcomes import profiled_catalogue_preflight_failure
    from .program import CompiledProgramInvariantDefect

    def structural_failure(
        defect: jnp.ndarray,
    ) -> HSMProfiledCatalogueComputation:
        published_defect = jnp.where(
            defect
            == jnp.asarray(
                int(CompiledProgramInvariantDefect.QUERY_DEPENDENCY_CYCLE),
                dtype=defect.dtype,
            ),
            jnp.asarray(
                int(HSMInvariantDefect.QUERY_DEPENDENCY_CYCLE),
                dtype=jnp.uint8,
            ),
            jnp.asarray(
                int(HSMInvariantDefect.MALFORMED_COMPILED_STRUCTURE),
                dtype=jnp.uint8,
            ),
        )
        failure = profiled_catalogue_preflight_failure(
            generation_id=archive.generation_id,
            request=request,
            defect=published_defect,
            topology_id=archive.num_players,
            capacity_manifest=capacity_manifest,
        )
        telemetry = empty_hsm_profile_telemetry().replace(
            failure_category=failure.category,
            failure_phase=failure.phase,
            outer_observer_seat=request.perspective_player,
            independent_outer_perspective_evaluations=jnp.asarray(
                1,
                dtype=jnp.int8,
            ),
        )
        return HSMProfiledCatalogueComputation(
            success_valid=jnp.asarray(False, dtype=jnp.bool_),
            failure_valid=jnp.asarray(True, dtype=jnp.bool_),
            failure=failure,
            telemetry=telemetry,
        )

    with jax.named_scope(PROFILE_CATALOGUE_HSM_SCOPE):
        projection = _project_observer_replay(
            archive,
            request,
            capacity_manifest=capacity_manifest,
        )
        boundary = _prepare_boundary(
            projection,
            request,
            capacity_manifest=capacity_manifest,
        )
        compilation, chronological_defect = _compile_chronological_knowledge(
            boundary,
            request,
            capacity_manifest=capacity_manifest,
            knowledge_queries_enabled=False,
        )

        def compile_semantics(_: None) -> HSMProfiledCatalogueComputation:
            multi_root, semantic_defect = _compile_multi_root_semantics(
                boundary,
                compilation,
                request,
                selected_action_id=None,
                capacity_manifest=capacity_manifest,
            )

            def solve(_: None) -> HSMProfiledCatalogueComputation:
                return _solve_and_project_profiled_catalogue(
                    boundary,
                    request,
                    compilation,
                    multi_root,
                    capacity_manifest=capacity_manifest,
                )

            return jax.lax.cond(
                semantic_defect
                == jnp.asarray(
                    int(CompiledProgramInvariantDefect.VALID),
                    dtype=semantic_defect.dtype,
                ),
                solve,
                lambda _: structural_failure(semantic_defect),
                operand=None,
            )

        return jax.lax.cond(
            chronological_defect
            == jnp.asarray(
                int(CompiledProgramInvariantDefect.VALID),
                dtype=chronological_defect.dtype,
            ),
            compile_semantics,
            lambda _: structural_failure(chronological_defect),
            operand=None,
        )


def _evaluate_selected_action_computation_jax(
    archive: HSMArchiveState,
    request: HSMEvaluationRequest,
    selected_action_id: jnp.ndarray,
    *,
    capacity_manifest: CapacityManifest,
    profile_all_actions: bool = False,
) -> HSMProfiledSelectedActionComputation:
    """Compose one fixed-capacity selected-action HSM and telemetry as pure JAX.

    The caller owns the outer ``jax.jit`` boundary. Keeping the four semantic
    regions in this one function lets training and profiling compile them as
    part of the surrounding production step while retaining named profiler
    regions.

    Args:
        archive: Fixed-shape HSM Archive State.
        request: Runtime evaluation coordinate, including Replay Boundary.
        selected_action_id: Runtime Canonical Action ID to classify.
        capacity_manifest: Static fixed-capacity selected-action layout.

    Returns:
        One complete selected-action success or typed structural failure.

    Raises:
        ValueError: If the manifest does not describe selected-action output.
    """

    from .contract import (
        HSMInvariantDefect,
        HSMProfiledSelectedActionComputation,
        HSMSelectedActionOutcome,
        SelectedActionMode,
        empty_hsm_profile_telemetry,
    )
    from .manifests import OutputMode
    from .outcomes import structural_preflight_failure_outcome
    from .program import CompiledProgramInvariantDefect

    if capacity_manifest.output_mode is not OutputMode.SELECTED_ACTION:
        raise ValueError("pure-JAX selected-action evaluation requires its manifest")

    def structural_failure(
        defect: jnp.ndarray,
    ) -> HSMProfiledSelectedActionComputation:
        published_defect = jnp.where(
            defect
            == jnp.asarray(
                int(CompiledProgramInvariantDefect.QUERY_DEPENDENCY_CYCLE),
                dtype=defect.dtype,
            ),
            jnp.asarray(
                int(HSMInvariantDefect.QUERY_DEPENDENCY_CYCLE),
                dtype=jnp.uint8,
            ),
            jnp.asarray(
                int(HSMInvariantDefect.MALFORMED_COMPILED_STRUCTURE),
                dtype=jnp.uint8,
            ),
        )
        outcome = structural_preflight_failure_outcome(
            generation_id=archive.generation_id,
            request=request,
            output_mode=SelectedActionMode(),
            selected_action_id=selected_action_id,
            defect=published_defect,
            topology_id=archive.num_players,
            capacity_manifest=capacity_manifest,
        )
        assert isinstance(outcome, HSMSelectedActionOutcome)
        telemetry = empty_hsm_profile_telemetry().replace(
            failure_category=outcome.failure.category,
            failure_phase=outcome.failure.phase,
            outer_observer_seat=request.perspective_player,
            independent_outer_perspective_evaluations=jnp.asarray(
                1,
                dtype=jnp.int8,
            ),
        )
        return HSMProfiledSelectedActionComputation(
            outcome=outcome,
            telemetry=telemetry,
        )

    with jax.named_scope(SELECTED_ACTION_HSM_SCOPE):
        projection = _project_observer_replay(
            archive,
            request,
            capacity_manifest=capacity_manifest,
        )
        boundary = _prepare_boundary(
            projection,
            request,
            capacity_manifest=capacity_manifest,
        )
        compilation, chronological_defect = _compile_chronological_knowledge(
            boundary,
            request,
            capacity_manifest=capacity_manifest,
            knowledge_queries_enabled=False,
        )

        def compile_semantics(_: None) -> HSMProfiledSelectedActionComputation:
            multi_root, semantic_defect = _compile_multi_root_semantics(
                boundary,
                compilation,
                request,
                None if profile_all_actions else selected_action_id,
                capacity_manifest=capacity_manifest,
            )

            def solve(_: None) -> HSMProfiledSelectedActionComputation:
                return _solve_and_project_selected_action(
                    boundary,
                    request,
                    compilation,
                    multi_root,
                    selected_action_id,
                    capacity_manifest=capacity_manifest,
                    profile_all_actions=profile_all_actions,
                )

            return jax.lax.cond(
                semantic_defect
                == jnp.asarray(
                    int(CompiledProgramInvariantDefect.VALID),
                    dtype=semantic_defect.dtype,
                ),
                solve,
                lambda _: structural_failure(semantic_defect),
                operand=None,
            )

        return jax.lax.cond(
            chronological_defect
            == jnp.asarray(
                int(CompiledProgramInvariantDefect.VALID),
                dtype=chronological_defect.dtype,
            ),
            compile_semantics,
            lambda _: structural_failure(chronological_defect),
            operand=None,
        )


def evaluate_profiled_selected_action_jax(
    archive: HSMArchiveState,
    request: HSMEvaluationRequest,
    selected_action_id: jnp.ndarray,
    *,
    capacity_manifest: CapacityManifest,
) -> HSMProfiledSelectedActionComputation:
    """Return a compact selected outcome and its same-run telemetry sidecar."""

    return _evaluate_selected_action_computation_jax(
        archive,
        request,
        selected_action_id,
        capacity_manifest=capacity_manifest,
        profile_all_actions=True,
    )


def evaluate_selected_action_jax(
    archive: HSMArchiveState,
    request: HSMEvaluationRequest,
    selected_action_id: jnp.ndarray,
    *,
    capacity_manifest: CapacityManifest,
) -> HSMSelectedActionOutcome:
    """Return the ordinary compact outcome without changing its public shape."""

    return _evaluate_selected_action_computation_jax(
        archive,
        request,
        selected_action_id,
        capacity_manifest=capacity_manifest,
        profile_all_actions=False,
    ).outcome


def evaluate_hsm_staged(
    archive: HSMArchiveState,
    request: HSMEvaluationRequest,
    *,
    output_mode: FullDiagnosticMode,
    selected_action_id: None,
    executor: HSMStageExecution,
    capacity_manifest: CapacityManifest,
) -> HSMFullDiagnosticOutcome:
    """Evaluate full diagnostics through the retained four-stage host lifecycle.

    Args:
        archive: HSM Archive State selected for evaluation.
        request: Complete observer-relative evaluation coordinate.
        output_mode: Static full-diagnostic output contract.
        selected_action_id: Must be ``None`` for full diagnostics.
        executor: Lifecycle boundary used to run each shared stage.
        capacity_manifest: Automatically selected static capacity identity.

    Returns:
        Complete full-diagnostic success or canonical typed failure.

    Raises:
        ValueError: If the Capacity Manifest does not match the request.
        TypeError: If selected-action production reaches this host-only seam.
    """

    from .contract import (
        FullDiagnosticMode,
        HSMInvariantDefect,
    )
    from .manifests import OutputMode
    from .outcomes import structural_preflight_failure_outcome
    from .program import CompiledProgramInvariantDefect

    if (
        not isinstance(output_mode, FullDiagnosticMode)
        or selected_action_id is not None
    ):
        raise TypeError(
            "selected-action evaluation is pure JAX and cannot use the host stage "
            "executor"
        )
    if (
        capacity_manifest.topology.num_players != int(archive.num_players)
        or capacity_manifest.output_mode is not OutputMode.FULL_DIAGNOSTIC
    ):
        raise ValueError("capacity manifest does not match the canonical HSM request")

    begin_request = getattr(executor, "begin_request", None)
    if begin_request is not None:
        begin_request()
    boundary_zero = (
        int(request.target_boundary) == 0 and int(request.evidence_boundary) == 0
    )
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
    boundary = _prepare_boundary(
        projection,
        request,
        capacity_manifest=capacity_manifest,
    )
    compilation, chronological_defect = executor.execute(
        HSMExecutionStage.CHRONOLOGICAL_KNOWLEDGE_COMPILATION,
        chronological_operation,
        boundary,
        request,
        capacity_manifest=capacity_manifest,
    )
    if int(chronological_defect) != int(CompiledProgramInvariantDefect.VALID):
        defect = chronological_defect
    else:
        multi_root, multi_root_defect = executor.execute(
            HSMExecutionStage.MULTI_ROOT_SEMANTIC_COMPILATION,
            semantic_operation,
            boundary,
            compilation,
            request,
            capacity_manifest=capacity_manifest,
        )
        if int(multi_root_defect) == int(CompiledProgramInvariantDefect.VALID):
            solve_operation = (
                _solve_and_project_boundary_zero_full_diagnostic
                if boundary_zero
                else _solve_and_project_full_diagnostic
            )
            solve_operation = _bind_full_diagnostic_exact_operation(
                solve_operation,
                request=request,
                capacity_manifest=capacity_manifest,
            )
            exact_computation = executor.execute(
                HSMExecutionStage.EXACT_SOLVING_RESULT_PROJECTION,
                solve_operation,
                projection,
                request,
                compilation,
                multi_root,
                capacity_manifest=capacity_manifest,
            )
            return _publish_full_diagnostic_exact_computation(
                exact_computation,
                request,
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
