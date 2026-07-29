"""Reproducible HSM profiler."""

from __future__ import annotations

import argparse
import math
import sys
from contextlib import nullcontext
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from time import monotonic, perf_counter_ns
from typing import Any, Callable

import jax
import jax.numpy as jnp
import jaxmarl

from llm_hanabi.game_seed import key_from_game_seed, runtime_key_from_game_seed

from . import api
from . import profile_instrumentation as _profile_instrumentation
from .config import semantic_profile_from_config
from .contract import (
    FullDiagnosticMode,
    HSMEvaluationFailureCategory,
    HSMEvaluationPhase,
)
from .evaluation import evaluation_generation_id
from .profile_instrumentation import (
    HSMStageMeasurement,
    HSMWorkMeasurements,
    InstrumentedArchiveReplaySpine,
    MeasurementCounter,
    ProfileTraceCapture,
    collect_profile_trace,
    unavailable_stage_measurements,
    unavailable_work_measurements,
)
from .profile_supervisor import (
    DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    DEFAULT_MEMORY_LIMIT_BYTES,
    DEFAULT_SAMPLE_INTERVAL_SECONDS,
    DEFAULT_TERMINATION_GRACE_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
    ProfileWorkerFailureKind,
    ProfileWorkerPhase,
)
from .pipeline import HSMExecutionStage, HSMStageEvent, HSMStageTiming
from .workflow_adapters import JAXMARLHSMAdapter

UINT32_MAX = _profile_instrumentation.UINT32_MAX


class TraversalSource(Enum):
    """Deterministic source used to select traversal actions."""

    POLICY = "policy"
    PRESET = "preset"
    MANUAL = "manual"


@dataclass(frozen=True)
class ProfileConfig:
    """Coordinates and traversal selection for one profiling run.

    Attributes:
        run_seed: Stable seed anchor for the run.
        game_index: Non-negative offset within the run.
        replay_boundary: Boundary at which the sole HSM evaluation occurs.
        policy_path: Optional trained-policy checkpoint directory.
        config_path: Optional saved policy configuration override.
        model_seed: Non-negative policy checkpoint seed.
        preset_action_ids: Optional exact sequence of Canonical Action IDs.
        manual: Whether to prompt for authority-legal actions.
        detail: Whether the report includes detailed measurements.
        num_players: Number of players in the profiling game.
        memory_limit_bytes: Combined worker process-tree RSS ceiling.
        timeout_seconds: Whole-command wall-time ceiling.
        heartbeat_interval_seconds: Standard-output progress interval.
        sample_interval_seconds: Process-tree resource sampling interval.
        termination_grace_seconds: Graceful process-group shutdown allowance.
        timeline: Whether to collect an explicit JAX/Perfetto timeline.
        timeline_directory: Requested persistent timeline output directory.
    """

    run_seed: int = 0
    game_index: int = 0
    replay_boundary: int = 0
    policy_path: Path | None = None
    config_path: Path | None = None
    model_seed: int = 0
    preset_action_ids: tuple[int, ...] | None = None
    manual: bool = False
    detail: bool = False
    num_players: int = 2
    memory_limit_bytes: int = DEFAULT_MEMORY_LIMIT_BYTES
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    heartbeat_interval_seconds: float = DEFAULT_HEARTBEAT_INTERVAL_SECONDS
    sample_interval_seconds: float = DEFAULT_SAMPLE_INTERVAL_SECONDS
    termination_grace_seconds: float = DEFAULT_TERMINATION_GRACE_SECONDS
    timeline: bool = False
    timeline_directory: Path | None = None

    def __post_init__(self) -> None:
        if (
            min(self.run_seed, self.game_index, self.replay_boundary, self.model_seed)
            < 0
        ):
            raise ValueError(
                "Run Seed, Game Index, Replay Boundary, and Model Seed must be "
                "non-negative"
            )
        if (
            self.policy_path is None
            and self.preset_action_ids is None
            and not self.manual
        ):
            raise ValueError("at least one traversal source must be supplied")
        if self.num_players < 2 or self.num_players > 5:
            raise ValueError("standard Hanabi requires two to five players")
        if self.memory_limit_bytes <= 0:
            raise ValueError("memory limit must be positive")
        timing_limits = (
            self.timeout_seconds,
            self.heartbeat_interval_seconds,
            self.sample_interval_seconds,
            self.termination_grace_seconds,
        )
        if not all(math.isfinite(value) and value > 0 for value in timing_limits):
            raise ValueError("profiler timing limits must be positive and finite")
        if self.timeline_directory is not None and not self.timeline:
            raise ValueError("timeline directory requires --timeline")

    @property
    def game_seed(self) -> int:
        """Return the reproducible Game Seed selected by this run."""

        return self.run_seed + self.game_index


def resolve_traversal_source(config: ProfileConfig) -> TraversalSource:
    """Resolve the documented policy, preset, then manual precedence."""

    if config.policy_path is not None:
        return TraversalSource.POLICY
    if config.preset_action_ids is not None:
        return TraversalSource.PRESET
    return TraversalSource.MANUAL


@dataclass(frozen=True)
class ProfileRun:
    """Completed host-facing profile result."""

    success: bool
    report: str
    failure_kind: ProfileWorkerFailureKind | None = None
    timings: dict[str, float | None] = field(default_factory=dict)


def _seconds(start_ns: int, end_ns: int) -> float:
    return (end_ns - start_ns) / 1_000_000_000


def _current_authority_agent(env: Any, state: Any) -> tuple[int, int, str]:
    actor_seat = int(jnp.argmax(state.cur_player_idx))
    roster_player = int(state.seat_order[actor_seat])
    return actor_seat, roster_player, env.agents[roster_player]


def _select_traversal_action(
    *,
    source: TraversalSource,
    config: ProfileConfig,
    boundary_index: int,
    authority_agent: str,
    roster_player: int,
    authority_legal: Any,
    action_encoding: dict[int, Any],
    observations: Any,
    policy: Any,
    hidden_states: list[Any] | None,
    runtime_key: Any,
    input_fn: Callable[[str], str],
) -> tuple[int, Any]:
    """Select one action from the resolved source without changing authority."""

    if source is TraversalSource.PRESET:
        assert config.preset_action_ids is not None
        return int(config.preset_action_ids[boundary_index]), runtime_key
    if source is TraversalSource.POLICY:
        assert policy is not None and hidden_states is not None
        runtime_key, policy_key = jax.random.split(runtime_key)
        decision = policy.greedy_action(
            observation=observations[authority_agent],
            legal_actions=authority_legal,
            hidden_state=hidden_states[roster_player],
            done=False,
            rng=policy_key,
        )
        hidden_states[roster_player] = decision.hidden_state
        return int(decision.action_index), runtime_key

    legal_ids = tuple(
        int(index) for index in jnp.flatnonzero(authority_legal[:-1]).tolist()
    )
    legal_actions = ", ".join(
        f"{action_id}={action_encoding.get(action_id, action_id)}"
        for action_id in legal_ids
    )
    while True:
        try:
            action = int(
                input_fn(
                    f"Boundary {boundary_index}; legal Canonical Action IDs "
                    f"{legal_actions}: "
                )
            )
        except (TypeError, ValueError):
            continue
        if action in legal_ids:
            return action, runtime_key


def _evaluate_full_diagnostic(
    hsm: api.HSMImplementation[Any],
    archive: Any,
    legal_action_mask: Any,
    *,
    replay_boundary: int,
    perspective_player: int,
    action_count: int,
    profile: Any,
) -> Any:
    """Evaluate the runner's equal-boundary full diagnostic publicly."""

    return api.evaluate_hsm(
        hsm,
        archive,
        target_boundary=jnp.asarray(replay_boundary, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(replay_boundary, dtype=jnp.int16),
        perspective_player=jnp.asarray(perspective_player, dtype=jnp.int8),
        action_count=jnp.asarray(action_count, dtype=jnp.int8),
        noop_action_id=jnp.asarray(action_count - 1, dtype=jnp.int8),
        legal_action_mask=legal_action_mask,
        semantic_profile=profile,
        output_mode=FullDiagnosticMode(),
    )


def _knowledge_reuse_report_rows(
    work: HSMWorkMeasurements,
) -> tuple[str, ...]:
    """Render the stable exact-knowledge reuse measurement rows."""

    return (
        (
            "Knowledge Frame Solve Requests: "
            f"{_render_measurement(work.knowledge_frame_solve_requests)}"
        ),
        (
            "Knowledge Frame Cache Hits: "
            f"{_render_measurement(work.knowledge_frame_cache_hits)}"
        ),
        (
            "Knowledge Frame Cache Misses: "
            f"{_render_measurement(work.knowledge_frame_cache_misses)}"
        ),
        (
            "Knowledge Frame Cache Fallbacks: "
            f"{_render_measurement(work.knowledge_frame_cache_fallbacks)}"
        ),
        (
            "Knowledge Query Cache Hits: "
            f"{_render_measurement(work.knowledge_query_cache_hits)}"
        ),
        (
            "Knowledge Query Cache Misses: "
            f"{_render_measurement(work.knowledge_query_cache_misses)}"
        ),
        (
            "Knowledge Query Cache Fallbacks: "
            f"{_render_measurement(work.knowledge_query_cache_fallbacks)}"
        ),
        (
            "Cardinality Passes Avoided: "
            f"{_render_measurement(work.cardinality_passes_avoided)}"
        ),
        (
            "Cardinality Propagation Passes: "
            f"{_render_measurement(work.cardinality_propagation_passes)}"
        ),
    )


def _render_measurement(counter: MeasurementCounter | None) -> str:
    """Render one available, disabled, overflowed, or unavailable counter."""

    return "n/a" if counter is None else counter.render()


def _matching_report_rows(
    work: HSMWorkMeasurements,
) -> tuple[str, ...]:
    """Render stable copy-feasibility matching measurement rows."""

    return (
        f"Matching Requests: {_render_measurement(work.matching_requests)}",
        (
            "Complete Matching Traversals: "
            f"{_render_measurement(work.complete_matching_traversals)}"
        ),
        (
            "Exact Matching Reused Results: "
            f"{_render_measurement(work.exact_matching_reused_results)}"
        ),
        (
            "Supported Identity Edges: "
            f"{_render_measurement(work.supported_identity_edges)}"
        ),
        (
            "Matching Avoided Duplicate Work: "
            f"{_render_measurement(work.matching_avoided_duplicate_work)}"
        ),
    )


def _format_success_report(
    config: ProfileConfig,
    *,
    acting_roster_player: int,
    timings: dict[str, float],
    report_materialization_seconds: float,
    work: HSMWorkMeasurements,
    stage_measurements: tuple[HSMStageMeasurement, ...],
    shared_stage_timings: tuple[HSMStageTiming, ...],
    cache_state: str,
    timeline_path: Path | None = None,
) -> str:
    """Render the stable successful HSM Profiler report.

    Args:
        config: Run coordinates and requested observational features.
        acting_roster_player: Roster Player whose turn follows the target boundary.
        timings: Host durations keyed by stable outer phase name.
        report_materialization_seconds: Time spent building the host report.
        work: Exact or explicitly unavailable work measurements.
        stage_measurements: Optional timeline-derived semantic stage durations.
        shared_stage_timings: Shared executable lifecycle measurements.
        cache_state: Human-readable JAX/XLA compilation-cache state.
        timeline_path: Final persistent trace artifact when collection succeeded.

    Returns:
        A newline-terminated terminal report.
    """

    phase_rows = (
        ("Startup", "startup"),
        ("Preparation", "preparation"),
        ("Traversal", "traversal"),
        ("Lowering", "lowering"),
        ("Compilation", "compilation"),
        ("Single Evaluation", "evaluation"),
        ("Final Synchronization", "synchronization"),
    )
    available_phases = [
        (label, timings[key]) for label, key in phase_rows if timings[key] >= 0
    ]
    slowest_label, slowest_seconds = max(available_phases, key=lambda item: item[1])
    additive_total = (
        sum(duration for _, duration in available_phases)
        + report_materialization_seconds
    )
    stage_by_name = {stage.name: stage.elapsed_seconds for stage in stage_measurements}
    for timing in shared_stage_timings:
        stage_by_name.setdefault(
            timing.stage.value,
            timing.lowering_seconds
            + timing.compilation_seconds
            + timing.evaluation_seconds
            + timing.synchronization_seconds,
        )

    def stage_duration(stage: HSMExecutionStage) -> str:
        elapsed = stage_by_name.get(stage.value)
        return "n/a" if elapsed is None else f"{elapsed:.3f} s"

    available_stages = [
        (stage, stage_by_name.get(stage.value))
        for stage in HSMExecutionStage
        if stage_by_name.get(stage.value) is not None
    ]
    if available_stages:
        slowest_stage, slowest_stage_seconds = max(
            available_stages,
            key=lambda item: item[1],
        )
        slowest_hsm_stage = f"{slowest_stage.value} ({slowest_stage_seconds:.3f} s)"
    else:
        slowest_hsm_stage = "n/a"
    shared_timing_rows = tuple(
        (
            f"{timing.stage.value:<45}"
            f"{timing.lowering_seconds:>10.3f} s"
            f"{timing.compilation_seconds:>10.3f} s"
            f"{timing.evaluation_seconds:>10.3f} s"
            f"{timing.synchronization_seconds:>10.3f} s"
            f"{sum((timing.lowering_seconds, timing.compilation_seconds, timing.evaluation_seconds, timing.synchronization_seconds)):>10.3f} s"
        )
        for timing in shared_stage_timings
    )
    exact_timing = next(
        (
            timing
            for timing in shared_stage_timings
            if timing.stage is HSMExecutionStage.EXACT_SOLVING_RESULT_PROJECTION
        ),
        None,
    )
    branches = work.branches
    if (
        exact_timing is None
        or branches is None
        or branches.disabled
        or branches.overflowed
        or branches.value == 0
    ):
        average_branch_time = (
            "Average Branch Time "
            "(Exact Solver dispatch + synchronization elapsed / Branches): n/a"
        )
    else:
        exact_elapsed = (
            exact_timing.evaluation_seconds + exact_timing.synchronization_seconds
        )
        average_branch_time = (
            "Average Branch Time "
            "(Exact Solver dispatch + synchronization elapsed / "
            f"{branches.value} Branches): "
            f"{exact_elapsed / branches.value * 1_000:.3f} ms"
        )
    rows = [
        "HSM PROFILER",
        "Result: OK",
        f"Measurements: {'OVERFLOWED' if work.overflowed else 'COMPLETE'}",
        "",
        "RUN",
        f"Run Seed: {config.run_seed}",
        f"Game Index: {config.game_index}",
        f"Game Seed: {config.game_seed}",
        f"Replay Boundary: {config.replay_boundary}",
        f"Acting Roster Player: {acting_roster_player}",
        f"Traversal Source: {resolve_traversal_source(config).value}",
        f"Instrumentation Mode: {'detailed' if config.detail else 'counters'}",
        (
            (
                f"Timeline: {timeline_path}"
                if timeline_path is not None
                else (
                    "Timeline: n/a "
                    f"(requested directory: {config.timeline_directory})"
                )
            )
            if config.timeline
            else "Timeline: disabled"
        ),
        "",
        "TIMING",
        f"Startup: {timings['startup']:.3f} s",
        f"Preparation: {timings['preparation']:.3f} s",
        f"Traversal: {timings['traversal']:.3f} s",
        (
            "Lowering: n/a"
            if timings["lowering"] < 0
            else f"Lowering: {timings['lowering']:.3f} s"
        ),
        (
            "JAX / XLA Compilation: n/a"
            if timings["compilation"] < 0
            else f"JAX / XLA Compilation: {timings['compilation']:.3f} s"
        ),
        f"JAX / XLA Compilation Cache: {cache_state}",
        f"Single Evaluation: {timings['evaluation']:.3f} s",
        f"Final Synchronization: {timings['synchronization']:.3f} s",
        f"Host Report Materialization: {report_materialization_seconds:.3f} s",
        f"Additive Total: {additive_total:.3f} s",
        f"Slowest Run Phase: {slowest_label} ({slowest_seconds:.3f} s)",
        "HSM attribution may overlap and does not sum to elapsed time.",
        (
            "Observer Replay Projection: "
            f"{stage_duration(HSMExecutionStage.OBSERVER_REPLAY_PROJECTION)}"
        ),
        (
            "Chronological Knowledge Compilation: "
            f"{stage_duration(HSMExecutionStage.CHRONOLOGICAL_KNOWLEDGE_COMPILATION)}"
        ),
        (
            "Multi-Root Semantic Compilation: "
            f"{stage_duration(HSMExecutionStage.MULTI_ROOT_SEMANTIC_COMPILATION)}"
        ),
        (
            "Exact Solving / Result Projection: "
            f"{stage_duration(HSMExecutionStage.EXACT_SOLVING_RESULT_PROJECTION)}"
        ),
        f"Slowest HSM Stage: {slowest_hsm_stage}",
        "",
        "SHARED HSM STAGE LIFECYCLE",
        (
            f"{'Stage':<45}{'Lower':>12}{'Compile':>12}"
            f"{'Dispatch':>12}{'Sync':>12}{'Total':>12}"
        ),
        *(shared_timing_rows or ("n/a",)),
        "",
        "WORK",
        "  PROGRAM CONSTRUCTION",
        f"Compiler Rows Emitted: {_render_measurement(work.compiler_rows_emitted)}",
        f"Compiler Rows Retained: {_render_measurement(work.compiler_rows_retained)}",
        f"Historical Roots: {_render_measurement(work.history_roots)}",
        f"Convention Sources: {_render_measurement(work.convention_sources)}",
        "",
        "  INVARIANTS & MISTAKEN ACTION FIXED POINT",
        "Invariant Handling: n/a",
        (
            "Mistaken Action Pass Bound: "
            f"{_render_measurement(work.mistaken_action_pass_bound)}"
        ),
        (
            "Correctness Capacity Pressure: "
            f"{_render_measurement(work.correctness_capacity_pressure)}"
        ),
        f"Mistaken Actions: {_render_measurement(work.mistaken_actions)}",
        "",
        "  BACKWARDS SLICING",
        f"Slice Roots: {_render_measurement(work.slice_roots)}",
        f"Backwards-Sliced Items: {_render_measurement(work.backwards_sliced_items)}",
        "",
        "  PROPAGATION & CANONICALIZATION",
        (
            "Propagation-Settled Queries: "
            f"{_render_measurement(work.propagation_settled_queries)}"
        ),
        (
            "Propagation-Executed Queries: "
            f"{_render_measurement(work.propagation_executed_queries)}"
        ),
        f"Semantic Don't-Cares: {_render_measurement(work.semantic_dont_cares)}",
        f"Residual Merges: {_render_measurement(work.residual_merges)}",
        f"Diagnosis Merges: {_render_measurement(work.diagnosis_merges)}",
        "",
        "  EXACT SOLVER",
        f"Relevant Solver Decisions: {_render_measurement(work.solver_decisions)}",
        f"Exact Queries: {_render_measurement(work.exact_queries)}",
        f"Witness Results: {_render_measurement(work.witness_results)}",
        f"Exhaustion Results: {_render_measurement(work.exhaustion_results)}",
        f"Branches: {_render_measurement(work.branches)}",
        f"Impossible Children: {_render_measurement(work.impossible_children)}",
        f"Backpressure Events: {_render_measurement(work.backpressure_events)}",
        average_branch_time,
        "",
        "  CACHE BEHAVIOR",
        f"Cache Hits: {_render_measurement(work.cache_hits)}",
        f"Cache Misses: {_render_measurement(work.cache_misses)}",
        f"Cache Fallbacks: {_render_measurement(work.cache_fallbacks)}",
        "",
        "  KNOWLEDGE FRAME & CARDINALITY",
        *_knowledge_reuse_report_rows(work),
        "",
        "  COPY-FEASIBILITY MATCHING",
        *_matching_report_rows(work),
        "",
        "  COMPLETED-STATE REUSE",
        f"Completed-State Reuse: {_render_measurement(work.cache_hits)}",
        f"Completed Branches: {_render_measurement(work.completed_branches)}",
        (
            "Distinct Guards Added After Reuse: "
            f"{_render_measurement(work.distinct_guard_reuses)}"
        ),
        f"Branch Releases: {_render_measurement(work.branch_releases)}",
        f"Peak Active Lanes: {_render_measurement(work.peak_active_lanes)}",
        "",
        "  HSM RESULT PROJECTION",
        (
            "Completed Interpretations: "
            f"{_render_measurement(work.completed_interpretations)}"
        ),
        (
            "Distinct Physical Guards: "
            f"{_render_measurement(work.distinct_physical_guards)}"
        ),
        f"Retained Diagnoses: {_render_measurement(work.retained_diagnoses)}",
    ]
    if config.detail:
        rows.extend(
            (
                f"Evaluation Invocations: {work.evaluation_invocations.render()}",
                (
                    "Transition Capacity: "
                    f"{_render_measurement(work.transition_capacity)}"
                ),
                f"Card Capacity: {_render_measurement(work.card_capacity)}",
                (
                    "Connection Capacity: "
                    f"{_render_measurement(work.connection_capacity)}"
                ),
                (
                    "Obligation Capacity: "
                    f"{_render_measurement(work.obligation_capacity)}"
                ),
                (
                    "Child Span Observer Replay Projection: "
                    f"{stage_duration(HSMExecutionStage.OBSERVER_REPLAY_PROJECTION)}"
                ),
                (
                    "Child Span Chronological Compilation: "
                    + stage_duration(
                        HSMExecutionStage.CHRONOLOGICAL_KNOWLEDGE_COMPILATION
                    )
                ),
                (
                    "Child Span Exact Solver / Result Projection: "
                    + stage_duration(HSMExecutionStage.EXACT_SOLVING_RESULT_PROJECTION)
                ),
            )
        )
    return "\n".join(rows) + "\n"


def _format_failure_report(
    config: ProfileConfig,
    *,
    failure: str,
    message: str,
    timings: dict[str, float | None],
) -> str:
    """Render a privacy-safe profiler failure before exact result projection.

    Args:
        config: Run coordinates and traversal configuration.
        failure: Stable parent-owned failure label.
        message: Privacy-safe explanation of the failure.
        timings: Available host durations keyed by outer phase name.

    Returns:
        A newline-terminated failure report.
    """

    def timing(name: str) -> str:
        value = timings.get(name)
        return "n/a" if value is None else f"{value:.3f} s"

    rows = (
        "HSM PROFILER",
        "Result: FAILED",
        "Measurements: COMPLETE",
        f"Failure: {failure}",
        f"Reason: {message}",
        "",
        "RUN",
        f"Run Seed: {config.run_seed}",
        f"Game Index: {config.game_index}",
        f"Game Seed: {config.game_seed}",
        f"Replay Boundary: {config.replay_boundary}",
        f"Traversal Source: {resolve_traversal_source(config).value}",
        "",
        "TIMING",
        f"Startup: {timing('startup')}",
        f"Preparation: {timing('preparation')}",
        f"Traversal: {timing('traversal')}",
        f"Lowering: {timing('lowering')}",
        f"JAX / XLA Compilation: {timing('compilation')}",
        "JAX / XLA Compilation Cache: unknown",
        f"Single Evaluation: {timing('evaluation')}",
        f"Final Synchronization: {timing('synchronization')}",
        f"Host Report Materialization: {timing('materialization')}",
    )
    return "\n".join(rows) + "\n"


def _format_hsm_failure_report(
    config: ProfileConfig,
    *,
    outcome: Any,
    timings: dict[str, float | None],
    work: HSMWorkMeasurements,
) -> str:
    """Render a complete typed HSM Evaluation Failure without partial results.

    Args:
        config: Run coordinates and requested detail mode.
        outcome: Canonical typed failure outcome.
        timings: Available host durations keyed by outer phase name.
        work: Exact or explicitly unavailable work measurements.

    Returns:
        A newline-terminated typed failure report.
    """

    failure = outcome.failure
    try:
        category = HSMEvaluationFailureCategory(int(failure.category)).name
    except ValueError:
        category = f"UNKNOWN_{int(failure.category)}"
    try:
        phase = HSMEvaluationPhase(int(failure.phase)).name
    except ValueError:
        phase = f"UNKNOWN_{int(failure.phase)}"
    base = _format_failure_report(
        config,
        failure="HSM_EVALUATION_FAILURE",
        message="full diagnostic evaluation returned a typed failure",
        timings=timings,
    ).rstrip()
    rows = [
        base,
        f"Category: {category}",
        f"Phase: {phase}",
        ("Invariant Defects: " f"{int(failure.invariant_failure.count)}"),
        ("Unsatisfiable Core Entries: " f"{int(failure.unsatisfiable_core.count)}"),
    ]
    if config.detail:
        rows.extend(
            (
                f"Topology Players: {int(failure.topology_id)}",
                f"Semantic Profile ID: {int(failure.semantic_profile_id)}",
            )
        )
        invariant = failure.invariant_failure
        for index in range(int(invariant.count)):
            rows.append(
                f"Invariant Row {index + 1}: "
                f"defect={int(invariant.defect[index])}, "
                f"transition={int(invariant.transition_index[index])}, "
                f"rule={int(invariant.rule_index[index])}, "
                f"subject={int(invariant.subject_index[index])}, "
                f"evidence={int(invariant.evidence_boundary[index])}, "
                f"provenance={int(invariant.provenance_id[index])}"
            )
        core = failure.unsatisfiable_core
        for index in range(int(core.count)):
            rows.append(
                f"Core Row {index + 1}: "
                f"kind={int(core.coordinate_kind[index])}, "
                f"transition={int(core.transition_index[index])}, "
                f"rule={int(core.rule_index[index])}, "
                f"subject={int(core.subject_index[index])}, "
                f"evidence={int(core.evidence_boundary[index])}, "
                f"provenance={int(core.provenance_id[index])}"
            )
        if int(core.count):
            rows.append(f"Core Subset-Minimal: {bool(core.subset_minimal)}")

    rows.extend(
        (
            "",
            "WORK",
            f"Evaluation Invocations: {work.evaluation_invocations.render()}",
            (
                "Compiler Rows Emitted: "
                f"{_render_measurement(work.compiler_rows_emitted)}"
            ),
            (
                "Compiler Rows Retained: "
                f"{_render_measurement(work.compiler_rows_retained)}"
            ),
            f"Historical Roots: {_render_measurement(work.history_roots)}",
            f"Convention Sources: {_render_measurement(work.convention_sources)}",
            (
                "Mistaken Action Pass Bound: "
                f"{_render_measurement(work.mistaken_action_pass_bound)}"
            ),
            f"Slice Roots: {_render_measurement(work.slice_roots)}",
            (
                "Backwards-Sliced Items: "
                f"{_render_measurement(work.backwards_sliced_items)}"
            ),
            (
                "Propagation-Settled Queries: "
                f"{_render_measurement(work.propagation_settled_queries)}"
            ),
            (
                "Propagation-Executed Queries: "
                f"{_render_measurement(work.propagation_executed_queries)}"
            ),
            f"Exact Queries: {_render_measurement(work.exact_queries)}",
            (
                "Relevant Solver Decisions: "
                f"{_render_measurement(work.solver_decisions)}"
            ),
            (
                "Completed Interpretations: "
                f"{_render_measurement(work.completed_interpretations)}"
            ),
            (
                "Distinct Physical Guards: "
                f"{_render_measurement(work.distinct_physical_guards)}"
            ),
            f"Witness Results: {_render_measurement(work.witness_results)}",
            f"Exhaustion Results: {_render_measurement(work.exhaustion_results)}",
            f"Branches: {_render_measurement(work.branches)}",
            (
                "Impossible Children: "
                f"{_render_measurement(work.impossible_children)}"
            ),
            (
                "Semantic Don't-Cares: "
                f"{_render_measurement(work.semantic_dont_cares)}"
            ),
            f"Residual Merges: {_render_measurement(work.residual_merges)}",
            f"Diagnosis Merges: {_render_measurement(work.diagnosis_merges)}",
            (
                "Correctness Capacity Pressure: "
                f"{_render_measurement(work.correctness_capacity_pressure)}"
            ),
            (
                "Backpressure Events: "
                f"{_render_measurement(work.backpressure_events)}"
            ),
            f"Cache Hits: {_render_measurement(work.cache_hits)}",
            f"Cache Misses: {_render_measurement(work.cache_misses)}",
            f"Cache Fallbacks: {_render_measurement(work.cache_fallbacks)}",
            *_knowledge_reuse_report_rows(work),
            *_matching_report_rows(work),
            f"Completed Branches: {_render_measurement(work.completed_branches)}",
            (
                "Distinct Guards Added After Reuse: "
                f"{_render_measurement(work.distinct_guard_reuses)}"
            ),
            f"Branch Releases: {_render_measurement(work.branch_releases)}",
            f"Peak Active Lanes: {_render_measurement(work.peak_active_lanes)}",
            f"Retained Diagnoses: {_render_measurement(work.retained_diagnoses)}",
            f"Mistaken Actions: {_render_measurement(work.mistaken_actions)}",
        )
    )
    report = "\n".join(rows) + "\n"
    if work.overflowed:
        report = report.replace("Measurements: COMPLETE", "Measurements: OVERFLOWED", 1)
    return report


def run_profile(
    config: ProfileConfig,
    *,
    implementation: api.HSMImplementation[Any] | None = None,
    input_fn: Callable[[str], str] = input,
    policy_loader: Callable[..., Any] | None = None,
    clock_ns: Callable[[], int] = perf_counter_ns,
    phase_callback: Callable[[ProfileWorkerPhase], None] = lambda phase: None,
    stage_callback: Callable[[HSMStageEvent], None] = lambda event: None,
) -> ProfileRun:
    """Traverse one JAXMARL game and evaluate exactly one Replay Boundary.

    Args:
        config: Reproducible coordinates and traversal source.
        implementation: Separately selected HSM implementation. The command
            supplies the instrumented implementation; callers may provide
            another implementation at this public HSM boundary.
        input_fn: Manual-input boundary used only for manual traversal.
        policy_loader: Repository trained-policy loader boundary accepting the
            checkpoint folder, saved-config override, and Model Seed.
        clock_ns: Monotonic host clock used for additive timing attribution.
        phase_callback: Structured observer for worker phase transitions.
        stage_callback: Observer for the active shared HSM stage lifecycle.

    Returns:
        Stable host-facing report and success status.
    """

    phase_callback(ProfileWorkerPhase.STARTUP)
    started = clock_ns()
    env = jaxmarl.make("hanabi", num_agents=config.num_players)
    startup_finished = clock_ns()
    phase_callback(ProfileWorkerPhase.PREPARATION)

    selected_source = resolve_traversal_source(config)
    if selected_source is TraversalSource.PRESET and (
        config.preset_action_ids is None
        or len(config.preset_action_ids) != config.replay_boundary
    ):
        raise ValueError(
            "preset Canonical Action IDs must have exactly Replay Boundary entries"
        )

    game_key = key_from_game_seed(config.game_seed)
    observations, state = env.reset(game_key)
    jax.block_until_ready(state)
    hsm = implementation or InstrumentedArchiveReplaySpine(
        detail=config.detail,
        stage_observer=stage_callback,
    )
    instrumented = isinstance(hsm, InstrumentedArchiveReplaySpine)
    adapter = JAXMARLHSMAdapter(hsm)
    archive = adapter.initialize_archive_from_state(
        generation_id=evaluation_generation_id(game_key),
        state=state,
    )
    runtime_key = runtime_key_from_game_seed(config.game_seed)
    policy = None
    hidden_states = None
    if selected_source is TraversalSource.POLICY:
        if policy_loader is None:
            from obl.obl_train.eval_inference import load_eval_inference_policy

            policy_loader = load_eval_inference_policy
        assert config.policy_path is not None
        policy = policy_loader(
            config.policy_path,
            config_path=config.config_path,
            model_seed=config.model_seed,
        )
        policy_players = getattr(getattr(policy, "env", None), "num_agents", None)
        if policy_players is not None and int(policy_players) != config.num_players:
            raise ValueError("policy topology does not match the profiling game")
        hidden_states = [
            policy.initial_hidden_state(batch_size=1) for _ in range(config.num_players)
        ]
    preparation_finished = clock_ns()
    phase_callback(ProfileWorkerPhase.TRAVERSAL)

    for boundary_index in range(config.replay_boundary):
        _, roster_player, authority_agent = _current_authority_agent(env, state)
        authority_legal = env.get_legal_moves(state)[authority_agent].astype(jnp.bool_)
        action, runtime_key = _select_traversal_action(
            source=selected_source,
            config=config,
            boundary_index=boundary_index,
            authority_agent=authority_agent,
            roster_player=roster_player,
            authority_legal=authority_legal,
            action_encoding=getattr(env, "action_encoding", {}),
            observations=observations,
            policy=policy,
            hidden_states=hidden_states,
            runtime_key=runtime_key,
            input_fn=input_fn,
        )

        action_is_legal = (
            action >= 0
            and action < authority_legal.shape[0] - 1
            and bool(authority_legal[action])
        )
        if not action_is_legal:
            failed = clock_ns()
            phase_callback(ProfileWorkerPhase.REPORT_MATERIALIZATION)
            report = _format_failure_report(
                config,
                failure=(
                    "POLICY_ILLEGAL_ACTION"
                    if selected_source is TraversalSource.POLICY
                    else "TRAVERSAL_ILLEGAL_ACTION"
                ),
                message=f"Canonical Action ID {action} is not authority-legal",
                timings={
                    "startup": _seconds(started, startup_finished),
                    "preparation": _seconds(startup_finished, preparation_finished),
                    "traversal": _seconds(preparation_finished, failed),
                },
            )
            return ProfileRun(
                success=False,
                report=report,
                failure_kind=ProfileWorkerFailureKind.RUN_FAILURE,
            )

        archive = adapter.record_action_archive(archive, action)
        actions = {agent: jnp.asarray(0, dtype=jnp.int32) for agent in env.agents}
        actions[authority_agent] = jnp.asarray(action, dtype=jnp.int32)
        runtime_key, step_key = jax.random.split(runtime_key)
        observations, state, _, dones, _ = env.step_env(step_key, state, actions)
        jax.block_until_ready(state)
        if bool(dones["__all__"]):
            failed = clock_ns()
            phase_callback(ProfileWorkerPhase.REPORT_MATERIALIZATION)
            report = _format_failure_report(
                config,
                failure="EARLY_TERMINAL",
                message=(
                    "JAXMARL terminated without a next actor before requested "
                    f"Replay Boundary {config.replay_boundary}"
                ),
                timings={
                    "startup": _seconds(started, startup_finished),
                    "preparation": _seconds(startup_finished, preparation_finished),
                    "traversal": _seconds(preparation_finished, failed),
                },
            )
            return ProfileRun(
                success=False,
                report=report,
                failure_kind=ProfileWorkerFailureKind.RUN_FAILURE,
            )
    traversal_finished = clock_ns()

    perspective_seat, acting_roster_player, authority_agent = _current_authority_agent(
        env, state
    )
    authority_legal = env.get_legal_moves(state)[authority_agent].astype(jnp.bool_)
    legal_action_mask = adapter.project_legal_actions_archive(archive, authority_legal)
    action_count = authority_legal.shape[0]
    profile = semantic_profile_from_config({})
    lowering_seconds = -1.0
    compilation_seconds = -1.0
    cache_state = "unknown"
    shared_stage_timings: tuple[HSMStageTiming, ...] = ()
    timeline_path: Path | None = None
    if instrumented:
        trace_context = (
            collect_profile_trace(output_directory=config.timeline_directory)
            if config.timeline
            else nullcontext(
                ProfileTraceCapture(measurements=unavailable_stage_measurements())
            )
        )
        phase_callback(ProfileWorkerPhase.EVALUATION)
        with trace_context as trace_capture:
            outcome = _evaluate_full_diagnostic(
                hsm,
                archive,
                legal_action_mask,
                replay_boundary=config.replay_boundary,
                perspective_player=perspective_seat,
                action_count=action_count,
                profile=profile,
            )
        phase_callback(ProfileWorkerPhase.SYNCHRONIZATION)
        jax.block_until_ready(outcome)
        synchronized = clock_ns()
        lowering_seconds = sum(timing.lowering_seconds for timing in hsm.stage_timings)
        compilation_seconds = sum(
            timing.compilation_seconds for timing in hsm.stage_timings
        )
        cache_state = "unknown"
        evaluation_seconds = sum(
            timing.evaluation_seconds for timing in hsm.stage_timings
        )
        synchronization_seconds = sum(
            timing.synchronization_seconds for timing in hsm.stage_timings
        )
        shared_stage_timings = hsm.stage_timings
        timeline_path = trace_capture.timeline_path
        work = hsm.work_measurements
        stage_measurements = trace_capture.measurements
    else:
        phase_callback(ProfileWorkerPhase.EVALUATION)
        evaluation_started = clock_ns()
        outcome = _evaluate_full_diagnostic(
            hsm,
            archive,
            legal_action_mask,
            replay_boundary=config.replay_boundary,
            perspective_player=perspective_seat,
            action_count=action_count,
            profile=profile,
        )
        evaluation_finished = clock_ns()
        phase_callback(ProfileWorkerPhase.SYNCHRONIZATION)
        jax.block_until_ready(outcome)
        synchronized = clock_ns()
        evaluation_seconds = _seconds(evaluation_started, evaluation_finished)
        synchronization_seconds = _seconds(evaluation_finished, synchronized)
    materialization_started = synchronized
    phase_callback(ProfileWorkerPhase.REPORT_MATERIALIZATION)
    if not instrumented:
        work = unavailable_work_measurements(evaluation_invocations=1)
        stage_measurements = unavailable_stage_measurements()
    if not bool(outcome.success_valid):
        failure_timings = {
            "startup": _seconds(started, startup_finished),
            "preparation": _seconds(startup_finished, preparation_finished),
            "traversal": _seconds(preparation_finished, traversal_finished),
            "lowering": None if lowering_seconds < 0 else lowering_seconds,
            "compilation": (None if compilation_seconds < 0 else compilation_seconds),
            "evaluation": evaluation_seconds,
            "synchronization": synchronization_seconds,
        }
        _format_hsm_failure_report(
            config,
            outcome=outcome,
            timings=failure_timings,
            work=work,
        )
        materialization_finished = clock_ns()
        failure_timings["materialization"] = _seconds(
            materialization_started, materialization_finished
        )
        report = _format_hsm_failure_report(
            config,
            outcome=outcome,
            timings=failure_timings,
            work=work,
        )
        return ProfileRun(
            success=False,
            report=report,
            failure_kind=ProfileWorkerFailureKind.HSM_EVALUATION,
        )

    timings = {
        "startup": _seconds(started, startup_finished),
        "preparation": _seconds(startup_finished, preparation_finished),
        "traversal": _seconds(preparation_finished, traversal_finished),
        "lowering": lowering_seconds,
        "compilation": compilation_seconds,
        "evaluation": evaluation_seconds,
        "synchronization": synchronization_seconds,
    }
    _format_success_report(
        config,
        acting_roster_player=acting_roster_player,
        timings=timings,
        report_materialization_seconds=0.0,
        work=work,
        stage_measurements=stage_measurements,
        shared_stage_timings=shared_stage_timings,
        cache_state=cache_state,
        timeline_path=timeline_path,
    )
    materialization_finished = clock_ns()
    report = _format_success_report(
        config,
        acting_roster_player=acting_roster_player,
        timings=timings,
        report_materialization_seconds=_seconds(
            materialization_started, materialization_finished
        ),
        work=work,
        stage_measurements=stage_measurements,
        shared_stage_timings=shared_stage_timings,
        cache_state=cache_state,
        timeline_path=timeline_path,
    )
    return ProfileRun(
        success=True,
        report=report,
        timings={
            "startup": timings["startup"],
            "preparation": timings["preparation"],
            "traversal": timings["traversal"],
            "lowering": (None if timings["lowering"] < 0 else timings["lowering"]),
            "compilation": (
                None if timings["compilation"] < 0 else timings["compilation"]
            ),
            "evaluation": timings["evaluation"],
            "synchronization": timings["synchronization"],
            "materialization": _seconds(
                materialization_started, materialization_finished
            ),
        },
    )


def _non_negative(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive and finite")
    return parsed


def _preset_actions(value: str) -> tuple[int, ...]:
    """Parse one comma-separated Canonical Action ID sequence."""

    if not value:
        return ()
    try:
        return tuple(int(action_id) for action_id in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "preset actions must be comma-separated integer IDs"
        ) from error


def parse_profile_args(
    argv: tuple[str, ...] | list[str] | None = None,
) -> ProfileConfig:
    """Parse the installed HSM profiler command."""

    parser = argparse.ArgumentParser(
        prog="hsm-profiler",
        description="Run the reproducible JAXMARL HSM profiler.",
    )
    parser.add_argument("--run-seed", type=_non_negative, default=0)
    parser.add_argument("--game-index", type=_non_negative, default=0)
    parser.add_argument(
        "--turn",
        "--replay-boundary",
        dest="replay_boundary",
        type=_non_negative,
        default=0,
    )
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model-seed", type=_non_negative, default=0)
    parser.add_argument(
        "--preset-actions",
        "--preset-action-ids",
        dest="preset_action_ids",
        type=_preset_actions,
    )
    parser.add_argument(
        "--manual-actions",
        "--manual",
        dest="manual",
        action="store_true",
    )
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--num-players", type=int, choices=range(2, 6), default=2)
    parser.add_argument(
        "--memory-limit-gib",
        type=_positive_float,
        default=DEFAULT_MEMORY_LIMIT_BYTES / 1024**3,
        help="combined worker process-tree RSS ceiling (default: 8 GiB)",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=_positive_float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="whole-command wall-time ceiling (default: 120 seconds)",
    )
    parser.add_argument(
        "--heartbeat-interval-seconds",
        type=_positive_float,
        default=DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
        help="standard-output progress interval (default: 5 seconds)",
    )
    parser.add_argument(
        "--sample-interval-seconds",
        type=_positive_float,
        default=DEFAULT_SAMPLE_INTERVAL_SECONDS,
        help="process-tree sampling interval (default: 0.25 seconds)",
    )
    parser.add_argument(
        "--termination-grace-seconds",
        type=_positive_float,
        default=DEFAULT_TERMINATION_GRACE_SECONDS,
        help="grace before force termination (default: 2 seconds)",
    )
    parser.add_argument(
        "--timeline",
        action="store_true",
        help="collect a JAX/Perfetto timeline (disabled by default)",
    )
    parser.add_argument(
        "--timeline-directory",
        type=Path,
        help=(
            "persistent timeline directory; requires --timeline "
            "(default when enabled: hsm-profiler-timeline)"
        ),
    )
    args = parser.parse_args(argv)
    timeline_directory = args.timeline_directory
    if args.timeline and timeline_directory is None:
        timeline_directory = Path("hsm-profiler-timeline")
    try:
        config = ProfileConfig(
            run_seed=args.run_seed,
            game_index=args.game_index,
            replay_boundary=args.replay_boundary,
            policy_path=args.policy,
            config_path=args.config,
            model_seed=args.model_seed,
            preset_action_ids=args.preset_action_ids,
            manual=args.manual,
            detail=args.detail,
            num_players=args.num_players,
            memory_limit_bytes=int(args.memory_limit_gib * 1024**3),
            timeout_seconds=args.timeout_seconds,
            heartbeat_interval_seconds=args.heartbeat_interval_seconds,
            sample_interval_seconds=args.sample_interval_seconds,
            termination_grace_seconds=args.termination_grace_seconds,
            timeline=args.timeline,
            timeline_directory=timeline_directory,
        )
    except ValueError as error:
        parser.error(str(error))
    if resolve_traversal_source(config) is TraversalSource.PRESET and (
        len(config.preset_action_ids or ()) != config.replay_boundary
    ):
        parser.error(
            "preset Canonical Action IDs must have exactly Replay Boundary entries"
        )
    return config


def _profile_worker_command(config: ProfileConfig) -> tuple[str, ...]:
    """Build the isolated worker command for one parsed profiler run."""

    from .profile_worker import encode_profile_config

    return (
        sys.executable,
        "-m",
        "obl.obl_train.conventions.h_group.profile_worker",
        encode_profile_config(config),
    )


def _format_supervision_summary(
    config: ProfileConfig,
    result: Any,
) -> str:
    """Render successful parent-owned resource measurements.

    Args:
        config: Configured resource ceilings and sampling intervals.
        result: Successful terminal state observed by the supervisor.

    Returns:
        A newline-delimited summary suitable for appending to the worker report.
    """

    observations = {
        observation.phase: observation for observation in result.phase_observations
    }
    labels = (
        (ProfileWorkerPhase.STARTUP, "Startup"),
        (ProfileWorkerPhase.PREPARATION, "Preparation"),
        (ProfileWorkerPhase.LOWERING, "Lowering"),
        (ProfileWorkerPhase.COMPILATION, "JAX / XLA Compilation"),
        (ProfileWorkerPhase.EVALUATION, "Evaluation"),
        (ProfileWorkerPhase.SYNCHRONIZATION, "Synchronization"),
        (ProfileWorkerPhase.REPORT_MATERIALIZATION, "Report Materialization"),
    )
    phase_rows = []
    for phase, label in labels:
        observation = observations.get(phase)
        duration = (
            "n/a"
            if observation is None
            else f"{observation.elapsed_seconds:.3f} s"
        )
        peak_memory = (
            "n/a"
            if observation is None or observation.sample_count == 0
            else f"{observation.peak_memory_bytes / 1024**2:.3f} MiB"
        )
        peak_processes = (
            "n/a"
            if observation is None or observation.sample_count == 0
            else str(observation.peak_process_count)
        )
        phase_rows.append(
            f"{label:<29}{duration:>12}{peak_memory:>16}{peak_processes:>16}"
        )
    available = [
        (label, observations[phase].elapsed_seconds)
        for phase, label in labels
        if phase in observations
    ]
    slowest = (
        "n/a"
        if not available
        else (
            f"{max(available, key=lambda item: item[1])[0]} "
            f"({max(available, key=lambda item: item[1])[1]:.3f} s)"
        )
    )
    return "\n".join(
        (
            "",
            "SUPERVISION",
            f"Memory Ceiling: {config.memory_limit_bytes / 1024**3:.3f} GiB",
            f"Wall-Time Ceiling: {config.timeout_seconds:.3f} s",
            ("Heartbeat Interval: " f"{config.heartbeat_interval_seconds:.3f} s"),
            f"Sampling Interval: {config.sample_interval_seconds:.3f} s",
            f"Termination Grace: {config.termination_grace_seconds:.3f} s",
            f"Whole-Command Elapsed: {result.elapsed_seconds:.3f} s",
            (
                "Peak Process-Tree Memory: "
                f"{result.peak_memory_bytes} bytes "
                f"({result.peak_memory_bytes / 1024**3:.3f} GiB)"
            ),
            f"Peak Process-Tree Size: {result.peak_process_count}",
            "",
            "PHASE RESOURCE OBSERVATIONS",
            (
                f"{'Phase':<29}{'Duration':>12}"
                f"{'Peak Memory':>16}{'Peak Processes':>16}"
            ),
            *phase_rows,
            f"Slowest Supervised Phase: {slowest}",
            "",
        )
    )


def main(argv: tuple[str, ...] | list[str] | None = None) -> int:
    """Run the installed profiler command and return a process exit status."""

    from .profile_supervisor import supervise_profile_worker

    command_started = monotonic()
    config = parse_profile_args(argv)
    result = supervise_profile_worker(
        _profile_worker_command(config),
        memory_limit_bytes=config.memory_limit_bytes,
        timeout_seconds=config.timeout_seconds,
        heartbeat_interval_seconds=config.heartbeat_interval_seconds,
        sample_interval_seconds=config.sample_interval_seconds,
        termination_grace_seconds=config.termination_grace_seconds,
        command_started=command_started,
    )
    if result.success:
        print(result.worker_stdout, end="", file=sys.stdout)
        print(result.report, end="", file=sys.stdout)
        print(_format_supervision_summary(config, result), end="", file=sys.stdout)
    else:
        print(result.report, end="", file=sys.stderr)
    return 0 if result.success else 1
