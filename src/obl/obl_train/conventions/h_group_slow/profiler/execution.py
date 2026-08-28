"""Execute one synchronized read-only profiler calculation."""

from __future__ import annotations

from time import perf_counter_ns
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from .boundary_catalogue import BoundaryCatalogueInspectionConfig
from .host import (
    HostRun,
    base_timings,
    build_host_success,
    elapsed_seconds,
    failed_host_run,
    host_snapshot_bytes,
)
from .inspection import make_boundary_inspection
from .preset import initialize_profile_environment, make_replay_scan
from .protocol import BoundaryCataloguePhase, ProfileWorkerFailureKind


def _compile_operations(
    config: BoundaryCatalogueInspectionConfig,
    *,
    clock_ns: Callable[[], int],
    phase_callback: Callable[[BoundaryCataloguePhase], None],
) -> tuple[Any, Any, Any, Any, Any, jnp.ndarray, dict[str, float | None]]:
    """Initialize and compile the canonical preset and inspection operations."""

    started = clock_ns()
    phase_callback(BoundaryCataloguePhase.STARTUP)
    environment, replay, profile_state = initialize_profile_environment(config)
    jax.block_until_ready(profile_state)
    startup_finished = clock_ns()

    phase_callback(BoundaryCataloguePhase.PREPARATION)
    replay_scan = make_replay_scan(environment, replay)
    inspect_boundary = make_boundary_inspection(
        environment,
        replay,
        num_players=config.num_players,
        include_decisions=config.include_search_choices,
    )
    assert config.preset_action_ids is not None
    preset_actions = jnp.asarray(config.preset_action_ids, dtype=jnp.int32)
    preparation_finished = clock_ns()

    jitted_replay = jax.jit(replay_scan)
    jitted_inspection = jax.jit(inspect_boundary)
    phase_callback(BoundaryCataloguePhase.LOWERING)
    lowering_started = clock_ns()
    lowered_replay = jitted_replay.lower(profile_state, preset_actions)
    lowered_inspection = jitted_inspection.lower(profile_state)
    lowering_finished = clock_ns()
    phase_callback(BoundaryCataloguePhase.COMPILATION)
    compilation_started = clock_ns()
    replay_executable = lowered_replay.compile()
    inspection_executable = lowered_inspection.compile()
    compilation_finished = clock_ns()
    timings = base_timings(
        started=started,
        startup_finished=startup_finished,
        preparation_finished=preparation_finished,
        lowering_started=lowering_started,
        lowering_finished=lowering_finished,
        compilation_started=compilation_started,
        compilation_finished=compilation_finished,
    )
    return (
        environment,
        profile_state,
        replay_executable,
        inspection_executable,
        replay,
        preset_actions,
        timings,
    )


def _execute_operations(
    profile_state: Any,
    replay_executable: Any,
    inspection_executable: Any,
    preset_actions: jnp.ndarray,
    timings: dict[str, float | None],
    *,
    clock_ns: Callable[[], int],
    phase_callback: Callable[[BoundaryCataloguePhase], None],
) -> tuple[Any, Any, Any]:
    """Dispatch and synchronize preset replay and one semantic inspection."""

    phase_callback(BoundaryCataloguePhase.BOUNDARY_ADVANCEMENT)
    replay_started = clock_ns()
    profile_state, traversal_metrics = replay_executable(profile_state, preset_actions)
    jax.block_until_ready((profile_state, traversal_metrics))
    replay_finished = clock_ns()
    timings["boundary_advancement"] = elapsed_seconds(replay_started, replay_finished)
    timings["replay"] = timings["boundary_advancement"]

    phase_callback(BoundaryCataloguePhase.TARGET_DISPATCH)
    dispatch_started = clock_ns()
    profile_state, target_metrics = inspection_executable(profile_state)
    dispatched = clock_ns()
    phase_callback(BoundaryCataloguePhase.TARGET_SYNCHRONIZATION)
    synchronization_started = clock_ns()
    jax.block_until_ready((profile_state, target_metrics))
    synchronized = clock_ns()
    timings["target_dispatch"] = elapsed_seconds(dispatch_started, dispatched)
    timings["target_synchronization"] = elapsed_seconds(
        synchronization_started, synchronized
    )
    timings["catalogue_dispatch"] = timings["target_dispatch"]
    timings["catalogue_synchronization"] = timings["target_synchronization"]
    return profile_state, traversal_metrics, target_metrics


def _replay_failure(
    config: BoundaryCatalogueInspectionConfig,
    profile_state: Any,
    traversal_metrics: Any,
    target_metrics: Any,
    timings: dict[str, float | None],
) -> HostRun | None:
    """Return a complete failure for an invalid preset boundary, if any."""

    earlier_steps = sum(
        int(value) for value in np.asarray(traversal_metrics.step_executed)
    )
    illegal_index = next(
        (
            index
            for index, value in enumerate(traversal_metrics.authority_action_legal)
            if not bool(value)
        ),
        None,
    )
    target_evaluations = int(bool(target_metrics.hsm_evaluated))
    failure_arguments = {
        "timings": timings,
        "failure_type": ProfileWorkerFailureKind.RUN_FAILURE.value,
        "step_executions": earlier_steps,
        "target_hsm_evaluations": target_evaluations,
    }
    if illegal_index is not None:
        assert config.preset_action_ids is not None
        return failed_host_run(
            code="TRAVERSAL_ILLEGAL_ACTION",
            message=(
                f"Action ID {config.preset_action_ids[illegal_index]} "
                "was not legal at that turn."
            ),
            **failure_arguments,
        )
    terminal_index = next(
        (
            index
            for index, value in enumerate(traversal_metrics.returned_episode)
            if bool(value) and index < config.replay_boundary - 1
        ),
        None,
    )
    if terminal_index is not None:
        return failed_host_run(
            code="EARLY_TERMINAL",
            message=(
                "The game ended before Replay Boundary "
                f"{config.replay_boundary} could be inspected."
            ),
            **failure_arguments,
        )
    transition_count = int(profile_state.hsm_lane.archive.transition_count)
    authority_turn = int(profile_state.authority_state.turn)
    if (
        transition_count != config.replay_boundary
        or authority_turn != config.replay_boundary
    ):
        return failed_host_run(
            code="ARCHIVE_REPLAY",
            message="Raw authority and canonical archive boundaries diverged.",
            **failure_arguments,
        )
    if target_evaluations != 1:
        return failed_host_run(
            code="HSM_INVOCATION_COUNT",
            message="The convention calculation did not run exactly once.",
            **failure_arguments,
        )
    if bool(target_metrics.hsm_failure_valid):
        return failed_host_run(
            code="HSM_EVALUATION",
            message="The convention calculation for this turn did not complete.",
            timings=timings,
            failure_type=ProfileWorkerFailureKind.HSM_EVALUATION.value,
            step_executions=earlier_steps,
            target_hsm_evaluations=target_evaluations,
        )
    return None


def run_boundary_catalogue_inspection(
    config: BoundaryCatalogueInspectionConfig,
    *,
    clock_ns: Callable[[], int] = perf_counter_ns,
    phase_callback: Callable[[BoundaryCataloguePhase], None] = lambda phase: None,
) -> HostRun:
    """Replay a preset and transfer one same-solve boundary catalogue."""

    (
        environment,
        profile_state,
        replay_executable,
        inspection_executable,
        _replay,
        preset_actions,
        timings,
    ) = _compile_operations(
        config,
        clock_ns=clock_ns,
        phase_callback=phase_callback,
    )
    profile_state, traversal_metrics, target_metrics = _execute_operations(
        profile_state,
        replay_executable,
        inspection_executable,
        preset_actions,
        timings,
        clock_ns=clock_ns,
        phase_callback=phase_callback,
    )
    host_started = clock_ns()
    profile_state, traversal_metrics, target_metrics = jax.device_get(
        (profile_state, traversal_metrics, target_metrics)
    )
    host_transfer_bytes = host_snapshot_bytes(
        (profile_state, traversal_metrics, target_metrics)
    )
    failure = _replay_failure(
        config,
        profile_state,
        traversal_metrics,
        target_metrics,
        timings,
    )
    phase_callback(BoundaryCataloguePhase.REPORT_MATERIALIZATION)
    if failure is not None:
        timings["host_projection"] = elapsed_seconds(host_started, clock_ns())
        failure.payload["timings"] = dict(timings)
        return failure
    memory_analysis = inspection_executable.memory_analysis()
    xla_result_bytes = (
        0 if memory_analysis is None else int(memory_analysis.output_size_in_bytes)
    )
    result = build_host_success(
        environment,
        profile_state,
        config,
        target_metrics.hsm_profile_telemetry,
        timings=timings,
        replay_device_dispatches=1,
        canonical_transitions=int(profile_state.hsm_lane.archive.transition_count),
        catalogue_device_dispatches=1,
        host_transfer_bytes=host_transfer_bytes,
        xla_result_bytes=xla_result_bytes,
    )
    timings["host_projection"] = elapsed_seconds(host_started, clock_ns())
    result.payload["timings"] = dict(timings)
    return result
