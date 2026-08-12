"""Execute one read-only profiler calculation from replay through report."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import textwrap
from dataclasses import dataclass, field, fields
from pathlib import Path
from time import monotonic, perf_counter_ns
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np

from llm_hanabi.game_seed import (
    game_seed_from_run_coordinates,
    keys_from_game_seed_range,
    runtime_key_from_game_seed,
)
from llm_hanabi.game_seed_contract import GAME_SEED_CONTRACT_VERSION
from obl.obl_train.hanabi_render import (
    format_card_identity,
    format_profiler_game_state,
)
from ..replay.archive import ArchiveReplay
from ..replay.state import generation_id_from_game_seed_key
from ..rules.meaning import (
    EvidenceFlag,
    FocusedMeaning,
    Classifier,
)
from ..projections.profile_result import (
    HSMEvaluationFailureCategory,
    HSMEvaluationPhase,
    HSMProfileCounter,
    HSMProfileTelemetry,
    empty_hsm_profile_telemetry,
)
from ..solver.capacities import standard_topology_shape
from .supervision_models import (
    DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    DEFAULT_SAMPLE_INTERVAL_SECONDS,
    DEFAULT_TERMINATION_GRACE_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
)
from .protocol import ProfileWorkerFailureKind, ProfileWorkerPhase
from ..solver.program import DecisionKind
from ..runtime import (
    HGroupLaneState,
    evaluate_h_group_profiled_catalogue,
    initialize_h_group_lane,
)
from ..replay.normalization import (
    JAXMARLHSMAdapter,
    boundary_zero_from_jaxmarl_state,
)


from .model import ProfileConfig, ProfileRun, seconds
from .replay_execution import (
    acting_legal_actions,
    initialize_profile_environment,
    make_boundary_inspection,
    make_replay_scan,
)
from .rendering import (
    format_production_failure_report,
    format_production_success_report,
    render_seconds,
)
from .reporting import (
    authority_hand_snapshot,
    base_timings,
    compact_authority_game_rows,
    finish_failure,
    host_snapshot_bytes,
    identity_context,
    profile_structured_result,
    report_timings,
)


def run_profile(
    config: ProfileConfig,
    *,
    clock_ns: Callable[[], int] = perf_counter_ns,
    phase_callback: Callable[[ProfileWorkerPhase], None] = lambda phase: None,
) -> ProfileRun:
    """Replay the preset history and inspect its unchanged boundary once.

    Args:
        config: Validated command-owned replay and report configuration.
        clock_ns: Monotonic nanosecond clock used to measure profiler phases.
        phase_callback: Observer notified when each worker phase begins.

    Returns:
        The complete text and structured report, or a command-owned evaluation
        failure report when replay or semantic inspection cannot complete.

    Raises:
        OSError: If profiler initialization cannot access a required resource.
        RuntimeError: If JAX lowering, compilation, or execution fails.
        ValueError: If command input violates the profiler contract.
    """

    started = clock_ns()
    phase_callback(ProfileWorkerPhase.STARTUP)
    environment, hsm, profile_state = initialize_profile_environment(config)
    jax.block_until_ready(profile_state)
    startup_finished = clock_ns()

    phase_callback(ProfileWorkerPhase.PREPARATION)
    replay_scan = make_replay_scan(environment, hsm)
    inspect_boundary = make_boundary_inspection(
        environment,
        hsm,
        num_players=config.num_players,
        include_decisions=config.hsm_detail == "decisions",
    )
    assert config.preset_action_ids is not None
    preset_actions = jnp.asarray(config.preset_action_ids, dtype=jnp.int32)
    preparation_finished = clock_ns()

    jitted_replay = jax.jit(replay_scan)
    jitted_inspection = jax.jit(inspect_boundary)
    phase_callback(ProfileWorkerPhase.LOWERING)
    lowering_started = clock_ns()
    lowered_replay = jitted_replay.lower(profile_state, preset_actions)
    lowered_inspection = jitted_inspection.lower(profile_state)
    lowering_finished = clock_ns()
    phase_callback(ProfileWorkerPhase.COMPILATION)
    compilation_started = clock_ns()
    replay_executable = lowered_replay.compile()
    inspection_executable = lowered_inspection.compile()
    compilation_finished = clock_ns()
    del lowered_replay, lowered_inspection, jitted_replay, jitted_inspection

    timings = base_timings(
        started=started,
        startup_finished=startup_finished,
        preparation_finished=preparation_finished,
        lowering_started=lowering_started,
        lowering_finished=lowering_finished,
        compilation_started=compilation_started,
        compilation_finished=compilation_finished,
    )

    phase_callback(ProfileWorkerPhase.BOUNDARY_ADVANCEMENT)
    boundary_advancement_started = clock_ns()
    replay_device_dispatches = 0
    replay_device_dispatches += 1
    profile_state, traversal_metrics = replay_executable(
        profile_state,
        preset_actions,
    )
    jax.block_until_ready((profile_state, traversal_metrics))
    boundary_advancement_finished = clock_ns()
    timings["boundary_advancement"] = seconds(
        boundary_advancement_started,
        boundary_advancement_finished,
    )
    timings["replay"] = timings["boundary_advancement"]

    phase_callback(ProfileWorkerPhase.TARGET_DISPATCH)
    target_dispatch_started = clock_ns()
    catalogue_device_dispatches = 0
    catalogue_device_dispatches += 1
    profile_state, target_metrics = inspection_executable(profile_state)
    target_dispatched = clock_ns()
    phase_callback(ProfileWorkerPhase.TARGET_SYNCHRONIZATION)
    target_synchronization_started = clock_ns()
    jax.block_until_ready((profile_state, target_metrics))
    target_synchronized = clock_ns()
    timings["target_dispatch"] = seconds(
        target_dispatch_started,
        target_dispatched,
    )
    timings["target_synchronization"] = seconds(
        target_synchronization_started,
        target_synchronized,
    )
    timings["catalogue_dispatch"] = timings["target_dispatch"]
    timings["catalogue_synchronization"] = timings["target_synchronization"]

    host_projection_started = clock_ns()
    profile_state, traversal_metrics, target_metrics = jax.device_get(
        (profile_state, traversal_metrics, target_metrics)
    )
    host_transfer_bytes = host_snapshot_bytes(
        (profile_state, traversal_metrics, target_metrics)
    )
    earlier_hsm_evaluations = 0
    earlier_step_executions = sum(
        int(value) for value in np.asarray(traversal_metrics.step_executed)
    )
    illegal_traversal_index = next(
        (
            index
            for index, value in enumerate(traversal_metrics.authority_action_legal)
            if not bool(value)
        ),
        None,
    )
    terminal_traversal_index = next(
        (
            index
            for index, value in enumerate(traversal_metrics.returned_episode)
            if bool(value) and index < config.replay_boundary - 1
        ),
        None,
    )
    archive_transition_count = int(profile_state.hsm_lane.archive.transition_count)
    authority_turn = int(profile_state.authority_state.turn)
    target_hsm_evaluations = int(bool(target_metrics.hsm_evaluated))
    total_step_executions = earlier_step_executions
    timings["host_projection"] = seconds(host_projection_started, clock_ns())
    phase_callback(ProfileWorkerPhase.REPORT_MATERIALIZATION)
    rendering_started = clock_ns()
    if illegal_traversal_index is not None:
        return finish_failure(
            config,
            failure="TRAVERSAL_ILLEGAL_ACTION",
            message=(
                "Action ID "
                f"{config.preset_action_ids[illegal_traversal_index]} "
                "was not legal at that turn."
            ),
            timings=timings,
            step_executions=earlier_step_executions,
            earlier_hsm_evaluations=earlier_hsm_evaluations,
            target_hsm_evaluations=target_hsm_evaluations,
            clock_ns=clock_ns,
            rendering_started=rendering_started,
            failure_kind=ProfileWorkerFailureKind.RUN_FAILURE,
        )
    if terminal_traversal_index is not None:
        return finish_failure(
            config,
            failure="EARLY_TERMINAL",
            message=(
                "The game ended before Replay Boundary "
                f"{config.replay_boundary} could be inspected."
            ),
            timings=timings,
            step_executions=earlier_step_executions,
            earlier_hsm_evaluations=earlier_hsm_evaluations,
            target_hsm_evaluations=target_hsm_evaluations,
            clock_ns=clock_ns,
            rendering_started=rendering_started,
            failure_kind=ProfileWorkerFailureKind.RUN_FAILURE,
        )
    if (
        archive_transition_count != config.replay_boundary
        or authority_turn != config.replay_boundary
    ):
        return finish_failure(
            config,
            failure="ARCHIVE_REPLAY",
            message="Raw authority and canonical archive boundaries diverged.",
            timings=timings,
            step_executions=earlier_step_executions,
            earlier_hsm_evaluations=earlier_hsm_evaluations,
            target_hsm_evaluations=target_hsm_evaluations,
            clock_ns=clock_ns,
            rendering_started=rendering_started,
            failure_kind=ProfileWorkerFailureKind.RUN_FAILURE,
        )
    if earlier_hsm_evaluations != 0 or target_hsm_evaluations != 1:
        return finish_failure(
            config,
            failure="HSM_INVOCATION_COUNT",
            message="The convention calculation did not run exactly once.",
            timings=timings,
            step_executions=total_step_executions,
            earlier_hsm_evaluations=earlier_hsm_evaluations,
            target_hsm_evaluations=target_hsm_evaluations,
            clock_ns=clock_ns,
            rendering_started=rendering_started,
            failure_kind=ProfileWorkerFailureKind.RUN_FAILURE,
        )
    if bool(target_metrics.hsm_failure_valid):
        return finish_failure(
            config,
            failure="HSM_EVALUATION",
            message="The convention calculation for this turn did not complete.",
            timings=timings,
            step_executions=total_step_executions,
            earlier_hsm_evaluations=earlier_hsm_evaluations,
            target_hsm_evaluations=target_hsm_evaluations,
            clock_ns=clock_ns,
            rendering_started=rendering_started,
            failure_kind=ProfileWorkerFailureKind.HSM_EVALUATION,
            telemetry=target_metrics.hsm_profile_telemetry,
        )

    telemetry = target_metrics.hsm_profile_telemetry
    identity_context = identity_context(profile_state, config, telemetry)
    game_rows = compact_authority_game_rows(
        environment,
        profile_state,
        config,
        telemetry,
        identity_context,
    )
    authority_hands = authority_hand_snapshot(
        environment,
        profile_state,
        config,
        identity_context,
    )
    memory_analysis = inspection_executable.memory_analysis()
    xla_result_bytes = (
        0 if memory_analysis is None else int(memory_analysis.output_size_in_bytes)
    )
    structured_result = profile_structured_result(
        config,
        telemetry,
        timings=timings,
        replay_device_dispatches=replay_device_dispatches,
        catalogue_device_dispatches=catalogue_device_dispatches,
        canonical_transitions=archive_transition_count,
        identity_context=identity_context,
        authority_hands=authority_hands,
        host_transfer_bytes=host_transfer_bytes,
        xla_result_bytes=xla_result_bytes,
    )
    timings["host_projection"] = seconds(host_projection_started, clock_ns())
    rendering_started = clock_ns()
    report = format_production_success_report(
        config,
        identity_context=identity_context,
        timings=timings,
        telemetry=telemetry,
        game_rows=game_rows,
        authority_hands=authority_hands,
        replay_device_dispatches=replay_device_dispatches,
        canonical_transitions=archive_transition_count,
        host_transfer_bytes=host_transfer_bytes,
        xla_result_bytes=xla_result_bytes,
    )
    timings["rendering"] = seconds(
        rendering_started,
        clock_ns(),
    )
    timings["materialization"] = timings["rendering"]
    report = report.replace(
        "Rendering: n/a",
        f"Rendering: {render_seconds(timings['rendering'])}",
    )
    structured_result["outcome"]["timings"] = report_timings(timings)
    structured_result["outcome"]["presentations"] = {"text": report}
    return ProfileRun(
        success=True,
        report=report,
        timings=timings,
        hsm_search_counters={
            "exact_solver_invocations": int(telemetry.search.exact_solver_invocations),
            "decision_choice_attempts": int(telemetry.search.decision_choice_attempts),
            "semantic_cells_verified": int(telemetry.search.semantic_cells_verified),
        },
        structured_result=structured_result,
    )
