"""Replay preset authority history and inspect one unchanged boundary."""

from __future__ import annotations

from time import perf_counter_ns
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np

from llm_hanabi.game_seed import (
    keys_from_game_seed_range,
    runtime_key_from_game_seed,
)

from ..contract import HSMProfileTelemetry, empty_hsm_profile_telemetry
from ..profile_protocol import ProfileWorkerFailureKind, ProfileWorkerPhase
from ..replay import CanonicalReplay, HGroupLaneState
from ..runtime import evaluate_h_group_profiled_catalogue
from .catalogue import _render_seconds
from .report import (
    _authority_hand_snapshot,
    _compact_authority_game_rows,
    _format_production_failure_report,
    _format_production_success_report,
    _identity_context,
)
from .run import ProfileConfig, ProfileRun
from .structured import (
    _base_timings,
    _failure_structured_result,
    _profile_structured_result,
    _report_timings,
    _seconds,
)

class _ProfileStepState(NamedTuple):
    """Raw authority and canonical archive state during preset replay."""

    authority_state: Any
    hsm_lane: HGroupLaneState
    rng: jnp.ndarray
    active: jnp.ndarray
    replay_valid: jnp.ndarray


class _ReplayMetrics(NamedTuple):
    """Minimal raw-authority replay status for one preset action."""

    step_executed: jnp.ndarray
    authority_action_legal: jnp.ndarray
    returned_episode: jnp.ndarray


class _BoundaryInspectionMetrics(NamedTuple):
    """Result status and telemetry for the sole semantic dispatch."""

    hsm_evaluated: jnp.ndarray
    hsm_failure_valid: jnp.ndarray
    acting_roster_player: jnp.ndarray
    hsm_profile_telemetry: HSMProfileTelemetry



def _initialize_profile_environment(
    config: ProfileConfig,
) -> tuple[Any, CanonicalReplay, _ProfileStepState]:
    """Initialize one raw Hanabi authority and canonical archive lane."""

    authority = jaxmarl.make("hanabi", num_agents=config.num_players)
    replay = CanonicalReplay()
    reset_key = keys_from_game_seed_range(config.game_seed, 1)[0]
    _, authority_state = authority.reset(reset_key)
    hsm_lane = replay.initialize_from_authority(
        generation_id=replay.generation_id(reset_key),
        authority_state=authority_state,
    )
    state = _ProfileStepState(
        authority_state=authority_state,
        hsm_lane=hsm_lane,
        rng=runtime_key_from_game_seed(config.game_seed),
        active=jnp.asarray(True, dtype=jnp.bool_),
        replay_valid=jnp.asarray(True, dtype=jnp.bool_),
    )
    return authority, replay, state


def _acting_legal_actions(
    environment: Any,
    authority_state: Any,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return the acting Roster Player and authority-legal action mask.

    Returns:
        The acting Roster Player index and its one-dimensional Boolean mask in
        authority action-space order.
    """

    actor_seat = jnp.argmax(authority_state.cur_player_idx).astype(jnp.int8)
    acting_roster_player = authority_state.seat_order[actor_seat].astype(jnp.int8)
    legal_moves = environment.get_legal_moves(authority_state)
    legal_by_agent = jnp.stack(
        [legal_moves[agent_id] for agent_id in environment.agents]
    )
    return acting_roster_player, legal_by_agent[acting_roster_player].astype(jnp.bool_)


def _make_replay_scan(
    environment: Any,
    replay: CanonicalReplay,
) -> Callable[[_ProfileStepState, jnp.ndarray], tuple[_ProfileStepState, Any]]:
    """Build the canonical raw-authority preset replay scan.

    The returned operation consumes a one-dimensional Canonical Action ID array
    and threads raw authority plus HSM Archive State through one ``lax.scan``.
    An illegal action or an action after a terminal boundary makes the remaining
    scan elements inert so no rejected suffix can enter the archive.
    """

    def replay_one(
        state: _ProfileStepState,
        action_id: jnp.ndarray,
    ) -> tuple[_ProfileStepState, _ReplayMetrics]:
        """Apply one accepted preset action to authority and archive state."""

        _, acting_legal = _acting_legal_actions(
            environment,
            state.authority_state,
        )
        # NOOP is the final authority action and cannot be an accepted Canonical
        # Transition. Clipping keeps traced indexing in bounds without making an
        # invalid ID legal.
        action_in_range = (action_id >= 0) & (action_id < acting_legal.shape[0] - 1)
        safe_action_id = jnp.clip(action_id, 0, acting_legal.shape[0] - 1)
        authority_action_legal = action_in_range & acting_legal[safe_action_id]
        accepted = state.active & authority_action_legal

        def advance(
            current: _ProfileStepState,
        ) -> tuple[_ProfileStepState, _ReplayMetrics]:
            """Advance both state owners after authority accepts the action."""

            actions = {
                agent_id: action_id.astype(jnp.int32) for agent_id in environment.agents
            }
            next_rng, environment_key = jax.random.split(current.rng)
            _, next_authority_state, _, done, _ = environment.step_env(
                environment_key,
                current.authority_state,
                actions,
            )
            next_lane = replay.advance(
                current.hsm_lane,
                selected_action_id=action_id,
            )
            returned_episode = done["__all__"]
            next_state = _ProfileStepState(
                authority_state=next_authority_state,
                hsm_lane=next_lane,
                rng=next_rng,
                active=~returned_episode,
                replay_valid=current.replay_valid,
            )
            return next_state, _ReplayMetrics(
                step_executed=jnp.asarray(True, dtype=jnp.bool_),
                authority_action_legal=jnp.asarray(True, dtype=jnp.bool_),
                returned_episode=returned_episode,
            )

        def skip(
            current: _ProfileStepState,
        ) -> tuple[_ProfileStepState, _ReplayMetrics]:
            """Reject this action and keep every later scan element inert."""

            # Once inactive, the scan preserves the first rejection while
            # reporting later padded iterations as inert rather than illegal.
            next_state = current._replace(
                active=jnp.asarray(False, dtype=jnp.bool_),
                replay_valid=jnp.asarray(False, dtype=jnp.bool_),
            )
            metrics = _ReplayMetrics(
                step_executed=jnp.asarray(False, dtype=jnp.bool_),
                authority_action_legal=(~current.active) | authority_action_legal,
                returned_episode=jnp.asarray(False, dtype=jnp.bool_),
            )
            return next_state, metrics

        return jax.lax.cond(
            accepted,
            advance,
            skip,
            state,
        )

    def replay_scan(
        state: _ProfileStepState,
        action_ids: jnp.ndarray,
    ) -> tuple[_ProfileStepState, Any]:
        """Replay the fixed-length action vector in one compiled scan."""

        return jax.lax.scan(replay_one, state, action_ids)

    return replay_scan


def _make_boundary_inspection(
    environment: Any,
    replay: CanonicalReplay,
    *,
    num_players: int,
    include_decisions: bool,
) -> Callable[
    [_ProfileStepState], tuple[_ProfileStepState, _BoundaryInspectionMetrics]
]:
    """Build one read-only catalogue inspection over the replay result.

    The returned operation derives the acting player's legal catalogue from the
    synchronized authority/archive boundary and returns the input state
    unchanged alongside the sole HSM evaluation result. ``include_decisions``
    selects whether the compiled result retains the bounded search-choice ledger.

    Args:
        environment: Raw Hanabi authority supplying the legal-action mask.
        replay: Durable canonical replay interface.
        num_players: Static authority topology for profiler compilation.
        include_decisions: Whether to retain the bounded search-choice ledger.

    Returns:
        A pure read-only boundary-inspection operation.
    """

    def evaluate_boundary(
        state: _ProfileStepState,
    ) -> tuple[_ProfileStepState, _BoundaryInspectionMetrics]:
        """Evaluate the legal catalogue without advancing either state owner."""

        archive = state.hsm_lane.archive
        acting_roster_player, acting_legal = _acting_legal_actions(
            environment,
            state.authority_state,
        )
        fixed_legal = replay.project_legal_actions(
            state.hsm_lane.archive,
            acting_legal,
        )
        perspective = archive.current_player[archive.transition_count].astype(jnp.int8)
        _, success, profile_telemetry = evaluate_h_group_profiled_catalogue(
            state.hsm_lane,
            perspective_player=perspective,
            legal_action_mask=fixed_legal,
            include_decisions=include_decisions,
            num_players=num_players,
        )
        return state, _BoundaryInspectionMetrics(
            hsm_evaluated=jnp.asarray(True, dtype=jnp.bool_),
            hsm_failure_valid=~success,
            acting_roster_player=acting_roster_player,
            hsm_profile_telemetry=profile_telemetry,
        )

    def reject_boundary(
        state: _ProfileStepState,
    ) -> tuple[_ProfileStepState, _BoundaryInspectionMetrics]:
        """Skip semantics when preset replay did not reach its boundary."""

        return state, _BoundaryInspectionMetrics(
            hsm_evaluated=jnp.asarray(False, dtype=jnp.bool_),
            hsm_failure_valid=jnp.asarray(False, dtype=jnp.bool_),
            acting_roster_player=jnp.asarray(-1, dtype=jnp.int8),
            hsm_profile_telemetry=empty_hsm_profile_telemetry(
                include_decisions=include_decisions
            ),
        )

    def inspect_boundary(
        state: _ProfileStepState,
    ) -> tuple[_ProfileStepState, _BoundaryInspectionMetrics]:
        """Evaluate only a Replay Boundary accepted by the raw scan."""

        return jax.lax.cond(
            state.replay_valid,
            evaluate_boundary,
            reject_boundary,
            state,
        )

    return inspect_boundary

def _host_snapshot_bytes(value: Any) -> int:
    """Return the exact bytes materialized by one synchronized host snapshot."""

    return sum(np.asarray(leaf).nbytes for leaf in jax.tree.leaves(value))


def _finish_failure(
    config: ProfileConfig,
    *,
    failure: str,
    message: str,
    timings: dict[str, float | None],
    step_executions: int,
    earlier_hsm_evaluations: int,
    target_hsm_evaluations: int,
    clock_ns: Callable[[], int],
    rendering_started: int,
    failure_kind: ProfileWorkerFailureKind,
    telemetry: HSMProfileTelemetry | None = None,
) -> ProfileRun:
    """Render one compact failure and preserve its structured envelope."""

    report = _format_production_failure_report(
        config,
        failure=failure,
        message=message,
        timings=timings,
        step_executions=step_executions,
        earlier_hsm_evaluations=earlier_hsm_evaluations,
        target_hsm_evaluations=target_hsm_evaluations,
        telemetry=telemetry,
    )
    timings["rendering"] = _seconds(rendering_started, clock_ns())
    timings["materialization"] = timings["rendering"]
    report = report.replace(
        "Rendering: n/a",
        f"Rendering: {_render_seconds(timings['rendering'])}",
    )
    structured_result = _failure_structured_result(
        config,
        failure=failure,
        message=message,
        timings=timings,
        telemetry=telemetry,
    )
    structured_result["outcome"]["presentations"] = {"text": report}
    return ProfileRun(
        success=False,
        report=report,
        failure_kind=failure_kind,
        timings=timings,
        structured_result=structured_result,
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
    environment, hsm, profile_state = _initialize_profile_environment(config)
    jax.block_until_ready(profile_state)
    startup_finished = clock_ns()

    phase_callback(ProfileWorkerPhase.PREPARATION)
    replay_scan = _make_replay_scan(environment, hsm)
    inspect_boundary = _make_boundary_inspection(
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

    timings = _base_timings(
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
    timings["boundary_advancement"] = _seconds(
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
    timings["target_dispatch"] = _seconds(
        target_dispatch_started,
        target_dispatched,
    )
    timings["target_synchronization"] = _seconds(
        target_synchronization_started,
        target_synchronized,
    )
    timings["catalogue_dispatch"] = timings["target_dispatch"]
    timings["catalogue_synchronization"] = timings["target_synchronization"]

    host_projection_started = clock_ns()
    profile_state, traversal_metrics, target_metrics = jax.device_get(
        (profile_state, traversal_metrics, target_metrics)
    )
    host_transfer_bytes = _host_snapshot_bytes(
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
    timings["host_projection"] = _seconds(host_projection_started, clock_ns())
    phase_callback(ProfileWorkerPhase.REPORT_MATERIALIZATION)
    rendering_started = clock_ns()
    if illegal_traversal_index is not None:
        return _finish_failure(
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
        return _finish_failure(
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
        return _finish_failure(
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
        return _finish_failure(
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
        return _finish_failure(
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
    identity_context = _identity_context(profile_state, config, telemetry)
    game_rows = _compact_authority_game_rows(
        environment,
        profile_state,
        config,
        telemetry,
        identity_context,
    )
    authority_hands = _authority_hand_snapshot(
        environment,
        profile_state,
        config,
        identity_context,
    )
    memory_analysis = inspection_executable.memory_analysis()
    xla_result_bytes = (
        0
        if memory_analysis is None
        else int(memory_analysis.output_size_in_bytes)
    )
    structured_result = _profile_structured_result(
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
    timings["host_projection"] = _seconds(host_projection_started, clock_ns())
    rendering_started = clock_ns()
    report = _format_production_success_report(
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
    timings["rendering"] = _seconds(
        rendering_started,
        clock_ns(),
    )
    timings["materialization"] = timings["rendering"]
    report = report.replace(
        "Rendering: n/a",
        f"Rendering: {_render_seconds(timings['rendering'])}",
    )
    structured_result["outcome"]["timings"] = _report_timings(timings)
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
