"""Reproducible one-boundary HSM profiling runner."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from time import perf_counter_ns
from typing import Any, Callable

import jax
import jax.numpy as jnp
import jaxmarl

from llm_hanabi.game_seed import key_from_game_seed, runtime_key_from_game_seed

from . import api, profile_instrumentation as _profile_instrumentation
from .config import semantic_profile_from_config
from .contract import (
    FullDiagnosticMode,
    HSMEvaluationFailureCategory,
    HSMEvaluationPhase,
)
from .evaluation import evaluation_generation_id
from .profile_instrumentation import (
    HSMWorkMeasurements,
    InstrumentedArchiveReplaySpine,
    MeasurementCounter,
    unavailable_work_measurements,
)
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
        preset_action_ids: Optional exact sequence of Canonical Action IDs.
        manual: Whether to prompt for authority-legal actions.
        detail: Whether the report includes detailed measurements.
    """

    run_seed: int = 0
    game_index: int = 0
    replay_boundary: int = 0
    policy_path: Path | None = None
    preset_action_ids: tuple[int, ...] | None = None
    manual: bool = False
    detail: bool = False
    num_players: int = 2

    def __post_init__(self) -> None:
        if min(self.run_seed, self.game_index, self.replay_boundary) < 0:
            raise ValueError(
                "Run Seed, Game Index, and Replay Boundary must be non-negative"
            )
        if (
            self.policy_path is None
            and self.preset_action_ids is None
            and not self.manual
        ):
            raise ValueError("at least one traversal source must be supplied")
        if self.num_players < 2 or self.num_players > 5:
            raise ValueError("standard Hanabi requires two to five players")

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


def _milliseconds(start_ns: int, end_ns: int) -> float:
    return (end_ns - start_ns) / 1_000_000


def _current_authority_agent(env: Any, state: Any) -> tuple[int, str]:
    actor_seat = int(jnp.argmax(state.cur_player_idx))
    roster_player = int(state.seat_order[actor_seat])
    return actor_seat, env.agents[roster_player]


def _format_success_report(
    config: ProfileConfig,
    *,
    perspective_player: int,
    timings: dict[str, float],
    report_materialization_ms: float,
    work: HSMWorkMeasurements,
    cache_state: str,
) -> str:
    def measurement(counter: MeasurementCounter | None) -> str:
        return "n/a" if counter is None else counter.render()

    rows = [
        "HSM ONE-BOUNDARY PROFILE",
        "Result: SUCCESS",
        f"Measurements: {'OVERFLOWED' if work.overflowed else 'COMPLETE'}",
        "",
        "RUN",
        f"Run Seed: {config.run_seed}",
        f"Game Index: {config.game_index}",
        f"Game Seed: {config.game_seed}",
        f"Replay Boundary: {config.replay_boundary}",
        f"Perspective Player: {perspective_player}",
        f"Traversal Source: {resolve_traversal_source(config).value}",
        f"Instrumentation Mode: {'detailed' if config.detail else 'counters'}",
        "",
        "TIMING",
        f"Startup: {timings['startup']:.3f} ms",
        f"Preparation: {timings['preparation']:.3f} ms",
        f"Traversal: {timings['traversal']:.3f} ms",
        (
            "Lowering: n/a"
            if timings["lowering"] < 0
            else f"Lowering: {timings['lowering']:.3f} ms"
        ),
        (
            "Compilation: n/a"
            if timings["compilation"] < 0
            else f"Compilation: {timings['compilation']:.3f} ms"
        ),
        f"Compilation Cache: {cache_state}",
        f"Single Evaluation: {timings['evaluation']:.3f} ms",
        f"Final Synchronization: {timings['synchronization']:.3f} ms",
        f"Host Report Materialization: {report_materialization_ms:.3f} ms",
        "Nested HSM spans overlap and are not additive.",
        "Stable Projection: n/a",
        "Compilation: n/a",
        "Backwards Slicing: n/a",
        "Propagation/Canonicalization: n/a",
        "Exact Solving: n/a",
        "Result Projection: n/a",
        "",
        "WORK",
        f"Sliced Items: {measurement(work.sliced_items)}",
        f"Propagation Steps: {measurement(work.propagation_steps)}",
        f"Exact Queries: {measurement(work.exact_queries)}",
        f"Branches: {measurement(work.branches)}",
        f"Pruned Branches: {measurement(work.pruned_branches)}",
        f"Merged Diagnoses: {measurement(work.merged_diagnoses)}",
        f"Diagnoses: {measurement(work.diagnoses)}",
        f"Mistaken Actions: {measurement(work.mistaken_actions)}",
        f"Cache Hits: {measurement(work.cache_hits)}",
        f"Cache Misses: {measurement(work.cache_misses)}",
        f"Capacity Pressure: {measurement(work.capacity_pressure)}",
    ]
    if config.detail:
        rows.extend(
            (
                f"Evaluation Invocations: {work.evaluation_invocations.render()}",
                f"Transition Capacity: {measurement(work.transition_capacity)}",
                f"Card Capacity: {measurement(work.card_capacity)}",
                f"Connection Capacity: {measurement(work.connection_capacity)}",
                f"Obligation Capacity: {measurement(work.obligation_capacity)}",
                "Child Span Stable Projection: n/a",
                "Child Span Semantic Compilation: n/a",
                "Child Span Exact Solver: n/a",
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
    def timing(name: str) -> str:
        value = timings.get(name)
        return "n/a" if value is None else f"{value:.3f} ms"

    rows = (
        "HSM ONE-BOUNDARY PROFILE",
        "Result: FAILURE",
        "Measurements: PARTIAL",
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
        f"Lowering/Compilation: {timing('compilation')}",
        "Compilation Cache: n/a",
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
    ]
    if config.detail:
        rows.extend(
            (
                f"Topology Players: {int(failure.topology_id)}",
                f"Semantic Profile ID: {int(failure.semantic_profile_id)}",
                (
                    "Invariant Defect: "
                    f"{int(failure.invariant_failure.primary_defect)}"
                ),
                (
                    "Unsatisfiable Core Entries: "
                    f"{int(failure.unsatisfiable_core.count)}"
                ),
            )
        )
    rows.extend(
        (
            "",
            "WORK",
            f"Evaluation Invocations: {work.evaluation_invocations.render()}",
        )
    )
    return "\n".join(rows) + "\n"


def run_profile(
    config: ProfileConfig,
    *,
    implementation: api.HSMImplementation[Any] | None = None,
    input_fn: Callable[[str], str] = input,
    policy_loader: Callable[[Path], Any] | None = None,
    clock_ns: Callable[[], int] = perf_counter_ns,
) -> ProfileRun:
    """Traverse one JAXMARL game and evaluate exactly one Replay Boundary.

    Args:
        config: Reproducible coordinates and traversal source.
        implementation: Separately selected HSM implementation. The command
            supplies the instrumented implementation; callers may provide
            another implementation at this public HSM boundary.
        input_fn: Manual-input boundary used only for manual traversal.
        policy_loader: Repository trained-policy loader boundary.
        clock_ns: Monotonic host clock used for additive timing attribution.

    Returns:
        Stable host-facing report and success status.
    """

    started = clock_ns()
    env = jaxmarl.make("hanabi", num_agents=config.num_players)
    startup_finished = clock_ns()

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
    instrumented = implementation is None
    hsm = implementation or InstrumentedArchiveReplaySpine(detail=config.detail)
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
        policy = policy_loader(config.policy_path)
        policy_players = getattr(getattr(policy, "env", None), "num_agents", None)
        if policy_players is not None and int(policy_players) != config.num_players:
            raise ValueError("policy topology does not match the profiling game")
        hidden_states = [
            policy.initial_hidden_state(batch_size=1) for _ in range(config.num_players)
        ]
    preparation_finished = clock_ns()

    for boundary_index in range(config.replay_boundary):
        actor_seat, authority_agent = _current_authority_agent(env, state)
        del actor_seat
        authority_legal = env.get_legal_moves(state)[authority_agent].astype(jnp.bool_)
        if selected_source is TraversalSource.PRESET:
            assert config.preset_action_ids is not None
            action = int(config.preset_action_ids[boundary_index])
        elif selected_source is TraversalSource.POLICY:
            assert policy is not None and hidden_states is not None
            roster_player = env.agents.index(authority_agent)
            runtime_key, policy_key = jax.random.split(runtime_key)
            decision = policy.greedy_action(
                observation=observations[authority_agent],
                legal_actions=authority_legal,
                hidden_state=hidden_states[roster_player],
                done=False,
                rng=policy_key,
            )
            hidden_states[roster_player] = decision.hidden_state
            action = int(decision.action_index)
        else:
            legal_ids = tuple(
                int(index) for index in jnp.flatnonzero(authority_legal[:-1]).tolist()
            )
            while True:
                try:
                    action = int(
                        input_fn(
                            f"Boundary {boundary_index}; legal Canonical Action "
                            f"IDs {legal_ids}: "
                        )
                    )
                except (TypeError, ValueError):
                    continue
                if action in legal_ids:
                    break

        action_is_legal = (
            action >= 0
            and action < authority_legal.shape[0] - 1
            and bool(authority_legal[action])
        )
        if not action_is_legal:
            failed = clock_ns()
            report = _format_failure_report(
                config,
                failure=(
                    "POLICY_ILLEGAL_ACTION"
                    if selected_source is TraversalSource.POLICY
                    else "TRAVERSAL_ILLEGAL_ACTION"
                ),
                message=f"Canonical Action ID {action} is not authority-legal",
                timings={
                    "startup": _milliseconds(started, startup_finished),
                    "preparation": _milliseconds(
                        startup_finished, preparation_finished
                    ),
                    "traversal": _milliseconds(preparation_finished, failed),
                },
            )
            return ProfileRun(success=False, report=report)

        archive = adapter.record_action_archive(archive, action)
        actions = {agent: jnp.asarray(0, dtype=jnp.int32) for agent in env.agents}
        actions[authority_agent] = jnp.asarray(action, dtype=jnp.int32)
        runtime_key, step_key = jax.random.split(runtime_key)
        observations, state, _, dones, _ = env.step_env(step_key, state, actions)
        jax.block_until_ready(state)
        if bool(dones["__all__"]):
            failed = clock_ns()
            report = _format_failure_report(
                config,
                failure="EARLY_TERMINAL",
                message=(
                    "JAXMARL terminated without a next actor before requested "
                    f"Replay Boundary {config.replay_boundary}"
                ),
                timings={
                    "startup": _milliseconds(started, startup_finished),
                    "preparation": _milliseconds(
                        startup_finished, preparation_finished
                    ),
                    "traversal": _milliseconds(preparation_finished, failed),
                },
            )
            return ProfileRun(success=False, report=report)
    traversal_finished = clock_ns()

    actor_seat, authority_agent = _current_authority_agent(env, state)
    authority_legal = env.get_legal_moves(state)[authority_agent].astype(jnp.bool_)
    legal_action_mask = adapter.project_legal_actions_archive(archive, authority_legal)
    action_count = authority_legal.shape[0]
    profile = semantic_profile_from_config({})
    lowering_ms = -1.0
    compilation_ms = -1.0
    cache_state = "n/a"
    if instrumented:
        evaluation_operation = jax.jit(
            lambda current_archive, current_legal: api.evaluate_hsm(
                hsm,
                current_archive,
                target_boundary=jnp.asarray(config.replay_boundary, dtype=jnp.int16),
                evidence_boundary=jnp.asarray(config.replay_boundary, dtype=jnp.int16),
                perspective_player=jnp.asarray(actor_seat, dtype=jnp.int8),
                action_count=jnp.asarray(action_count, dtype=jnp.int8),
                noop_action_id=jnp.asarray(action_count - 1, dtype=jnp.int8),
                legal_action_mask=current_legal,
                semantic_profile=profile,
                output_mode=FullDiagnosticMode(),
            )
        )
        lowering_started = clock_ns()
        lowered = evaluation_operation.lower(archive, legal_action_mask)
        lowering_finished = clock_ns()
        executable = lowered.compile()
        compilation_finished = clock_ns()
        lowering_ms = _milliseconds(lowering_started, lowering_finished)
        compilation_ms = _milliseconds(lowering_finished, compilation_finished)
        cache_state = "MISS"
        evaluation_started = clock_ns()
        outcome = executable(archive, legal_action_mask)
    else:
        evaluation_started = clock_ns()
        outcome = api.evaluate_hsm(
            hsm,
            archive,
            target_boundary=jnp.asarray(config.replay_boundary, dtype=jnp.int16),
            evidence_boundary=jnp.asarray(config.replay_boundary, dtype=jnp.int16),
            perspective_player=jnp.asarray(actor_seat, dtype=jnp.int8),
            action_count=jnp.asarray(action_count, dtype=jnp.int8),
            noop_action_id=jnp.asarray(action_count - 1, dtype=jnp.int8),
            legal_action_mask=legal_action_mask,
            semantic_profile=profile,
            output_mode=FullDiagnosticMode(),
        )
    evaluation_finished = clock_ns()
    jax.block_until_ready(outcome)
    synchronized = clock_ns()
    if not bool(outcome.success_valid):
        if isinstance(hsm, InstrumentedArchiveReplaySpine):
            failed_work = hsm.materialize_work(outcome)
        else:
            failed_work = unavailable_work_measurements(evaluation_invocations=1)
        report = _format_hsm_failure_report(
            config,
            outcome=outcome,
            timings={
                "startup": _milliseconds(started, startup_finished),
                "preparation": _milliseconds(startup_finished, preparation_finished),
                "traversal": _milliseconds(preparation_finished, traversal_finished),
                "compilation": (
                    None if compilation_ms < 0 else compilation_ms + lowering_ms
                ),
                "evaluation": _milliseconds(evaluation_started, evaluation_finished),
                "synchronization": _milliseconds(evaluation_finished, synchronized),
            },
            work=failed_work,
        )
        return ProfileRun(success=False, report=report)
    if isinstance(hsm, InstrumentedArchiveReplaySpine):
        work = hsm.materialize_work(outcome)
    else:
        work = unavailable_work_measurements(evaluation_invocations=1)

    timings = {
        "startup": _milliseconds(started, startup_finished),
        "preparation": _milliseconds(startup_finished, preparation_finished),
        "traversal": _milliseconds(preparation_finished, traversal_finished),
        "lowering": lowering_ms,
        "compilation": compilation_ms,
        "evaluation": _milliseconds(evaluation_started, evaluation_finished),
        "synchronization": _milliseconds(evaluation_finished, synchronized),
    }
    materialization_started = clock_ns()
    _format_success_report(
        config,
        perspective_player=actor_seat,
        timings=timings,
        report_materialization_ms=0.0,
        work=work,
        cache_state=cache_state,
    )
    materialization_finished = clock_ns()
    report = _format_success_report(
        config,
        perspective_player=actor_seat,
        timings=timings,
        report_materialization_ms=_milliseconds(
            materialization_started, materialization_finished
        ),
        work=work,
        cache_state=cache_state,
    )
    return ProfileRun(success=True, report=report)


def _non_negative(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def parse_profile_args(
    argv: tuple[str, ...] | list[str] | None = None,
) -> ProfileConfig:
    """Parse the installed one-boundary profiler command."""

    parser = argparse.ArgumentParser(
        prog="hsm-one-boundary-profile",
        description="Run one reproducible JAXMARL HSM boundary profile.",
    )
    parser.add_argument("--run-seed", type=_non_negative, default=0)
    parser.add_argument("--game-index", type=_non_negative, default=0)
    parser.add_argument("--replay-boundary", type=_non_negative, default=0)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--preset-action-ids", nargs="*", type=int)
    parser.add_argument("--manual", action="store_true")
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--num-players", type=int, choices=range(2, 6), default=2)
    args = parser.parse_args(argv)
    try:
        config = ProfileConfig(
            run_seed=args.run_seed,
            game_index=args.game_index,
            replay_boundary=args.replay_boundary,
            policy_path=args.policy,
            preset_action_ids=(
                None
                if args.preset_action_ids is None
                else tuple(args.preset_action_ids)
            ),
            manual=args.manual,
            detail=args.detail,
            num_players=args.num_players,
        )
    except ValueError as error:
        parser.error(str(error))
    if (
        resolve_traversal_source(config) is TraversalSource.PRESET
        and len(config.preset_action_ids or ()) != config.replay_boundary
    ):
        parser.error(
            "preset Canonical Action IDs must have exactly Replay Boundary entries"
        )
    return config


def main(argv: tuple[str, ...] | list[str] | None = None) -> int:
    """Run the installed profiler command and return a process exit status."""

    config = parse_profile_args(argv)
    try:
        result = run_profile(config)
    except (OSError, RuntimeError, ValueError) as error:
        result = ProfileRun(
            success=False,
            report=_format_failure_report(
                config,
                failure="INITIALIZATION",
                message=str(error),
                timings={},
            ),
        )
    print(result.report, end="")
    return 0 if result.success else 1
