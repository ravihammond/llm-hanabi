"""One-game training-equivalent selected-action HSM profiler."""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from time import monotonic, perf_counter_ns
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import jaxmarl
import optax
from flax.training.train_state import TrainState

from llm_hanabi.game_seed import key_from_game_seed, runtime_key_from_game_seed
from obl.obl_train.networks import ActorCritic, BeliefModel, LSTMEncoder
from obl.obl_train.production_step import (
    ProductionStepControl,
    make_production_step,
)
from obl.obl_train.rollout import batchify
from obl.obl_train.wrappers import ConventionRewardLogWrapper

from . import api
from .archive import ArchiveReplaySpine
from .config import semantic_profile_from_config
from .contract import (
    MAX_TRANSITIONS,
    Classifier,
    HSMEvaluationFailureCategory,
    HSMEvaluationPhase,
    HSMProfileCounter,
    HSMProfileTelemetry,
    empty_hsm_profile_telemetry,
)
from .profile_instrumentation import (
    HSMRegionMeasurement,
    unavailable_region_measurements,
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
from .program import DecisionKind
from .wrapper import HGroupWrapper


@dataclass(frozen=True)
class ProfileConfig:
    """Public coordinates and operational limits for one profiler run."""

    run_seed: int = 0
    game_index: int = 0
    replay_boundary: int = 0
    model_seed: int = 0
    preset_action_ids: tuple[int, ...] | None = None
    num_players: int = 2
    hsm_detail: str | None = None
    memory_limit_bytes: int = DEFAULT_MEMORY_LIMIT_BYTES
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    heartbeat_interval_seconds: float = DEFAULT_HEARTBEAT_INTERVAL_SECONDS
    sample_interval_seconds: float = DEFAULT_SAMPLE_INTERVAL_SECONDS
    termination_grace_seconds: float = DEFAULT_TERMINATION_GRACE_SECONDS

    def __post_init__(self) -> None:
        if (
            min(
                self.run_seed,
                self.game_index,
                self.replay_boundary,
                self.model_seed,
            )
            < 0
        ):
            raise ValueError(
                "Run Seed, Game Index, Replay Boundary, and Model Seed must be "
                "non-negative"
            )
        if self.preset_action_ids is None:
            raise ValueError("preset Canonical Action IDs must be supplied")
        if len(self.preset_action_ids) != self.replay_boundary:
            raise ValueError(
                "preset Canonical Action IDs must have exactly Replay Boundary "
                "entries"
            )
        if any(
            action_id < 0 or action_id >= 20 for action_id in self.preset_action_ids
        ):
            raise ValueError(
                "preset Canonical Action IDs must fit the two-player action "
                "range 0 through 19"
            )
        if self.num_players != 2:
            raise ValueError(
                "the fixed-capacity selected-action profiler supports two players"
            )
        if self.hsm_detail not in (None, "decisions"):
            raise ValueError("HSM detail must be 'decisions' when supplied")
        if self.replay_boundary > MAX_TRANSITIONS:
            raise ValueError("Replay Boundary exceeds the fixed two-player capacity")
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

    @property
    def game_seed(self) -> int:
        """Return the reproducible Game Seed selected by this run."""

        return self.run_seed + self.game_index


@dataclass(frozen=True)
class ProfileRun:
    """Completed worker-facing profile result."""

    success: bool
    report: str
    failure_kind: ProfileWorkerFailureKind | None = None
    timings: dict[str, float | None] = field(default_factory=dict)
    hsm_search_counters: dict[str, int] = field(default_factory=dict)


class _ProfileStepState(NamedTuple):
    """Current production state plus an asynchronous traversal activity mask."""

    production: Any
    active: jnp.ndarray


class _ProfileStepMetrics(NamedTuple):
    """Small profiler projection that keeps HSM work live without transitions."""

    step_executed: jnp.ndarray
    authority_action_legal: jnp.ndarray
    returned_episode: jnp.ndarray
    hsm_evaluated: jnp.ndarray
    hsm_failure_valid: jnp.ndarray
    acting_roster_player: jnp.ndarray
    selected_action_id: jnp.ndarray
    selected_follow: jnp.ndarray
    selected_violation: jnp.ndarray
    hsm_profile_telemetry: HSMProfileTelemetry


def _seconds(start_ns: int, end_ns: int) -> float:
    return (end_ns - start_ns) / 1_000_000_000


def _profile_step_config(num_players: int) -> dict[str, Any]:
    """Return the fixed inference configuration for one profiler game."""

    return {
        "NUM_ACTORS": num_players,
        "NUM_ENVS": 1,
        "ENV_KWARGS": {"num_agents": num_players},
        "RNN": False,
        "NUM_RNN_LAYERS": 1,
        "NUM_FF_LAYERS": 0,
        "LAYER_WIDTH": 32,
        "PUBLIC_RNN": False,
        "ACTOR_FF_STREAM": False,
        "CRITIC_FF_STREAM": False,
        "MULTIPLY_PUBLIC_PRIVATE": True,
        "CRITIC_CENTRALIZED": False,
        "LAYER_NORM": False,
        "DROPOUT_RATE": 0.0,
        "PRE_LSTM_DROPOUT": False,
        "POST_LSTM_LAYER_NORM": False,
        "TRAIN_BELIEF_MODEL": True,
        "ACTOR_CRITIC_FOLDER": False,
        "REWARD_SHAPING_MODE": "none",
    }


def _initialize_profile_environment(
    config: ProfileConfig,
    implementation: api.HSMImplementation[Any] | None,
) -> tuple[Any, dict[str, Any], Any, Any]:
    """Initialize one production-wrapped Hanabi game and HSM lane."""

    step_config = _profile_step_config(config.num_players)
    authority = jaxmarl.make("hanabi", num_agents=config.num_players)
    hsm = implementation or ArchiveReplaySpine(
        selected_action_num_players=config.num_players
    )
    environment = ConventionRewardLogWrapper(
        HGroupWrapper(
            authority,
            implementation=hsm,
            semantic_profile=semantic_profile_from_config({}),
            profile_hsm_telemetry=True,
        )
    )
    reset_keys = jax.random.split(
        key_from_game_seed(config.game_seed),
        step_config["NUM_ENVS"],
    )
    observations, environment_state = jax.vmap(environment.reset)(reset_keys)
    return environment, step_config, observations, environment_state


def _initialize_production_runner(
    config: ProfileConfig,
    environment: Any,
    step_config: dict[str, Any],
    observations: Any,
    environment_state: Any,
) -> tuple[Callable[..., Any], Any]:
    """Initialize real policy and belief inference state for the shared step."""

    num_actors = step_config["NUM_ACTORS"]
    done = jnp.ones((num_actors,), dtype=jnp.bool_)
    previous_action = jnp.full(
        (num_actors,),
        environment.action_space(environment.agents[0]).n - 1,
        dtype=jnp.int32,
    )
    actor_observations = batchify(
        observations,
        environment.agents,
        num_actors,
    )
    authority_state = environment_state.env_state.env_state
    available_actions = batchify(
        jax.vmap(environment.get_legal_moves)(authority_state),
        environment.agents,
        num_actors,
    )
    hands = authority_state.player_hands
    flattened_hands = hands.swapaxes(0, 1).reshape((num_actors, -1))

    _, policy_key, belief_key = jax.random.split(
        jax.random.PRNGKey(config.model_seed),
        3,
    )
    policy = ActorCritic(
        environment.action_space(environment.agents[0]).n,
        config=step_config,
    )
    policy_hidden = ActorCritic.initialize_hidden_state(
        step_config["RNN"],
        step_config["NUM_RNN_LAYERS"],
        num_actors,
        step_config["LAYER_WIDTH"],
    )
    policy_state = TrainState.create(
        apply_fn=policy.apply,
        params=policy.init(
            policy_key,
            policy_hidden,
            (
                actor_observations[None],
                flattened_hands[None],
                done[None],
                available_actions[None],
            ),
        ),
        tx=optax.sgd(0.0),
    )

    belief = BeliefModel(
        hidden_size=step_config["LAYER_WIDTH"],
        num_colors=environment.num_colors,
        num_ranks=environment.num_ranks,
        hand_size=environment.hand_size,
        num_rnn_layers=step_config["NUM_RNN_LAYERS"],
        num_ff_layers_encoder=0,
        num_ff_layers_decoder=0,
        count_based=True,
    )
    belief_hidden = LSTMEncoder.initialize_hidden_state(
        step_config["NUM_RNN_LAYERS"],
        num_actors,
        step_config["LAYER_WIDTH"],
    )
    belief_state = TrainState.create(
        apply_fn=belief.apply,
        params=belief.init(
            belief_key,
            belief_hidden,
            actor_observations,
            done,
            method=BeliefModel.encode,
        ),
        tx=optax.sgd(0.0),
    )

    runner_state = (
        policy_state,
        belief_state,
        environment_state,
        previous_action,
        observations,
        done,
        policy_hidden,
        belief_hidden,
        jnp.asarray(0.0, dtype=jnp.float32),
        runtime_key_from_game_seed(config.game_seed),
    )
    production_step = make_production_step(
        environment,
        step_config,
        h_group_route=True,
        verifier=None,
        belief_encode_method=BeliefModel.encode,
    )
    return production_step, runner_state


def _make_profile_step(
    production_step: Callable[..., Any],
) -> Callable[
    [_ProfileStepState, ProductionStepControl],
    tuple[_ProfileStepState, _ProfileStepMetrics],
]:
    """Project the shared production step onto bounded profiler outputs.

    The production module still owns all policy, belief, Hanabi, and HSM work.
    This adapter keeps only the current runner and scalar observations required
    by the profiler, allowing each full rollout ``Transition`` to become dead
    inside the compiled call. Its activity mask also prevents later preset
    calls from advancing after an asynchronously observed illegal or terminal
    turn.
    """

    def profile_step(
        state: _ProfileStepState,
        control: ProductionStepControl,
    ) -> tuple[_ProfileStepState, _ProfileStepMetrics]:
        def execute(current_production):
            next_production, transition = production_step(
                current_production,
                control,
            )
            info = transition.info
            authority_action_legal = jnp.any(info["authority_action_legal"])
            returned_episode = jnp.any(info["returned_episode"])
            hsm_evaluated = jnp.any(info["hsm_evaluated"])
            hsm_failure_valid = jnp.any(info["hsm_failure_valid"])
            acting_roster_player = jnp.argmax(info["is_acting_player"]).astype(jnp.int8)
            selected_action_id = info["hsm_action_time"].selected_action_id[
                acting_roster_player
            ]
            profile_telemetry = jax.tree.map(
                lambda value: value[acting_roster_player],
                info["hsm_profile_telemetry"],
            )
            metrics = _ProfileStepMetrics(
                step_executed=jnp.asarray(True, dtype=jnp.bool_),
                authority_action_legal=authority_action_legal,
                returned_episode=returned_episode,
                hsm_evaluated=hsm_evaluated,
                hsm_failure_valid=hsm_failure_valid,
                acting_roster_player=acting_roster_player,
                selected_action_id=selected_action_id,
                selected_follow=jnp.any(info["hsm_follow"]),
                selected_violation=jnp.any(info["hsm_violation"]),
                hsm_profile_telemetry=profile_telemetry,
            )
            next_active = (
                authority_action_legal & ~returned_episode & ~hsm_failure_valid
            )
            return _ProfileStepState(next_production, next_active), metrics

        def skip(current_production):
            metrics = _ProfileStepMetrics(
                step_executed=jnp.asarray(False, dtype=jnp.bool_),
                authority_action_legal=jnp.asarray(True, dtype=jnp.bool_),
                returned_episode=jnp.asarray(False, dtype=jnp.bool_),
                hsm_evaluated=jnp.asarray(False, dtype=jnp.bool_),
                hsm_failure_valid=jnp.asarray(False, dtype=jnp.bool_),
                acting_roster_player=jnp.asarray(-1, dtype=jnp.int8),
                selected_action_id=jnp.asarray(-1, dtype=jnp.int8),
                selected_follow=jnp.asarray(False, dtype=jnp.bool_),
                selected_violation=jnp.asarray(False, dtype=jnp.bool_),
                hsm_profile_telemetry=empty_hsm_profile_telemetry(),
            )
            return _ProfileStepState(current_production, state.active), metrics

        return jax.lax.cond(
            state.active,
            execute,
            skip,
            state.production,
        )

    return profile_step


def _step_control(
    *,
    action_id: int | None,
    evaluate_hsm: bool,
    num_actors: int,
    num_envs: int,
) -> ProductionStepControl:
    """Build fixed-shape runtime controls without inspecting device state."""

    return ProductionStepControl(
        action_override=jnp.full((num_actors,), -1, dtype=jnp.int32),
        authority_action_override=jnp.full(
            (num_envs,),
            -1 if action_id is None else action_id,
            dtype=jnp.int32,
        ),
        evaluate_hsm=jnp.asarray(evaluate_hsm, dtype=jnp.bool_),
    )


def _render_seconds(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f} s"


_REGION_LABELS = {
    "selected_action_hsm": "Selected Action HSM",
    "observer_replay_projection": "Observer Replay Projection",
    "chronological_knowledge_compilation": "Chronological Knowledge Construction",
    "multi_root_semantic_compilation": "Multi-Root Semantic Construction",
    "exact_solving_result_projection": "Exact Solve / Selected Result Projection",
}


_IDENTITY_COLOR_LABELS = ("R", "Y", "G", "W", "B")


def _identity_set(identity_mask: int) -> str:
    """Render one exact Physical Card Identity mask in canonical order."""

    identities = [
        f"{_IDENTITY_COLOR_LABELS[identity // 5]}{identity % 5 + 1}"
        for identity in range(25)
        if identity_mask & (1 << identity)
    ]
    return f"[{' '.join(identities)}]"


def _classification_label(follow: bool, violation: bool) -> str:
    """Render the compact selected-action classification."""

    return {
        (False, False): "neither",
        (True, False): "follow",
        (False, True): "violation",
        (True, True): "follow and violation",
    }[(follow, violation)]


def _rule_label(classifier: Classifier) -> str:
    """Render one stable HSM Classification Row label."""

    return classifier.name.replace("_", " ").title().replace("Mcvp", "MCVP")


def _format_decision_ledger(
    telemetry: HSMProfileTelemetry,
) -> tuple[str, ...]:
    """Render the bounded per-Decision aggregate ledger."""

    ledger = telemetry.decisions
    rows: list[str] = ["", "HSM DECISION LEDGER"]
    overflow_labels = (
        "Choice Attempts",
        "Feasible Children",
        "Contradictory Children",
        "Completed Residuals",
    )

    def coordinate(value: int) -> str:
        return "n/a" if value < 0 else str(value)

    for row, valid in enumerate(ledger.valid):
        if not bool(valid):
            continue
        kind_value = int(ledger.kind[row])
        try:
            kind = DecisionKind(kind_value).name.replace("_", " ").title()
        except ValueError:
            kind = f"Unknown ({kind_value})"
        overflowed = [
            label
            for index, label in enumerate(overflow_labels)
            if bool(ledger.counter_overflow[row, index])
        ]
        rows.extend(
            (
                f"Decision Index: {int(ledger.decision_index[row])}",
                f"Decision Kind: {kind}",
                "Associated Coordinate:",
                f"  Card: {coordinate(int(ledger.card_id[row]))}",
                f"  Source: {coordinate(int(ledger.source_id[row]))}",
                f"  Root: {coordinate(int(ledger.root_boundary[row]))}",
                f"  Rule: {coordinate(int(ledger.rule_id[row]))}",
                f"Domain Width: {int(ledger.domain_width[row])}",
                ("Status: " + ("relevant" if bool(ledger.relevant[row]) else "pruned")),
                f"Choice Attempts: {int(ledger.choice_attempts[row])}",
                f"Feasible Children: {int(ledger.feasible_children[row])}",
                (
                    "Contradictory Children: "
                    f"{int(ledger.contradictory_children[row])}"
                ),
                (
                    "Completed Residuals Below Decision: "
                    f"{int(ledger.completed_residuals[row])}"
                ),
                (
                    "Counter Overflow: "
                    + ("none" if not overflowed else ", ".join(overflowed))
                ),
                "",
            )
        )
    rows.append(
        "Decision ledger truncated: " + ("yes" if bool(ledger.truncated) else "no")
    )
    return tuple(rows)


def _format_hsm_telemetry_sections(
    telemetry: HSMProfileTelemetry,
    *,
    acting_roster_player: int,
    include_decisions: bool,
) -> tuple[str, ...]:
    """Materialize structured same-run HSM summaries and aggregate card notes."""

    program = telemetry.program
    search = telemetry.search
    overflowed = [
        counter.name.replace("_", " ").title()
        for counter in HSMProfileCounter
        if bool(search.counter_overflow[int(counter)])
    ]
    overflow_label = "none" if not overflowed else ", ".join(overflowed)
    rule_rows = []
    for classifier in Classifier:
        rule_rows.append(
            f"{_rule_label(classifier)}="
            + _classification_label(
                bool(telemetry.rule_follow_mask[int(classifier)]),
                bool(telemetry.rule_violation_mask[int(classifier)]),
            )
        )
    mistaken_rows = [
        str(int(telemetry.mistaken_actions.transition_index[row]))
        for row, valid in enumerate(telemetry.mistaken_actions.valid)
        if bool(valid)
    ]
    mistaken_label = "none" if not mistaken_rows else f"[{' '.join(mistaken_rows)}]"
    card_rows: list[str] = []
    notes = telemetry.card_notes
    for slot, valid in enumerate(notes.valid):
        if not bool(valid):
            continue
        card_rows.extend(
            (
                f"Card {slot} (Stable Card ID {int(notes.stable_card_id[slot])})",
                (
                    "  Candidate Identities: "
                    f"{_identity_set(int(notes.candidate_identity_mask[slot]))}"
                ),
                f"  Play Reasons: {_identity_set(int(notes.play_identity_mask[slot]))}",
                (
                    "  Ready/Waiting Reasons: "
                    f"ready={_identity_set(int(notes.ready_play_identity_mask[slot]))}; "
                    f"waiting={_identity_set(int(notes.waiting_play_identity_mask[slot]))}"
                ),
                (
                    "  Save Reasons: "
                    f"five={_identity_set(int(notes.five_save_identity_mask[slot]))}; "
                    f"two={_identity_set(int(notes.two_save_identity_mask[slot]))}; "
                    "critical="
                    f"{_identity_set(int(notes.critical_save_identity_mask[slot]))}"
                ),
                (
                    "  Prompt Reasons: "
                    f"{_identity_set(int(notes.prompt_identity_mask[slot]))}"
                ),
                (
                    "  Finesse Reasons: "
                    f"{_identity_set(int(notes.finesse_identity_mask[slot]))}"
                ),
                (
                    "  Good-Touch Reasons: "
                    f"{_identity_set(int(notes.good_touch_identity_mask[slot]))}"
                ),
                f"  Trash Reasons: {_identity_set(int(notes.trash_identity_mask[slot]))}",
            )
        )
    if not card_rows:
        card_rows.append("No valid current-hand card notes.")
    return (
        "",
        "HSM PERSPECTIVE",
        f"Outer Observer Seat: {int(telemetry.outer_observer_seat)}",
        f"Acting Roster Player: {acting_roster_player}",
        f"Historical Actor Frames: {int(telemetry.historical_actor_frames)}",
        (
            "Independent Outer-Perspective Evaluations: "
            f"{int(telemetry.independent_outer_perspective_evaluations)}"
        ),
        "",
        "HSM PROGRAM",
        f"Historical Roots: {int(program.historical_roots)}",
        f"Current Roots: {int(program.current_roots)}",
        f"Rule Candidates: {int(program.rule_candidates)}",
        f"Connections: {int(program.connections)}",
        f"Obligations: {int(program.obligations)}",
        f"Represented Decisions: {int(program.represented_decisions)}",
        f"Relevant Search Decisions: {int(program.relevant_search_decisions)}",
        f"Pruned Decisions: {int(program.pruned_decisions)}",
        "",
        "HSM SEARCH",
        (
            "Selected Exact Solver Invocations: "
            f"{int(search.selected_exact_solver_invocations)}"
        ),
        (
            "Mistaken Action Fixed-Point Passes: "
            f"{int(search.mistaken_action_fixed_point_passes)}"
        ),
        (
            "Historical Multi-Root Solver Invocations: "
            f"{int(search.historical_multi_root_solver_invocations)}"
        ),
        f"Historical Roots Evaluated: {int(search.historical_roots_evaluated)}",
        f"Decision Choice Attempts: {int(search.decision_choice_attempts)}",
        (
            "Immediately Inconsistent Choices: "
            f"{int(search.immediately_inconsistent_choices)}"
        ),
        f"Completed Residuals: {int(search.completed_residuals)}",
        f"Retained Interpretations: {int(search.retained_interpretations)}",
        "",
        "PHYSICAL FEASIBILITY",
        f"Semantic Cells Attempted: {int(search.semantic_cells_attempted)}",
        f"Semantic Cells Verified: {int(search.semantic_cells_verified)}",
        f"Knowledge-Frame Solves: {int(search.knowledge_frame_solves)}",
        ("Cardinality Passes Executed: " f"{int(search.cardinality_passes_executed)}"),
        f"Cardinality Passes Avoided: {int(search.cardinality_passes_avoided)}",
        f"Matching Requests: {int(search.matching_requests)}",
        f"Matching Traversals: {int(search.matching_traversals)}",
        "",
        "SEARCH REUSE AND SCHEDULING",
        f"Completed-State Reuses: {int(search.completed_state_reuses)}",
        f"Cache Misses: {int(search.cache_misses)}",
        f"Cache Fallbacks: {int(search.cache_fallbacks)}",
        f"Parallel Lane Forks: {int(search.parallel_lane_forks)}",
        f"Backpressure Descents: {int(search.backpressure_descents)}",
        f"Peak Active Lanes: {int(search.peak_active_lanes)}",
        f"Counter Overflow: {overflow_label}",
        "",
        "HSM RESULT",
        f"Selected Action: {int(telemetry.selected_action_id)}",
        (
            "Final Classification: "
            + _classification_label(
                bool(telemetry.final_follow),
                bool(telemetry.final_violation),
            )
        ),
        f"Rule Classification: {'; '.join(rule_rows)}",
        f"Mistaken Actions: {mistaken_label}",
        "Result Quantifier: universal Follow / existential Violation",
        (
            "Diagnostic Capacity Used: "
            f"{int(telemetry.diagnostic_capacity_used)} "
            "(aggregate selected-action mode; diagnoses not materialized)"
        ),
        "",
        "HSM CARD BELIEFS",
        "Perspective: outer observer",
        "Representation: exact candidate sets, not probabilities",
        *card_rows,
        (
            "Note: aggregate candidate sets do not preserve cross-card diagnosis "
            "correlation; diagnosis-by-diagnosis worlds are not materialized."
        ),
        *(_format_decision_ledger(telemetry) if include_decisions else ()),
    )


def _format_production_success_report(
    config: ProfileConfig,
    *,
    acting_roster_player: int,
    selected_action_id: int,
    selected_follow: bool,
    selected_violation: bool,
    timings: dict[str, float | None],
    regions: tuple[HSMRegionMeasurement, ...],
    telemetry: HSMProfileTelemetry | None = None,
) -> str:
    """Render one stable report without inventing internal host stages."""

    selected_result = _classification_label(selected_follow, selected_violation)
    region_rows = tuple(
        (
            f"{_REGION_LABELS.get(measurement.name, measurement.name)}: "
            f"{_render_seconds(measurement.elapsed_seconds)}"
        )
        for measurement in regions
    )
    return "\n".join(
        (
            "HSM PROFILER",
            "",
            "RUN",
            "Result: OK",
            f"Run Seed: {config.run_seed}",
            f"Game Index: {config.game_index}",
            f"Game Seed: {config.game_seed}",
            f"Replay Boundary: {config.replay_boundary}",
            "Execution Size: 1 game",
            "Topology: 2 players",
            "Selected-Action Capacity: fixed",
            f"Acting Roster Player: {acting_roster_player}",
            f"Selected Canonical Action ID: {selected_action_id}",
            "",
            "EXECUTION",
            "Unified Step Executable Compilations: 1",
            f"Step Executions: {config.replay_boundary + 1}",
            "Earlier-Turn HSM Evaluations: 0",
            "Selected-Action HSM Evaluations: 1",
            f"Selected Result: {selected_result}",
            (
                "Executable Reused Across Turns: "
                + ("yes" if config.replay_boundary > 0 else "not applicable")
            ),
            "",
            "HOST TIMING",
            f"Startup: {_render_seconds(timings['startup'])}",
            f"Preparation: {_render_seconds(timings['preparation'])}",
            f"Unified Step Lowering: {_render_seconds(timings['lowering'])}",
            f"Unified Step Compilation: {_render_seconds(timings['compilation'])}",
            (
                "Boundary Advancement: "
                f"{_render_seconds(timings['boundary_advancement'])}"
            ),
            f"Target Step Dispatch: {_render_seconds(timings['target_dispatch'])}",
            (
                "Target Completion Wait: "
                f"{_render_seconds(timings['target_synchronization'])}"
            ),
            (
                "Host Report Materialization: "
                f"{_render_seconds(timings['materialization'])}"
            ),
            "",
            "HSM REGION ATTRIBUTION",
            *region_rows,
            (
                "Note: compiled regions may overlap, fuse, or be reordered; "
                "their durations are not additive."
            ),
            *(
                ()
                if telemetry is None
                else _format_hsm_telemetry_sections(
                    telemetry,
                    acting_roster_player=acting_roster_player,
                    include_decisions=config.hsm_detail == "decisions",
                )
            ),
            "",
        )
    )


def _format_production_failure_report(
    config: ProfileConfig,
    *,
    failure: str,
    message: str,
    timings: dict[str, float | None] | None = None,
    executable_compilations: int = 1,
    step_executions: int = 0,
    earlier_hsm_evaluations: int = 0,
    target_hsm_evaluations: int = 0,
    telemetry: HSMProfileTelemetry | None = None,
) -> str:
    """Render one complete failure without partial semantic output."""

    timing_rows = (
        ()
        if timings is None
        else (
            "",
            "HOST TIMING",
            f"Startup: {_render_seconds(timings['startup'])}",
            f"Preparation: {_render_seconds(timings['preparation'])}",
            f"Unified Step Lowering: {_render_seconds(timings['lowering'])}",
            f"Unified Step Compilation: {_render_seconds(timings['compilation'])}",
            (
                "Boundary Advancement: "
                f"{_render_seconds(timings['boundary_advancement'])}"
            ),
            f"Target Step Dispatch: {_render_seconds(timings['target_dispatch'])}",
            (
                "Target Completion Wait: "
                f"{_render_seconds(timings['target_synchronization'])}"
            ),
            (
                "Host Report Materialization: "
                f"{_render_seconds(timings['materialization'])}"
            ),
        )
    )
    hsm_rows: tuple[str, ...] = ()
    if telemetry is not None:
        phase_value = int(telemetry.failure_phase)
        category_value = int(telemetry.failure_category)
        try:
            phase = HSMEvaluationPhase(phase_value).name.replace("_", " ").title()
        except ValueError:
            phase = f"Unknown ({phase_value})"
        try:
            category = (
                HSMEvaluationFailureCategory(category_value)
                .name.replace("_", " ")
                .title()
            )
        except ValueError:
            category = f"Unknown ({category_value})"
        overflowed = [
            counter.name.replace("_", " ").title()
            for counter in HSMProfileCounter
            if bool(telemetry.search.counter_overflow[int(counter)])
        ]
        hsm_rows = (
            "",
            "HSM RESULT",
            "Result: FAILED",
            f"Failure Phase: {phase}",
            f"Failure Category: {category}",
            f"Failure Reason: {message}",
            "",
            "PARTIAL WORK TELEMETRY",
            "Semantic Result Valid: no",
            (
                "Decision Choice Attempts Before Failure: "
                f"{int(telemetry.search.decision_choice_attempts)}"
            ),
            (
                "Completed Residuals Before Failure: "
                f"{int(telemetry.search.completed_residuals)}"
            ),
            (
                "Counter Overflow: "
                + ("none" if not overflowed else ", ".join(overflowed))
            ),
        )
    return "\n".join(
        (
            "HSM PROFILER",
            "",
            "RUN",
            "Result: FAILED",
            f"Run Seed: {config.run_seed}",
            f"Game Index: {config.game_index}",
            f"Game Seed: {config.game_seed}",
            f"Replay Boundary: {config.replay_boundary}",
            "Execution Size: 1 game",
            f"Failure: {failure}",
            f"Message: {message}",
            "",
            "EXECUTION",
            ("Unified Step Executable Compilations: " f"{executable_compilations}"),
            f"Step Executions: {step_executions}",
            f"Earlier-Turn HSM Evaluations: {earlier_hsm_evaluations}",
            f"Selected-Action HSM Evaluations: {target_hsm_evaluations}",
            *timing_rows,
            *hsm_rows,
            "",
        )
    )


def _base_timings(
    *,
    started: int,
    startup_finished: int,
    preparation_finished: int,
    lowering_started: int,
    lowering_finished: int,
    compilation_started: int,
    compilation_finished: int,
) -> dict[str, float | None]:
    return {
        "startup": _seconds(started, startup_finished),
        "preparation": _seconds(startup_finished, preparation_finished),
        "lowering": _seconds(lowering_started, lowering_finished),
        "compilation": _seconds(compilation_started, compilation_finished),
        "boundary_advancement": None,
        "target_dispatch": None,
        "target_synchronization": None,
        "materialization": None,
    }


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
    materialization_started: int,
    failure_kind: ProfileWorkerFailureKind,
    telemetry: HSMProfileTelemetry | None = None,
) -> ProfileRun:
    """Materialize a failure twice so its displayed duration is authoritative."""

    _format_production_failure_report(
        config,
        failure=failure,
        message=message,
        timings=timings,
        step_executions=step_executions,
        earlier_hsm_evaluations=earlier_hsm_evaluations,
        target_hsm_evaluations=target_hsm_evaluations,
        telemetry=telemetry,
    )
    timings["materialization"] = _seconds(
        materialization_started,
        clock_ns(),
    )
    return ProfileRun(
        success=False,
        report=_format_production_failure_report(
            config,
            failure=failure,
            message=message,
            timings=timings,
            step_executions=step_executions,
            earlier_hsm_evaluations=earlier_hsm_evaluations,
            target_hsm_evaluations=target_hsm_evaluations,
            telemetry=telemetry,
        ),
        failure_kind=failure_kind,
        timings=timings,
    )


def run_profile(
    config: ProfileConfig,
    *,
    implementation: api.HSMImplementation[Any] | None = None,
    clock_ns: Callable[[], int] = perf_counter_ns,
    phase_callback: Callable[[ProfileWorkerPhase], None] = lambda phase: None,
) -> ProfileRun:
    """Compile one production step, advance one game, and solve one target."""

    started = clock_ns()
    phase_callback(ProfileWorkerPhase.STARTUP)
    environment, step_config, observations, environment_state = (
        _initialize_profile_environment(config, implementation)
    )
    startup_finished = clock_ns()

    phase_callback(ProfileWorkerPhase.PREPARATION)
    production_step, runner_state = _initialize_production_runner(
        config,
        environment,
        step_config,
        observations,
        environment_state,
    )
    profile_step = _make_profile_step(production_step)
    profile_state = _ProfileStepState(
        production=runner_state,
        active=jnp.asarray(True, dtype=jnp.bool_),
    )
    preparation_finished = clock_ns()

    template_control = _step_control(
        action_id=None,
        evaluate_hsm=False,
        num_actors=step_config["NUM_ACTORS"],
        num_envs=step_config["NUM_ENVS"],
    )
    jitted_step = jax.jit(profile_step)
    phase_callback(ProfileWorkerPhase.LOWERING)
    lowering_started = clock_ns()
    lowered = jitted_step.lower(profile_state, template_control)
    lowering_finished = clock_ns()
    phase_callback(ProfileWorkerPhase.COMPILATION)
    compilation_started = clock_ns()
    executable = lowered.compile()
    compilation_finished = clock_ns()
    del lowered, jitted_step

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
    traversal_metrics = []
    assert config.preset_action_ids is not None
    for action_id in config.preset_action_ids:
        profile_state, metrics = executable(
            profile_state,
            _step_control(
                action_id=action_id,
                evaluate_hsm=False,
                num_actors=step_config["NUM_ACTORS"],
                num_envs=step_config["NUM_ENVS"],
            ),
        )
        traversal_metrics.append(metrics)
    if traversal_metrics:
        jax.block_until_ready((profile_state, traversal_metrics))
    boundary_advancement_finished = clock_ns()
    timings["boundary_advancement"] = _seconds(
        boundary_advancement_started,
        boundary_advancement_finished,
    )

    earlier_hsm_evaluations = sum(
        int(bool(metrics.hsm_evaluated)) for metrics in traversal_metrics
    )
    earlier_step_executions = sum(
        int(bool(metrics.step_executed)) for metrics in traversal_metrics
    )
    illegal_traversal_index = next(
        (
            index
            for index, metrics in enumerate(traversal_metrics)
            if not bool(metrics.authority_action_legal)
        ),
        None,
    )
    terminal_traversal_index = next(
        (
            index
            for index, metrics in enumerate(traversal_metrics)
            if bool(metrics.returned_episode)
        ),
        None,
    )
    if illegal_traversal_index is not None:
        phase_callback(ProfileWorkerPhase.REPORT_MATERIALIZATION)
        materialization_started = clock_ns()
        return _finish_failure(
            config,
            failure="TRAVERSAL_ILLEGAL_ACTION",
            message=(
                "Canonical Action ID "
                f"{config.preset_action_ids[illegal_traversal_index]} "
                "is not authority-legal"
            ),
            timings=timings,
            step_executions=earlier_step_executions,
            earlier_hsm_evaluations=earlier_hsm_evaluations,
            target_hsm_evaluations=0,
            clock_ns=clock_ns,
            materialization_started=materialization_started,
            failure_kind=ProfileWorkerFailureKind.RUN_FAILURE,
        )
    if terminal_traversal_index is not None:
        phase_callback(ProfileWorkerPhase.REPORT_MATERIALIZATION)
        materialization_started = clock_ns()
        return _finish_failure(
            config,
            failure="EARLY_TERMINAL",
            message=(
                "JAXMARL terminated before the requested Replay Boundary "
                f"{config.replay_boundary}"
            ),
            timings=timings,
            step_executions=earlier_step_executions,
            earlier_hsm_evaluations=earlier_hsm_evaluations,
            target_hsm_evaluations=0,
            clock_ns=clock_ns,
            materialization_started=materialization_started,
            failure_kind=ProfileWorkerFailureKind.RUN_FAILURE,
        )

    phase_callback(ProfileWorkerPhase.TARGET_DISPATCH)
    target_dispatch_started = clock_ns()
    profile_state, target_metrics = executable(
        profile_state,
        _step_control(
            action_id=None,
            evaluate_hsm=True,
            num_actors=step_config["NUM_ACTORS"],
            num_envs=step_config["NUM_ENVS"],
        ),
    )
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

    target_hsm_evaluations = int(bool(target_metrics.hsm_evaluated))
    target_action_legal = bool(target_metrics.authority_action_legal)
    total_step_executions = earlier_step_executions + int(
        bool(target_metrics.step_executed)
    )
    phase_callback(ProfileWorkerPhase.REPORT_MATERIALIZATION)
    materialization_started = clock_ns()
    if not target_action_legal:
        return _finish_failure(
            config,
            failure="TARGET_ILLEGAL_ACTION",
            message="the production policy selected an authority-illegal action",
            timings=timings,
            step_executions=total_step_executions,
            earlier_hsm_evaluations=earlier_hsm_evaluations,
            target_hsm_evaluations=target_hsm_evaluations,
            clock_ns=clock_ns,
            materialization_started=materialization_started,
            failure_kind=ProfileWorkerFailureKind.RUN_FAILURE,
        )
    if earlier_hsm_evaluations != 0 or target_hsm_evaluations != 1:
        return _finish_failure(
            config,
            failure="HSM_INVOCATION_COUNT",
            message="the run did not isolate exactly one target HSM evaluation",
            timings=timings,
            step_executions=total_step_executions,
            earlier_hsm_evaluations=earlier_hsm_evaluations,
            target_hsm_evaluations=target_hsm_evaluations,
            clock_ns=clock_ns,
            materialization_started=materialization_started,
            failure_kind=ProfileWorkerFailureKind.RUN_FAILURE,
        )
    if bool(target_metrics.hsm_failure_valid):
        return _finish_failure(
            config,
            failure="HSM_EVALUATION",
            message="selected-action HSM evaluation failed",
            timings=timings,
            step_executions=total_step_executions,
            earlier_hsm_evaluations=earlier_hsm_evaluations,
            target_hsm_evaluations=target_hsm_evaluations,
            clock_ns=clock_ns,
            materialization_started=materialization_started,
            failure_kind=ProfileWorkerFailureKind.HSM_EVALUATION,
            telemetry=target_metrics.hsm_profile_telemetry,
        )

    acting_roster_player = int(target_metrics.acting_roster_player)
    selected_action_id = int(target_metrics.selected_action_id)
    selected_follow = bool(target_metrics.selected_follow)
    selected_violation = bool(target_metrics.selected_violation)
    telemetry = target_metrics.hsm_profile_telemetry
    _format_production_success_report(
        config,
        acting_roster_player=acting_roster_player,
        selected_action_id=selected_action_id,
        selected_follow=selected_follow,
        selected_violation=selected_violation,
        timings=timings,
        regions=unavailable_region_measurements(),
        telemetry=telemetry,
    )
    timings["materialization"] = _seconds(
        materialization_started,
        clock_ns(),
    )
    return ProfileRun(
        success=True,
        report=_format_production_success_report(
            config,
            acting_roster_player=acting_roster_player,
            selected_action_id=selected_action_id,
            selected_follow=selected_follow,
            selected_violation=selected_violation,
            timings=timings,
            regions=unavailable_region_measurements(),
            telemetry=telemetry,
        ),
        timings=timings,
        hsm_search_counters={
            "selected_exact_solver_invocations": int(
                telemetry.search.selected_exact_solver_invocations
            ),
            "decision_choice_attempts": int(telemetry.search.decision_choice_attempts),
            "semantic_cells_verified": int(telemetry.search.semantic_cells_verified),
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
    """Parse the installed two-player selected-action profiler command."""

    parser = argparse.ArgumentParser(
        prog="hsm-profiler",
        description=(
            "Profile one fixed-capacity two-player production selected-action "
            "HSM evaluation."
        ),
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
    parser.add_argument("--model-seed", type=_non_negative, default=0)
    parser.add_argument(
        "--preset-actions",
        "--preset-action-ids",
        dest="preset_action_ids",
        type=_preset_actions,
        required=True,
        help="comma-separated actions for turns before the target boundary",
    )
    parser.add_argument("--num-players", type=int, choices=(2,), default=2)
    parser.add_argument("--hsm-detail", choices=("decisions",), default=None)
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
        help=(
            "whole-command wall-time ceiling "
            f"(default: {DEFAULT_TIMEOUT_SECONDS:g} seconds)"
        ),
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
    args = parser.parse_args(argv)
    try:
        return ProfileConfig(
            run_seed=args.run_seed,
            game_index=args.game_index,
            replay_boundary=args.replay_boundary,
            model_seed=args.model_seed,
            preset_action_ids=args.preset_action_ids,
            num_players=args.num_players,
            hsm_detail=args.hsm_detail,
            memory_limit_bytes=int(args.memory_limit_gib * 1024**3),
            timeout_seconds=args.timeout_seconds,
            heartbeat_interval_seconds=args.heartbeat_interval_seconds,
            sample_interval_seconds=args.sample_interval_seconds,
            termination_grace_seconds=args.termination_grace_seconds,
        )
    except ValueError as error:
        parser.error(str(error))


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
    """Render successful parent-owned resource measurements."""

    observations = {
        observation.phase: observation for observation in result.phase_observations
    }
    labels = (
        (ProfileWorkerPhase.STARTUP, "Startup"),
        (ProfileWorkerPhase.PREPARATION, "Preparation"),
        (ProfileWorkerPhase.LOWERING, "Unified Step Lowering"),
        (ProfileWorkerPhase.COMPILATION, "Unified Step Compilation"),
        (ProfileWorkerPhase.BOUNDARY_ADVANCEMENT, "Boundary Advancement"),
        (ProfileWorkerPhase.TARGET_DISPATCH, "Target Step Dispatch"),
        (
            ProfileWorkerPhase.TARGET_SYNCHRONIZATION,
            "Target Completion Wait",
        ),
        (
            ProfileWorkerPhase.REPORT_MATERIALIZATION,
            "Host Report Materialization",
        ),
    )
    phase_rows = []
    for phase, label in labels:
        observation = observations.get(phase)
        duration = (
            "n/a" if observation is None else f"{observation.elapsed_seconds:.3f} s"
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
            f"Heartbeat Interval: {config.heartbeat_interval_seconds:.3f} s",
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
