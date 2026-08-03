"""One-game read-only-boundary Hanabi convention profiler."""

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

import distrax
import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np
from flax.traverse_util import unflatten_dict
from safetensors.flax import load_file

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
from obl.obl_train.networks import ActorCritic
from obl.obl_train.rollout import batchify
from obl.obl_train.wrappers import ConventionRewardLogWrapper

from . import api
from .archive import ArchiveReplaySpine
from .config import semantic_profile_from_config
from .contract import (
    EvidenceFlag,
    FocusedMeaning,
    Classifier,
    HSMEvaluationFailureCategory,
    HSMEvaluationPhase,
    HSMProfileCounter,
    HSMProfileTelemetry,
    empty_hsm_profile_telemetry,
)
from .manifests import standard_topology_shape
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
from .runtime import evaluate_h_group_profiled_catalogue
from .workflow_adapters import JAXMARLHSMAdapter
from .wrapper import HGroupWrapper


@dataclass(frozen=True)
class ProfileConfig:
    """Public coordinates and operational limits for one profiler run."""

    run_seed: int = 0
    game_index: int = 0
    replay_boundary: int = 0
    model_seed: int = 0
    policy_checkpoint: str | None = None
    preset_action_ids: tuple[int, ...] | None = None
    num_players: int = 2
    hsm_detail: str | None = None
    json_output: str | None = None
    memory_limit_bytes: int = DEFAULT_MEMORY_LIMIT_BYTES
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    heartbeat_interval_seconds: float = DEFAULT_HEARTBEAT_INTERVAL_SECONDS
    sample_interval_seconds: float = DEFAULT_SAMPLE_INTERVAL_SECONDS
    termination_grace_seconds: float = DEFAULT_TERMINATION_GRACE_SECONDS

    def __post_init__(self) -> None:
        topology = standard_topology_shape(self.num_players)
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
                "run number, game number, turn, and model number must be "
                "zero or greater"
            )
        game_seed_from_run_coordinates(self.run_seed, self.game_index)
        if self.preset_action_ids is None:
            raise ValueError("preset actions must be supplied")
        if len(self.preset_action_ids) != self.replay_boundary:
            raise ValueError(
                "preset actions must contain exactly one action ID for each "
                "earlier turn"
            )
        if any(
            action_id < 0 or action_id >= topology.action_count - 1
            for action_id in self.preset_action_ids
        ):
            raise ValueError(
                "each preset action ID must fit the action range for a "
                f"{self.num_players}-player game "
                f"(0 through {topology.action_count - 2})"
            )
        if self.replay_boundary > topology.max_transitions:
            raise ValueError(
                f"a {self.num_players}-player game can contain at most "
                f"{topology.max_transitions} actions"
            )
        if self.hsm_detail not in (None, "decisions"):
            raise ValueError(
                "the only available optional detail is the search-choice list"
            )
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

        return game_seed_from_run_coordinates(self.run_seed, self.game_index)


@dataclass(frozen=True)
class ProfileRun:
    """Completed worker-facing profile result."""

    success: bool
    report: str
    failure_kind: ProfileWorkerFailureKind | None = None
    timings: dict[str, float | None] = field(default_factory=dict)
    hsm_search_counters: dict[str, int] = field(default_factory=dict)
    structured_result: dict[str, Any] = field(default_factory=dict)

    @property
    def json_result(self) -> str:
        """Return the complete machine-readable result as stable JSON."""

        return json.dumps(self.structured_result, sort_keys=True)


@dataclass(frozen=True)
class _IdentityContext:
    """Host-side player identities indexed by physical HSM Seat ID."""

    names_by_seat: tuple[str, ...]
    roster_player_by_seat: tuple[int, ...]
    observer_seat: int
    acting_seat: int

    def label(self, seat: int) -> str:
        """Return a coordinate-explicit identity label for one Seat ID."""

        return (
            f"{self.names_by_seat[seat]} — seat {seat} — "
            f"Player {self.roster_player_by_seat[seat]}"
        )


@dataclass(frozen=True)
class _AuthorityCardSnapshot:
    """Display-only Physical Truth Overlay for one HSM Hand Slot."""

    slot: int
    physical_identity: str


@dataclass(frozen=True)
class _AuthorityHandSnapshot:
    """Display-only Physical Truth Overlay for one named Seat ID."""

    player_name: str
    seat: int
    cards: tuple[_AuthorityCardSnapshot, ...]


class _ProfileStepState(NamedTuple):
    """Current profiler inputs plus an asynchronous replay activity mask."""

    environment_state: Any
    observations: Any
    rng: jnp.ndarray
    active: jnp.ndarray


class _ProfileOperationControl(NamedTuple):
    """Choose either one replay transition or one read-only catalogue."""

    action_id: jnp.ndarray
    evaluate_catalogue: jnp.ndarray


class _ProfileStepMetrics(NamedTuple):
    """Small profiler projection for replay or read-only catalogue work."""

    step_executed: jnp.ndarray
    authority_action_legal: jnp.ndarray
    returned_episode: jnp.ndarray
    hsm_evaluated: jnp.ndarray
    hsm_failure_valid: jnp.ndarray
    acting_roster_player: jnp.ndarray
    hsm_profile_telemetry: HSMProfileTelemetry


def _seconds(start_ns: int, end_ns: int) -> float:
    return (end_ns - start_ns) / 1_000_000_000


def _profile_step_config(num_players: int) -> dict[str, Any]:
    """Return fixed environment and optional-policy configuration."""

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
    implementation: api.HSMProfileImplementation[Any] | None,
) -> tuple[Any, api.HSMProfileImplementation[Any], dict[str, Any], Any, Any]:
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
    reset_keys = keys_from_game_seed_range(
        config.game_seed,
        step_config["NUM_ENVS"],
    )
    observations, environment_state = jax.vmap(environment.reset)(reset_keys)
    return environment, hsm, step_config, observations, environment_state


def _initialize_profile_state(
    config: ProfileConfig,
    environment: Any,
    observations: Any,
    environment_state: Any,
) -> _ProfileStepState:
    """Initialize replay state without constructing a policy."""

    del environment
    return _ProfileStepState(
        environment_state=environment_state,
        observations=observations,
        rng=runtime_key_from_game_seed(config.game_seed),
        active=jnp.asarray(True, dtype=jnp.bool_),
    )


def _sample_policy_proposal(
    config: ProfileConfig,
    environment: Any,
    step_config: dict[str, Any],
    state: _ProfileStepState,
) -> int:
    """Sample one supplied checkpoint at the unchanged inspected boundary."""

    if config.policy_checkpoint is None:
        raise ValueError("policy proposal requires an explicit checkpoint")
    checkpoint_path = os.path.abspath(os.path.expanduser(config.policy_checkpoint))
    loaded = unflatten_dict(load_file(checkpoint_path), sep=",")
    params = loaded if "params" in loaded else {"params": loaded}
    policy_config = {
        **step_config,
        "ACTOR_CRITIC_FOLDER": checkpoint_path,
    }
    policy = ActorCritic(
        environment.action_space(environment.agents[0]).n,
        config=policy_config,
    )
    num_actors = step_config["NUM_ACTORS"]
    actor_observations = batchify(
        state.observations,
        environment.agents,
        num_actors,
    )
    authority_state = state.environment_state.env_state.env_state
    available_actions = batchify(
        jax.vmap(environment.get_legal_moves)(authority_state),
        environment.agents,
        num_actors,
    )
    hands = authority_state.player_hands
    flattened_hands = hands.swapaxes(0, 1).reshape((num_actors, -1))
    hidden = ActorCritic.initialize_hidden_state(
        policy_config["RNN"],
        policy_config["NUM_RNN_LAYERS"],
        num_actors,
        policy_config["LAYER_WIDTH"],
    )
    done = jnp.zeros((num_actors,), dtype=jnp.bool_)
    _, action_logits, _ = policy.apply(
        params,
        hidden,
        (
            actor_observations[None],
            flattened_hands[None],
            done[None],
            available_actions[None],
        ),
    )
    actor_seat = jnp.argmax(authority_state.cur_player_idx, axis=-1)
    acting_roster_player = jnp.take_along_axis(
        authority_state.seat_order,
        actor_seat[:, None],
        axis=1,
    )[:, 0].astype(jnp.int32)
    acting_actor_index = acting_roster_player[0]
    acting_logits = action_logits.reshape((num_actors, -1))[acting_actor_index]
    proposal = distrax.Categorical(acting_logits).sample(
        seed=jax.random.PRNGKey(config.model_seed)
    )
    return int(jax.device_get(proposal))


def _make_profile_step(
    environment: Any,
    implementation: api.HSMProfileImplementation[Any],
    *,
    semantic_profile: Any,
) -> Callable[
    [_ProfileStepState, _ProfileOperationControl],
    tuple[_ProfileStepState, _ProfileStepMetrics],
]:
    """Build one compiled replay-or-inspect operation."""

    adapter = JAXMARLHSMAdapter(implementation)

    def profile_step(
        state: _ProfileStepState,
        control: _ProfileOperationControl,
    ) -> tuple[_ProfileStepState, _ProfileStepMetrics]:
        def inspect_boundary(
            current: _ProfileStepState,
        ) -> tuple[_ProfileStepState, _ProfileStepMetrics]:
            lane_state = jax.tree.map(
                lambda value: value[0],
                current.environment_state,
            )
            wrapped_state = lane_state.env_state
            authority_state = wrapped_state.env_state
            archive = wrapped_state.hsm_lane.archive
            legal_moves = environment.get_legal_moves(authority_state)
            legal_by_agent = jnp.stack(
                [legal_moves[agent_id] for agent_id in environment.agents]
            )
            actor_seat = jnp.argmax(authority_state.cur_player_idx).astype(jnp.int8)
            acting_roster_player = authority_state.seat_order[actor_seat].astype(
                jnp.int8
            )
            fixed_legal = adapter.project_legal_actions_archive(
                archive,
                legal_by_agent[acting_roster_player].astype(jnp.bool_),
            )
            perspective = archive.current_player[
                archive.transition_count
            ].astype(jnp.int8)
            _, success, profile_telemetry = evaluate_h_group_profiled_catalogue(
                implementation,
                wrapped_state.hsm_lane,
                perspective_player=perspective,
                legal_action_mask=fixed_legal,
                semantic_profile=semantic_profile,
            )
            metrics = _ProfileStepMetrics(
                step_executed=jnp.asarray(False, dtype=jnp.bool_),
                authority_action_legal=jnp.asarray(True, dtype=jnp.bool_),
                returned_episode=jnp.asarray(False, dtype=jnp.bool_),
                hsm_evaluated=jnp.asarray(True, dtype=jnp.bool_),
                hsm_failure_valid=~success,
                acting_roster_player=acting_roster_player,
                hsm_profile_telemetry=profile_telemetry,
            )
            return current, metrics

        def replay_action(
            current: _ProfileStepState,
        ) -> tuple[_ProfileStepState, _ProfileStepMetrics]:
            lane_state = jax.tree.map(
                lambda value: value[0],
                current.environment_state,
            )
            actions = {
                agent_id: control.action_id.astype(jnp.int32)
                for agent_id in environment.agents
            }
            next_rng, environment_key = jax.random.split(current.rng)
            observations, next_lane_state, _, _, info = environment.step(
                environment_key,
                lane_state,
                actions,
                jnp.asarray(0.0, dtype=jnp.float32),
                evaluate_hsm=False,
            )
            authority_action_legal = jnp.any(info["authority_action_legal"])
            returned_episode = jnp.any(info["returned_episode"])
            hsm_failure_valid = jnp.any(info["hsm_failure_valid"])
            acting_roster_player = jnp.argmax(info["is_acting_player"]).astype(jnp.int8)
            next_state = _ProfileStepState(
                environment_state=jax.tree.map(
                    lambda value: jnp.expand_dims(value, axis=0),
                    next_lane_state,
                ),
                observations=jax.tree.map(
                    lambda value: jnp.expand_dims(value, axis=0),
                    observations,
                ),
                rng=next_rng,
                active=(
                    authority_action_legal
                    & ~returned_episode
                    & ~hsm_failure_valid
                ),
            )
            return next_state, _ProfileStepMetrics(
                step_executed=jnp.asarray(True, dtype=jnp.bool_),
                authority_action_legal=authority_action_legal,
                returned_episode=returned_episode,
                hsm_evaluated=jnp.asarray(False, dtype=jnp.bool_),
                hsm_failure_valid=hsm_failure_valid,
                acting_roster_player=acting_roster_player,
                hsm_profile_telemetry=empty_hsm_profile_telemetry(),
            )

        def execute(current: _ProfileStepState):
            return jax.lax.cond(
                control.evaluate_catalogue,
                inspect_boundary,
                replay_action,
                current,
            )

        def skip(current: _ProfileStepState):
            metrics = _ProfileStepMetrics(
                step_executed=jnp.asarray(False, dtype=jnp.bool_),
                authority_action_legal=jnp.asarray(True, dtype=jnp.bool_),
                returned_episode=jnp.asarray(False, dtype=jnp.bool_),
                hsm_evaluated=jnp.asarray(False, dtype=jnp.bool_),
                hsm_failure_valid=jnp.asarray(False, dtype=jnp.bool_),
                acting_roster_player=jnp.asarray(-1, dtype=jnp.int8),
                hsm_profile_telemetry=empty_hsm_profile_telemetry(),
            )
            return current, metrics

        return jax.lax.cond(
            state.active,
            execute,
            skip,
            state,
        )

    return profile_step


def _step_control(
    *,
    action_id: int | None,
    evaluate_hsm: bool,
) -> _ProfileOperationControl:
    """Build fixed-shape runtime controls without inspecting device state."""

    return _ProfileOperationControl(
        action_id=jnp.asarray(-1 if action_id is None else action_id, dtype=jnp.int32),
        evaluate_catalogue=jnp.asarray(evaluate_hsm, dtype=jnp.bool_),
    )


def _render_seconds(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f} s"


_REGION_LABELS = {
    "selected_action_hsm": "Complete convention analysis",
    "profile_catalogue_hsm": "Complete convention analysis",
    "observer_replay_projection": "Build the observer's view",
    "chronological_knowledge_compilation": "Reconstruct knowledge over time",
    "multi_root_semantic_compilation": "Prepare possible convention meanings",
    "exact_solving_result_projection": "Solve possibilities and calculate results",
}


_PLAYER_NAMES = ("Alice", "Bob", "Cathy", "Donald", "Emily")
_COLOR_NAMES = ("red", "yellow", "green", "white", "blue")
_PROFILE_COUNTER_LIMIT_LABELS = {
    HSMProfileCounter.EXACT_SOLVER_INVOCATIONS: (
        "complete convention calculations"
    ),
    HSMProfileCounter.MISTAKEN_ACTION_FIXED_POINT_PASSES: (
        "passes used to recheck proven past mistakes"
    ),
    HSMProfileCounter.HISTORICAL_MULTI_ROOT_SOLVER_INVOCATIONS: (
        "grouped past-turn calculations"
    ),
    HSMProfileCounter.HISTORICAL_ROOTS_EVALUATED: (
        "past decision points checked"
    ),
    HSMProfileCounter.DECISION_CHOICE_ATTEMPTS: "possible values tried",
    HSMProfileCounter.IMMEDIATELY_INCONSISTENT_CHOICES: (
        "values rejected immediately as contradictory"
    ),
    HSMProfileCounter.COMPLETED_RESIDUALS: (
        "completed remaining search paths"
    ),
    HSMProfileCounter.RETAINED_INTERPRETATIONS: (
        "possible explanations retained"
    ),
    HSMProfileCounter.SEMANTIC_CELLS_ATTEMPTED: (
        "rule-and-card combinations tried"
    ),
    HSMProfileCounter.SEMANTIC_CELLS_VERIFIED: (
        "rule-and-card combinations proved possible"
    ),
    HSMProfileCounter.KNOWLEDGE_FRAME_SOLVES: "observer-belief calculations",
    HSMProfileCounter.CARDINALITY_PASSES_EXECUTED: (
        "card-count constraint passes run"
    ),
    HSMProfileCounter.CARDINALITY_PASSES_AVOIDED: (
        "card-count constraint passes avoided"
    ),
    HSMProfileCounter.MATCHING_REQUESTS: "card-matching questions asked",
    HSMProfileCounter.MATCHING_TRAVERSALS: (
        "complete card-matching traversals"
    ),
    HSMProfileCounter.COMPLETED_STATE_REUSES: "completed calculations reused",
    HSMProfileCounter.CACHE_MISSES: "reusable-result lookups missed",
    HSMProfileCounter.CACHE_FALLBACKS: (
        "full recalculations after storage filled"
    ),
    HSMProfileCounter.PARALLEL_LANE_FORKS: "parallel work branches started",
    HSMProfileCounter.BACKPRESSURE_DESCENTS: (
        "times work continued after parallel slots filled"
    ),
    HSMProfileCounter.PEAK_ACTIVE_LANES: (
        "most simultaneous work branches"
    ),
}
_MAJOR_REPORT_SECTIONS = (
    "RUN CONTEXT",
    "WHAT HAPPENED",
    "GAME STATE",
    "HSM CARD BELIEFS",
    "ACTIONS",
    "TECHNICAL APPENDIX",
)
_ANSI_RESET = "\033[0m"

_CARD_ANNOTATIONS = (
    ("Could be intended to play", "play_identity_mask"),
    ("Ready to play", "ready_play_identity_mask"),
    ("Waiting for earlier plays", "waiting_play_identity_mask"),
    ("Could be saved because it may be a 5", "five_save_identity_mask"),
    ("Could be saved because it may be a 2", "two_save_identity_mask"),
    ("Could be saved because it may be critical", "critical_save_identity_mask"),
    ("Could be prompted to play", "prompt_identity_mask"),
    ("Could be indirectly prompted to play", "finesse_identity_mask"),
    ("Supported as a useful clue touch", "good_touch_identity_mask"),
    ("Known to be useless if it is", "trash_identity_mask"),
)


def _identity_possibilities(identity_mask: int) -> str:
    """Render exact card possibilities in compact card shorthand."""

    colors = ("R", "Y", "G", "W", "B")
    return ",".join(
        f"{colors[identity // 5]}{identity % 5 + 1}"
        for identity in range(25)
        if identity_mask & (1 << identity)
    )


def _action_catalogue_rows(
    telemetry: HSMProfileTelemetry,
    *,
    acting_seat: int,
    num_players: int,
    player_names_by_seat: tuple[str, ...],
    authority_hands: tuple[_AuthorityHandSnapshot, ...],
) -> tuple[str, ...]:
    """Describe every gameplay action in human reading order."""

    hand_size = 5 if num_players <= 3 else 4
    actions = [
        (slot, f"Discard card {slot} ({slot})")
        for slot in range(hand_size)
    ]
    actions.extend(
        (hand_size + slot, f"Play card {slot} ({hand_size + slot})")
        for slot in range(hand_size)
    )
    color_base = 2 * hand_size
    rank_base = color_base + (num_players - 1) * len(_COLOR_NAMES)
    for relative_target in range(num_players - 1):
        target_seat = (acting_seat + relative_target + 1) % num_players
        target_name = player_names_by_seat[target_seat]
        actions.extend(
            (
                color_base + relative_target * 5 + color,
                (
                    f"Clue {color_name.title()} to {target_name} "
                    f"({color_base + relative_target * 5 + color})"
                ),
            )
            for color, color_name in enumerate(_COLOR_NAMES)
        )
        actions.extend(
            (
                rank_base + relative_target * 5 + rank,
                (
                    f"Clue {rank + 1} to {target_name} "
                    f"({rank_base + relative_target * 5 + rank})"
                ),
            )
            for rank in range(5)
        )
    classification = telemetry.action_classification
    rows = []
    for action_id, description in actions:
        if not bool(telemetry.legal_action_mask[action_id]):
            continue
        suffixes = []
        if bool(classification.final_follow_mask[action_id]):
            suffixes.append("✓ FOLLOWS")
        elif bool(classification.final_violation_mask[action_id]):
            suffixes.append("✗ VIOLATES")
        if bool(telemetry.policy_action_valid) and action_id == int(
            telemetry.policy_action_id
        ):
            suffixes.append("POLICY WOULD CHOOSE")
        rows.append(
            description
            if not suffixes
            else f"{description}  {'  '.join(suffixes)}"
        )
        rows.extend(
            _action_calculation_rows(
                telemetry,
                action_id,
                hand_size=hand_size,
                acting_seat=acting_seat,
                num_players=num_players,
                authority_hands=authority_hands,
            )
        )
    return tuple(rows)


def _action_calculation_rows(
    telemetry: HSMProfileTelemetry,
    action_id: int,
    *,
    hand_size: int,
    acting_seat: int,
    num_players: int,
    authority_hands: tuple[_AuthorityHandSnapshot, ...],
) -> tuple[str, ...]:
    """Render the fixed Boolean meanings relevant to one legal action."""

    def glyph(established: Any) -> str:
        return "✓" if bool(established) else "✗"

    classification = telemetry.action_classification
    if action_id < hand_size:
        target_values = (
            ("Known trash", EvidenceFlag.KNOWN_TRASH_DISCARD),
            ("Chop", EvidenceFlag.CHOP_DISCARD),
        )
        check_values = (
            ("Trash before chop", Classifier.TRASH_BEFORE_CHOP),
            ("Early Game", Classifier.EARLY_GAME),
        )
        targets = ", ".join(
            f"{label} "
            f"{glyph(classification.semantic_evidence_mask[action_id, int(flag)])}"
            for label, flag in target_values
        )
        checks = ", ".join(
            f"{label} {glyph(classification.rule_follow_mask[int(row), action_id])}"
            for label, row in check_values
        )
        return (f"  Target: {targets}", f"  Checks: {checks}")

    if hand_size <= action_id < 2 * hand_size:
        response_values = (
            ("Play", Classifier.PLAY_RESPONSE),
            ("Prompt", Classifier.PROMPT_RESPONSE),
            ("Finesse", Classifier.FINESSE_RESPONSE),
        )
        responses = ", ".join(
            f"{label} {glyph(classification.rule_follow_mask[int(row), action_id])}"
            for label, row in response_values
        )
        return (f"  Responses: {responses}",)

    color_base = 2 * hand_size
    rank_base = color_base + (num_players - 1) * len(_COLOR_NAMES)
    relative_action = (
        action_id - color_base
        if action_id < rank_base
        else action_id - rank_base
    )
    recipient_seat = (acting_seat + relative_action // 5 + 1) % num_players
    focus_slot = int(classification.clue_focus_slot[action_id])
    recipient_hand = next(
        hand for hand in authority_hands if hand.seat == recipient_seat
    )
    physical_identity = next(
        card.physical_identity
        for card in recipient_hand.cards
        if card.slot == focus_slot
    )
    meaning_values = (
        ("Play", FocusedMeaning.PLAY),
        ("5 Save", FocusedMeaning.FIVE_SAVE),
        ("2 Save", FocusedMeaning.TWO_SAVE),
        ("Critical Save", FocusedMeaning.CRITICAL_SAVE),
    )
    meanings = ", ".join(
        f"{label} "
        f"{glyph(classification.focused_meaning_mask[action_id, int(meaning)])}"
        for label, meaning in meaning_values
    )
    play_connection_values = (
        ("Direct", EvidenceFlag.PLAY_READY),
        ("Prompt", EvidenceFlag.PLAY_PROMPT),
        ("Finesse", EvidenceFlag.PLAY_FINESSE),
    )
    play_connections = ", ".join(
        f"{label} "
        f"{glyph(classification.semantic_evidence_mask[action_id, int(flag)])}"
        for label, flag in play_connection_values
    )
    check_values = [
        ("Good Touch", Classifier.GOOD_TOUCH),
        ("Save Principle", Classifier.SAVE_PRINCIPLE),
    ]
    mcvp_row = int(Classifier.MCVP)
    if bool(
        telemetry.rule_candidate_mask[mcvp_row, action_id]
        | classification.rule_follow_mask[mcvp_row, action_id]
        | classification.rule_violation_mask[mcvp_row, action_id]
    ):
        check_values.append(("MCVP", Classifier.MCVP))
    checks = ", ".join(
        f"{label} {glyph(classification.rule_follow_mask[int(row), action_id])}"
        for label, row in check_values
    )
    return (
        f"  Focus: Card {focus_slot} ({physical_identity})",
        f"  Meaning: {meanings}",
        f"  Play via: {play_connections}",
        f"  Checks: {checks}",
    )


def _format_decision_ledger(
    telemetry: HSMProfileTelemetry,
) -> tuple[str, ...]:
    """Render the bounded per-Decision aggregate ledger."""

    ledger = telemetry.decisions
    choice_kinds = {
        DecisionKind.IDENTITY: "which card identity is possible",
        DecisionKind.BRANCH: "which convention explanation applies",
        DecisionKind.WITNESS: "which evidence supports the explanation",
        DecisionKind.OWNER: "which player owns the expected response",
        DecisionKind.PROGRESS: "how far a required play sequence has progressed",
    }
    rows: list[str] = ["", "DETAILED SEARCH CHOICES", "───────────────────────"]
    overflow_labels = (
        "values tried",
        "possible continuations",
        "contradictory continuations",
        "completed remaining paths",
    )

    def ordinal_reference(value: int, label: str) -> str:
        return "not applicable" if value < 0 else f"{label} {value + 1}"

    for row, valid in enumerate(ledger.valid):
        if not bool(valid):
            continue
        kind_value = int(ledger.kind[row])
        try:
            kind = choice_kinds[DecisionKind(kind_value)]
        except ValueError:
            kind = "an unrecognized stored choice"
        overflowed = [
            label
            for index, label in enumerate(overflow_labels)
            if bool(ledger.counter_overflow[row, index])
        ]
        rows.extend(
            (
                f"Search choice {int(ledger.decision_index[row]) + 1}",
                f"  What it chooses: {kind}",
                (
                    "  Related card: "
                    + ordinal_reference(
                        int(ledger.card_id[row]),
                        "card tracked throughout this game as",
                    )
                ),
                (
                    "  Supporting explanation: "
                    + ordinal_reference(
                        int(ledger.source_id[row]),
                        "stored explanation",
                    )
                ),
                (
                    "  Turn being reconsidered: "
                    + (
                        "not applicable"
                        if int(ledger.root_boundary[row]) < 0
                        else f"after {int(ledger.root_boundary[row])} actions"
                    )
                ),
                (
                    "  Convention check: "
                    + ordinal_reference(
                        int(ledger.rule_id[row]),
                        "stored check",
                    )
                ),
                f"  Possible values: {int(ledger.domain_width[row])}",
                (
                    "  Needed for this calculation: "
                    + ("yes" if bool(ledger.relevant[row]) else "no")
                ),
                f"  Values tried: {int(ledger.choice_attempts[row])}",
                f"  Possible continuations: {int(ledger.feasible_children[row])}",
                (
                    "  Contradictory continuations: "
                    f"{int(ledger.contradictory_children[row])}"
                ),
                (
                    "  Completed remaining paths: "
                    f"{int(ledger.completed_residuals[row])}"
                ),
                (
                    "  Counts reached their storage limit: "
                    + ("none" if not overflowed else ", ".join(overflowed))
                ),
                "",
            )
        )
    rows.append(
        "Some search choices omitted because the display limit was reached: "
        + ("yes" if bool(ledger.truncated) else "no")
    )
    return tuple(rows)


def _card_belief_rows(
    telemetry: HSMProfileTelemetry,
    *,
    identity_context: _IdentityContext,
    authority_hands: tuple[_AuthorityHandSnapshot, ...],
) -> tuple[str, ...]:
    """Render exact modeled self-beliefs with active aggregate annotations."""

    observer_name = identity_context.names_by_seat[identity_context.observer_seat]
    rows: list[str] = [f"Perspective: {observer_name}"]
    modeled = telemetry.modeled_self_beliefs
    notes = modeled.card_notes
    for hand in authority_hands:
        if not bool(modeled.player_valid[hand.seat]):
            continue
        rows.extend(("", f"Hand: {hand.player_name}", ""))
        physical_by_slot = {
            card.slot: card.physical_identity for card in hand.cards
        }
        for slot, valid in enumerate(notes.valid[hand.seat]):
            if not bool(valid):
                continue
            rows.append(f"Card {slot} ({physical_by_slot[slot]}):")
            rows.append(
                "  Belief: "
                + _identity_possibilities(
                    int(notes.candidate_identity_mask[hand.seat, slot])
                )
            )
            masks = [
                int(getattr(notes, field)[hand.seat, slot])
                for _label, field in _CARD_ANNOTATIONS
            ]
            specific_play = masks[1] | masks[2]
            if masks[0] & ~specific_play == 0:
                masks[0] = 0
            play_save_coverage = masks[0] | masks[1] | masks[2]
            play_save_coverage |= masks[3] | masks[4] | masks[5]
            if masks[8] & ~play_save_coverage == 0:
                masks[8] = 0
            for (label, _field), mask in zip(
                _CARD_ANNOTATIONS,
                masks,
                strict=True,
            ):
                if mask:
                    rows.append(f"  {label}: {_identity_possibilities(mask)}")
    return tuple(rows)


def _rate_record(numerator: int, denominator: int) -> dict[str, int | float | None]:
    """Return one derived rate with its explicit source counts."""

    return {
        "numerator": int(numerator),
        "denominator": int(denominator),
        "value": None if denominator == 0 else numerator / denominator,
    }


def _profile_rate_records(
    telemetry: HSMProfileTelemetry,
) -> dict[str, dict[str, int | float | None]]:
    """Derive every published HSM performance rate from same-run counters."""

    program = telemetry.program
    search = telemetry.search
    cache_requests = int(search.completed_state_reuses) + int(search.cache_misses)
    return {
        "pruning": _rate_record(
            int(program.pruned_decisions),
            int(program.represented_decisions),
        ),
        "contradiction": _rate_record(
            int(search.immediately_inconsistent_choices),
            int(search.decision_choice_attempts),
        ),
        "semantic_cell_survival": _rate_record(
            int(search.semantic_cells_verified),
            int(search.semantic_cells_attempted),
        ),
        "cache_reuse": _rate_record(
            int(search.completed_state_reuses),
            cache_requests,
        ),
    }


def _format_rate(label: str, record: dict[str, int | float | None]) -> str:
    """Render a rate without hiding its counts or zero denominator."""

    numerator = int(record["numerator"])
    denominator = int(record["denominator"])
    value = record["value"]
    rendered = "n/a" if value is None else f"{float(value):.1%}"
    return f"{label}: {rendered} ({numerator}/{denominator})"


def _technical_telemetry_rows(
    telemetry: HSMProfileTelemetry,
    *,
    include_decisions: bool,
) -> tuple[str, ...]:
    """Translate all same-run work measurements into plain English."""

    program = telemetry.program
    search = telemetry.search
    overflowed = [
        _PROFILE_COUNTER_LIMIT_LABELS[counter]
        for counter in HSMProfileCounter
        if bool(search.counter_overflow[int(counter)])
    ]
    overflow_label = "none" if not overflowed else ", ".join(overflowed)
    mistaken_rows = [
        str(int(telemetry.mistaken_actions.transition_index[row]) + 1)
        for row, valid in enumerate(telemetry.mistaken_actions.valid)
        if bool(valid)
    ]
    mistaken_label = "none" if not mistaken_rows else ", ".join(mistaken_rows)
    rates = _profile_rate_records(telemetry)
    return (
        "HSM SEARCH",
        "──────────",
        (
            "Past actor viewpoints reconstructed: "
            f"{int(telemetry.historical_actor_frames)}"
        ),
        (
            "Independent calculations from the observer's viewpoint: "
            f"{int(telemetry.independent_outer_perspective_evaluations)}"
        ),
        f"Past decision points reconstructed: {int(program.historical_roots)}",
        f"Current decision points reconstructed: {int(program.current_roots)}",
        f"Possible rule checks prepared: {int(program.rule_candidates)}",
        f"Planned play sequences represented: {int(program.connections)}",
        f"Expected responses represented: {int(program.obligations)}",
        f"Uncertain choices represented: {int(program.represented_decisions)}",
        (
            "Uncertain choices explored: "
            f"{int(program.relevant_search_decisions)}"
        ),
        f"Choices proved irrelevant: {int(program.pruned_decisions)}",
        _format_rate("Pruning rate", rates["pruning"]),
        (
            "Exact solver invocations: "
            f"{int(search.exact_solver_invocations)}"
        ),
        (
            "Passes used to recheck proven past mistakes: "
            f"{int(search.mistaken_action_fixed_point_passes)}"
        ),
        (
            "Grouped past-turn calculations: "
            f"{int(search.historical_multi_root_solver_invocations)}"
        ),
        f"Past decision points checked: {int(search.historical_roots_evaluated)}",
        f"Possible values tried: {int(search.decision_choice_attempts)}",
        (
            "Values rejected immediately as contradictory: "
            f"{int(search.immediately_inconsistent_choices)}"
        ),
        _format_rate("Contradiction rate", rates["contradiction"]),
        f"Completed remaining search paths: {int(search.completed_residuals)}",
        f"Possible explanations retained: {int(search.retained_interpretations)}",
        "",
        "HSM CARD FEASIBILITY",
        "────────────────────",
        f"Rule-and-card combinations tried: {int(search.semantic_cells_attempted)}",
        f"Rule-and-card combinations proved possible: {int(search.semantic_cells_verified)}",
        _format_rate(
            "Semantic-cell survival rate",
            rates["semantic_cell_survival"],
        ),
        f"Observer-belief calculations: {int(search.knowledge_frame_solves)}",
        f"Card-count constraint passes run: {int(search.cardinality_passes_executed)}",
        f"Card-count constraint passes avoided: {int(search.cardinality_passes_avoided)}",
        f"Card-matching questions asked: {int(search.matching_requests)}",
        f"Complete card-matching traversals: {int(search.matching_traversals)}",
        "",
        "HSM REUSE AND SCHEDULING",
        "────────────────────────",
        f"Completed calculations reused: {int(search.completed_state_reuses)}",
        f"Reusable-result lookups missed: {int(search.cache_misses)}",
        _format_rate("Cache reuse rate", rates["cache_reuse"]),
        f"Full recalculations after storage filled: {int(search.cache_fallbacks)}",
        f"Parallel work branches started: {int(search.parallel_lane_forks)}",
        f"Backpressure count: {int(search.backpressure_descents)}",
        f"Most simultaneous work branches: {int(search.peak_active_lanes)}",
        f"Counts that reached their storage limit: {overflow_label}",
        "",
        "RESULT ACCOUNTING",
        "─────────────────",
        f"Past actions proven mistaken: {mistaken_label}",
        (
            "How results are established: an action follows only when every "
            "remaining explanation agrees; one violating explanation is "
            "enough to establish a violation."
        ),
        (
            "Correlated explanation tables retained: 0 "
            "(the compact report keeps aggregate possibilities only)"
        ),
        *(_format_decision_ledger(telemetry) if include_decisions else ()),
    )


def _format_production_success_report(
    config: ProfileConfig,
    *,
    identity_context: _IdentityContext,
    timings: dict[str, float | None],
    regions: tuple[HSMRegionMeasurement, ...],
    telemetry: HSMProfileTelemetry | None = None,
    game_rows: tuple[str, ...] = (),
    authority_hands: tuple[_AuthorityHandSnapshot, ...] = (),
) -> str:
    """Render one human-first report with a complete technical appendix."""

    played_actions = (
        "none"
        if not config.preset_action_ids
        else ", ".join(str(action_id) for action_id in config.preset_action_ids)
    )
    policy_context = (
        "No policy supplied."
        if config.policy_checkpoint is None
        else (
            "Policy proposal: action ID "
            f"{int(telemetry.policy_action_id)} (sampled once and not played)."
        )
    )
    observer_label = identity_context.label(identity_context.observer_seat)
    actor_label = identity_context.label(identity_context.acting_seat)
    turn_order = " → ".join(_PLAYER_NAMES[: config.num_players])
    region_rows = tuple(
        (
            f"{_REGION_LABELS.get(measurement.name, measurement.name)}: "
            f"{_render_seconds(measurement.elapsed_seconds)}"
        )
        for measurement in regions
    )
    return "\n".join(
        (
            "HANABI CONVENTION PROFILER",
            "",
            "RUN CONTEXT",
            "───────────",
            "Status: completed successfully",
            f"Reproducible run number: {config.run_seed}",
            f"Game number within the run: {config.game_index}",
            f"Reproducible game number: {config.game_seed}",
            f"Played actions: {played_actions}",
            f"Inspected state: boundary {config.replay_boundary}",
            policy_context,
            f"Players: {config.num_players}",
            f"Observer: {observer_label}",
            f"Acting now: {actor_label}",
            f"Turn order: {turn_order}",
            "",
            "GAME STATE",
            "──────────",
            *game_rows,
            "",
            "HSM CARD BELIEFS",
            "────────────────",
            *(
                _card_belief_rows(
                    telemetry,
                    identity_context=identity_context,
                    authority_hands=authority_hands,
                )
                if telemetry is not None
                else ("Card beliefs were not available.",)
            ),
            "",
            "ACTIONS",
            "───────",
            f"Actor: {identity_context.names_by_seat[identity_context.acting_seat]}",
            "",
            *(
                _action_catalogue_rows(
                    telemetry,
                    acting_seat=identity_context.acting_seat,
                    num_players=config.num_players,
                    player_names_by_seat=identity_context.names_by_seat,
                    authority_hands=authority_hands,
                )
                if telemetry is not None
                else ()
            ),
            "",
            "TECHNICAL APPENDIX",
            "──────────────────",
            "ONE-RUN EXECUTION",
            "─────────────────",
            "Games profiled: 1",
            "Action storage: fixed size",
            "Compiled step programs built: 1",
            f"Game steps run: {config.replay_boundary}",
            "Boundary environment steps run: 0",
            "Earlier turns analyzed for conventions: 0",
            "Boundary action catalogues analyzed for conventions: 1",
            (
                "Same compiled step reused across turns: "
                + ("yes" if config.replay_boundary > 0 else "not applicable")
            ),
            "",
            "TIME MEASURED BY THIS COMPUTER",
            "──────────────────────────────",
            f"Start-up: {_render_seconds(timings['startup'])}",
            f"Preparing the run: {_render_seconds(timings['preparation'])}",
            f"Turning the game step into executable work: {_render_seconds(timings['lowering'])}",
            f"Compiling the game logic: {_render_seconds(timings['compilation'])}",
            f"Advancing to the requested turn: {_render_seconds(timings['boundary_advancement'])}",
            f"Starting boundary inspection: {_render_seconds(timings['target_dispatch'])}",
            f"Waiting for boundary inspection: {_render_seconds(timings['target_synchronization'])}",
            f"Building this report: {_render_seconds(timings['materialization'])}",
            "",
            "JAX/XLA TIMING",
            "──────────────",
            *region_rows,
            (
                "Compiled operations can overlap or be rearranged, so these "
                "times cannot be added together."
            ),
            *(
                ()
                if telemetry is None
                else (
                    "",
                    *_technical_telemetry_rows(
                        telemetry,
                        include_decisions=config.hsm_detail == "decisions",
                    ),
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

    failure_labels = {
        "TRAVERSAL_ILLEGAL_ACTION": "An earlier action was not legal",
        "EARLY_TERMINAL": "The game ended before the requested turn",
        "HSM_INVOCATION_COUNT": "The convention calculation ran an unexpected number of times",
        "HSM_EVALUATION": "Convention calculation failed",
    }
    timing_rows = (
        ()
        if timings is None
        else (
            "",
            "TIME MEASURED BY THIS COMPUTER",
            "──────────────────────────────",
            f"Start-up: {_render_seconds(timings['startup'])}",
            f"Preparing the run: {_render_seconds(timings['preparation'])}",
            (
                "Turning the game step into executable work: "
                f"{_render_seconds(timings['lowering'])}"
            ),
            f"Compiling the game logic: {_render_seconds(timings['compilation'])}",
            (
                "Advancing to the requested turn: "
                f"{_render_seconds(timings['boundary_advancement'])}"
            ),
            f"Starting boundary inspection: {_render_seconds(timings['target_dispatch'])}",
            (
                "Waiting for boundary inspection: "
                f"{_render_seconds(timings['target_synchronization'])}"
            ),
            (
                "Building this report: "
                f"{_render_seconds(timings['materialization'])}"
            ),
        )
    )
    partial_rows: tuple[str, ...] = ()
    if telemetry is not None:
        phase_value = int(telemetry.failure_phase)
        category_value = int(telemetry.failure_category)
        phase_labels = {
            HSMEvaluationPhase.ARCHIVE_PROJECTION: "building the observer's view",
            HSMEvaluationPhase.SEMANTIC_COMPILATION: "preparing possible convention meanings",
            HSMEvaluationPhase.EXACT_SOLVING: "checking every remaining possibility",
            HSMEvaluationPhase.RESULT_PROJECTION: "building the final action results",
            HSMEvaluationPhase.STRUCTURAL_VALIDATION: "checking the calculation's safety rules",
        }
        category_labels = {
            HSMEvaluationFailureCategory.OBSERVER_EVIDENCE_UNSATISFIABLE: (
                "The observer's available evidence contradicts itself."
            ),
            HSMEvaluationFailureCategory.SEMANTIC_PROGRAM_UNSATISFIABLE: (
                "No complete convention explanation fits the available evidence."
            ),
            HSMEvaluationFailureCategory.STRUCTURAL_INVARIANT_FAILURE: (
                "The stored calculation did not satisfy its safety checks."
            ),
        }
        try:
            phase = phase_labels[HSMEvaluationPhase(phase_value)]
        except ValueError:
            phase = "an unrecognized calculation step"
        try:
            category = category_labels[HSMEvaluationFailureCategory(category_value)]
        except ValueError:
            category = "The calculation reported an unrecognized failure."
        overflowed = [
            _PROFILE_COUNTER_LIMIT_LABELS[counter]
            for counter in HSMProfileCounter
            if bool(telemetry.search.counter_overflow[int(counter)])
        ]
        partial_rows = (
            "",
            "PARTIAL CALCULATION WORK",
            "────────────────────────",
            f"The calculation stopped while: {phase}",
            f"Why no result was published: {category}",
            "Card beliefs and action results published: no",
            (
                "Possible values tried before the failure: "
                f"{int(telemetry.search.decision_choice_attempts)}"
            ),
            (
                "Completed search paths before the failure: "
                f"{int(telemetry.search.completed_residuals)}"
            ),
            (
                "Counts that reached their storage limit: "
                + ("none" if not overflowed else ", ".join(overflowed))
            ),
        )
    return "\n".join(
        (
            "HANABI CONVENTION PROFILER",
            "",
            "RUN CONTEXT",
            "───────────",
            "Status: could not complete",
            f"Reproducible run number: {config.run_seed}",
            f"Game number within the run: {config.game_index}",
            f"Reproducible game number: {config.game_seed}",
            f"Requested action count: {config.replay_boundary}",
            "",
            "WHAT HAPPENED",
            "─────────────",
            failure_labels.get(failure, "The profiler could not complete"),
            f"Explanation: {message}",
            "No partial card belief or action result was published.",
            "",
            "TECHNICAL APPENDIX",
            "──────────────────",
            "ONE-RUN EXECUTION",
            "─────────────────",
            f"Compiled step programs built: {executable_compilations}",
            f"Game steps run: {step_executions}",
            f"Earlier turns analyzed for conventions: {earlier_hsm_evaluations}",
            (
                "Boundary action catalogues analyzed for conventions: "
                f"{target_hsm_evaluations}"
            ),
            *timing_rows,
            *partial_rows,
            "",
        )
    )


def _compact_authority_game_rows(
    environment: Any,
    profile_state: _ProfileStepState,
    config: ProfileConfig,
    telemetry: HSMProfileTelemetry,
    identity_context: _IdentityContext,
) -> tuple[str, ...]:
    """Materialize the synchronized, unchanged JAXMARL authority state."""

    batched_authority_state = profile_state.environment_state.env_state.env_state
    authority_state = jax.device_get(
        jax.tree.map(lambda value: value[0], batched_authority_state)
    )
    authority_turn = int(authority_state.turn)
    if authority_turn != config.replay_boundary:
        raise AssertionError(
            "synchronized authority turn does not match the Replay Boundary"
        )
    return format_profiler_game_state(
        environment,
        authority_state,
        turn=authority_turn,
        player_names=identity_context.names_by_seat,
    )


def _authority_hand_snapshot(
    environment: Any,
    profile_state: _ProfileStepState,
    config: ProfileConfig,
    identity_context: _IdentityContext,
) -> tuple[_AuthorityHandSnapshot, ...]:
    """Materialize display-only physical truth by Seat ID and HSM Hand Slot."""

    batched_authority_state = profile_state.environment_state.env_state.env_state
    authority_state = jax.device_get(
        jax.tree.map(lambda value: value[0], batched_authority_state)
    )
    hands = np.asarray(authority_state.player_hands)
    return tuple(
        _AuthorityHandSnapshot(
            player_name=identity_context.names_by_seat[seat],
            seat=seat,
            cards=tuple(
                _AuthorityCardSnapshot(
                    slot=slot,
                    physical_identity=format_card_identity(
                        environment,
                        hands[seat, slot],
                    ),
                )
                for slot in range(int(environment.hand_size))
            ),
        )
        for seat in range(config.num_players)
    )


def _identity_context(
    profile_state: _ProfileStepState,
    config: ProfileConfig,
    telemetry: HSMProfileTelemetry,
) -> _IdentityContext:
    """Materialize the shared host-side identity coordinates for the report."""

    batched_authority_state = profile_state.environment_state.env_state.env_state
    authority_state = jax.device_get(
        jax.tree.map(lambda value: value[0], batched_authority_state)
    )
    first_seat = int(telemetry.game_state.first_player)
    names_by_seat = [""] * config.num_players
    for offset in range(config.num_players):
        seat = (first_seat + offset) % config.num_players
        names_by_seat[seat] = _PLAYER_NAMES[offset]
    return _IdentityContext(
        names_by_seat=tuple(names_by_seat),
        roster_player_by_seat=tuple(
            int(authority_state.seat_order[seat])
            for seat in range(config.num_players)
        ),
        observer_seat=int(telemetry.outer_observer_seat),
        acting_seat=int(telemetry.game_state.current_player),
    )


def _json_value(value: Any) -> Any:
    """Convert one device-backed scalar or array to JSON-native data."""

    host = np.asarray(jax.device_get(value))
    return host.item() if host.ndim == 0 else host.tolist()


def _json_dataclass_fields(value: Any) -> dict[str, Any]:
    """Project a Flax/dataclass record without embedding implementation types."""

    return {
        coordinate.name: _json_value(getattr(value, coordinate.name))
        for coordinate in fields(value)
    }


def _profile_structured_result(
    config: ProfileConfig,
    telemetry: HSMProfileTelemetry,
    *,
    timings: dict[str, float | None],
    regions: tuple[HSMRegionMeasurement, ...],
) -> dict[str, Any]:
    """Build the versioned comparison artifact underlying the human report."""

    policy = (
        {
            "action_id": int(telemetry.policy_action_id),
            "played": False,
        }
        if bool(telemetry.policy_action_valid)
        else None
    )
    return {
        "schema_version": 1,
        "coordinates": {
            "run_seed": config.run_seed,
            "game_index": config.game_index,
            "game_seed": config.game_seed,
            "game_seed_contract_version": GAME_SEED_CONTRACT_VERSION,
            "replay_boundary": config.replay_boundary,
            "num_players": config.num_players,
            "observer_player": int(telemetry.outer_observer_seat),
            "current_player": int(telemetry.game_state.current_player),
        },
        "hsm": {
            "program": _json_dataclass_fields(telemetry.program),
            "search": _json_dataclass_fields(telemetry.search),
            "rates": _profile_rate_records(telemetry),
            "capacity": _json_dataclass_fields(telemetry.capacity_diagnostics),
        },
        "timings": {
            "host": dict(timings),
            "jax_xla_regions": [
                {
                    "name": measurement.name,
                    "elapsed_seconds": measurement.elapsed_seconds,
                }
                for measurement in regions
            ],
        },
        "policy": policy,
    }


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
    implementation: api.HSMProfileImplementation[Any] | None = None,
    clock_ns: Callable[[], int] = perf_counter_ns,
    phase_callback: Callable[[ProfileWorkerPhase], None] = lambda phase: None,
) -> ProfileRun:
    """Replay the preset history and inspect its unchanged boundary once."""

    started = clock_ns()
    phase_callback(ProfileWorkerPhase.STARTUP)
    environment, hsm, step_config, observations, environment_state = (
        _initialize_profile_environment(config, implementation)
    )
    startup_finished = clock_ns()

    phase_callback(ProfileWorkerPhase.PREPARATION)
    profile_state = _initialize_profile_state(
        config,
        environment,
        observations,
        environment_state,
    )
    profile_step = _make_profile_step(
        environment,
        hsm,
        semantic_profile=semantic_profile_from_config({}),
    )
    preparation_finished = clock_ns()

    template_control = _step_control(
        action_id=None,
        evaluate_hsm=False,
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
                "Action ID "
                f"{config.preset_action_ids[illegal_traversal_index]} "
                "was not legal at that turn."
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
                "The game ended before Replay Boundary "
                f"{config.replay_boundary} could be inspected."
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
    total_step_executions = earlier_step_executions
    phase_callback(ProfileWorkerPhase.REPORT_MATERIALIZATION)
    materialization_started = clock_ns()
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
            materialization_started=materialization_started,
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
            materialization_started=materialization_started,
            failure_kind=ProfileWorkerFailureKind.HSM_EVALUATION,
            telemetry=target_metrics.hsm_profile_telemetry,
        )

    telemetry = target_metrics.hsm_profile_telemetry
    if config.policy_checkpoint is not None:
        policy_action_id = _sample_policy_proposal(
            config,
            environment,
            step_config,
            profile_state,
        )
        if (
            policy_action_id < 0
            or policy_action_id >= telemetry.legal_action_mask.shape[0]
            or not bool(telemetry.legal_action_mask[policy_action_id])
        ):
            raise ValueError(
                "the supplied policy proposed an action that is not legal at "
                "the inspected boundary"
            )
        telemetry = telemetry.replace(
            policy_action_valid=jnp.asarray(True, dtype=jnp.bool_),
            policy_action_id=jnp.asarray(policy_action_id, dtype=jnp.int8),
        )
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
    regions = unavailable_region_measurements()
    _format_production_success_report(
        config,
        identity_context=identity_context,
        timings=timings,
        regions=regions,
        telemetry=telemetry,
        game_rows=game_rows,
        authority_hands=authority_hands,
    )
    timings["materialization"] = _seconds(
        materialization_started,
        clock_ns(),
    )
    return ProfileRun(
        success=True,
        report=_format_production_success_report(
            config,
            identity_context=identity_context,
            timings=timings,
            regions=regions,
            telemetry=telemetry,
            game_rows=game_rows,
            authority_hands=authority_hands,
        ),
        timings=timings,
        hsm_search_counters={
            "exact_solver_invocations": int(
                telemetry.search.exact_solver_invocations
            ),
            "decision_choice_attempts": int(telemetry.search.decision_choice_attempts),
            "semantic_cells_verified": int(telemetry.search.semantic_cells_verified),
        },
        structured_result=_profile_structured_result(
            config,
            telemetry,
            timings=timings,
            regions=regions,
        ),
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
    """Parse the installed standard-Hanabi profiler command."""

    arguments = tuple(sys.argv[1:] if argv is None else argv)
    # Preserve older spellings without advertising implementation-oriented
    # vocabulary in the reader-facing help.
    argv = tuple(
        {
            "--run-seed": "--seed",
            "--replay-boundary": "--turn",
            "--preset-action-ids": "--preset-actions",
            "--hsm-detail": "--legacy-detail",
        }.get(argument, argument)
        for argument in arguments
    )

    parser = argparse.ArgumentParser(
        prog="hsm-profiler",
        description=(
            "Explain one Hanabi turn: what the observer believes, how every "
            "action is classified, and how much work the calculation required."
        ),
    )
    parser.add_argument(
        "--seed",
        dest="run_seed",
        type=_non_negative,
        default=0,
        metavar="NUMBER",
        help="number used to reproduce a series of games (default: 0)",
    )
    parser.add_argument(
        "--game-index",
        type=_non_negative,
        default=0,
        metavar="NUMBER",
        help="game within that reproducible series (default: 0)",
    )
    parser.add_argument(
        "--turn",
        type=_non_negative,
        default=0,
        metavar="NUMBER",
        help="number of earlier actions to replay before the explained turn",
    )
    parser.add_argument(
        "--model-seed",
        type=_non_negative,
        default=0,
        metavar="NUMBER",
        help=(
            "number used to reproduce an explicitly supplied policy proposal "
            "(default: 0)"
        ),
    )
    parser.add_argument(
        "--policy-checkpoint",
        default=None,
        metavar="PATH",
        help=(
            "trained policy checkpoint to sample at the inspected state; "
            "the proposal is not played"
        ),
    )
    parser.add_argument(
        "--preset-actions",
        dest="preset_action_ids",
        type=_preset_actions,
        required=True,
        metavar="ACTIONS",
        help=(
            "comma-separated action IDs for earlier turns; pass an empty value "
            "for the first turn"
        ),
    )
    parser.add_argument(
        "--num-players",
        type=int,
        choices=(2, 3, 4, 5),
        default=2,
        metavar="COUNT",
        help="number of players; this command supports 2 through 5",
    )
    parser.add_argument(
        "--show-search-choices",
        dest="hsm_detail",
        action="store_const",
        const="decisions",
        default=None,
        help="Show how uncertain choices were explored.",
    )
    parser.add_argument(
        "--legacy-detail",
        dest="hsm_detail",
        choices=("decisions",),
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--json-output",
        default=None,
        metavar="PATH",
        help="write the complete structured comparison result as JSON",
    )
    parser.add_argument(
        "--memory-limit-gib",
        type=_positive_float,
        default=DEFAULT_MEMORY_LIMIT_BYTES / 1024**3,
        metavar="GIB",
        help="combined memory limit for the command (default: 8 GiB)",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=_positive_float,
        default=DEFAULT_TIMEOUT_SECONDS,
        metavar="SECONDS",
        help=(
            "maximum time allowed for the whole command "
            f"(default: {DEFAULT_TIMEOUT_SECONDS:g} seconds)"
        ),
    )
    parser.add_argument(
        "--heartbeat-interval-seconds",
        type=_positive_float,
        default=DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
        metavar="SECONDS",
        help="time between redirected progress updates (default: 5 seconds)",
    )
    parser.add_argument(
        "--sample-interval-seconds",
        type=_positive_float,
        default=DEFAULT_SAMPLE_INTERVAL_SECONDS,
        metavar="SECONDS",
        help="time between memory-use checks (default: 0.25 seconds)",
    )
    parser.add_argument(
        "--termination-grace-seconds",
        type=_positive_float,
        default=DEFAULT_TERMINATION_GRACE_SECONDS,
        metavar="SECONDS",
        help="time allowed for a clean stop (default: 2 seconds)",
    )
    args = parser.parse_args(argv)
    try:
        return ProfileConfig(
            run_seed=args.run_seed,
            game_index=args.game_index,
            replay_boundary=args.turn,
            model_seed=args.model_seed,
            policy_checkpoint=args.policy_checkpoint,
            preset_action_ids=args.preset_action_ids,
            num_players=args.num_players,
            hsm_detail=args.hsm_detail,
            json_output=args.json_output,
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
        (ProfileWorkerPhase.STARTUP, "Starting the game"),
        (ProfileWorkerPhase.PREPARATION, "Preparing the game state"),
        (ProfileWorkerPhase.LOWERING, "Preparing executable game logic"),
        (ProfileWorkerPhase.COMPILATION, "Compiling the game logic"),
        (ProfileWorkerPhase.BOUNDARY_ADVANCEMENT, "Replaying earlier actions"),
        (ProfileWorkerPhase.TARGET_DISPATCH, "Starting boundary inspection"),
        (
            ProfileWorkerPhase.TARGET_SYNCHRONIZATION,
            "Waiting for boundary inspection",
        ),
        (
            ProfileWorkerPhase.REPORT_MATERIALIZATION,
            "Building the explanation",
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
            f"{label:<32}{duration:>10}{peak_memory:>16}{peak_processes:>16}"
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
            "RESOURCE SAFETY",
            "───────────────",
            f"Memory limit: {config.memory_limit_bytes / 1024**3:.3f} GiB",
            f"Time limit: {config.timeout_seconds:.3f} s",
            f"Progress update interval: {config.heartbeat_interval_seconds:.3f} s",
            f"Resource check interval: {config.sample_interval_seconds:.3f} s",
            f"Time allowed for a clean shutdown: {config.termination_grace_seconds:.3f} s",
            f"Whole command time: {result.elapsed_seconds:.3f} s",
            (
                "Highest memory used while calculating: "
                f"{result.peak_memory_bytes} bytes "
                f"({result.peak_memory_bytes / 1024**3:.3f} GiB)"
            ),
            (
                "Most calculation processes running at once: "
                f"{result.peak_process_count}"
            ),
            "",
            "RESOURCES BY STEP",
            "─────────────────",
            (
                f"{'Step':<32}{'Time':>10}"
                f"{'Most memory':>16}{'Most processes':>16}"
            ),
            *phase_rows,
            f"Slowest step: {slowest}",
            "",
        )
    )


def _terminal_presentation_enabled(stream: Any) -> bool:
    """Return whether completed output should use terminal presentation."""

    return bool(
        hasattr(stream, "isatty")
        and stream.isatty()
        and os.environ.get("TERM") not in {None, "dumb"}
        and "CI" not in os.environ
        and "NO_COLOR" not in os.environ
    )


def _completed_report_width(stream: Any) -> int:
    """Return the safe visible width for completed terminal output."""

    try:
        columns = os.get_terminal_size(stream.fileno()).columns
    except (AttributeError, OSError, ValueError):
        columns = 80
    return max(20, columns - 1)


def _ansi(text: str, code: str) -> str:
    return f"\033[{code}m{text}{_ANSI_RESET}"


def _style_card_shorthand(content: str) -> str:
    """Color compact card tokens after layout has already been measured."""

    codes = {
        "R": "1;31",
        "Y": "1;33",
        "G": "1;32",
        "W": "1;97",
        "B": "1;34",
    }
    styled = re.sub(
        r"(?<![A-Za-z0-9])([RYGWB])([0-5])(?![0-9])",
        lambda match: _ansi(match.group(0), codes[match.group(1)]),
        content,
    )
    knowledge = "RYGWB12345"
    if knowledge in styled:
        colored_symbols = "".join(_ansi(symbol, codes[symbol]) for symbol in "RYGWB")
        styled = styled.replace(knowledge, colored_symbols + "12345")
    return styled


def _style_completed_content(content: str, *, section: str | None) -> str:
    """Apply the restrained completed-report palette to one wrapped line."""

    if not content:
        return content
    if "ILLEGAL" in content:
        return _ansi(content, "2;37")
    if section == "ACTIONS" and content.startswith(" "):
        return "".join(
            _ansi(part, "32" if part == "✓" else "31")
            if part in {"✓", "✗"}
            else _ansi(part, "2;37")
            for part in re.split(r"([✓✗])", content)
            if part
        )
    if (
        content.isupper()
        and any(character.isalpha() for character in content)
        and not any(character.isdigit() for character in content)
        and "|" not in content
    ):
        return _ansi(content, "1;37")
    if set(content.strip()) == {"─"}:
        return _ansi(content, "34")
    if section == "HSM CARD BELIEFS" and content.startswith("Hand: "):
        return _ansi(content, "1;37")
    if section == "HSM CARD BELIEFS" and re.match(r"Card \d+ \(", content):
        return _style_card_shorthand(_ansi(content, "1;37"))

    follow_marker = "\0HSM_FOLLOWS\0"
    violation_marker = "\0HSM_VIOLATES\0"
    styled = content.replace("✓ FOLLOWS", follow_marker)
    styled = styled.replace("✗ VIOLATES", violation_marker)
    styled = styled.replace("✓", _ansi("✓", "32"))
    styled = styled.replace("✗", _ansi("✗", "31"))
    styled = styled.replace(follow_marker, _ansi("✓ FOLLOWS", "32"))
    styled = styled.replace(violation_marker, _ansi("✗ VIOLATES", "31"))
    styled = styled.replace(
        "POLICY WOULD CHOOSE",
        _ansi("POLICY WOULD CHOOSE", "1;34"),
    )
    if section == "ACTIONS":
        clue_codes = {
            "Red": "1;31",
            "Yellow": "1;33",
            "Green": "1;32",
            "White": "1;97",
            "Blue": "1;34",
        }
        styled = re.sub(
            r"(?<=Clue )(Red|Yellow|Green|White|Blue)(?= to )",
            lambda match: _ansi(match.group(0), clue_codes[match.group(0)]),
            styled,
        )
        styled = re.sub(
            r"(?<=Clue )([1-5])(?= to )",
            lambda match: _ansi(match.group(0), "1;97"),
            styled,
        )
    if styled != content:
        return _style_card_shorthand(styled)

    if ":" in content and not content.lstrip().startswith(("├", "└", "│", "↓")):
        label, value = content.split(":", 1)
        label_code = "34" if section == "RUN CONTEXT" else "2;37"
        styled = f"{_ansi(label + ':', label_code)}{_ansi(value, '1;37')}"
    return _style_card_shorthand(styled)


def _wrapped_report_lines(line: str, width: int) -> tuple[str, ...]:
    """Wrap one plain report line while preserving calculation indentation."""

    if not line:
        return ("",)
    leading = line[: len(line) - len(line.lstrip())]
    continuation = leading + ("  " if leading else "")
    identity_list = re.fullmatch(
        r"(?P<prefix>\s*[^:]+: )(?P<identities>[RYGWB][1-5](?:,[RYGWB][1-5])*)",
        line,
    )
    if identity_list is not None:
        prefix = identity_list.group("prefix")
        identities = identity_list.group("identities").split(",")
        pieces = tuple(
            identity + ("," if index < len(identities) - 1 else "")
            for index, identity in enumerate(identities)
        )
        rows: list[str] = []
        current = prefix
        for piece in pieces:
            if len(current) + len(piece) > width and current != prefix:
                rows.append(current)
                current = continuation + piece
            else:
                current += piece
        rows.append(current)
        return tuple(rows)
    wrapped = textwrap.wrap(
        line,
        width=max(1, width),
        subsequent_indent=continuation,
        break_long_words=False,
        break_on_hyphens=False,
        replace_whitespace=False,
        drop_whitespace=True,
    )
    return tuple(wrapped or ("",))


def _render_completed_terminal_report(report: str, stream: Any) -> str:
    """Panelize and color one completed report for an interactive terminal."""

    width = _completed_report_width(stream)
    content_width = max(1, width - 2)
    rendered: list[str] = []
    current_section: str | None = None
    pending_blank_lines = 0
    skip_rule = False

    def close_panel() -> None:
        nonlocal pending_blank_lines
        pending_blank_lines = 0
        if current_section is not None:
            rendered.append(_ansi("╰" + "─" * (width - 1), "34"))

    def flush_blank_lines() -> None:
        nonlocal pending_blank_lines
        rendered.extend(_ansi("│", "34") for _ in range(pending_blank_lines))
        pending_blank_lines = 0

    for raw_line in report.splitlines():
        if raw_line in _MAJOR_REPORT_SECTIONS:
            close_panel()
            if rendered and rendered[-1] != "":
                rendered.append("")
            current_section = raw_line
            suffix = max(1, width - len(raw_line) - 4)
            rendered.append(
                _ansi("╭─ ", "34")
                + _ansi(raw_line, "1;37")
                + _ansi(" " + "─" * suffix, "34")
            )
            skip_rule = True
            continue
        if skip_rule and set(raw_line) == {"─"}:
            skip_rule = False
            continue
        skip_rule = False
        if current_section is None:
            for wrapped in _wrapped_report_lines(raw_line, width):
                rendered.append(
                    _ansi(wrapped, "1;37")
                    if wrapped == "HANABI CONVENTION PROFILER"
                    else wrapped
                )
            continue
        if not raw_line:
            pending_blank_lines += 1
            continue
        flush_blank_lines()
        for wrapped in _wrapped_report_lines(raw_line, content_width):
            rendered.append(
                _ansi("│ ", "34")
                + _style_completed_content(
                    wrapped,
                    section=current_section,
                )
            )
    close_panel()
    return "\n".join(rendered) + "\n"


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
        if config.json_output is not None:
            Path(config.json_output).expanduser().write_text(
                json.dumps(result.structured_result, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        print(result.worker_stdout, end="", file=sys.stdout)
        completed_report = result.report.rstrip("\n") + _format_supervision_summary(
            config,
            result,
        )
        if _terminal_presentation_enabled(sys.stdout):
            print(
                _render_completed_terminal_report(completed_report, sys.stdout),
                end="",
                file=sys.stdout,
            )
        else:
            print(completed_report, end="", file=sys.stdout)
    else:
        resource_summary = (
            ""
            if "\nRESOURCE SAFETY\n" in result.report
            else _format_supervision_summary(config, result)
        )
        completed_report = result.report.rstrip("\n") + resource_summary
        if _terminal_presentation_enabled(sys.stderr):
            print(
                _render_completed_terminal_report(completed_report, sys.stderr),
                end="",
                file=sys.stderr,
            )
        else:
            print(completed_report, end="", file=sys.stderr)
    return 0 if result.success else 1
