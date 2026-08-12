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
from .replay.archive import ArchiveReplay
from .replay.state import generation_id_from_game_seed_key
from .rules.meaning import (
    EvidenceFlag,
    FocusedMeaning,
    Classifier,
)
from .projections.profile_result import (
    HSMEvaluationFailureCategory,
    HSMEvaluationPhase,
    HSMProfileCounter,
    HSMProfileTelemetry,
    empty_hsm_profile_telemetry,
)
from ._runtime_shapes import standard_topology_shape
from .profile_supervisor import (
    DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    DEFAULT_SAMPLE_INTERVAL_SECONDS,
    DEFAULT_TERMINATION_GRACE_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
    ProfileWorkerFailureKind,
    ProfileWorkerPhase,
)
from .program import DecisionKind
from .runtime import (
    HGroupLaneState,
    evaluate_h_group_profiled_catalogue,
    initialize_h_group_lane,
)
from .replay.normalization import (
    JAXMARLHSMAdapter,
    boundary_zero_from_jaxmarl_state,
)


@dataclass(frozen=True)
class ProfileConfig:
    """Public coordinates and operational limits for one profiler run.

    Attributes:
        run_seed: Stable seed anchor used to derive the Game Seed.
        game_index: Non-negative offset from the Run Seed.
        replay_boundary: Number of accepted preset actions before inspection.
        preset_action_ids: Canonical Action IDs for the complete preset history.
        num_players: Supported game topology, from two through five players.
        hsm_detail: Optional bounded search-choice detail selector.
        json_output: Optional path for the structured report envelope.
        timeout_seconds: Hard whole-command wall-time deadline.
        heartbeat_interval_seconds: Target cadence for redirected progress rows.
        sample_interval_seconds: Target cadence for process-tree RSS samples.
        termination_grace_seconds: Grace period before forced process cleanup.
    """

    run_seed: int = 0
    game_index: int = 0
    replay_boundary: int = 0
    preset_action_ids: tuple[int, ...] | None = None
    num_players: int = 2
    hsm_detail: str | None = None
    json_output: str | None = None
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    heartbeat_interval_seconds: float = DEFAULT_HEARTBEAT_INTERVAL_SECONDS
    sample_interval_seconds: float = DEFAULT_SAMPLE_INTERVAL_SECONDS
    termination_grace_seconds: float = DEFAULT_TERMINATION_GRACE_SECONDS

    def __post_init__(self) -> None:
        """Validate run coordinates, preset history, and operational limits.

        Raises:
            ValueError: If a coordinate, action, detail selector, or operational
                limit is invalid for the selected topology.
        """

        topology = standard_topology_shape(self.num_players)
        if (
            min(
                self.run_seed,
                self.game_index,
                self.replay_boundary,
            )
            < 0
        ):
            raise ValueError(
                "run number, game number, and turn must be zero or greater"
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


def _seconds(start_ns: int, end_ns: int) -> float:
    return (end_ns - start_ns) / 1_000_000_000


def _initialize_profile_environment(
    config: ProfileConfig,
) -> tuple[Any, ArchiveReplay, _ProfileStepState]:
    """Initialize one raw Hanabi authority and canonical archive lane."""

    authority = jaxmarl.make("hanabi", num_agents=config.num_players)
    hsm = ArchiveReplay()
    reset_key = keys_from_game_seed_range(config.game_seed, 1)[0]
    _, authority_state = authority.reset(reset_key)
    hsm_lane = initialize_h_group_lane(
        hsm,
        generation_id=generation_id_from_game_seed_key(reset_key),
        boundary_zero_game=boundary_zero_from_jaxmarl_state(authority_state),
    )
    state = _ProfileStepState(
        authority_state=authority_state,
        hsm_lane=hsm_lane,
        rng=runtime_key_from_game_seed(config.game_seed),
        active=jnp.asarray(True, dtype=jnp.bool_),
        replay_valid=jnp.asarray(True, dtype=jnp.bool_),
    )
    return authority, hsm, state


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
    replay: ArchiveReplay,
) -> Callable[[_ProfileStepState, jnp.ndarray], tuple[_ProfileStepState, Any]]:
    """Build the canonical raw-authority preset replay scan.

    The returned operation consumes a one-dimensional Canonical Action ID array
    and threads raw authority plus HSM Archive State through one ``lax.scan``.
    An illegal action or an action after a terminal boundary makes the remaining
    scan elements inert so no rejected suffix can enter the archive.
    """

    adapter = JAXMARLHSMAdapter(replay)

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
            next_archive = adapter.record_action_archive(
                current.hsm_lane.archive,
                action_id,
            )
            returned_episode = done["__all__"]
            next_state = _ProfileStepState(
                authority_state=next_authority_state,
                hsm_lane=current.hsm_lane.replace(archive=next_archive),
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
    replay: ArchiveReplay,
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
        replay: Canonical archive replay owner.
        num_players: Static authority topology for profiler compilation.
        include_decisions: Whether to retain the bounded search-choice ledger.

    Returns:
        A pure read-only boundary-inspection operation.
    """

    adapter = JAXMARLHSMAdapter(replay)

    def evaluate_boundary(
        state: _ProfileStepState,
    ) -> tuple[_ProfileStepState, _BoundaryInspectionMetrics]:
        """Evaluate the legal catalogue without advancing either state owner."""

        archive = state.hsm_lane.archive
        acting_roster_player, acting_legal = _acting_legal_actions(
            environment,
            state.authority_state,
        )
        fixed_legal = adapter.project_legal_actions_archive(
            archive,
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


def _render_seconds(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f} s"


_PLAYER_NAMES = ("Alice", "Bob", "Cathy", "Donald", "Emily")
_COLOR_NAMES = ("red", "yellow", "green", "white", "blue")
_STRUCTURED_RESULT_SCHEMA_VERSION = 5
_REPORT_TIMING_KEYS = (
    "initialization",
    "replay",
    "catalogue_dispatch",
    "catalogue_synchronization",
    "host_projection",
    "rendering",
)
_PROFILE_COUNTER_LIMIT_LABELS = {
    HSMProfileCounter.EXACT_SOLVER_INVOCATIONS: ("complete convention calculations"),
    HSMProfileCounter.MISTAKEN_ACTION_FIXED_POINT_PASSES: (
        "passes used to recheck proven past mistakes"
    ),
    HSMProfileCounter.HISTORICAL_MULTI_ROOT_SOLVER_INVOCATIONS: (
        "grouped past-turn calculations"
    ),
    HSMProfileCounter.HISTORICAL_ROOTS_EVALUATED: ("past decision points checked"),
    HSMProfileCounter.DECISION_CHOICE_ATTEMPTS: "possible values tried",
    HSMProfileCounter.IMMEDIATELY_INCONSISTENT_CHOICES: (
        "values rejected immediately as contradictory"
    ),
    HSMProfileCounter.COMPLETED_RESIDUALS: ("completed remaining search paths"),
    HSMProfileCounter.RETAINED_INTERPRETATIONS: ("possible explanations retained"),
    HSMProfileCounter.SEMANTIC_CELLS_ATTEMPTED: ("rule-and-card combinations tried"),
    HSMProfileCounter.SEMANTIC_CELLS_VERIFIED: (
        "rule-and-card combinations proved possible"
    ),
    HSMProfileCounter.KNOWLEDGE_FRAME_SOLVES: "observer-belief calculations",
    HSMProfileCounter.CARDINALITY_PASSES_EXECUTED: ("card-count constraint passes run"),
    HSMProfileCounter.CARDINALITY_PASSES_AVOIDED: (
        "card-count constraint passes avoided"
    ),
    HSMProfileCounter.MATCHING_REQUESTS: "card-matching questions asked",
    HSMProfileCounter.MATCHING_TRAVERSALS: ("complete card-matching traversals"),
    HSMProfileCounter.COMPLETED_STATE_REUSES: "completed calculations reused",
    HSMProfileCounter.CACHE_MISSES: "reusable-result lookups missed",
    HSMProfileCounter.CACHE_FALLBACKS: ("full recalculations after storage filled"),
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


def _action_description(
    action_id: int,
    *,
    acting_seat: int,
    num_players: int,
    player_names_by_seat: tuple[str, ...],
) -> str:
    """Return the named display label for one authority-legal action.

    Canonical Action IDs use zero-based HSM Hand Slots for discards and plays,
    followed by recipient-relative colour blocks and then rank blocks. The
    caller supplies a legal non-NOOP ID for the selected topology and names
    indexed by physical Seat ID.

    Args:
        action_id: Authority action-space ID excluding the final NOOP entry.
        acting_seat: Physical Seat ID of the current actor.
        num_players: Supported standard-Hanabi player count.
        player_names_by_seat: Display names indexed by physical Seat ID.

    Returns:
        A slot-explicit discard/play label or a named clue-recipient label.
    """

    hand_size = 5 if num_players <= 3 else 4
    if action_id < hand_size:
        return f"Discard card {action_id}"
    if action_id < 2 * hand_size:
        return f"Play card {action_id - hand_size}"
    # Authority groups clue IDs first by clue kind and then by the recipient's
    # actor-relative offset; convert that offset back to a physical Seat ID.
    color_base = 2 * hand_size
    rank_base = color_base + (num_players - 1) * len(_COLOR_NAMES)
    if action_id < rank_base:
        relative_target = (action_id - color_base) // 5
        clue = _COLOR_NAMES[(action_id - color_base) % 5].title()
    else:
        relative_target = (action_id - rank_base) // 5
        clue = str((action_id - rank_base) % 5 + 1)
    target_seat = (acting_seat + relative_target + 1) % num_players
    return f"Clue {clue} to {player_names_by_seat[target_seat]}"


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
    actions = []
    for action_id in _canonical_action_ids(num_players):
        description = _action_description(
            action_id,
            acting_seat=acting_seat,
            num_players=num_players,
            player_names_by_seat=player_names_by_seat,
        )
        description = f"{description} ({action_id})"
        actions.append((action_id, description))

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
        rows.append(
            description if not suffixes else f"{description}  {'  '.join(suffixes)}"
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


def _canonical_action_ids(num_players: int) -> tuple[int, ...]:
    """Return the topology-derived action axis in command presentation order."""

    hand_size = 5 if num_players <= 3 else 4
    color_base = 2 * hand_size
    rank_base = color_base + (num_players - 1) * len(_COLOR_NAMES)
    action_ids = [*range(hand_size), *range(hand_size, 2 * hand_size)]
    # Authority stores all colour clues before all rank clues. Presentation is
    # recipient-major, so each recipient's two disjoint ID blocks are appended
    # together without changing the canonical IDs used for semantic lookup.
    for relative_target in range(num_players - 1):
        action_ids.extend(
            range(
                color_base + relative_target * 5,
                color_base + (relative_target + 1) * 5,
            )
        )
        action_ids.extend(
            range(
                rank_base + relative_target * 5,
                rank_base + (relative_target + 1) * 5,
            )
        )
    return tuple(action_ids)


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
        action_id - color_base if action_id < rank_base else action_id - rank_base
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
    if ledger is None:
        return ()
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
        physical_by_slot = {card.slot: card.physical_identity for card in hand.cards}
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
        ("Uncertain choices explored: " f"{int(program.relevant_search_decisions)}"),
        f"Choices proved irrelevant: {int(program.pruned_decisions)}",
        _format_rate("Pruning rate", rates["pruning"]),
        ("Exact solver invocations: " f"{int(search.exact_solver_invocations)}"),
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
        (
            "Incident card-count constraints processed: "
            f"{int(telemetry.local_propagation_steps)}"
        ),
        f"Card-count constraint passes avoided: {int(search.cardinality_passes_avoided)}",
        f"Card-matching questions asked: {int(search.matching_requests)}",
        f"Complete card-matching traversals: {int(search.matching_traversals)}",
        "",
        "HSM REUSE",
        "─────────",
        f"Completed calculations reused: {int(search.completed_state_reuses)}",
        f"Reusable-result lookups missed: {int(search.cache_misses)}",
        _format_rate("Cache reuse rate", rates["cache_reuse"]),
        f"Full recalculations after storage filled: {int(search.cache_fallbacks)}",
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
    telemetry: HSMProfileTelemetry | None = None,
    game_rows: tuple[str, ...] = (),
    authority_hands: tuple[_AuthorityHandSnapshot, ...] = (),
    replay_device_dispatches: int = 1,
    canonical_transitions: int | None = None,
    host_transfer_bytes: int = 0,
    xla_result_bytes: int = 0,
) -> str:
    """Render one human-first report with a complete technical appendix."""

    played_actions = (
        "none"
        if not config.preset_action_ids
        else ", ".join(str(action_id) for action_id in config.preset_action_ids)
    )
    observer_label = identity_context.label(identity_context.observer_seat)
    actor_label = identity_context.label(identity_context.acting_seat)
    turn_order = " → ".join(_PLAYER_NAMES[: config.num_players])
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
            "Compiled step programs built: 2",
            f"Game steps run: {config.replay_boundary}",
            f"Replay device dispatches: {replay_device_dispatches}",
            (
                "Canonical archive transitions recorded: "
                f"{config.replay_boundary if canonical_transitions is None else canonical_transitions}"
            ),
            "Boundary environment steps run: 0",
            "Earlier turns analyzed for conventions: 0",
            "Boundary action catalogues analyzed for conventions: 1",
            "Preset replay implementation: one canonical raw-authority scan",
            "Bulk synchronized host snapshots: 1",
            f"Host transfer: {host_transfer_bytes} bytes",
            f"XLA catalogue result: {xla_result_bytes} bytes",
            "",
            "TIME MEASURED BY THIS COMPUTER",
            "──────────────────────────────",
            f"Initialization: {_render_seconds(timings.get('initialization'))}",
            f"Replay: {_render_seconds(timings.get('replay'))}",
            (
                "Catalogue dispatch: "
                f"{_render_seconds(timings.get('catalogue_dispatch'))}"
            ),
            (
                "Catalogue synchronization: "
                f"{_render_seconds(timings.get('catalogue_synchronization'))}"
            ),
            f"Host projection: {_render_seconds(timings.get('host_projection'))}",
            f"Rendering: {_render_seconds(timings.get('rendering'))}",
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
    executable_compilations: int = 2,
    step_executions: int = 0,
    earlier_hsm_evaluations: int = 0,
    target_hsm_evaluations: int = 0,
    telemetry: HSMProfileTelemetry | None = None,
) -> str:
    """Render one complete failure without partial semantic output."""

    failure_labels = {
        "TRAVERSAL_ILLEGAL_ACTION": "An earlier action was not legal",
        "EARLY_TERMINAL": "The game ended before the requested turn",
        "ARCHIVE_REPLAY": "The requested history could not be reconstructed",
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
            f"Initialization: {_render_seconds(timings.get('initialization'))}",
            f"Replay: {_render_seconds(timings.get('replay'))}",
            f"Catalogue dispatch: {_render_seconds(timings.get('catalogue_dispatch'))}",
            (
                "Catalogue synchronization: "
                f"{_render_seconds(timings.get('catalogue_synchronization'))}"
            ),
            f"Host projection: {_render_seconds(timings.get('host_projection'))}",
            f"Rendering: {_render_seconds(timings.get('rendering'))}",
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
        }
        category_labels = {
            HSMEvaluationFailureCategory.OBSERVER_EVIDENCE_UNSATISFIABLE: (
                "The observer's available evidence contradicts itself."
            ),
            HSMEvaluationFailureCategory.SEMANTIC_PROGRAM_UNSATISFIABLE: (
                "No complete convention explanation fits the available evidence."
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

    authority_state = profile_state.authority_state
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

    authority_state = profile_state.authority_state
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

    authority_state = profile_state.authority_state
    first_seat = int(telemetry.game_state.first_player)
    names_by_seat = [""] * config.num_players
    for offset in range(config.num_players):
        seat = (first_seat + offset) % config.num_players
        names_by_seat[seat] = _PLAYER_NAMES[offset]
    return _IdentityContext(
        names_by_seat=tuple(names_by_seat),
        roster_player_by_seat=tuple(
            int(authority_state.seat_order[seat]) for seat in range(config.num_players)
        ),
        observer_seat=int(telemetry.outer_observer_seat),
        acting_seat=int(telemetry.game_state.current_player),
    )


def _json_value(value: Any) -> Any:
    """Convert one synchronized host scalar or array to JSON-native data."""

    host = np.asarray(value)
    return host.item() if host.ndim == 0 else host.tolist()


def _json_dataclass_fields(value: Any) -> dict[str, Any]:
    """Project a Flax/dataclass record without embedding implementation types."""

    return {
        coordinate.name: _json_value(getattr(value, coordinate.name))
        for coordinate in fields(value)
    }


def _report_timings(
    timings: dict[str, float | None],
) -> dict[str, float | None]:
    """Project only the non-overlapping command report phases."""

    return {key: timings.get(key) for key in _REPORT_TIMING_KEYS}


def _host_snapshot_bytes(value: Any) -> int:
    """Return the exact bytes materialized by one synchronized host snapshot."""

    return sum(np.asarray(leaf).nbytes for leaf in jax.tree.leaves(value))


def _profile_structured_result(
    config: ProfileConfig,
    telemetry: HSMProfileTelemetry,
    *,
    timings: dict[str, float | None],
    replay_device_dispatches: int,
    catalogue_device_dispatches: int,
    canonical_transitions: int,
    identity_context: _IdentityContext | None = None,
    authority_hands: tuple[_AuthorityHandSnapshot, ...] = (),
    host_transfer_bytes: int = 0,
    xla_result_bytes: int = 0,
) -> dict[str, Any]:
    """Build the versioned structured result underlying the human report.

    The action list contains every authority-legal action in Canonical Action ID
    order and preserves Follow and Violation as independent Booleans.

    Args:
        config: Public profiler coordinates and operational limits.
        telemetry: Synchronized results from the read-only catalogue solve.
        timings: Host phase durations in seconds.
        replay_device_dispatches: Device executions used by preset replay.
        catalogue_device_dispatches: Device executions used by inspection.
        canonical_transitions: Accepted transitions appended during replay.
        identity_context: Optional host identity mapping for names and Seat IDs.
        authority_hands: Display-only Physical Truth Overlay by HSM Hand Slot.
        host_transfer_bytes: Bytes in the single synchronized host snapshot.
        xla_result_bytes: Compiled catalogue executable output size in bytes.

    Returns:
        The command-owned, JSON-serializable structured profiler result.
    """

    classification = telemetry.action_classification
    names_by_seat = (
        identity_context.names_by_seat
        if identity_context is not None
        else _PLAYER_NAMES[: config.num_players]
    )
    actions = [
        {
            "action_id": action_id,
            "description": _action_description(
                action_id,
                acting_seat=int(telemetry.game_state.current_player),
                num_players=config.num_players,
                player_names_by_seat=names_by_seat,
            ),
            "follows": bool(classification.final_follow_mask[action_id]),
            "violates": bool(classification.final_violation_mask[action_id]),
            "rule_candidates": _json_value(
                telemetry.rule_candidate_mask[:, action_id]
            ),
            "rule_follows": _json_value(
                classification.rule_follow_mask[:, action_id]
            ),
            "rule_violations": _json_value(
                classification.rule_violation_mask[:, action_id]
            ),
            "semantic_evidence": _json_value(
                classification.semantic_evidence_mask[action_id]
            ),
            "focused_meanings": _json_value(
                classification.focused_meaning_mask[action_id]
            ),
            "focus_slot": int(classification.clue_focus_slot[action_id]),
        }
        for action_id in _canonical_action_ids(config.num_players)
        if bool(telemetry.legal_action_mask[action_id])
    ]
    modeled = telemetry.modeled_self_beliefs
    physical_by_coordinate = {
        (hand.seat, card.slot): card.physical_identity
        for hand in authority_hands
        for card in hand.cards
    }
    beliefs = [
        {
            "seat": seat,
            "hand_slot": slot,
            "candidate_identity_mask": int(
                modeled.card_notes.candidate_identity_mask[seat, slot]
            ),
            "semantic_evidence": {
                label: int(getattr(modeled.card_notes, field)[seat, slot])
                for label, field in _CARD_ANNOTATIONS
            },
            **(
                {"physical_truth_overlay": physical_by_coordinate[(seat, slot)]}
                if (seat, slot) in physical_by_coordinate
                else {}
            ),
        }
        for seat in range(config.num_players)
        if bool(modeled.player_valid[seat])
        for slot in range(modeled.card_notes.valid.shape[1])
        if bool(modeled.card_notes.valid[seat, slot])
    ]
    outcome: dict[str, Any] = {
        "kind": "success",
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
        "turn_order": list(_PLAYER_NAMES[: config.num_players]),
        "players": [
            {
                "name": names_by_seat[seat],
                "seat": seat,
                **(
                    {
                        "roster_player": identity_context.roster_player_by_seat[seat]
                    }
                    if identity_context is not None
                    else {}
                ),
            }
            for seat in range(config.num_players)
        ],
        "authority": {
            "game_state": _json_dataclass_fields(telemetry.game_state),
            "hands": [
                {
                    "player_name": hand.player_name,
                    "seat": hand.seat,
                    "cards": [
                        {
                            "hand_slot": card.slot,
                            "physical_identity": card.physical_identity,
                        }
                        for card in hand.cards
                    ],
                }
                for hand in authority_hands
            ],
        },
        "beliefs": beliefs,
        "classifications": actions,
        "summary": {
            "replay_boundary": config.replay_boundary,
            "legal_action_count": len(actions),
            "follow_count": sum(action["follows"] for action in actions),
            "violation_count": sum(action["violates"] for action in actions),
        },
        "calculation": {
            "hierarchy_work": {
                "training_worlds_visited": int(
                    telemetry.training_hierarchy_worlds_visited
                ),
                "profiler_worlds_visited": int(
                    telemetry.profiler_hierarchy_worlds_visited
                ),
                "local_propagation_steps": int(telemetry.local_propagation_steps),
            },
            "program": _json_dataclass_fields(telemetry.program),
            "search": _json_dataclass_fields(telemetry.search),
            "rates": _profile_rate_records(telemetry),
            "capacity": _json_dataclass_fields(telemetry.capacity_diagnostics),
        },
        "timings": _report_timings(timings),
        "transfer": {
            "host_snapshot_count": 1,
            "host_transfer_bytes": host_transfer_bytes,
            "xla_result_bytes": xla_result_bytes,
        },
        "replay": {
            "device_dispatches": replay_device_dispatches,
            "canonical_transitions": canonical_transitions,
            "convention_evaluations": 0,
        },
        "catalogue": {
            "device_dispatches": catalogue_device_dispatches,
        },
    }
    if config.hsm_detail == "decisions" and telemetry.decisions is not None:
        outcome["search_choices"] = _json_dataclass_fields(telemetry.decisions)
    return {
        "schema_version": _STRUCTURED_RESULT_SCHEMA_VERSION,
        "outcome": outcome,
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
        "initialization": _seconds(started, compilation_finished),
        "startup": _seconds(started, startup_finished),
        "preparation": _seconds(startup_finished, preparation_finished),
        "lowering": _seconds(lowering_started, lowering_finished),
        "compilation": _seconds(compilation_started, compilation_finished),
        "boundary_advancement": None,
        "target_dispatch": None,
        "target_synchronization": None,
        "replay": None,
        "catalogue_dispatch": None,
        "catalogue_synchronization": None,
        "host_projection": None,
        "rendering": None,
        "materialization": None,
    }


def _failure_structured_result(
    config: ProfileConfig,
    *,
    failure: str,
    message: str,
    timings: dict[str, float | None],
    telemetry: HSMProfileTelemetry | None = None,
) -> dict[str, Any]:
    """Build a compact discriminated failure without unavailable semantics."""

    outcome: dict[str, Any] = {
        "kind": "failure",
        "code": failure,
        "message": message,
        "coordinates": {
            "run_seed": config.run_seed,
            "game_index": config.game_index,
            "game_seed": config.game_seed,
            "replay_boundary": config.replay_boundary,
            "num_players": config.num_players,
        },
        "timings": _report_timings(timings),
        "summary": {"completed": False, "code": failure},
    }
    if telemetry is not None:
        outcome["partial_calculation"] = {
            "failure_phase": int(telemetry.failure_phase),
            "failure_category": int(telemetry.failure_category),
            "search": _json_dataclass_fields(telemetry.search),
        }
    return {
        "schema_version": _STRUCTURED_RESULT_SCHEMA_VERSION,
        "outcome": outcome,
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
    # Preserve coordinate spellings that remain part of the command contract.
    argv = tuple(
        {
            "--run-seed": "--seed",
            "--replay-boundary": "--turn",
            "--preset-action-ids": "--preset-actions",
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
        "--json-output",
        default=None,
        metavar="PATH",
        help="write the versioned report envelope as JSON",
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
            preset_action_ids=args.preset_action_ids,
            num_players=args.num_players,
            hsm_detail=args.hsm_detail,
            json_output=args.json_output,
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
    envelope: dict[str, Any],
) -> str:
    """Render parent-owned resource measurements from the report envelope."""

    outcome = envelope["outcome"]
    resources = outcome["resources"]
    observations = {
        ProfileWorkerPhase(observation["phase"]): observation
        for observation in resources["phase_observations"]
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
            "n/a"
            if observation is None
            else f"{observation['elapsed_seconds']:.3f} s"
        )
        peak_memory = (
            "n/a"
            if observation is None or observation["sample_count"] == 0
            else f"{observation['sampled_rss_bytes'] / 1024**2:.3f} MiB"
        )
        peak_processes = (
            "n/a"
            if observation is None or observation["sample_count"] == 0
            else str(observation["sampled_process_count"])
        )
        phase_rows.append(
            f"{label:<32}{duration:>10}{peak_memory:>16}{peak_processes:>16}"
        )
    available = [
        (label, observations[phase]["elapsed_seconds"])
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
            f"Time limit: {config.timeout_seconds:.3f} s",
            f"Progress update interval: {config.heartbeat_interval_seconds:.3f} s",
            f"Resource check interval: {config.sample_interval_seconds:.3f} s",
            f"Time allowed for a clean shutdown: {config.termination_grace_seconds:.3f} s",
            f"Whole command time: {outcome['timings']['whole_command']:.3f} s",
            (
                "Highest sampled summed process-tree RSS: "
                f"{resources['sampled_rss_bytes']} bytes "
                f"({resources['sampled_rss_bytes'] / 1024**3:.3f} GiB)"
            ),
            (
                "Most calculation processes running at once: "
                f"{resources['sampled_process_count']}"
            ),
            "",
            "RESOURCES BY STEP",
            "─────────────────",
            (f"{'Step':<32}{'Time':>10}" f"{'Sampled RSS':>16}{'Most processes':>16}"),
            *phase_rows,
            f"Slowest step: {slowest}",
            "",
        )
    )


def _with_supervision_observations(
    config: ProfileConfig,
    result: Any,
) -> dict[str, Any]:
    """Add parent-observed timing and sampled resources to one report envelope."""

    envelope = dict(result.structured_result)
    if not envelope:
        failure_kind = result.failure_kind
        envelope = {
            "schema_version": _STRUCTURED_RESULT_SCHEMA_VERSION,
            "outcome": {
                "kind": "success" if result.success else "failure",
                **(
                    {}
                    if result.success
                    else {
                        "code": (
                            "unknown_failure"
                            if failure_kind is None
                            else failure_kind.value
                        ),
                        "message": "The profiler command did not complete.",
                    }
                ),
                "timings": dict(getattr(result, "timings", {})),
            },
        }
    outcome = dict(envelope.get("outcome", {}))
    if not outcome:
        return envelope
    timings = dict(getattr(result, "timings", {}))
    timings.update(outcome.get("timings", {}))
    timings["whole_command"] = float(result.elapsed_seconds)
    outcome["timings"] = timings
    outcome["resources"] = {
        "sampled_rss_bytes": int(result.peak_memory_bytes),
        "rss_measurement": "sampled_summed_process_tree",
        "is_hard_peak_ceiling": False,
        "sampled_process_count": int(result.peak_process_count),
        "sample_interval_seconds": config.sample_interval_seconds,
        "maximum_sample_lateness_seconds": (
            result.evidence.maximum_sample_lateness_seconds
        ),
        "supervisor_cpu_seconds": result.evidence.supervisor_cpu_seconds,
        "cleanup_elapsed_seconds": result.evidence.cleanup_elapsed_seconds,
        "stream_capture_limit_bytes": result.evidence.stream_capture_limit_bytes,
        "captured_stdout_bytes": result.evidence.captured_stdout_bytes,
        "captured_stderr_bytes": result.evidence.captured_stderr_bytes,
        "supervision_elapsed_seconds": float(result.elapsed_seconds),
        "phase_observations": [
            {
                "phase": observation.phase.value,
                "elapsed_seconds": observation.elapsed_seconds,
                "sampled_rss_bytes": observation.peak_memory_bytes,
                "sampled_process_count": observation.peak_process_count,
                "sample_count": observation.sample_count,
            }
            for observation in result.phase_observations
        ],
    }
    presentations = dict(outcome.get("presentations", {}))
    presentations.setdefault("text", result.report)
    outcome["presentations"] = presentations
    envelope["outcome"] = outcome
    return envelope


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
            (
                _ansi(part, "32" if part == "✓" else "31")
                if part in {"✓", "✗"}
                else _ansi(part, "2;37")
            )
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


def _replace_report_duration(report: str, label: str, seconds: float) -> str:
    """Replace one provisional report duration with its final measurement."""

    return re.sub(
        rf"({re.escape(label)}: )(?:n/a|[0-9]+(?:\.[0-9]+)? s)",
        rf"\g<1>{seconds:.3f} s",
        report,
    )


def main(argv: tuple[str, ...] | list[str] | None = None) -> int:
    """Run the installed profiler command and return a process exit status."""

    from .profile_supervisor import supervise_profile_worker

    command_started = monotonic()
    config = parse_profile_args(argv)
    result = supervise_profile_worker(
        config,
        timeout_seconds=config.timeout_seconds,
        heartbeat_interval_seconds=config.heartbeat_interval_seconds,
        sample_interval_seconds=config.sample_interval_seconds,
        termination_grace_seconds=config.termination_grace_seconds,
        command_started=command_started,
    )
    structured_result = _with_supervision_observations(config, result)
    outcome = structured_result.get("outcome", {})
    presentations = dict(outcome.get("presentations", {}))
    report = str(presentations.get("text", result.report)).rstrip("\n")
    parent_rendering_started = monotonic()
    if result.success:
        completed_report = report + _format_supervision_summary(
            config,
            structured_result,
        )
        if _terminal_presentation_enabled(sys.stdout):
            rendered_report = _render_completed_terminal_report(
                completed_report,
                sys.stdout,
            )
        else:
            rendered_report = completed_report
    else:
        resource_summary = (
            ""
            if "\nRESOURCE SAFETY\n" in report
            else _format_supervision_summary(config, structured_result)
        )
        completed_report = report + resource_summary
        if _terminal_presentation_enabled(sys.stderr):
            rendered_report = _render_completed_terminal_report(
                completed_report,
                sys.stderr,
            )
        else:
            rendered_report = completed_report

    timings = dict(outcome.get("timings", {}))
    worker_rendering = timings.get("rendering")
    timings["rendering"] = max(0.0, float(worker_rendering or 0.0)) + (
        monotonic() - parent_rendering_started
    )
    timings["whole_command"] = monotonic() - command_started
    outcome["timings"] = timings
    completed_report = _replace_report_duration(
        completed_report,
        "Rendering",
        timings["rendering"],
    )
    completed_report = _replace_report_duration(
        completed_report,
        "Whole command time",
        timings["whole_command"],
    )
    rendered_report = _replace_report_duration(
        rendered_report,
        "Rendering",
        timings["rendering"],
    )
    rendered_report = _replace_report_duration(
        rendered_report,
        "Whole command time",
        timings["whole_command"],
    )
    presentations["text"] = completed_report
    outcome["presentations"] = presentations
    structured_result["outcome"] = outcome
    if config.json_output is not None and structured_result:
        Path(config.json_output).expanduser().write_text(
            json.dumps(structured_result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if result.success:
        print(result.worker_stdout, end="", file=sys.stdout)
        print(rendered_report, end="", file=sys.stdout)
    else:
        print(rendered_report, end="", file=sys.stderr)
    return 0 if result.success else 1
