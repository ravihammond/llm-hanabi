"""Define immutable coordinates and host-side records for one profiler run."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import NamedTuple

import jax.numpy as jnp

from llm_hanabi.game_seed import game_seed_from_run_coordinates

from ..projections.profile_result import HSMProfileTelemetry
from ..solver.capacities import standard_topology_shape
from .protocol import ProfileWorkerFailureKind
from .supervision_models import (
    DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    DEFAULT_SAMPLE_INTERVAL_SECONDS,
    DEFAULT_TERMINATION_GRACE_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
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
    """Completed worker-facing profile result.

    Attributes:
        success: Owned success value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        report: Owned report value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        failure_kind: Owned failure kind value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        timings: Owned timings value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        hsm_search_counters: Owned hsm search counters value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        structured_result: Owned structured result value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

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
class IdentityContext:
    """Host-side player identities indexed by physical HSM Seat ID.

    Attributes:
        names_by_seat: Owned names by seat value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        roster_player_by_seat: Owned roster player by seat value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        observer_seat: Owned observer seat value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        acting_seat: Owned acting seat value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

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
class AuthorityCardSnapshot:
    """Display-only Physical Truth Overlay for one HSM Hand Slot.

    Attributes:
        slot: Owned slot value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        physical_identity: Owned physical identity value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

    slot: int
    physical_identity: str


@dataclass(frozen=True)
class AuthorityHandSnapshot:
    """Display-only Physical Truth Overlay for one named Seat ID.

    Attributes:
        player_name: Owned player name value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        seat: Owned seat value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        cards: Owned cards value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

    player_name: str
    seat: int
    cards: tuple[AuthorityCardSnapshot, ...]


class ReplayMetrics(NamedTuple):
    """Minimal raw-authority replay status for one preset action.

    Attributes:
        step_executed: Owned step executed value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        authority_action_legal: Owned authority action legal value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        returned_episode: Owned returned episode value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

    step_executed: jnp.ndarray
    authority_action_legal: jnp.ndarray
    returned_episode: jnp.ndarray


class BoundaryInspectionMetrics(NamedTuple):
    """Result status and telemetry for the sole semantic dispatch.

    Attributes:
        hsm_evaluated: Owned hsm evaluated value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        hsm_failure_valid: Owned hsm failure valid value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        acting_roster_player: Owned acting roster player value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        hsm_profile_telemetry: Owned hsm profile telemetry value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

    hsm_evaluated: jnp.ndarray
    hsm_failure_valid: jnp.ndarray
    acting_roster_player: jnp.ndarray
    hsm_profile_telemetry: HSMProfileTelemetry


def seconds(start_ns: int, end_ns: int) -> float:
    """Return an elapsed nanosecond interval in fractional seconds."""

    return (end_ns - start_ns) / 1_000_000_000
