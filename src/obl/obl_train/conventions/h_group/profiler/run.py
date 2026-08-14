"""Own one profiler run's validated coordinates and worker outcome."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from typing import Any

from llm_hanabi.game_seed import game_seed_from_run_coordinates

from .._runtime_shapes import standard_topology_shape
from ..profile_protocol import ProfileWorkerFailureKind
from ..profile_supervisor import (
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
