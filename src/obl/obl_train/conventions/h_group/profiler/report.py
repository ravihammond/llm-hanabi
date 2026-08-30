"""Small host report models shared by profiler presentation formats."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class BoundaryReport:
    """Host-projected result of one Boundary Catalogue Inspection."""

    run_seed: int
    game_index: int
    game_seed: int
    replay_boundary: int
    num_players: int
    hand_size: int
    action_count: int
    turn: int
    played_actions: tuple[int, ...]
    observer_seat: int
    acting_seat: int
    acting_roster_player: int
    player_names_by_seat: tuple[str, ...]
    physical_turn_order: tuple[str, ...]
    roster_player_by_seat: tuple[int, ...]
    players: tuple[dict[str, Any], ...]
    authority_hands: tuple[dict[str, Any], ...]
    game_state_rows: tuple[str, ...]
    beliefs: tuple[dict[str, Any], ...]
    actions: tuple[dict[str, Any], ...]
    hsm_state_bytes: int
    existing_capacity_overflow: bool
    legal_action_count: int
    hsm_call_count: int
    timings: dict[str, float]


@dataclass(frozen=True)
class RolloutReport:
    """Host result of synchronized Selected Rollout Timing."""

    num_players: int
    num_games: int
    hsm_enabled: bool
    game_seeds: tuple[int, ...]
    timed_turns: tuple[dict[str, Any], ...]
    games: tuple[dict[str, Any], ...]
    follow_count: int
    violation_count: int
    capacity_overflow_count: int
    hsm_call_count: int
    hsm_state_bytes_per_game: int
    initialization_seconds: float
    compilation_seconds: float


def structured_boundary(report: BoundaryReport) -> dict[str, Any]:
    """Return the versioned replacement JSON schema."""

    return {
        "schema": "hsm-profiler-boundary-v3",
        "workload": "boundary_inspection",
        "result": asdict(report),
    }


def structured_rollout(report: RolloutReport) -> dict[str, Any]:
    """Return the versioned selected-rollout JSON schema."""

    return {
        "schema": "hsm-profiler-selected-rollout-v2",
        "workload": "selected_rollout_timing",
        "result": asdict(report),
    }
