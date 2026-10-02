# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Store completed profiler reports and their JSON format versions.

Store one game inspection in BoundaryReport and saved-game timing and final
scores in RolloutReport. Use structured_boundary or structured_rollout to
copy a report into a dictionary with its format version and task name.
"""

from __future__ import annotations

import dataclasses
from typing import Any


@dataclasses.dataclass(frozen=True)
class BoundaryReport:
    """Store the game facts, HSM decisions, and timings from one inspection.

    Store ordinary Python values for the game after its given action
    history. The dataclass prevents field reassignment, but dictionaries
    inside it can still change; structured_boundary copies those nested
    values before publication.

    Attributes:
        run_seed: Reproducible run anchor before adding Game Index.
        game_index: Nonnegative offset selecting a game within the run.
        game_seed: Game Seed identifying the Seeded Initial Layout.
        replay_boundary: Number of real actions preceding this inspection.
        num_players: Number of physical seats in the compiled game layout.
        hand_size: Maximum cards per hand in this game layout.
        action_count: Full action ID width, including NOOP.
        turn: Authority turn index at the inspected boundary.
        played_actions: Complete real action prefix leading to the boundary.
        observer_seat: Seat ID whose knowledge supplies the displayed
            beliefs.
        acting_seat: Seat ID of the player choosing the next action.
        acting_roster_player: Corresponding stable roster player coordinate.
        player_names_by_seat: Display names indexed by Seat ID.
        physical_turn_order: Display names in order from the reset starter.
        roster_player_by_seat: Roster coordinates indexed by Seat ID.
        players: Display names and both player coordinates for every seat.
        authority_hands: Host-only actual-card display for each hand.
        game_state_rows: Rendered public game facts and authority hand rows.
        beliefs: Grounded identities and current convention notes for each
            card.
        actions: Legal action rows with kept same-call explanation evidence.
        hsm_state_bytes: Persistent device state bytes for this one game.
        existing_capacity_overflow: Sticky overflow recorded before
            inspection.
        legal_action_count: Number of authority-legal catalogue entries.
        hsm_call_count: Number of catalogue classification calls in the
            report.
        timings: Profiling-stage durations in seconds.
        snapshot: Canonical semantic values before any presentation.
        performance: Optional host diagnostics excluded from canonical JSON.
    """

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
    snapshot: dict[str, Any]
    performance: dict[str, Any] | None = None


@dataclasses.dataclass(frozen=True)
class RolloutReport:
    """Store HSM timings and final scores from a batch of saved games.

    Store one measured HSM duration per shared turn and one completion row
    per game. These are Python values rather than device arrays, and the
    frozen dataclass prevents assigning replacement fields.

    Attributes:
        num_players: Player count shared by all synchronized lanes.
        num_games: Number of game lanes, including repeated corpus entries.
        hsm_enabled: Whether selected steps classify and advance HSM state.
        game_seeds: Reproducible Game Seed for each lane.
        timed_turns: Per-turn synchronized compiled HSM durations in
            seconds.
        games: Game Seeds, actual action counts, and terminal scores per
            lane.
        follow_count: Following selected actions across active game-turns.
        violation_count: Violating selected actions across active
            game-turns.
        capacity_overflow_count: Selected actions reporting Capacity
            Overflow.
        hsm_call_count: Number of compiled batch calls measured.
        hsm_state_bytes_per_game: Persistent device state bytes per game
            lane.
        initialization_seconds: Corpus loading and authority/HSM setup
            duration.
        compilation_seconds: Selected-step compilation duration.
        performance: Optional host diagnostics excluded from canonical JSON.
    """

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
    performance: dict[str, Any] | None = None


def structured_boundary(report: BoundaryReport) -> dict[str, Any]:
    """Copy a boundary report into its versioned JSON data format.

    Convert the dataclass and its nested values into a new dictionary. Add
    the boundary format version and task name so a reader knows how to
    interpret the report fields.

    Args:
        report: Completed boundary report containing JSON-ready values.

    Returns:
        A dictionary with schema hsm-profiler-boundary-v12, workload
        boundary_inspection, and a deep-copied result mapping suitable for
        JSON encoding.
    """
    # Publish a separate copy so consumers cannot mutate the inspected report.
    document = dataclasses.asdict(report)
    # Terminal rows are derived views, not a second serialized semantic format.
    for field in (
        "beliefs",
        "actions",
        "authority_hands",
        "game_state_rows",
        "performance",
    ):
        del document[field]
    return {
        "schema": "hsm-profiler-boundary-v12",
        "workload": "boundary_inspection",
        "result": document,
    }


def structured_rollout(report: RolloutReport) -> dict[str, Any]:
    """Copy a rollout report into its versioned JSON data format.

    Convert the dataclass and its nested values into a new dictionary. Add
    the rollout format version and task name so saved timing results can be
    read independently of their text report.

    Args:
        report: Completed rollout report containing JSON-ready values.

    Returns:
        A dictionary with schema hsm-profiler-selected-rollout-v2, workload
        selected_rollout_timing, and a deep-copied result mapping suitable
        for JSON encoding.
    """
    # Copy nested results so serialized timing data cannot mutate the report.
    document = dataclasses.asdict(report)
    del document["performance"]
    return {
        "schema": "hsm-profiler-selected-rollout-v2",
        "workload": "selected_rollout_timing",
        "result": document,
    }
