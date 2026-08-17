"""PROTOTYPE — pure state model for retained profiler progress rows.

This throwaway model answers one question: can the profiler retain every setup
phase and Timed Turn as its own row, animate only the active row from the
supervisor clock, then replace that estimate with the exact worker duration
before advancing to the next row and ultimately the terminal report?
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

RowKind = Literal["phase", "turn"]
TimelineStatus = Literal["running", "ready_for_report", "failed"]


@dataclass(frozen=True)
class RowSpec:
    """One planned progress row."""

    key: str
    label: str
    kind: RowKind


@dataclass(frozen=True)
class CompletedRow:
    """One immutable row settled with a worker-authoritative duration."""

    spec: RowSpec
    authoritative_duration_ns: int


@dataclass(frozen=True)
class TimelineState:
    """Complete pure state of the progress-timeline prototype."""

    setup_lines: tuple[str, ...]
    plan: tuple[RowSpec, ...]
    completed: tuple[CompletedRow, ...]
    active: RowSpec | None
    active_started_ns: int | None
    supervisor_now_ns: int
    status: TimelineStatus


def create_timeline(*, num_games: int = 3, hsm_enabled: bool = True) -> TimelineState:
    """Create a sample timeline with profiler phases followed by Timed Turns."""

    if num_games < 1:
        raise ValueError("num_games must be positive")
    phases = (
        RowSpec("phase:startup", "Starting the game", "phase"),
        RowSpec("phase:preparation", "Preparing the game state", "phase"),
        RowSpec(
            "phase:lowering",
            "Preparing executable game logic",
            "phase",
        ),
        RowSpec("phase:compilation", "Compiling the game logic", "phase"),
    )
    turns = tuple(
        RowSpec(f"turn:{turn}", f"Turn {turn}", "turn") for turn in range(num_games)
    )
    plan = phases + turns
    return TimelineState(
        setup_lines=(
            "Workload: Selected Rollout Timing",
            f"Games: {num_games}",
            f"Game Seeds: 0..{num_games - 1}",
            f"HSM: {'enabled' if hsm_enabled else 'disabled'}",
        ),
        plan=plan,
        completed=(),
        active=plan[0],
        active_started_ns=0,
        supervisor_now_ns=0,
        status="running",
    )


def tick(state: TimelineState, *, delta_ns: int = 160_000_000) -> TimelineState:
    """Advance only the supervisor-owned visual clock."""

    if delta_ns < 0 or isinstance(delta_ns, bool):
        raise ValueError("delta_ns must be a nonnegative integer")
    if state.status != "running" or state.active is None:
        return state
    return replace(
        state,
        supervisor_now_ns=state.supervisor_now_ns + delta_ns,
    )


def complete_active(
    state: TimelineState,
    *,
    authoritative_duration_ns: int,
) -> TimelineState:
    """Freeze the active row exactly, then start its planned successor."""

    if isinstance(authoritative_duration_ns, bool) or authoritative_duration_ns < 0:
        raise ValueError("authoritative_duration_ns must be nonnegative")
    if state.status != "running" or state.active is None:
        raise ValueError("no running row can be completed")
    completed = state.completed + (
        CompletedRow(state.active, authoritative_duration_ns),
    )
    if len(completed) == len(state.plan):
        return replace(
            state,
            completed=completed,
            active=None,
            active_started_ns=None,
            status="ready_for_report",
        )
    return replace(
        state,
        completed=completed,
        active=state.plan[len(completed)],
        active_started_ns=state.supervisor_now_ns,
    )


def fail_active(state: TimelineState) -> TimelineState:
    """Stop without inventing an exact duration for an interrupted row."""

    if state.status != "running":
        return state
    return replace(state, active_started_ns=None, status="failed")


def visual_elapsed_ns(state: TimelineState) -> int:
    """Return the active row's non-authoritative supervisor estimate."""

    if state.active_started_ns is None:
        return 0
    return max(0, state.supervisor_now_ns - state.active_started_ns)
