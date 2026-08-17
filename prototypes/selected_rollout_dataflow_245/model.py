"""Pure state model for the throwaway Selected Rollout Timing prototype.

Question: does one fixed-width batch model make the required ordering visible
and coherent when games have different history lengths? In particular, the
prototype checks that inactive lanes borrow safe inputs only for fixed-width
work, callback-returned values form the dependency chain, terminal actions are
advanced exactly once, and completed lanes remain frozen.

This is a planning artifact, not production rollout code. It deliberately uses
plain Python values instead of JAX arrays.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum


class Phase(str, Enum):
    """One visible phase of a concurrent Timed Turn."""

    READY = "ready"
    START_CALLBACK = "start callback"
    HSM = "selected-action HSM"
    STOP_CALLBACK = "stop callback"
    ADVANCE = "authority + CanonicalReplay advance"
    COMPLETE = "complete"


@dataclass(frozen=True)
class Lane:
    """Observable state for one fixed batch lane."""

    game_seed: int
    actions: tuple[int, ...]
    cursor: int = 0
    authority_turn: int = 0
    replay_boundary: int = 0
    active: bool = True
    terminal: bool = False
    safe_action: int | None = None
    borrowed_from_seed: int | None = None
    follow: bool = False
    violation: bool = False


@dataclass(frozen=True)
class RolloutState:
    """Fixed-width concurrent rollout state."""

    hsm_enabled: bool
    turn: int
    phase: Phase
    lanes: tuple[Lane, ...]
    event: str


def initial_state(hsm_enabled: bool = True) -> RolloutState:
    """Build a heterogeneous three-game sample batch."""

    return RolloutState(
        hsm_enabled=hsm_enabled,
        turn=0,
        phase=Phase.READY,
        lanes=(
            Lane(game_seed=0, actions=(7, 12, 4, 31)),
            Lane(game_seed=1, actions=(9, 6)),
            Lane(game_seed=2, actions=(11, 28, 3)),
        ),
        event="Ready to begin one compiled fixed-width rollout.",
    )


def toggle_hsm(state: RolloutState) -> RolloutState:
    """Select the other static executable before the rollout starts."""

    if state.turn != 0 or state.phase is not Phase.READY:
        return replace(
            state,
            event="HSM on/off is static; reset before choosing another executable.",
        )
    enabled = not state.hsm_enabled
    return replace(
        state,
        hsm_enabled=enabled,
        event=f"Selected the statically compiled HSM-{'on' if enabled else 'off'} path.",
    )


def advance_phase(state: RolloutState) -> RolloutState:
    """Advance the model by one visible dependency phase."""

    if state.phase is Phase.COMPLETE:
        return replace(state, event="All lanes are terminal; reset to run again.")
    if state.phase is Phase.READY:
        return _start_callback(state)
    if state.phase is Phase.START_CALLBACK:
        return _evaluate_hsm(state)
    if state.phase is Phase.HSM:
        return _stop_callback(state)
    if state.phase is Phase.STOP_CALLBACK:
        return replace(
            state,
            phase=Phase.ADVANCE,
            event="Stop-returned actions now permit authority/archive advancement.",
        )
    return _advance_transitions(state)


def _start_callback(state: RolloutState) -> RolloutState:
    active = tuple(lane for lane in state.lanes if lane.active)
    if not active:
        return replace(state, phase=Phase.COMPLETE, event="All lanes are terminal.")

    representative = active[0]
    representative_action = representative.actions[representative.cursor]
    lanes = []
    for lane in state.lanes:
        if lane.active:
            action = lane.actions[lane.cursor]
            lanes.append(
                replace(lane, safe_action=action, borrowed_from_seed=None)
            )
        else:
            # Fixed-width device work still needs a structurally valid input.
            lanes.append(
                replace(
                    lane,
                    safe_action=representative_action,
                    borrowed_from_seed=representative.game_seed,
                )
            )
    return replace(
        state,
        phase=Phase.START_CALLBACK,
        lanes=tuple(lanes),
        event=(
            f"Turn {state.turn}: start callback returned one safe action per lane; "
            "its timestamp is now authoritative."
        ),
    )


def _evaluate_hsm(state: RolloutState) -> RolloutState:
    lanes = []
    for lane in state.lanes:
        assert lane.safe_action is not None
        if state.hsm_enabled:
            # Deterministic stand-in that makes the returned dependency visible.
            follow = lane.safe_action % 2 == 0
            violation = lane.safe_action % 5 == 0
        else:
            follow = False
            violation = False
        lanes.append(replace(lane, follow=follow, violation=violation))
    label = "exact selected-action HSM" if state.hsm_enabled else "static false/false replacement"
    return replace(
        state,
        phase=Phase.HSM,
        lanes=tuple(lanes),
        event=f"The fixed-width batch ran the {label}; inactive results will be discarded.",
    )


def _stop_callback(state: RolloutState) -> RolloutState:
    return replace(
        state,
        phase=Phase.STOP_CALLBACK,
        event=(
            "Stop callback consumed and returned action + Follow/Violation; it "
            "recorded the duration before any completion event."
        ),
    )


def _advance_transitions(state: RolloutState) -> RolloutState:
    lanes = []
    completed = []
    for lane in state.lanes:
        if not lane.active:
            lanes.append(replace(lane, safe_action=None, borrowed_from_seed=None))
            continue

        cursor = lane.cursor + 1
        terminal = cursor == len(lane.actions)
        lanes.append(
            replace(
                lane,
                cursor=cursor,
                authority_turn=lane.authority_turn + 1,
                replay_boundary=lane.replay_boundary + 1,
                active=not terminal,
                terminal=terminal,
                safe_action=None,
                borrowed_from_seed=None,
            )
        )
        if terminal:
            completed.append(str(lane.game_seed))

    next_turn = state.turn + 1
    all_terminal = all(lane.terminal for lane in lanes)
    event = "Advanced every active lane exactly once."
    if completed:
        event += f" Game Seed(s) {', '.join(completed)} froze after their terminal action."
    if all_terminal:
        event += " Final synchronization may now begin."
    return replace(
        state,
        turn=next_turn,
        phase=Phase.COMPLETE if all_terminal else Phase.READY,
        lanes=tuple(lanes),
        event=event,
    )
