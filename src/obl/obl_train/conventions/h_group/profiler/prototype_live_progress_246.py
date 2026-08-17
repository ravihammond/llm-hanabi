"""PROTOTYPE — interactive retained timeline for Wayfinder ticket 246.

Run with ``uv run prototype-hsm-profiler-live-progress-246``. The prototype
lets a reader advance the supervisor animation clock and then finish each row
with a deliberately different worker-authoritative duration. The replacement
and retention behavior is visible before any production implementation exists.
"""

from __future__ import annotations

from dataclasses import dataclass

from .prototype_live_progress_246_model import (
    TimelineState,
    complete_active,
    create_timeline,
    fail_active,
    tick,
    visual_elapsed_ns,
)

_BOLD = "\x1b[1m"
_DIM = "\x1b[2m"
_GREEN = "\x1b[32m"
_BLUE = "\x1b[34m"
_RED = "\x1b[31m"
_RESET = "\x1b[0m"
_CLEAR = "\033[2J\033[H"
_DEFAULT_EXACT_SECONDS = (0.420, 0.890, 1.730, 2.480, 1.340, 2.170, 0.860)


@dataclass
class Session:
    """Mutable shell state around the pure timeline model."""

    timeline: TimelineState


def _seconds(nanoseconds: int) -> str:
    return f"{nanoseconds / 1_000_000_000:.3f} s"


def _render(session: Session) -> None:
    state = session.timeline
    print(_CLEAR, end="")
    print(f"{_BOLD}Hanabi Convention Profiler — PROTOTYPE{_RESET}")
    print()
    print(f"{_BOLD}Setup{_RESET}")
    for line in state.setup_lines:
        print(f"  {line}")
    print()
    print(f"{_BOLD}Progress{_RESET}")
    for row in state.completed:
        print(
            f"  {_GREEN}OK{_RESET} "
            f"{row.spec.label:<38} "
            f"{_seconds(row.authoritative_duration_ns):>10}"
        )
    if state.active is not None:
        indicator = (
            f"{_RED}!!{_RESET}" if state.status == "failed" else f"{_BLUE}..{_RESET}"
        )
        elapsed = visual_elapsed_ns(state)
        suffix = " interrupted" if state.status == "failed" else " supervisor estimate"
        print(
            f"  {indicator} {state.active.label:<38} "
            f"{_seconds(elapsed):>10}{_DIM}{suffix}{_RESET}"
        )

    if state.status == "ready_for_report":
        print()
        print(f"{_BOLD}Final profiler report{_RESET}")
        print(
            f"  {_DIM}[The terminal report designed by the next Wayfinder ticket goes here.]{_RESET}"
        )

    print()
    active = state.active.label if state.active else "none"
    print(
        f"{_DIM}State: {state.status}; active: {active}; frozen rows: {len(state.completed)}{_RESET}"
    )
    print()
    print(
        f"{_BOLD}[t]{_RESET} tick 0.16 s   "
        f"{_BOLD}[f]{_RESET} finish with sample exact time   "
        f"{_BOLD}[e]{_RESET} enter exact time"
    )
    print(
        f"{_BOLD}[x]{_RESET} fail current row   "
        f"{_BOLD}[r]{_RESET} reset   "
        f"{_BOLD}[q]{_RESET} quit"
    )


def _sample_exact_nanoseconds(state: TimelineState) -> int:
    index = len(state.completed)
    seconds = _DEFAULT_EXACT_SECONDS[index % len(_DEFAULT_EXACT_SECONDS)]
    return int(seconds * 1_000_000_000)


def main() -> None:
    """Drive the throwaway state model one reader action at a time."""

    session = Session(create_timeline())
    while True:
        _render(session)
        command = input("\nAction: ").strip().lower()
        if command == "q":
            return
        if command == "r":
            session.timeline = create_timeline()
        elif command == "t":
            session.timeline = tick(session.timeline)
        elif command == "f" and session.timeline.status == "running":
            session.timeline = complete_active(
                session.timeline,
                authoritative_duration_ns=_sample_exact_nanoseconds(session.timeline),
            )
        elif command == "e" and session.timeline.status == "running":
            try:
                seconds = float(input("Exact worker duration in seconds: "))
                session.timeline = complete_active(
                    session.timeline,
                    authoritative_duration_ns=int(seconds * 1_000_000_000),
                )
            except (ValueError, OverflowError):
                input("Invalid duration. Press Enter to continue.")
        elif command == "x":
            session.timeline = fail_active(session.timeline)


if __name__ == "__main__":
    main()
