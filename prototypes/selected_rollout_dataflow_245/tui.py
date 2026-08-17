"""Interactive shell for the throwaway Selected Rollout Timing prototype."""

from __future__ import annotations

from prototypes.selected_rollout_dataflow_245.model import (
    Phase,
    RolloutState,
    advance_phase,
    initial_state,
    toggle_hsm,
)

BOLD = "\x1b[1m"
DIM = "\x1b[2m"
RESET = "\x1b[0m"
CLEAR = "\x1b[2J\x1b[H"


def _render(state: RolloutState) -> None:
    print(CLEAR, end="")
    print(f"{BOLD}Selected Rollout Timing dataflow — throwaway prototype{RESET}")
    print(f"{DIM}One fixed-width compiled batch; press n to expose each dependency.{RESET}\n")
    print(f"{BOLD}Executable:{RESET} HSM-{'on' if state.hsm_enabled else 'off'} (static)")
    print(f"{BOLD}Concurrent turn:{RESET} {state.turn}")
    print(f"{BOLD}Phase:{RESET} {state.phase.value}")
    print(f"{BOLD}Latest event:{RESET} {state.event}\n")

    print(
        f"{BOLD}seed  active terminal cursor authority replay  safe input  HSM result{RESET}"
    )
    for lane in state.lanes:
        safe = "—" if lane.safe_action is None else str(lane.safe_action)
        if lane.borrowed_from_seed is not None:
            safe += f" (borrowed from {lane.borrowed_from_seed})"
        result = "—"
        if state.phase in {Phase.HSM, Phase.STOP_CALLBACK, Phase.ADVANCE}:
            result = f"follow={lane.follow} violation={lane.violation}"
            if not lane.active:
                result += " (discarded)"
        print(
            f"{lane.game_seed:>4}  {str(lane.active):>6} {str(lane.terminal):>8} "
            f"{lane.cursor:>3}/{len(lane.actions):<3} {lane.authority_turn:>9} "
            f"{lane.replay_boundary:>6}  {safe:<20} {result}"
        )

    print(
        f"\n{BOLD}[n]{RESET} next phase  {BOLD}[h]{RESET} toggle static HSM path  "
        f"{BOLD}[r]{RESET} reset  {BOLD}[q]{RESET} quit"
    )


def main() -> None:
    """Run the interactive prototype."""

    state = initial_state()
    while True:
        _render(state)
        choice = input("> ").strip().lower()
        if choice == "q":
            return
        if choice == "n":
            state = advance_phase(state)
        elif choice == "h":
            state = toggle_hsm(state)
        elif choice == "r":
            state = initial_state(hsm_enabled=state.hsm_enabled)
        else:
            state = RolloutState(
                hsm_enabled=state.hsm_enabled,
                turn=state.turn,
                phase=state.phase,
                lanes=state.lanes,
                event="Unknown key; choose n, h, r, or q.",
            )


if __name__ == "__main__":
    main()
