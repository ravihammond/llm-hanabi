"""Tiny terminal shell for probing the four-card exact DP by hand."""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp

from frontier_dp import NUM_IDENTITIES, STANDARD_COPY_COUNTS, solve_compact_4
from oracle import matching_oracle

BOLD = "\x1b[1m"
DIM = "\x1b[2m"
RESET = "\x1b[0m"


@dataclass
class DemoState:
    """Editable compact-frontier input shown by the inspection shell."""

    domains: list[int] = field(default_factory=lambda: [3, 3, 0, 0])
    frontier_count: int = 2
    residual: list[int] = field(default_factory=lambda: list(STANDARD_COPY_COUNTS))
    selected_card: int = 0
    message: str = "Ready."


def _identities(mask: int) -> str:
    """Render a packed identity mask without hiding empty domains."""

    values = [str(identity) for identity in range(NUM_IDENTITIES) if mask & (1 << identity)]
    return "{" + ",".join(values) + "}" if values else "EMPTY"


def _render(state: DemoState) -> None:
    """Clear and redraw the complete current input and exact outputs."""

    result = jax.device_get(
        solve_compact_4(
            jnp.asarray(state.domains, dtype=jnp.uint32),
            state.frontier_count,
            jnp.asarray(state.residual, dtype=jnp.int32),
        )
    )
    oracle = matching_oracle(state.domains, state.frontier_count, state.residual)
    print("\033[2J\033[H", end="")
    print(f"{BOLD}P1 frontier subset-DP inspector{RESET}")
    print(f"{DIM}Component-only physical feasibility; identities are 0..24.{RESET}\n")
    print(f"{BOLD}frontier_count:{RESET} {state.frontier_count}")
    print(f"{BOLD}selected_card:{RESET} {state.selected_card}")
    for card, domain in enumerate(state.domains):
        marker = ">" if card == state.selected_card else " "
        support = int(result.supported_domains[card])
        print(f"{marker} card {card}: input={_identities(domain):14s} support={_identities(support)}")
    nonstandard = [
        f"{identity}:{count}"
        for identity, count in enumerate(state.residual)
        if count != STANDARD_COPY_COUNTS[identity]
    ]
    print(f"{BOLD}residual overrides:{RESET} {' '.join(nonstandard) or 'none'}")
    print(f"{BOLD}valid_input:{RESET} {bool(result.valid_input)}")
    print(f"{BOLD}satisfiable:{RESET} {bool(result.satisfiable)}")
    agrees = (
        bool(result.valid_input),
        bool(result.satisfiable),
        tuple(int(value) for value in result.supported_domains),
    ) == (oracle.valid_input, oracle.satisfiable, oracle.supported_domains)
    print(f"{BOLD}scalar oracle agrees:{RESET} {agrees}")
    print(f"{DIM}{state.message}{RESET}\n")
    print(f"{BOLD}n{RESET} next card   {BOLD}t ID{RESET} toggle identity on selected card")
    print(f"{BOLD}r ID N{RESET} set residual   {BOLD}c N{RESET} set count   {BOLD}q{RESET} quit")


def _dispatch(state: DemoState, command: str) -> bool:
    """Apply one user command; return false only for quit."""

    parts = command.strip().split()
    if not parts:
        return True
    try:
        if parts[0] == "q":
            return False
        if parts[0] == "n":
            state.selected_card = (state.selected_card + 1) % 4
        elif parts[0] == "t" and len(parts) == 2:
            identity = int(parts[1])
            if not 0 <= identity < NUM_IDENTITIES:
                raise ValueError("identity must be 0..24")
            state.domains[state.selected_card] ^= 1 << identity
        elif parts[0] == "r" and len(parts) == 3:
            identity, count = int(parts[1]), int(parts[2])
            if not 0 <= identity < NUM_IDENTITIES:
                raise ValueError("identity must be 0..24")
            state.residual[identity] = count
        elif parts[0] == "c" and len(parts) == 2:
            state.frontier_count = int(parts[1])
        else:
            raise ValueError("unknown command")
        state.message = f"Applied: {command.strip()}"
    except ValueError as error:
        state.message = f"Rejected command: {error}"
    return True


def main() -> int:
    """Run the single-screen inspection loop until quit or end-of-input."""

    state = DemoState()
    while True:
        _render(state)
        try:
            command = input("> ")
        except EOFError:
            break
        if not _dispatch(state, command):
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

