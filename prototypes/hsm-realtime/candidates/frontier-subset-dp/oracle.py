"""Independent scalar matching and brute-force oracles for the subset DP."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Sequence

from frontier_dp import IDENTITY_MASK, NUM_IDENTITIES, STANDARD_COPY_COUNTS


@dataclass(frozen=True)
class OracleResult:
    """Host-oracle result using ordinary Python values."""

    valid_input: bool
    satisfiable: bool
    supported_domains: tuple[int, ...]


def _valid_compact(
    domains: Sequence[int], frontier_count: int, residual: Sequence[int]
) -> bool:
    """Apply the same structural compact-input contract as the JAX kernel."""

    width = len(domains)
    if len(residual) != NUM_IDENTITIES or not 0 <= frontier_count <= width:
        return False
    if any(value < 0 or value > limit for value, limit in zip(residual, STANDARD_COPY_COUNTS)):
        return False
    if any(value < 0 or value & ~IDENTITY_MASK for value in domains):
        return False
    return all(value == 0 for value in domains[frontier_count:])


def _matching_feasible(
    domains: Sequence[int],
    frontier_count: int,
    residual: Sequence[int],
    forced: tuple[int, int] | None = None,
) -> bool:
    """Decide capacity feasibility by augmenting over labeled copy slots."""

    remaining = list(residual)
    cards = list(range(frontier_count))
    if any(domains[card] == 0 for card in cards):
        return False
    if forced is not None:
        forced_card, identity = forced
        if not domains[forced_card] & (1 << identity) or remaining[identity] == 0:
            return False
        remaining[identity] -= 1
        cards.remove(forced_card)
    slots = [identity for identity, count in enumerate(remaining) for _ in range(count)]
    cards.sort(key=lambda card: (domains[card].bit_count(), card))
    matched_card = [-1] * len(slots)

    def augment(card: int, seen: list[bool]) -> bool:
        for slot, identity in enumerate(slots):
            if seen[slot] or not domains[card] & (1 << identity):
                continue
            seen[slot] = True
            if matched_card[slot] < 0 or augment(matched_card[slot], seen):
                matched_card[slot] = card
                return True
        return False

    return all(augment(card, [False] * len(slots)) for card in cards)


def matching_oracle(
    domains: Sequence[int], frontier_count: int, residual: Sequence[int]
) -> OracleResult:
    """Return exact identity support by forcing each eligible matching edge."""

    values = tuple(int(value) for value in domains)
    capacities = tuple(int(value) for value in residual)
    if not _valid_compact(values, int(frontier_count), capacities):
        return OracleResult(False, False, (0,) * len(values))
    satisfiable = _matching_feasible(values, frontier_count, capacities)
    supported = [0] * len(values)
    if satisfiable:
        for card in range(frontier_count):
            for identity in range(NUM_IDENTITIES):
                if _matching_feasible(
                    values, frontier_count, capacities, (card, identity)
                ):
                    supported[card] |= 1 << identity
    return OracleResult(True, satisfiable, tuple(supported))


def brute_force_oracle(
    domains: Sequence[int], frontier_count: int, residual: Sequence[int]
) -> OracleResult:
    """Enumerate assignments; intended only for exhaustive reduced tests."""

    values = tuple(int(value) for value in domains)
    capacities = tuple(int(value) for value in residual)
    if not _valid_compact(values, int(frontier_count), capacities):
        return OracleResult(False, False, (0,) * len(values))
    choices = [
        tuple(identity for identity in range(NUM_IDENTITIES) if values[card] & (1 << identity))
        for card in range(frontier_count)
    ]
    supported = [0] * len(values)
    satisfiable = False
    for assignment in product(*choices):
        counts = [0] * NUM_IDENTITIES
        for identity in assignment:
            counts[identity] += 1
        if any(count > limit for count, limit in zip(counts, capacities)):
            continue
        satisfiable = True
        for card, identity in enumerate(assignment):
            supported[card] |= 1 << identity
    return OracleResult(True, satisfiable, tuple(supported))

