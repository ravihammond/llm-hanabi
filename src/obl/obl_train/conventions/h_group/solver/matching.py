"""Enforce exact physical-copy feasibility for Candidate Identity Masks.

The bounded augmenting-path matcher assigns each represented card to a distinct
standard-deck copy. It narrows unsupported identities while preserving every
complete assignment and executes entirely through fixed-shape JAX control flow.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct
from jax import lax

from ..replay.limits import MAX_CARDS, NUM_IDENTITIES, STANDARD_IDENTITY_COPY_COUNTS

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_COPY_SLOT_IDENTITIES = jnp.asarray(
    [
        identity
        for identity, count in enumerate(STANDARD_IDENTITY_COPY_COUNTS)
        for _ in range(count)
    ],
    dtype=jnp.int8,
)


@struct.dataclass
class FrameSolution:
    """Exact feasible identity edges for one physical Knowledge Frame."""

    satisfiable: jnp.ndarray
    card_valid: jnp.ndarray
    identity_domains: jnp.ndarray
    matching_requests: jnp.ndarray
    complete_matching_traversals: jnp.ndarray
    exact_reused_results: jnp.ndarray
    supported_edges: jnp.ndarray
    avoided_duplicate_work: jnp.ndarray


def _augment_matching(
    compatible: jnp.ndarray,
    match_slot_card: jnp.ndarray,
    start_card: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Find and apply one augmenting path without recursion."""

    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)
    # Breadth-first state records the alternating path in reverse: each newly
    # reached slot remembers its source card, and each displaced card remembers
    # the occupied slot through which it was reached.
    frontier = card_axis == start_card
    seen_cards = frontier
    seen_slots = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
    parent_slot = jnp.full((MAX_CARDS,), -1, dtype=jnp.int32)
    slot_from_card = jnp.full((MAX_CARDS,), -1, dtype=jnp.int32)
    found_slot = jnp.asarray(-1, dtype=jnp.int32)

    def expand(_, state):
        """Expand one breadth-first layer of the alternating path search."""

        (
            current_frontier,
            current_seen_cards,
            current_seen_slots,
            current_parent_slot,
            current_slot_from_card,
            current_found_slot,
        ) = state
        active = (current_found_slot < 0) & jnp.any(current_frontier)
        edges = current_frontier[:, None] & compatible & ~current_seen_slots[None, :]
        new_slots = jnp.any(edges, axis=0) & active
        from_cards = jnp.argmax(edges, axis=0).astype(jnp.int32)
        current_slot_from_card = jnp.where(
            new_slots, from_cards, current_slot_from_card
        )
        free_slots = new_slots & (match_slot_card < 0)
        has_free = jnp.any(free_slots)
        first_free = jnp.argmax(free_slots).astype(jnp.int32)
        current_found_slot = jnp.where(
            (current_found_slot < 0) & has_free,
            first_free,
            current_found_slot,
        )

        occupied_edges = new_slots[:, None] & (
            match_slot_card[:, None] == card_axis[None, :]
        )
        discovered_cards = jnp.any(occupied_edges, axis=0) & ~current_seen_cards
        discovered_parent = jnp.argmax(occupied_edges, axis=0).astype(jnp.int32)
        current_parent_slot = jnp.where(
            discovered_cards, discovered_parent, current_parent_slot
        )
        next_frontier = discovered_cards & ~has_free
        return (
            next_frontier,
            current_seen_cards | discovered_cards,
            current_seen_slots | new_slots,
            current_parent_slot,
            current_slot_from_card,
            current_found_slot,
        )

    (
        _,
        _,
        _,
        parent_slot,
        slot_from_card,
        found_slot,
    ) = lax.fori_loop(
        0,
        MAX_CARDS,
        expand,
        (
            frontier,
            seen_cards,
            seen_slots,
            parent_slot,
            slot_from_card,
            found_slot,
        ),
    )

    def flip(_, state):
        """Flip one reverse-link edge while walking back from the free slot."""

        # Walk those reverse links from the free slot and flip every alternating
        # edge. MAX_CARDS bounds the path length and keeps control flow static.
        matching, slot = state
        active = slot >= 0
        safe_slot = jnp.maximum(slot, 0)
        card = slot_from_card[safe_slot]
        safe_card = jnp.maximum(card, 0)
        previous_slot = parent_slot[safe_card]
        matching = lax.cond(
            active,
            lambda value: value.at[safe_slot].set(card),
            lambda value: value,
            matching,
        )
        return matching, jnp.where(active, previous_slot, slot)

    match_slot_card, _ = lax.fori_loop(
        0, MAX_CARDS, flip, (match_slot_card, found_slot)
    )
    return match_slot_card, found_slot >= 0


def _complete_copy_assignment(
    identity_domains: jnp.ndarray,
    card_valid: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Build one complete card-to-copy-slot matching when one exists.

    Args:
        identity_domains: Candidate Identity Mask for every Stable Card row.
        card_valid: Stable Cards that must be assigned to standard-deck copies.

    Returns:
        A tuple containing the slot-to-card matching with ``-1`` for free copy
        slots, whether every valid card was matched, and the card-by-slot
        compatibility matrix.
    """

    slot_bits = jnp.left_shift(
        jnp.asarray(1, dtype=jnp.uint32),
        _COPY_SLOT_IDENTITIES.astype(jnp.uint32),
    )
    compatible = (identity_domains[:, None] & slot_bits[None, :]) != 0
    matching = jnp.full((MAX_CARDS,), -1, dtype=jnp.int32)
    satisfiable = jnp.asarray(True, dtype=jnp.bool_)

    def match_card(card, state):
        """Augment the matching for one valid card while preserving failure."""

        current_matching, current_satisfiable = state

        def augment(value):
            """Apply one augmenting path and combine its feasibility result."""

            next_matching, found = _augment_matching(compatible, value[0], card)
            return next_matching, value[1] & found

        return lax.cond(card_valid[card], augment, lambda value: value, state)

    matching, satisfiable = lax.fori_loop(
        0, MAX_CARDS, match_card, (matching, satisfiable)
    )
    return matching, satisfiable, compatible


def has_complete_copy_assignment(
    identity_domains: jnp.ndarray,
    card_valid: jnp.ndarray,
) -> jnp.ndarray:
    """Return whether all valid cards fit standard deck multiplicities."""

    _, satisfiable, _ = _complete_copy_assignment(identity_domains, card_valid)
    return satisfiable


def enforce_copy_feasibility(
    identity_domains: jnp.ndarray,
    card_valid: jnp.ndarray,
) -> FrameSolution:
    """Enforce generalized arc consistency for standard Hanabi copies.

    One complete matching witnesses satisfiability. Fixed-shape alternating
    reachability then derives every edge that can participate in any complete
    matching, sharing the witness instead of rebuilding a matching per edge.
    This detects copy exhaustion, multiplicity conflicts, and Hall sets without
    relying on scalar counts.

    Args:
        identity_domains: Candidate Identity Mask for every Stable Card row.
        card_valid: Stable Cards participating in the selected frame.

    Returns:
        Frame feasibility and exactly supported card--Identity edges.
    """

    matching, base_satisfiable, compatible = _complete_copy_assignment(
        identity_domains, card_valid
    )
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)
    safe_matched_cards = jnp.maximum(matching, 0)
    # Rows and columns are copy slots. An edge i -> j means the card currently
    # occupying slot i can move to slot j during an alternating-path repair.
    alternating_edges = (matching[:, None] >= 0) & compatible[safe_matched_cards]
    reachability = alternating_edges | jnp.eye(MAX_CARDS, dtype=jnp.bool_)

    def close_reachability(pivot, reachable):
        """Add every slot path passing through one Floyd-Warshall pivot."""

        return reachable | (reachable[:, pivot, None] & reachable[pivot, None, :])

    reachability = lax.fori_loop(
        0,
        MAX_CARDS,
        close_reachability,
        reachability,
    )
    free_slots = matching < 0
    reaches_free_slot = jnp.any(reachability & free_slots[None, :], axis=1)
    # A forced card-to-slot edge can also release that card's currently matched
    # slot. Indexing the closure by [candidate slot, released slot] detects the
    # alternating cycle that repairs the displaced assignment.
    matched_card_slot = jnp.argmax(
        matching[:, None] == card_axis[None, :],
        axis=0,
    ).astype(jnp.int32)
    reaches_released_slot = jax.vmap(
        lambda card: reachability[:, matched_card_slot[card]]
    )(card_axis)
    supported_slots = (
        compatible
        & (free_slots[None, :] | reaches_free_slot[None, :] | reaches_released_slot)
        & card_valid[:, None]
        & base_satisfiable
    )
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int8)
    supported = jnp.any(
        supported_slots[:, None, :]
        & (_COPY_SLOT_IDENTITIES[None, None, :] == identity_axis[None, :, None]),
        axis=2,
    )
    identity_bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    )
    filtered = jnp.bitwise_or.reduce(
        jnp.where(supported, identity_bits[None, :], jnp.uint32(0)), axis=1
    )
    filtered = jnp.where(card_valid & base_satisfiable, filtered, jnp.uint32(0))
    eligible = card_valid[:, None] & (
        (identity_domains[:, None] & identity_bits[None, :]) != 0
    )
    eligible_edge_count = jnp.sum(eligible, dtype=jnp.int32)
    return FrameSolution(
        satisfiable=base_satisfiable,
        card_valid=card_valid,
        identity_domains=filtered,
        matching_requests=jnp.int32(1) + eligible_edge_count,
        complete_matching_traversals=jnp.asarray(1, dtype=jnp.int32),
        exact_reused_results=eligible_edge_count,
        supported_edges=jnp.sum(supported, dtype=jnp.int32),
        avoided_duplicate_work=eligible_edge_count,
    )
