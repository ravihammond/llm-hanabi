"""Calculate response opportunities from existing original connection stages."""

from typing import NamedTuple

import jax
import jax.numpy as jnp


class BlindWindow(NamedTuple):
    """Keep original card positions and their forward response eligibility."""

    positions: jax.Array
    eligible: jax.Array


def turns_to_receiver(owner, receiver, players):
    """Count clockwise turns after a prerequisite owner has acted.

    Args:
        owner: Scalar or array of seats supplying the preceding rank.
        receiver: Seat holding the focused card.
        players: Number of physical seats.

    Returns:
        Positive distances, including a full rotation for the receiver itself.
    """
    # The prerequisite spends its owner's turn, including a receiver's turn.
    return (receiver - owner - 1) % players + 1


def blind_window(facts, supplier, cutoff):
    """Keep blind responses after every anchor and before the receiver.

    Args:
        facts: Existing observer-safe permissions and physical card positions.
        supplier: Already selected ordinary supplier and competing owners.
        cutoff: Shortest receiver distance from the recorded prerequisite owners.

    Returns:
        Original positions and eligibility within the common forward window.
    """
    # Each available player offers only their newest original unmarked card.
    players = facts.required.size
    hand = facts.cards.size // players
    seats = jnp.arange(players)
    unmarked = ~facts.gotten.reshape((players, hand))
    unmarked &= facts.cards.reshape((players, hand)) >= 0
    slot = jnp.max(jnp.where(unmarked, jnp.arange(hand), -1), axis=-1)
    positions = seats * hand + jnp.maximum(slot, 0)
    available = (slot >= 0) & ~supplier.possible_owners
    available &= (seats != facts.giver) & (seats != facts.target)
    # Only a protected original can tie up its owner's next blind response.
    waiting = facts.gotten & (facts.roles[:, 2] != 0)
    available &= ~jnp.any(waiting.reshape((players, hand)), axis=-1)
    # The closest recorded anchor leaves the shortest response opportunity.
    # Equality excludes an anchor owner's next turn, after the receiver acts.
    eligible = available & (turns_to_receiver(seats, facts.target, players) < cutoff)
    return BlindWindow(positions, eligible)
