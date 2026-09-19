# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Build consistent hands and decks for shared conditional finesse scenarios."""

import jax
import jax.numpy as jnp
from rl.conventions import h_group
from rl.conventions.h_group import game_topology
from tests.src.rl.conventions.h_group import semantic_test_fixtures


def complete_deck(authority, hands):
    """Fill undrawn cards consistently with explicitly arranged full hands.

    Args:
        authority: Initial authority boundary with the arranged hands.
        hands: Complete seat-to-identity mapping for those initial hands.

    Returns:
        Authority whose undrawn deck respects standard physical copy counts.
    """
    # Remove the dealt cards before choosing any card that a later turn draws.
    remaining = [
        identity
        for identity in range(25)
        for _ in range((3, 2, 2, 2, 1)[identity % 5])
    ]
    for hand in hands.values():
        for identity in hand:
            remaining.remove(identity)
    deck = jax.nn.one_hot(jnp.asarray(remaining), 25).reshape(-1, 5, 5)
    dealt = sum(map(len, hands.values()))
    return authority.replace(deck=authority.deck.at[0, dealt:].set(deck))


def three_responder_boundary(
    *, bob_has_red: bool = True
) -> tuple[h_group.HSM, object, object]:
    """Arrange three response positions before Emily's R2.

    Args:
        bob_has_red: Whether Bob joins Cathy and Donald as an R1 supplier.

    Returns:
        The HSM, authority boundary, and initialized convention state.
    """
    # Cathy and Donald can connect; Bob may instead hold an unrelated Y1.
    hands = {
        0: (6, 11, 16, 21),
        1: (7, 12, 17, 0 if bob_has_red else 5),
        2: (8, 13, 18, 0),
        3: (9, 14, 19, 0),
        4: (1, 22, 23, 24),
    }
    authority = semantic_test_fixtures.authority_boundary(
        5, hands, fireworks=(0, 0, 0, 0, 0)
    )

    # Complete a physical deck so real draws respect the standard copy counts.
    authority = complete_deck(authority, hands)
    machine = h_group.HSM(game_topology.Topology.standard(5))
    return machine, authority, machine.initialize(authority)
