# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Advance and reorder shared finesse boundaries without changing card identities."""

from typing import Any
import jax.numpy as jnp
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.conventions.h_group import (
    finesse_connection_test_support as finesse_cases,
)


def _red_clue_boundary() -> tuple[Any, Any, Any]:
    """Advance Alice's clue while three intervening R1 cards remain possible.

    Returns:
        The topology, engine boundary, and matching HSM state before Bob acts.
    """
    # Share hands and the remaining deck with the semantic regressions.
    machine, authority, state = finesse_cases.three_responder_boundary()

    # The real clue creates every reported convention interpretation.
    after, update = semantic_test_fixtures.selected_turn(
        state, authority, 23, num_players=5
    )
    return machine.topology, after, update.next_state


def _reorder_current_hand(
    authority: Any, state: Any, seat: int, order: tuple[int, ...]
) -> tuple[Any, Any]:
    """Construct a consistently reordered current hand for a reference check.

    Args:
        authority: Current batched physical and literal card facts.
        state: Aligned HSM state with stable references and observer guards.
        seat: Physical owner whose current hand slots are rearranged.
        order: Original slot indices in the constructed current order.

    Returns:
        Aligned authority and HSM states, without claiming a played transition.
    """
    # Move slot-based facts together while retaining stable Route references.
    slots = jnp.asarray(order)
    fields = {}
    for field in (
        "player_hands",
        "card_knowledge",
        "colors_revealed",
        "ranks_revealed",
    ):
        values = getattr(authority, field)
        fields[field] = values.at[:, seat].set(values[:, seat][:, slots])
    guards = state.variant_guard_masks
    state = state.replace(
        hand_card_ids=state.hand_card_ids.at[:, seat].set(
            state.hand_card_ids[:, seat][:, slots]
        ),
        variant_guard_masks=jnp.where(
            state.variant_outer[..., None] == seat,
            guards[..., slots],
            guards,
        ),
    )
    return authority.replace(**fields), state
