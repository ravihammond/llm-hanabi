# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Retain learned prefix restrictions when a Prompt's useful role expires."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import finesse_connection_test_support
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.conventions.h_group import test_retained_route_identity
from tests.src.rl.conventions.h_group import test_prompt_identity


@pytest.mark.jax
@pytest.mark.parametrize("original_supplier", [False, True])
def test_expired_prompt_keeps_previously_established_safe_prefix_identity(original_supplier):
    """Keep B2 excluded after either original or independent R2 is revealed.

    Args:
        original_supplier: Whether Alice reveals her original later candidate.
    """
    # On R1/G1/B0, the first rank-two candidate could literally be R2, G2,
    # or B2. A later candidate could be R2 or G2. The original R3 clue permits
    # either R2 first or safe G2 followed by R2; it cannot permit B2 first.
    machine, authority, state = (
        test_retained_route_identity._conditional_supplier_boundary()
    )
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, 0, 21].set(1)
    )
    state = state.replace(
        variant_guard_masks=state.variant_guard_masks.at[0, 0, 0].set(
            (1 << 1) | (1 << 11) | (1 << 21)
        )
    )
    if original_supplier:
        authority = authority.replace(cur_player_idx=jnp.asarray([[True, False]]))
    before, _ = semantic_test_fixtures.project_views(
        state, authority, jnp.asarray([[5]]), machine.topology,
        all_outer=True, variant_limit=2,
    )
    assert bool(before.variant_active[0, 0])
    assert int(before.semantic_identity_masks[0, 0, 0, 0]) == (1 << 1) | (1 << 11)

    # Bob plays a different R2. Retiring the Prompt must preserve the identity
    # restriction it already established on Alice's untouched first candidate.
    after, update = semantic_test_fixtures.selected_turn(
        state, authority, 6 if original_supplier else 5, num_players=2
    )
    assert update.capacity_overflow.tolist() == [False]
    views, _ = semantic_test_fixtures.project_views(
        update.next_state, after, jnp.asarray([[0]]), machine.topology,
        all_outer=True, variant_limit=2,
    )
    assert not bool(jnp.any(views.capacity_overflow))
    assert bool(views.variant_active[0, 0])
    # Revealing the original R2 alongside Bob's visible R2 exhausts both copies.
    expected = (1 << 11) if original_supplier else (1 << 1) | (1 << 11)
    assert int(views.semantic_identity_masks[0, 0, 0, 0]) == expected


def _two_stage_boundary():
    """Accept an existing two-stage Prompt scenario with an independent R2.

    Returns:
        Machine, post-clue authority, and the accepted convention state.
    """
    # The existing scenario obtains both Prompt stages from a real R4 clue.
    machine, authority, state = test_prompt_identity._multistage_prompt_boundary(1, False)
    hands = {0: (5, 10, 15, 20, 1), 1: (2, 22, 1, 21, 8),
             2: (6, 12, 16, 23, 3)}
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 0, 4].set(semantic_test_fixtures.card(1))
    )
    authority = finesse_connection_test_support.complete_deck(authority, hands)
    after, update = semantic_test_fixtures.selected_turn(state, authority, 15, num_players=3)
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]
    return machine, after, update.next_state


def _bob_support(machine, state, authority):
    """Read exact supplier support across Bob's active original interpretations.

    Args:
        machine: Standard three-player HSM.
        state: Current observer and Route records.
        authority: Matching public authority boundary.

    Returns:
        Union of supported identities at Bob's original rank-three prefix card.
    """
    # Select Bob by observer identity rather than assuming a compacted row index.
    views, _ = semantic_test_fixtures.project_views(
        state, authority, jnp.asarray([[8]]), machine.topology,
        all_outer=True, variant_limit=8,
    )
    assert not bool(jnp.any(views.capacity_overflow))
    bob = (state.variant_outer[0, :8] == 1) & views.variant_active[0]
    assert bool(jnp.any(bob))
    return int(jnp.bitwise_or.reduce(jnp.where(
        bob, views.semantic_identity_masks[0, :, 1, 1], jnp.uint32(0)
    )))


@pytest.mark.jax
def test_retained_prefix_keeps_cross_stage_and_independent_group_conditions():
    """Keep an accepted first prefix paired with the later stage after expiry."""
    machine, authority, state = _two_stage_boundary()
    assert _bob_support(machine, state, authority) & (1 << 22)
    # Alice plays her separate R2 before Bob responds to the accepted R4 clue.
    authority = authority.replace(cur_player_idx=jnp.asarray([[True, False, False]]))
    after, update = semantic_test_fixtures.selected_turn(state, authority, 9, num_players=3)
    assert update.capacity_overflow.tolist() == [False]
    state = update.next_state
    # An independent accepted group identifies Bob's original earlier prefix
    # as B2. A later non-red prefix can now be B3, never the unrelated G3.
    row = int(jnp.argmax(state.route_variant_bits[0] == 0))
    memberships = jnp.bitwise_or.reduce(jnp.where(
        state.variant_outer[0] >= 0,
        jnp.uint32(1) << jnp.arange(state.variant_outer.shape[-1], dtype=jnp.uint32), 0,
    ))
    state = state.replace(
        route_variant_bits=state.route_variant_bits.at[0, row].set(memberships),
        route_group_id=state.route_group_id.at[0, row].set(63),
        route_focus_card_id=state.route_focus_card_id.at[0, row].set(state.hand_card_ids[0, 1, 3]),
        route_identity_mask=state.route_identity_mask.at[0, row].set(1 << 21),
        route_final_kind=state.route_final_kind.at[0, row].set(int(hsm_types.RouteKind.PLAY)),
    )
    assert _bob_support(machine, state, after) == (1 << 2) | (1 << 22)
