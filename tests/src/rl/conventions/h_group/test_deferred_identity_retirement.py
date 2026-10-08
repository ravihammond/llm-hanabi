# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep an established deferred supplier's identity after another copy plays."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import semantic_test_fixtures as cases
from tests.src.rl.conventions.h_group.finesse_connection_test_support import complete_deck
from tests.src.rl.conventions.h_group.test_deferred_finesse import _blue_chain_boundary


def _blue_chain_with_hidden_copy():
    """Place another physical B3 in Cathy's still-hidden last position.

    Returns:
        Machine, physically complete authority, and initialized convention state.
    """
    machine, authority, _ = _blue_chain_boundary()
    hands = {
        owner: tuple(int(identity) for identity in identities)
        for owner, identities in enumerate(jnp.argmax(
            authority.player_hands[0].reshape(5, 4, 25), axis=-1
        ).tolist())
    }
    hands[2] = (*hands[2][:-1], 22)
    # Cathy cannot see this second copy. Her own unresolved supplier position
    # creates the original conditional row, which Bob's B2 play later resolves.
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 2, 3].set(
            jax.nn.one_hot(22, 25).reshape(5, 5)
        ),
    )
    authority = complete_deck(authority, hands)
    return machine, authority, machine.initialize(authority)


def _cathy_view(machine, authority, state):
    """Project the current boundary and select Cathy's surviving interpretations.

    Args:
        machine: Existing five-player HSM.
        authority: Current public authority boundary.
        state: Current compact convention bank.

    Returns:
        Public safe projection and the active Cathy-observer mask.
    """
    # Keep Cathy's complete surviving interpretations, including hidden copies.
    views, _ = cases.project_views(
        state, authority, jnp.asarray([[4]]), machine.topology,
        all_outer=True, variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    )
    return views, views.variant_active[0] & (views.outer_observer[0] == 2)


def _cathy_deferred_suppliers(state, original):
    """Read Cathy's original conditional windows that include Bob's supplier.

    Args:
        state: Current route bank and original observer memberships.
        original: Bob's Stable Card ID before his prerequisite play.

    Returns:
        Original candidate IDs, with unrelated rows and stages set to -1.
    """
    # Check the actual retained interpretation rather than inferring its type
    # from a displayed Finesse note, which an ordinary route could also supply.
    bits = jnp.uint32(1) << jnp.arange(state.variant_outer.shape[1], dtype=jnp.uint32)
    cathy = jnp.bitwise_or.reduce(jnp.where(state.variant_outer[0] == 2, bits, 0))
    member = (state.route_variant_bits[0] & cathy) != 0
    cards = state.route_candidate_card_ids[0]
    conditional = state.route_prerequisite_kinds[0] == int(hsm_types.RouteKind.CONDITIONAL_FINESSE)
    selected = member[:, None] & conditional & jnp.any(cards == original, axis=-1)
    return jnp.where(selected[..., None], cards, -1)


@pytest.mark.jax
def test_established_deferred_supplier_identity_survives_another_copy_play():
    """Retain Bob's learned B3 after Cathy supplies the other physical copy."""
    machine, authority, state = _blue_chain_with_hidden_copy()
    original = int(state.hand_card_ids[0, 1, 3])
    # Emily plays B1, Alice clues B4, then Bob's established B2 play proves his
    # own deferred B3 supplier to the intervening observers.
    for turn, action in enumerate((4, 46, 4)):
        authority, update = cases.selected_turn(state, authority, action, num_players=5)
        assert update.capacity_overflow.tolist() == [False]
        state = update.next_state
        if turn == 1:
            candidates = _cathy_deferred_suppliers(state, original)
            assert bool(jnp.any((candidates >= 0) & (candidates != original)))
    candidates = _cathy_deferred_suppliers(state, original)
    assert bool(jnp.any(candidates == original))
    assert not bool(jnp.any((candidates >= 0) & (candidates != original)))
    assert int(state.hand_card_ids[0, 1, 2]) == original
    before, active = _cathy_view(machine, authority, state)
    assert bool(jnp.any(active))
    assert bool(jnp.all(~active | (before.semantic_identity_masks[0, :, 1, 2] == (1 << 22))))
    assert bool(jnp.all(~active | (before.card_notes.ready_masks[0, :, 1, 2, 2] != 0)))

    # Public completion retires the useful role while the same physical card
    # remains in Bob's hand with the identity established by his earlier play.
    authority, update = cases.selected_turn(state, authority, 7, num_players=5)
    assert update.capacity_overflow.tolist() == [False]
    assert int(jnp.sum(authority.fireworks[0, 4])) == 3
    state = update.next_state
    assert int(state.hand_card_ids[0, 1, 2]) == original
    after, active = _cathy_view(machine, authority, state)
    assert bool(jnp.any(active))
    assert bool(jnp.all(~active | (after.semantic_identity_masks[0, :, 1, 2] == (1 << 22))))
    assert not bool(jnp.any((after.card_notes.ready_masks[0, :, 1, 2] != 0) & active[:, None]))
