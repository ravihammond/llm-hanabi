# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve raw actor meanings through a real, unrelated public transition.

The initial variants are controlled production grammar, not a claim that a
particular clue history reaches this state. Counterfactual projection changes
only Bob's unrevealed card and its matching undrawn deck copy.
"""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import observer_state
from tests.src.rl.conventions.h_group import semantic_test_fixtures as cases
from tests.src.rl.conventions.h_group.finesse_connection_test_support import complete_deck


def _raw_actor_family_boundary():
    """Arrange a dormant R5 interpretation beside Alice's viable Y5 meaning.

    Returns:
        Production machine, physical authority, and controlled raw meanings.
    """
    # Bob visibly holds the sole R5, so Alice's R5 guard has no actual SELF
    # witness. Public literal knowledge still permits Bob to hold B5 instead.
    hands = {0: (9, 1, 6, 11, 16), 1: (4, 2, 7, 12, 17), 2: (0, 3, 8, 13, 18)}
    authority = complete_deck(cases.authority_boundary(
        3, hands, fireworks=(0, 0, 0, 0, 0)
    ), hands)
    knowledge = jax.nn.one_hot(jnp.asarray(tuple(hands.values())), 25)[None]
    knowledge = knowledge.at[0, 0, 0].set(
        (jnp.uint32((1 << 4) | (1 << 9)) & hsm_types.IDENTITY_BITS) != 0
    )
    knowledge = knowledge.at[0, 1, 0].set(
        (jnp.uint32((1 << 4) | (1 << 24)) & hsm_types.IDENTITY_BITS) != 0
    )
    authority = authority.replace(
        card_knowledge=knowledge,
        cur_player_idx=jnp.zeros_like(authority.cur_player_idx).at[0, 2].set(1),
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    # Reserve two distinct actor guards; projections may merge them later if
    # their union preserves the complete counterfactual meaning family.
    guards = state.variant_guard_masks.at[0, 3].set(state.variant_guard_masks[0, 0])
    guards = guards.at[0, 0, 0].set(jnp.uint32(1 << 9))
    guards = guards.at[0, 3, 0].set(jnp.uint32(1 << 4))
    state = state.replace(
        variant_outer=state.variant_outer.at[0, 3].set(0),
        variant_guard_masks=guards,
    )
    return machine, authority, state


def _receiver_blue_five(authority):
    """Substitute a compatible receiver card without changing public facts.

    Args:
        authority: Physical boundary with Bob's original unrevealed R5.

    Returns:
        Boundary with Bob's B5 exchanged against the undrawn deck's B5.
    """
    # Preserve exact deck multiplicities in both pre-event and post-event
    # counterfactuals. The revealed R1 and current draw stay unchanged.
    deck_ids = jnp.argmax(authority.deck[0].reshape(-1, 25), axis=-1)
    available = jnp.arange(deck_ids.size) >= authority.num_cards_dealt[0]
    candidates = available & (deck_ids == 24)
    assert int(jnp.sum(candidates)) == 1
    slot = int(jnp.argmax(candidates))
    assert jnp.array_equal(authority.player_hands[0, 1, 0], cases.card(4))
    return authority.replace(
        player_hands=authority.player_hands.at[0, 1, 0].set(cases.card(24)),
        deck=authority.deck.at[0, slot].set(cases.card(4)),
    )


def _alice_target_support(machine, authority, state):
    """Project the union of Alice's current target meanings through production.

    Args:
        machine: Production HSM supplying the three-player topology.
        authority: Actual or counterfactual physical boundary.
        state: Original or selected-transition convention memory.

    Returns:
        Packed support across all feasible Alice interpretations.
    """
    # Inspect Alice's own knowledge; no raw row index or allocation policy is
    # part of the assertion. The selected public event is performed separately.
    inspected = authority.replace(cur_player_idx=jax.nn.one_hot(0, 3)[None])
    views, _ = cases.project_views(
        state, inspected, jnp.asarray([[0]], jnp.int32), machine.topology,
        all_outer=True, variant_limit=4,
    )
    assert not bool(jnp.any(views.capacity_overflow))
    active = views.variant_active[0] & (views.outer_observer[0] == 0)
    assert bool(jnp.any(active))
    masks = views.semantic_identity_masks[0, :, 0, 0]
    return int(jnp.bitwise_or.reduce(jnp.where(active, masks, jnp.uint32(0))))


@pytest.mark.jax
def test_unrelated_public_play_preserves_counterfactual_actor_meaning():
    """Keep a raw actor branch that a compatible receiver assignment revives."""
    machine, authority, state = _raw_actor_family_boundary()
    assert _alice_target_support(machine, authority, state) == 1 << 9
    counterfactual = _receiver_blue_five(authority)
    assert _alice_target_support(machine, counterfactual, state) == (1 << 4) | (1 << 9)

    # Cathy publicly plays her known R1. Neither uncertain five is revealed,
    # clued, moved, or consumed, and the replacement draw is another R1.
    after, update = cases.selected_turn(state, authority, 5, num_players=3)
    assert update.follows.tolist() == [True]
    assert update.violations.tolist() == [False]
    assert update.capacity_overflow.tolist() == [False]
    assert jnp.array_equal(after.player_hands[0, 2, -1], cases.card(0))
    assert jnp.array_equal(after.card_knowledge[0, :2], authority.card_knowledge[0, :2])
    assert jnp.array_equal(update.next_state.hand_card_ids[0, :2], state.hand_card_ids[0, :2])
    assert _alice_target_support(machine, after, update.next_state) == 1 << 9

    # Current SELF pruning deletes Alice's R5 row during this real event.
    # The same receiver X must still recover both original actor meanings.
    counterfactual_after = _receiver_blue_five(after)
    assert _alice_target_support(machine, counterfactual_after, update.next_state) == (
        (1 << 4) | (1 << 9)
    )


def _strong_actor_family_boundary():
    """Arrange an R1 branch excluded by another original strong R1 supplier.

    Returns:
        Production machine, complete authority, and guarded strong meanings.
    """
    # Physical copies allow either actor identity. Only the two independent
    # strong useful-copy guarantees exclude Alice's R1 interpretation.
    hands = {0: (5, 1, 6, 11, 16), 1: (0, 2, 7, 12, 17), 2: (10, 3, 8, 13, 18)}
    authority = complete_deck(cases.authority_boundary(
        3, hands, fireworks=(0, 0, 0, 0, 0)
    ), hands)
    identities = jnp.uint32((1 << 0) | (1 << 5))
    supplier_identities = jnp.uint32((1 << 0) | (1 << 20))
    knowledge = jax.nn.one_hot(jnp.asarray(tuple(hands.values())), 25)[None]
    knowledge = knowledge.at[0, 0, 0].set((identities & hsm_types.IDENTITY_BITS) != 0)
    knowledge = knowledge.at[0, 1, 0].set(
        (supplier_identities & hsm_types.IDENTITY_BITS) != 0
    )
    authority = authority.replace(
        card_knowledge=knowledge,
        cur_player_idx=jnp.zeros_like(authority.cur_player_idx).at[0, 1].set(1),
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    guards = state.variant_guard_masks.at[0, 3].set(state.variant_guard_masks[0, 0])
    state = state.replace(
        variant_outer=state.variant_outer.at[0, 3].set(0),
        variant_guard_masks=guards.at[0, 0, 0].set(jnp.uint32(1 << 5))
        .at[0, 3, 0].set(jnp.uint32(1 << 0)),
    )
    for owner, mask in ((0, identities), (1, supplier_identities)):
        state = observer_state.insert_good_touch_facts(
            state, valid=jnp.asarray([True]), card_id=state.hand_card_ids[:, owner, 0],
            identity_mask=mask[None], variant_bits=jnp.asarray([15], jnp.uint32),
            requires_useful_copy=True,
        )
    return machine, authority, state


@pytest.mark.jax
def test_played_strong_supplier_does_not_revive_excluded_actor_identity():
    """Preserve learned Y1 when the independent R1 supplier becomes public Trash."""
    machine, authority, state = _strong_actor_family_boundary()
    assert _alice_target_support(machine, authority, state) == 1 << 5

    # Alice sees Bob's R1; Bob himself admits playable R1/B1. Public literal
    # knowledge alone cannot discard Alice's dormant branch. Bob's actual play
    # conditions that original relationship while retiring his useful role.
    # Alice's card and public
    # literal R1/Y1 domain do not change; her learned Y1 restriction must remain.
    after, update = cases.selected_turn(state, authority, 5, num_players=3)
    assert update.follows.tolist() == [True]
    assert update.violations.tolist() == [False]
    assert update.capacity_overflow.tolist() == [False]
    assert int(after.fireworks[0, 0].sum()) == 1
    assert jnp.array_equal(after.player_hands[0, 1, -1], cases.card(0))
    assert jnp.array_equal(after.card_knowledge[0, 0], authority.card_knowledge[0, 0])
    assert jnp.array_equal(update.next_state.hand_card_ids[0, 0], state.hand_card_ids[0, 0])
    assert _alice_target_support(machine, after, update.next_state) == 1 << 5
