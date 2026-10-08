# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Retain several independently required live witnesses from one discard."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import observer_state
from tests.src.rl.conventions.h_group import semantic_test_fixtures as cases
from tests.src.rl.conventions.h_group import test_discard_inference as discard_cases
from tests.src.rl.conventions.h_group.finesse_connection_test_support import complete_deck


def _different_live_witness_boundary(earlier_cards=2):
    """Give each earlier red card a different required blue live witness.

    Args:
        earlier_cards: Two or four earlier cards before the public-Trash target.

    Returns:
        Production machine, physically complete authority, and initialized state.
    """
    # This controlled boundary uses disjoint rank rectangles, without claiming
    # a reconstructed clue history. Charge every public red play to the deck.
    if earlier_cards == 2:
        hands = {0: (0, 1, 2, 7, 12), 1: (20, 20, 21, 5, 10)}
        played = 3
    else:
        hands = {0: (0, 1, 2, 3, 0), 1: (20, 21, 22, 23, 5)}
        played = 4
    authority = cases.authority_boundary(2, hands, fireworks=(played, 0, 0, 0, 0))
    domains = jnp.asarray([(1 << i) | (1 << (20 + i)) for i in range(earlier_cards)], jnp.uint32)
    alice = jax.nn.one_hot(jnp.asarray(hands[0]), 25)
    alice = alice.at[:earlier_cards].set((domains[:, None] & hsm_types.IDENTITY_BITS) != 0)
    ranks = jax.nn.one_hot(jnp.asarray(hands[0]) % 5, 5)
    ranks *= (jnp.arange(5) <= earlier_cards)[:, None]
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0].set(alice),
        ranks_revealed=authority.ranks_revealed.at[0, 0].set(ranks),
        info_tokens=jnp.zeros_like(authority.info_tokens).at[0, :5].set(1),
        num_cards_dealt=authority.num_cards_dealt + played,
        remaining_deck_size=authority.remaining_deck_size - played,
    )
    authority = complete_deck(authority, {**hands, 2: tuple(range(played))})
    machine = h_group.HSM(game_topology.Topology.standard(2))
    state = machine.initialize(authority).replace(early_game_active=jnp.asarray([False]))
    return machine, authority, state


@pytest.mark.jax
def test_discard_retains_each_different_singleton_live_requirement():
    """Keep a spare B1 and a spare B2 without choosing just one explanation."""
    machine, authority, state = _different_live_witness_boundary()
    exhausted_hands = ((20, 20, 20, 5, 10), (20, 20, 21, 21, 10))
    for hand in exhausted_hands:
        assert discard_cases._bob_source_assignment_is_feasible(
            machine, authority, state, hand, slots=(0, 1, 2, 3, 4)
        )

    # Alice needs separate counterexamples for her R1/B1 and R2/B2 cards.
    # Both spare-copy requirements must survive this one trusted R3 discard.
    after, discard = cases.selected_turn(state, authority, 2, num_players=2)
    assert discard.follows.tolist() == [True]
    assert discard.violations.tolist() == [False]
    assert discard.capacity_overflow.tolist() == [False]
    for hand in exhausted_hands:
        assert not discard_cases._bob_source_assignment_is_feasible(
            machine, after, discard.next_state, hand, slots=(0, 1, 2, 3, 4)
        )
    assert discard_cases._bob_source_assignment_is_feasible(
        machine, after, discard.next_state, (20, 20, 21, 5, 10), slots=(0, 1, 2, 3, 4)
    )


@pytest.mark.jax
def test_discard_retains_all_four_possible_singleton_live_requirements():
    """Keep a separate spare blue card for all four earlier actor slots."""
    machine, authority, state = _different_live_witness_boundary(4)
    exhausted_hands = (
        (20, 20, 20, 23, 5), (20, 21, 21, 23, 5),
        (20, 21, 22, 22, 5), (20, 21, 22, 23, 23),
    )
    for hand in exhausted_hands:
        assert discard_cases._bob_source_assignment_is_feasible(
            machine, authority, state, hand, slots=(0, 1, 2, 3, 4)
        )

    # Four different earlier domains require four independent counterexamples.
    # Each exhausted hand violates just its corresponding spare-copy bound.
    after, discard = cases.selected_turn(state, authority, 4, num_players=2)
    assert discard.follows.tolist() == [True]
    assert discard.violations.tolist() == [False]
    assert discard.capacity_overflow.tolist() == [False]
    for hand in exhausted_hands:
        assert not discard_cases._bob_source_assignment_is_feasible(
            machine, after, discard.next_state, hand, slots=(0, 1, 2, 3, 4)
        )
    assert discard_cases._bob_source_assignment_is_feasible(
        machine, after, discard.next_state, (20, 21, 22, 23, 5), slots=(0, 1, 2, 3, 4)
    )


def _positive_live_witness_boundary(strong=False):
    """Give one original receiver card positive roles for both required identities.

    Args:
        strong: Whether the shared positive evidence also requires a useful copy.

    Returns:
        Machine, complete authority, and shared weak or strong direct evidence.
    """
    # The controlled literal rectangle admits both blue ranks and both yellow
    # ranks; the actual positive Y1 supplies neither earlier blue alternative.
    machine, authority, _ = _different_live_witness_boundary()
    rectangle = sum(1 << identity for identity in (5, 6, 20, 21))
    authority = authority.replace(card_knowledge=authority.card_knowledge.at[0, 1, 3].set(
        (rectangle & hsm_types.IDENTITY_BITS) != 0
    ))
    state = machine.initialize(authority).replace(early_game_active=jnp.asarray([False]))
    state = observer_state.insert_good_touch_facts(
        state, valid=jnp.asarray([True]), card_id=state.hand_card_ids[:, 1, 3],
        identity_mask=jnp.asarray([rectangle], jnp.uint32),
        variant_bits=jnp.asarray([3], jnp.uint32), requires_useful_copy=strong,
    )
    return machine, authority, state


@pytest.mark.jax
@pytest.mark.parametrize("strong", [False, True], ids=["weak", "strong"])
def test_each_live_requirement_retains_its_count_without_excluding_positive_sources(strong):
    """Keep both blue quotas while admitting positive copies within those bounds.

    Args:
        strong: Whether the positive original source is weak or strong.
    """
    machine, authority, state = _positive_live_witness_boundary(strong)
    possibilities = (
        ((20, 20, 21, 5, 20), False), ((20, 20, 21, 5, 21), False),
        ((20, 5, 21, 20, 10), True), ((20, 20, 5, 21, 10), True),
    )
    for hand, _ in possibilities:
        assert discard_cases._bob_source_assignment_is_feasible(
            machine, authority, state, hand, slots=(0, 1, 2, 3, 4)
        )

    # The first two hands exhaust one physical supply while leaving positive Y1.
    # The last two satisfy both quotas and may independently supply B1/B2.
    after, discard = cases.selected_turn(state, authority, 2, num_players=2)
    assert discard.follows.tolist() == [True]
    assert discard.violations.tolist() == [False]
    assert discard.capacity_overflow.tolist() == [False]
    for hand, expected in possibilities:
        assert discard_cases._bob_source_assignment_is_feasible(
            machine, after, discard.next_state, hand, slots=(0, 1, 2, 3, 4)
        ) == expected
    assert discard_cases._bob_source_assignment_is_feasible(
        machine, after, discard.next_state, (20, 20, 21, 5, 10), slots=(0, 1, 2, 3, 4)
    )


@pytest.mark.jax
def test_reveal_conditions_each_requirement_and_preserves_original_source_positions():
    """Update one quota, preserve the original cohort, and leave the draw unbound."""
    machine, authority, state = _positive_live_witness_boundary()
    # Preserve physical counts while reserving the spare B1 for Bob's next draw.
    # Alice draws first; Bob then reveals his first original B1 and draws this one.
    next_draw = authority.num_cards_dealt[0] + 1
    blue_one = jnp.all(authority.deck[0] == cases.card(20), axis=(-2, -1))
    blue_one &= jnp.arange(authority.deck.shape[1]) >= authority.num_cards_dealt[0]
    blue_index = jnp.argmax(blue_one)
    authority = authority.replace(deck=authority.deck.at[0, next_draw].set(
        authority.deck[0, blue_index]
    ).at[0, blue_index].set(authority.deck[0, next_draw]))
    after_discard, discard = cases.selected_turn(state, authority, 2, num_players=2)
    assert discard.follows.tolist() == [True]
    assert discard.capacity_overflow.tolist() == [False]
    originals = set(discard.next_state.hand_card_ids[0, 1].tolist())
    after_reveal, revealed = cases.selected_turn(
        discard.next_state, after_discard, 0, num_players=2
    )
    assert revealed.capacity_overflow.tolist() == [False]
    assert int(revealed.next_state.hand_card_ids[0, 1, 4]) not in originals
    assert int(jnp.argmax(after_reveal.player_hands[0, 1, 4].reshape(-1))) == 20

    # Only B1's quota decreases. The old cohort follows its surviving Stable Card
    # IDs; a positive source remains allowed and the new draw stays unconstrained.
    expectations = (
        ((20, 21, 5, 10, 20), True),
        ((20, 20, 5, 10, 10), False), ((21, 21, 5, 10, 10), False),
        ((5, 21, 20, 10, 5), True), ((20, 5, 21, 10, 5), True),
        ((5, 21, 5, 20, 5), True), ((20, 5, 5, 21, 5), True),
    )
    for hand, expected in expectations:
        assert discard_cases._bob_source_assignment_is_feasible(
            machine, after_reveal, revealed.next_state, hand, slots=(0, 1, 2, 3, 4)
        ) == expected
