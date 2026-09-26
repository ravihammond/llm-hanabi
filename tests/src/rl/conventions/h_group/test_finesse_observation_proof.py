# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep observer finesse proofs tied to safe original response windows."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import group_choices
from tests.src.rl.conventions.h_group import observation_test_support as cases
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.conventions.h_group import test_finesse_connections
from tests.src.rl.conventions.h_group import test_waiting_conditional_finesse


@pytest.mark.jax
def test_a_later_hidden_supplier_keeps_the_visible_card_unresolved():
    """Require the observer's later candidate to resolve before attribution."""
    # Reversing the original window leaves a hidden supplier after visible R1.
    inputs = cases.observation_inputs()
    state = inputs[0].replace(
        route_candidate_card_ids=inputs[0].route_candidate_card_ids.at[
            0, 0, 0, :2
        ].set(jnp.asarray([6, 2], dtype=jnp.int8))
    )
    result = cases.observed_query((state, *inputs[1:]))
    assert bool(result.grounding.feasible)
    assert not bool(result.overflow)
    assert not bool(jnp.any(result.observation_masks))


@pytest.mark.jax
def test_a_visible_recipient_fallback_is_not_an_observed_blind_finesse():
    """Keep the clue recipient's own lower meaning outside finesse observations."""
    # The visible R1 is now the clue's focus as well as the fallback supplier.
    inputs = cases.observation_inputs()
    state = inputs[0].replace(
        route_focus_card_id=inputs[0].route_focus_card_id.at[0, 0].set(6),
        route_identity_mask=inputs[0].route_identity_mask.at[0, 0].set(1),
    )
    result = cases.observed_query((state, *inputs[1:]))
    assert bool(result.grounding.feasible)
    assert not bool(result.overflow)
    assert not bool(jnp.any(result.observation_masks))


@pytest.mark.jax
def test_a_matching_visible_card_without_a_connection_has_no_observation():
    """Require a retained connection even when the physical card is unchanged."""
    # Removing route membership leaves exactly the same visible R1 in the hand.
    inputs = cases.observation_inputs()
    state = inputs[0].replace(
        route_variant_bits=jnp.zeros_like(inputs[0].route_variant_bits)
    )
    result = cases.observed_query((state, *inputs[1:]))
    assert bool(result.grounding.feasible)
    assert not bool(jnp.any(result.observation_masks))


@pytest.mark.jax
def test_impossible_complete_support_proves_no_observation():
    """Reject observation when the connection contradicts its visible focus."""
    # Requiring R3 at the visible R2 focus makes the sole explanation impossible.
    inputs = cases.observation_inputs()
    state = inputs[0].replace(
        route_identity_mask=inputs[0].route_identity_mask.at[0, 0].set(1 << 2)
    )
    result = cases.observed_query((state, *inputs[1:]))
    assert not bool(result.grounding.feasible)
    assert not bool(result.overflow)
    assert not bool(jnp.any(result.observation_masks))


@pytest.mark.jax
def test_incomplete_choice_traversal_proves_no_observation(monkeypatch):
    """Suppress certainty when the complete explanation exceeds query capacity.

    Args:
        monkeypatch: Fixture restoring the production traversal limit afterward.
    """
    # Even the smallest complete connection needs one allowed explanation.
    inputs = cases.observation_inputs()
    monkeypatch.setattr(group_choices, "MAX_COMBINATIONS", 0)
    with jax.disable_jit():
        result = cases.observed_query(inputs)
    assert bool(result.overflow)
    assert not bool(result.grounding.feasible)
    assert not bool(jnp.any(result.observation_masks))


@pytest.mark.jax
def test_hidden_physical_cards_do_not_change_observer_attribution():
    """Keep the same observation when only the observer's hidden deal changes."""
    # Swapping two hidden physical cards preserves every public copy count and
    # literal domain, including the possibilities at the original candidate.
    inputs = cases.observation_inputs()
    before = cases.observed_query(inputs)
    physical = inputs[3].at[0, 0, 1].set(inputs[3][0, 0, 2])
    physical = physical.at[0, 0, 2].set(inputs[3][0, 0, 1])
    after = cases.observed_query((*inputs[:3], physical, inputs[4]))
    assert bool(before.grounding.feasible) and bool(after.grounding.feasible)
    assert int(before.observation_masks[1, 1]) == 1
    assert before.observation_masks.tolist() == after.observation_masks.tolist()


@pytest.mark.jax
def test_observation_follows_the_original_card_and_not_its_replacement():
    """Move the original supplier safely and clear attribution after it leaves."""
    # Swap two visible hand positions without changing either card's identity.
    inputs = cases.observation_inputs()
    original = cases.observed_query(inputs)
    state = inputs[0].replace(
        hand_card_ids=inputs[0].hand_card_ids.at[0, 1, 1:3].set(
            jnp.asarray([7, 6], dtype=jnp.int8)
        )
    )
    physical = inputs[3].at[0, 1, 1].set(inputs[3][0, 1, 2])
    physical = physical.at[0, 1, 2].set(inputs[3][0, 1, 1])
    moved = cases.observed_query((state, *inputs[1:3], physical, inputs[4]))
    assert bool(moved.grounding.feasible)
    assert int(original.observation_masks[1, 1]) == 1
    assert int(moved.observation_masks[1, 1]) == 0
    assert int(moved.observation_masks[1, 2]) == 1

    # A matching replacement in that slot cannot join the original response window.
    state = state.replace(hand_card_ids=state.hand_card_ids.at[0, 1, 2].set(10))
    replaced = cases.observed_query((state, *inputs[1:3], physical, inputs[4]))
    assert bool(replaced.grounding.feasible)
    assert not bool(jnp.any(replaced.observation_masks))


@pytest.mark.jax
def test_a_future_response_cannot_use_todays_observer_nonresponse():
    """Preserve a real delayed G3 connection while its G2 predecessor waits."""
    # Alice's green clue leaves Bob and Cathy as possible G3 suppliers after G2.
    machine, authority, state = test_waiting_conditional_finesse._waiting_boundary()
    bob_card = int(state.hand_card_ids[0, 1, 3])
    cathy_card = int(state.hand_card_ids[0, 2, 3])
    authority, clue = semantic_test_fixtures.selected_turn(
        state, authority, 25, num_players=5
    )
    assert clue.follows.tolist() == [True]
    result = test_finesse_connections.profile_actions(
        clue.next_state, authority, jnp.asarray([[0]], dtype=jnp.int32),
        jnp.asarray([[True]]), machine.topology,
    )

    # Bob cannot settle a future response by reasoning that he will not play now.
    conditions = result.evidence.conditional_finesses
    assert bool(jnp.any(
        (conditions.card_ids == cathy_card)
        & (conditions.identity_masks == 1 << 12)
        & (conditions.blocker_card_ids == bob_card)
    ))
    assert int(result.evidence.observed_finesse_masks[0, 2, 3]) == 0
    assert not bool(jnp.any(result.evidence.ready_masks[0, 1:3, :, 2]))
    assert not bool(jnp.any(result.evidence.capacity_overflow))
