# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep prompted connections through other choices and later real turns."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.conventions.h_group import test_discard_semantics


@pytest.mark.jax
@pytest.mark.parametrize(
    "action, prompt_action", [(0, 8), (5, 8), (19, 9)],
    ids=["discard", "known-play", "five-save"],
)
def test_other_actions_defer_a_prompt_until_a_later_turn(action, prompt_action):
    """Keep B1 available after another action and complete its B2 connection.

    Args:
        action: Alice's unrelated discard, known R1 play, or Five Save to Bob.
        prompt_action: B1's play action after any resulting hand compaction.
    """
    # Alice knows R1 and has a ready B1 prompt supporting Bob's B2.
    authority, state = test_discard_semantics._response_boundary(
        hsm_types.RouteKind.PROMPT
    )
    authority = authority.replace(
        info_tokens=authority.info_tokens.at[0, :3].set(1),
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(
            jax.nn.one_hot(0, 25)
        ),
        player_hands=authority.player_hands.at[0, 1, 0].set(
            semantic_test_fixtures.card(4)
        ),
    )
    actions = jnp.asarray([[action, 9]], dtype=jnp.int32)
    catalogue = test_discard_semantics._discard_catalogue(2)(
        state, authority, actions, jnp.ones_like(actions, dtype=jnp.bool_)
    )
    assert catalogue.result.follows.tolist() == [[True, True]]
    assert catalogue.result.violations.tolist() == [[False, False]]

    # Her real alternative action agrees with inspection and retains the link.
    after_alice, deferred = semantic_test_fixtures.selected_turn(
        state, authority, action, num_players=2
    )
    assert deferred.follows.tolist() == [True]
    assert deferred.violations.tolist() == [False]
    assert int(deferred.next_state.route_variant_bits[0, 0]) != 0
    assert int(deferred.next_state.route_focus_card_id[0, 0]) == 9

    # Bob's intervening turn lets Alice return to the same stable B1 card.
    after_bob, waiting = semantic_test_fixtures.selected_turn(
        deferred.next_state, after_alice, 1 if action == 19 else 0, num_players=2
    )
    assert int(waiting.next_state.route_variant_bits[0, 0]) != 0
    _, answered = semantic_test_fixtures.selected_turn(
        waiting.next_state, after_bob, prompt_action, num_players=2
    )
    assert answered.follows.tolist() == [True]
    assert answered.violations.tolist() == [False]
    assert not bool(jnp.any(answered.capacity_overflow))
    assert int(answered.next_state.route_variant_bits[0, 0]) != 0
    # The optional response finishes the connection without retaining its history.
    assert int(answered.next_state.route_cursor[0, 0]) == 0
    assert int(answered.next_state.route_prerequisite_count[0, 0]) == 0
    assert int(answered.next_state.route_focus_card_id[0, 0]) == 9
