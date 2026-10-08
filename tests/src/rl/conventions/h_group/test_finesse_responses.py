# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check required finesse responses through the production profiler seam."""

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import rule_hierarchy
from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.conventions.h_group import test_discard_semantics


@pytest.mark.jax
def test_eligible_prompt_prevents_finessing_the_same_connector():
    """Prompt Bob's clued R1 despite another R1 in his finesse position."""
    # Bob's older red card was clued before the unclued R1 reached his hand.
    authority = semantic_test_fixtures.authority_boundary(
        3,
        {
            0: (6, 11, 16, 21, 7),
            1: (0, 8, 12, 17, 0),
            2: (1, 9, 13, 18, 22),
        },
        fireworks=(0, 0, 0, 0, 0),
    )
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 1, 0].set(
            (jnp.arange(25) < 5).astype(jnp.float32)
        ),
        colors_revealed=authority.colors_revealed.at[0, 1, 0, 0].set(1),
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)

    # Alice's red clue to Cathy must recognize the clued supplier first.
    inspected = test_discard_semantics._discard_catalogue(3)(
        state, authority, jnp.asarray([[15]]), jnp.asarray([[True]])
    )
    assert inspected.result.follows.tolist() == [[True]]
    assert inspected.result.violations.tolist() == [[False]]
    assert inspected.result.capacity_overflow.tolist() == [[False]]
    assert inspected.evidence.prompt_route.tolist() == [[True]]
    assert inspected.evidence.finesse_route.tolist() == [[False]]

    # Selecting the real clue preserves its classification and capacity result.
    _, clue = semantic_test_fixtures.selected_turn(
        state, authority, 15, num_players=3
    )
    assert clue.follows.tolist() == [True]
    assert clue.violations.tolist() == [False]
    assert clue.capacity_overflow.tolist() == [False]


def _add_white_response(state, kind):
    """Add W1 connecting the other hand's W2 beside the existing B1.

    Args:
        state: Two-player HSM state with the blue connection in Route zero.
        kind: Prompt or Finesse meaning for the white connector.

    Returns:
        State with the independent white connection in Route one.
    """
    # Both responses belong to the actor's original interpretation.
    return candidate_storage.update(state,
        route_variant_bits=state.route_variant_bits.at[0, 1].set(1),
        route_focus_card_id=state.route_focus_card_id.at[0, 1].set(8),
        route_identity_mask=state.route_identity_mask.at[0, 1].set(1 << 16),
        route_final_kind=state.route_final_kind.at[0, 1].set(
            int(hsm_types.RouteKind.PLAY)
        ),
        route_candidate_card_ids=state.route_candidate_card_ids.at[
            0, 1, 0, 0
        ].set(3),
        route_candidate_counts=state.route_candidate_counts.at[0, 1, 0].set(1),
        route_prerequisite_identity_masks=(
            state.route_prerequisite_identity_masks.at[0, 1, 0].set(1 << 15)
        ),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[
            0, 1, 0
        ].set(int(kind)),
        route_prerequisite_owners=state.route_prerequisite_owners.at[
            0, 1, 0
        ].set(0),
        route_prerequisite_count=state.route_prerequisite_count.at[0, 1].set(
            1
        ),
    )


@pytest.mark.jax
def test_required_finesse_blocks_every_other_card_action():
    """Require B1 while every alternative play and discard violates."""
    # Start after the opening with B1 already connecting the other hand's B2.
    authority, state = test_discard_semantics._response_boundary()
    actions = jnp.arange(10, dtype=jnp.int32)[None]

    # Inspect the same production evidence that the profiler presents.
    profiled = test_discard_semantics._discard_catalogue(2)(
        state, authority, actions, jnp.ones_like(actions, dtype=jnp.bool_)
    )

    # B1 occupies slot four, so action nine is its only following response.
    assert profiled.result.follows.tolist() == [[False] * 9 + [True]]
    assert profiled.result.violations.tolist() == [[True] * 9 + [False]]
    blocked = profiled.evidence.rule_violations[
        ..., int(rule_hierarchy.RuleKind.FINESSE_RESPONSE)
    ]
    assert blocked.tolist() == [[True] * 9 + [False]]


@pytest.mark.jax
def test_required_finesse_takes_priority_over_a_ready_prompt():
    """Answer B1 before a separately clued W1 Prompt."""
    # White is clued, so both the Prompt and the blue Finesse are ready.
    authority, state = test_discard_semantics._response_boundary()
    authority = semantic_test_fixtures.after_clue(
        authority, target=0, next_player=0, color=3
    )
    state = _add_white_response(state, hsm_types.RouteKind.PROMPT)

    # The established blue obligation controls which response may be played.
    actions = jnp.asarray([[8, 9]], dtype=jnp.int32)
    profiled = test_discard_semantics._discard_catalogue(2)(
        state, authority, actions, jnp.ones_like(actions, dtype=jnp.bool_)
    )

    assert profiled.result.follows.tolist() == [[False, True]]
    assert profiled.result.violations.tolist() == [[True, False]]
    assert profiled.evidence.rule_violations[
        ..., int(rule_hierarchy.RuleKind.FINESSE_RESPONSE)
    ].tolist() == [[True, False]]


@pytest.mark.jax
def test_required_finesses_choose_the_leftmost_current_card():
    """Require leftmost B1 before the separate W1 finesse."""
    # White and blue both owe a response, with blue farther left in slot four.
    authority, state = test_discard_semantics._response_boundary()
    state = _add_white_response(state, hsm_types.RouteKind.FINESSE)
    actions = jnp.asarray([[8, 9]], dtype=jnp.int32)

    # The catalogue must choose one required card rather than accept both.
    profiled = test_discard_semantics._discard_catalogue(2)(
        state, authority, actions, jnp.ones_like(actions, dtype=jnp.bool_)
    )

    assert profiled.result.follows.tolist() == [[False, True]]
    assert profiled.result.violations.tolist() == [[True, False]]
    assert profiled.evidence.rule_violations[
        ..., int(rule_hierarchy.RuleKind.FINESSE_RESPONSE)
    ].tolist() == [[True, False]]


@pytest.mark.jax
def test_possible_finesse_does_not_block_an_unobligated_interpretation():
    """Allow ordinary Chop when the actor cannot establish a required card."""
    # The actor also retains an interpretation without the blue obligation.
    authority, state = test_discard_semantics._response_boundary()
    state = state.replace(
        variant_outer=state.variant_outer.at[0, 2].set(0),
        variant_guard_masks=state.variant_guard_masks.at[0, 2].set(
            state.variant_guard_masks[0, 0]
        ),
    )

    # A merely possible obligation must not override the normal discard check.
    actions = jnp.asarray([[0]], dtype=jnp.int32)
    profiled = test_discard_semantics._discard_catalogue(2)(
        state, authority, actions, jnp.ones_like(actions, dtype=jnp.bool_)
    )

    assert profiled.result.follows.tolist() == [[True]]
    assert profiled.result.violations.tolist() == [[False]]
    assert profiled.evidence.rule_violations[
        ..., int(rule_hierarchy.RuleKind.FINESSE_RESPONSE)
    ].tolist() == [[False]]


@pytest.mark.jax
def test_refused_finesse_remains_required_after_hand_compaction():
    """Require the same B1 after refusal and the other player's turn."""
    # Alice refuses B1 by discarding R1; the surviving blue card changes slot.
    authority, state = test_discard_semantics._response_boundary()
    after_alice, refusal = semantic_test_fixtures.selected_turn(
        state, authority, 0, num_players=2
    )
    assert refusal.follows.tolist() == [False]
    assert refusal.violations.tolist() == [True]

    # Bob discards an unrelated card, returning the actual turn to Alice.
    after_bob, waiting = semantic_test_fixtures.selected_turn(
        refusal.next_state, after_alice, 0, num_players=2
    )
    actions = jnp.arange(10, dtype=jnp.int32)[None]
    profiled = test_discard_semantics._discard_catalogue(2)(
        waiting.next_state,
        after_bob,
        actions,
        jnp.ones_like(actions, dtype=jnp.bool_),
    )

    # B1 now occupies slot three, so its action is eight rather than nine.
    assert profiled.result.follows.tolist() == [[False] * 8 + [True, False]]
    assert profiled.result.violations.tolist() == [[True] * 8 + [False, True]]
    assert profiled.evidence.rule_violations[
        ..., int(rule_hierarchy.RuleKind.FINESSE_RESPONSE)
    ].tolist() == [[True] * 8 + [False, True]]

    # A second refusal still cannot release B1 as the hand compacts again.
    after_alice, refusal = semantic_test_fixtures.selected_turn(
        waiting.next_state, after_bob, 0, num_players=2
    )
    assert refusal.violations.tolist() == [True]
    after_bob, waiting = semantic_test_fixtures.selected_turn(
        refusal.next_state, after_alice, 0, num_players=2
    )
    repeated = test_discard_semantics._discard_catalogue(2)(
        waiting.next_state,
        after_bob,
        jnp.asarray([[7, 8]], dtype=jnp.int32),
        jnp.asarray([[True, True]]),
    )
    assert repeated.result.follows.tolist() == [[True, False]]
    assert repeated.result.violations.tolist() == [[False, True]]


@pytest.mark.jax
@pytest.mark.parametrize(
    "deferred_kind", [hsm_types.RouteKind.PROMPT, hsm_types.RouteKind.FINESSE]
)
def test_answering_finesse_preserves_the_deferred_response(deferred_kind):
    """Answer leftmost B1 before returning to the deferred W1 response.

    Args:
        deferred_kind: Whether the white connection is a Prompt or Finesse.
    """
    # Give white its own connection while the leftmost blue finesse is due.
    authority, state = test_discard_semantics._response_boundary()
    if deferred_kind == hsm_types.RouteKind.PROMPT:
        authority = semantic_test_fixtures.after_clue(
            authority, target=0, next_player=0, color=3
        )
    state = _add_white_response(state, deferred_kind)

    # Alice answers B1 and Bob discards an unrelated card on his real turn.
    after_alice, response = semantic_test_fixtures.selected_turn(
        state, authority, 9, num_players=2
    )
    assert response.follows.tolist() == [True]
    after_bob, waiting = semantic_test_fixtures.selected_turn(
        response.next_state, after_alice, 0, num_players=2
    )

    # White still owes its response when Alice's next turn arrives.
    actions = jnp.asarray([[8, 9]], dtype=jnp.int32)
    profiled = test_discard_semantics._discard_catalogue(2)(
        waiting.next_state,
        after_bob,
        actions,
        jnp.ones_like(actions, dtype=jnp.bool_),
    )
    assert profiled.result.follows.tolist() == [[True, False]]
    assert profiled.result.violations.tolist() == [[False, True]]


@pytest.mark.jax
@pytest.mark.parametrize("final_turn", [False, True])
def test_required_finesse_blocks_the_complete_legal_catalogue(final_turn):
    """Require B1 despite known Trash, another known play, and a Five Save.

    Args:
        final_turn: Whether this boundary is the actor's final endgame turn.
    """
    # R1 is known Trash, W1 is known playable, and Bob's Chop is a lone R5.
    authority, state = test_discard_semantics._response_boundary()
    knowledge = authority.card_knowledge.at[0, 0, 0].set(jax.nn.one_hot(0, 25))
    knowledge = knowledge.at[0, 0, 3].set(jax.nn.one_hot(15, 25))
    authority = authority.replace(
        card_knowledge=knowledge,
        fireworks=authority.fireworks.at[0, 0, 0].set(1),
        score=jnp.ones_like(authority.score),
        info_tokens=authority.info_tokens.at[0, 0].set(1),
        player_hands=authority.player_hands.at[0, 1, 0].set(
            semantic_test_fixtures.card(4)
        ),
    )
    if final_turn:
        authority = authority.replace(
            num_cards_dealt=jnp.full_like(authority.num_cards_dealt, 50),
            remaining_deck_size=jnp.zeros_like(authority.remaining_deck_size),
            last_round_count=jnp.full_like(authority.last_round_count, 2),
        )

    # Obtain the entire actor catalogue from actual engine legality.
    environment = jaxmarl.make(
        "hanabi", num_agents=2, shuffle_player_order=False
    )
    legal = jax.vmap(environment.get_legal_moves)(authority)["agent_0"].astype(
        jnp.bool_
    )
    actions = jnp.arange(21, dtype=jnp.int32)[None]
    profiled = test_discard_semantics._discard_catalogue(2)(
        state, authority, actions, legal
    )

    # Every legal alternative waits, including the protective clue to R5.
    expected_legal = [True] * 15 + [False, True, False, False, True, False]
    assert legal.tolist() == [expected_legal]
    assert bool(profiled.evidence.known_trash[0, 0])
    assert bool(profiled.evidence.five_save_meaning[0, 19])
    # The independent protection fact survives even when a required response wins.
    assert bool(profiled.evidence.save_principle[0, 19])
    expected_follow = [False] * 9 + [True] + [False] * 11
    assert profiled.result.follows.tolist() == [expected_follow]
    violations = [True] * 9 + [False] + [True] * 5
    violations += [False, True, False, False, True, False]
    assert profiled.result.violations.tolist() == [violations]
    assert profiled.evidence.rule_violations[
        ..., int(rule_hierarchy.RuleKind.FINESSE_RESPONSE)
    ].tolist() == [violations]
