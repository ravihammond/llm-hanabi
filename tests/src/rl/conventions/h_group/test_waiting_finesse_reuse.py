# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Reuse original waiting finesse duties through later selected clues."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import rule_hierarchy
from rl.conventions.h_group import semantic_model
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.conventions.h_group.finesse_connection_test_support import (
    complete_deck,
)
from tests.src.rl.conventions.h_group.waiting_finesse_test_support import (
    _retain_established_plays,
)


profile_actions = jax.jit(
    semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
)


def _waiting_green_two_boundary():
    """Create Bob's waiting G2 through Alice's actual rank-three clue.

    Returns:
        Machine, next authority, selected update, and Bob's original card ID.
    """
    # Alice's G1 is the only seeded promise; the first real clue creates G2.
    hands = {
        0: (10, 0, 5, 15), 1: (1, 6, 16, 11),
        2: (3, 8, 18, 12), 3: (0, 5, 15, 13),
        4: (1, 6, 16, 14),
    }
    authority = semantic_test_fixtures.authority_boundary(
        5, hands, fireworks=(0, 0, 0, 0, 0)
    )
    authority = complete_deck(authority, hands)
    authority = authority.replace(info_tokens=authority.info_tokens.at[0, 4:].set(0))
    machine = h_group.HSM(game_topology.Topology.standard(5))
    authority, state = _retain_established_plays(
        machine.initialize(authority), authority, 0, [10]
    )
    state = state.replace(early_game_active=jnp.asarray([False]))
    original = int(state.hand_card_ids[0, 1, 3])
    after, first = semantic_test_fixtures.selected_turn(
        state, authority, 35, num_players=5
    )
    assert first.follows.tolist() == [True]
    return machine, after, first, original


def _finesse_obligations(state, identity):
    """Identify duties by their original focus and supplier candidates.

    Args:
        state: Retained state after actual selected actions.
        identity: Exact required identity whose duties should be compared.

    Returns:
        Unique semantic duties, independent of observer rows and route counts.
    """
    # Different observer rows can describe the same physical obligation.
    obligations = set()
    for route, live in enumerate(state.route_variant_bits[0].tolist()):
        if not live:
            continue
        for stage in range(int(state.route_prerequisite_count[0, route])):
            kind = int(state.route_prerequisite_kinds[0, route, stage])
            required = int(state.route_prerequisite_identity_masks[0, route, stage])
            if kind != int(hsm_types.RouteKind.FINESSE) or required != 1 << identity:
                continue
            count = int(state.route_candidate_counts[0, route, stage])
            candidates = tuple(
                state.route_candidate_card_ids[0, route, stage, :count].tolist()
            )
            obligations.add((
                int(state.route_focus_card_id[0, route]),
                int(state.route_prerequisite_owners[0, route, stage]),
                candidates,
            ))
    return obligations


def _assert_reused_stage(state, focus, original):
    """Require each new focus route to reuse G2 as an established Play.

    Args:
        state: State after the later clue has been selected.
        focus: Later clue's original recipient card.
        original: Bob's originally finessed G2 card.
    """
    # Dependency rows may grow, but their supplier must keep the old physical ID.
    routes = (state.route_variant_bits != 0) & (state.route_focus_card_id == focus)
    stages = routes[..., None] & (state.route_prerequisite_identity_masks == 1 << 11)
    assert bool(jnp.any(stages))
    assert bool(jnp.all(jnp.where(
        stages, state.route_prerequisite_kinds == int(hsm_types.RouteKind.PLAY), True
    )))
    assert bool(jnp.all(jnp.where(
        stages, state.route_candidate_card_ids[..., 0] == original, True
    )))
    assert bool(jnp.all(jnp.where(stages, state.route_candidate_counts == 1, True)))


@pytest.mark.jax
def test_later_clue_reuses_waiting_finesse_and_adds_one_new_connector():
    """Reuse Bob's waiting G2 while establishing Donald's blind G4 for G5."""
    # Bob already owes G2, although the actual green stack is still empty.
    machine, authority, first, original = _waiting_green_two_boundary()
    before = profile_actions(
        first.next_state, authority, jnp.asarray([[42]]),
        jnp.asarray([[True]]), machine.topology,
    )
    finesse = hsm_types.CardNoteKind.FINESSE
    assert int(before.evidence.card_note_masks[0, 1, 3, finesse]) == 1 << 11
    assert int(before.evidence.ready_masks[0, 1, 3, 2]) == 0

    # Bob's rank-five clue may add only Donald's G4 to the established chain.
    assert before.result.follows.tolist() == [[True]]
    assert before.evidence.finesse_route.tolist() == [[True]]
    after, second = semantic_test_fixtures.selected_turn(
        first.next_state, authority, 42, num_players=5
    )
    assert second.follows.tolist() == [True]
    assert int(second.next_state.hand_card_ids[0, 1, 3]) == original
    assert _finesse_obligations(first.next_state, 11)
    assert _finesse_obligations(second.next_state, 11) == _finesse_obligations(
        first.next_state, 11
    )
    _assert_reused_stage(
        second.next_state, int(second.next_state.hand_card_ids[0, 4, 3]), original
    )

    # Cathy cannot rule out her own older G4, so inspect Donald on his real turn.
    after, waited = semantic_test_fixtures.selected_turn(
        second.next_state, after, 0, num_players=5
    )
    assert waited.follows.tolist() == [True]
    response = profile_actions(
        waited.next_state, after, jnp.asarray([[0]]),
        jnp.asarray([[True]]), machine.topology,
    )
    assert int(response.evidence.card_note_masks[0, 1, 3, finesse]) == 1 << 11
    assert int(response.evidence.card_note_masks[0, 3, 3, finesse]) == 1 << 13
    assert int(response.evidence.ready_masks[0, 1, 3, 2]) == 0
    assert int(response.evidence.ready_masks[0, 3, 3, 2]) == 0
    assert not bool(jnp.any(response.result.capacity_overflow))


@pytest.mark.jax
def test_reuse_only_clue_does_not_count_the_original_finesse_again():
    """Reuse Bob's G2 for Donald's G4 without creating or recounting a duty."""
    # G1, G2, and G3 already form the entire prerequisite chain for G4.
    machine, authority, first, original = _waiting_green_two_boundary()
    inspected = profile_actions(
        first.next_state, authority, jnp.asarray([[36]]),
        jnp.asarray([[True]]), machine.topology,
    )
    assert inspected.result.follows.tolist() == [[True]]
    assert inspected.evidence.direct_route.tolist() == [[True]]
    assert inspected.evidence.finesse_route.tolist() == [[False]]
    assert inspected.evidence.minimum_value.tolist() == [[True]]
    after, second = semantic_test_fixtures.selected_turn(
        first.next_state, authority, 36, num_players=5
    )
    assert second.follows.tolist() == [True]
    assert _finesse_obligations(second.next_state, 11) == _finesse_obligations(
        first.next_state, 11
    )
    _assert_reused_stage(
        second.next_state, int(second.next_state.hand_card_ids[0, 3, 3]), original
    )

    # Cathy repeats the same rank-four clue: the old duty adds no new value.
    repeated = profile_actions(
        second.next_state, after, jnp.asarray([[31]]),
        jnp.asarray([[True]]), machine.topology,
    )
    assert repeated.result.follows.tolist() == [[True]]
    assert repeated.evidence.finesse_route.tolist() == [[False]]
    assert repeated.evidence.minimum_value.tolist() == [[False]]
    assert not bool(jnp.any(repeated.result.capacity_overflow))


@pytest.mark.jax
def test_reusing_an_old_finesse_does_not_allow_two_new_blind_connectors():
    """Reject G5 when an earlier G1 finesse still leaves G3 and G4 unknown."""
    # Bob has no blind slot, so Alice's first clue establishes Cathy's G1.
    hands = {
        0: (0, 5, 15, 20), 1: (1, 6, 16, 21),
        2: (2, 7, 12, 10), 3: (3, 8, 13, 11),
        4: (0, 5, 15, 14),
    }
    authority = semantic_test_fixtures.authority_boundary(
        5, hands, fireworks=(0, 0, 0, 0, 0)
    )
    authority = complete_deck(authority, hands)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 1].set(
            jax.nn.one_hot(jnp.asarray(hands[1]), 25)
        ),
        ranks_revealed=authority.ranks_revealed.at[0, 1, :, 1].set(1),
    )
    machine = h_group.HSM(game_topology.Topology.standard(5))
    state = machine.initialize(authority).replace(
        early_game_active=jnp.asarray([False])
    )
    authority, first = semantic_test_fixtures.selected_turn(
        state, authority, 39, num_players=5
    )
    assert first.follows.tolist() == [True]

    # G1 and Donald's clued G2 cannot excuse both remaining blind gaps.
    inspected = profile_actions(
        first.next_state, authority, jnp.asarray([[42]]),
        jnp.asarray([[True]]), machine.topology,
    )
    assert int(inspected.evidence.card_note_masks[
        0, 2, 3, hsm_types.CardNoteKind.FINESSE
    ]) == 1 << 10
    assert inspected.result.follows.tolist() == [[False]]
    assert inspected.evidence.finesse_route.tolist() == [[False]]
    _, rejected = semantic_test_fixtures.selected_turn(
        first.next_state, authority, 42, num_players=5
    )
    assert rejected.follows.tolist() == [False]
    assert not _finesse_obligations(rejected.next_state, 12)
    assert not _finesse_obligations(rejected.next_state, 13)


@pytest.mark.jax
def test_reused_and_new_finesses_become_required_from_the_actual_stacks():
    """Require the original G2 and later G4 only as real earlier cards play."""
    # Both real clues establish their duties while the green stack is empty.
    machine, authority, first, original = _waiting_green_two_boundary()
    authority, update = semantic_test_fixtures.selected_turn(
        first.next_state, authority, 42, num_players=5
    )
    state = update.next_state
    later = int(state.hand_card_ids[0, 3, 3])
    for action in (0, 0, 0, 4):
        # Cathy, Donald, and Emily discard; Alice then actually plays G1.
        authority, update = semantic_test_fixtures.selected_turn(
            state, authority, action, num_players=5
        )
        assert update.follows.tolist() == [True]
        state = update.next_state

    # Bob must honor the original duty; Donald's compacted G4 still waits.
    response_rule = int(rule_hierarchy.RuleKind.FINESSE_RESPONSE)
    bob = profile_actions(
        state, authority, jnp.asarray([[0, 7]]),
        jnp.asarray([[True, True]]), machine.topology,
    )
    assert int(state.hand_card_ids[0, 1, 3]) == original
    assert int(state.hand_card_ids[0, 3, 2]) == later
    assert int(bob.evidence.ready_masks[0, 1, 3, 2]) == 1 << 11
    assert int(bob.evidence.ready_masks[0, 3, 2, 2]) == 0
    assert bool(bob.evidence.rule_violations[0, 0, response_rule])
    assert bob.result.follows[0, 1].tolist() is True

    # Successful G2 and G3 plays, rather than elapsed turns, release G4.
    for action in (7, 6):
        authority, update = semantic_test_fixtures.selected_turn(
            state, authority, action, num_players=5
        )
        assert update.follows.tolist() == [True]
        state = update.next_state
    donald = profile_actions(
        state, authority, jnp.asarray([[0, 6]]),
        jnp.asarray([[True, True]]), machine.topology,
    )
    assert int(state.hand_card_ids[0, 3, 2]) == later
    assert int(donald.evidence.ready_masks[0, 3, 2, 2]) == 1 << 13
    assert bool(donald.evidence.rule_violations[0, 0, response_rule])
    assert donald.result.follows[0, 1].tolist() is True


def _draw_matching_green_two(authority):
    """Put the remaining G2 at the actual next draw without adding copies.

    Args:
        authority: Complete physical deck after the intervening real turns.

    Returns:
        Authority with two undrawn cards exchanged and every copy preserved.
    """
    # Read the engine's draw position instead of assuming how many cards moved.
    position = int(authority.num_cards_dealt[0])
    undrawn = jnp.argmax(authority.deck[0, position:].reshape(-1, 25), axis=-1)
    assert bool(jnp.any(undrawn == 11))
    matching = position + int(jnp.argmax(undrawn == 11))
    next_card, green_two = authority.deck[0, position], authority.deck[0, matching]
    return authority.replace(
        deck=authority.deck.at[0, position].set(green_two).at[0, matching].set(next_card)
    )


@pytest.mark.jax
@pytest.mark.parametrize("removal", (3, 7), ids=("discard", "failed_play"))
def test_removed_reused_finesse_cannot_recruit_a_matching_draw(removal):
    """Invalidate the dependent chain when its original waiting G2 leaves.

    Args:
        removal: Legal physical discard or premature unsuccessful play of G2.
    """
    # Establish both duties and pass through real turns without playing G1.
    machine, authority, first, original = _waiting_green_two_boundary()
    authority, update = semantic_test_fixtures.selected_turn(
        first.next_state, authority, 42, num_players=5
    )
    state = update.next_state
    for action in (0, 0, 0, 1):
        authority, update = semantic_test_fixtures.selected_turn(
            state, authority, action, num_players=5
        )
        assert update.follows.tolist() == [True]
        state = update.next_state

    # Even a violating removal is real; its matching draw gets a different ID.
    authority = _draw_matching_green_two(authority)
    authority, removed = semantic_test_fixtures.selected_turn(
        state, authority, removal, num_players=5
    )
    assert removed.follows.tolist() == [False]
    state = removed.next_state
    assert not bool(jnp.any(state.hand_card_ids == original))
    assert int(state.hand_card_ids[0, 1, 3]) != original
    assert int(jnp.argmax(authority.player_hands[0, 1, 3])) == 11

    # Neither dependent focus may recreate support for its own missing supplier.
    inspected = profile_actions(
        state, authority, jnp.asarray([[37]]),
        jnp.asarray([[True]]), machine.topology,
    )
    notes = inspected.evidence.card_note_masks
    assert int(notes[0, 1, 3, hsm_types.CardNoteKind.FINESSE]) == 0
    assert int(notes[0, 2, 2, hsm_types.CardNoteKind.PLAY]) == 0
    assert int(notes[0, 3, 2, hsm_types.CardNoteKind.FINESSE]) == 0
    assert int(notes[0, 4, 2, hsm_types.CardNoteKind.PLAY]) == 0
    assert inspected.result.follows.tolist() == [[False]]
    assert not bool(jnp.any(inspected.result.capacity_overflow))
