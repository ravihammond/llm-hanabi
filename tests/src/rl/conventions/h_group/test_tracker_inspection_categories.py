"""Project current card categories without reviving exhaustive observer banks."""

from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import (
    discard_rules, inspection_boundary, records,
)
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import record_support, scenario_support


@lru_cache
def _boundary_projection(players):
    """Share the existing boundary consumer for one standard geometry.

    Args:
        players: Standard number of physical players in the declared boundary.

    Returns:
        The production diagnostic projection with only topology fixed.
    """
    # These tests supply declared inputs to a real consumer. They do not claim
    # that their hand-written cached words came from a genuine clue history.
    return jax.jit(partial(
        inspection_boundary.collect_boundary, topology=Topology.standard(players)))


def _public_stack_boundary(players, identity):
    """Build a public rank-one stack through the genuine physical environment.

    Args:
        players: Standard physical player count, from two through five.
        identity: Actual rank-one identity played by Alice's original first card.

    Returns:
        A genuine next-player boundary with the stated public rank-one stack.
    """
    # The public success is required; the unmarked opening card needs no trusted
    # convention verdict to establish its revealed identity and public stack.
    hand = 5 if players < 4 else 4
    cards = (identity,) + tuple(value for value in (0, 5, 10, 15, 20)
                               if value != identity)[:hand - 1]
    game = scenario_support.Scenario(players, {0: cards})
    result = game.advance(hand)
    assert result.capacity_overflow.tolist() == [False]
    assert result.unresolved.tolist() == [False]
    assert int(game.authority.fireworks[0, identity // 5].sum()) == 1
    assert int(game.authority.cur_player_idx[0].argmax()) == 1
    return game


@pytest.mark.jax
@pytest.mark.parametrize("players", (2, 3, 4, 5))
def test_known_trash_requires_every_current_supported_identity(players):
    """Preserve beliefs24's nonempty, partial, missing and foreign controls.

    Args:
        players: Original standard topology parameter from two through five.
    """
    # The current supported word represents all retained alternatives together:
    # R1 is dead, R1|Y1 has a live alternative, and empty support proves nothing.
    game = _public_stack_boundary(players, 0)
    state = record_support.prepared_state(players)
    words = [1, 33, 0, 1] + ([1] if players < 4 else [])
    ids = game.state.hand_card_ids.at[0, 1, 3].set(-1)
    support = state.ready.support_masks.at[0, :, 1].set(jnp.asarray(words, jnp.uint32))
    state = state.replace(hand_card_ids=ids,
        revealed_identities=game.state.revealed_identities,
        ready=state.ready.replace(support_masks=support))
    facts = discard_rules.actor_facts(state, game.authority)
    expected = [True, False, False, False] + ([True] if players < 4 else [])
    assert facts.known[0].tolist() == [expected] * players

    # A foreign observer's certain dead word cannot certify Bob's own mixed
    # possibilities. Removing Bob's own support cannot turn absence into proof.
    mixed = support.at[0, 1, 1, 0].set(jnp.uint32(33))
    changed = state.replace(ready=state.ready.replace(support_masks=mixed))
    facts = discard_rules.actor_facts(changed, game.authority)
    assert bool(facts.known[0, 0, 0])
    assert not bool(facts.known[0, 1, 0])
    absent = mixed.at[0, 1, 1].set(jnp.uint32(0))
    changed = state.replace(ready=state.ready.replace(support_masks=absent))
    facts = discard_rules.actor_facts(changed, game.authority)
    assert bool(facts.known[0, 0, 0])
    assert not bool(jnp.any(facts.known[0, 1]))


def _literal_trash_boundary():
    """Declare the original R1|Y1 and Y1 diagnostic words beside public Y1.

    Returns:
        Genuine geometry plus explicitly supplied current literal/cache premises.
    """
    # Bob's true originals are R1 and Y1, so both declared domains are physically
    # consistent. No accepted convention group or useful permission is supplied.
    game = scenario_support.Scenario(2, {
        0: (5, 10, 15, 20, 1), 1: (0, 5, 11, 16, 21),
    })
    result = game.advance(5)
    assert result.capacity_overflow.tolist() == [False]
    assert result.unresolved.tolist() == [False]
    state = record_support.prepared_state(2).replace(
        hand_card_ids=game.state.hand_card_ids,
        revealed_identities=game.state.revealed_identities)
    grounded = state.ready.grounded_masks.at[0, :, 1, :2].set(jnp.asarray((33, 32), jnp.uint32))
    literal = state.literal_masks.at[0, 5:7].set(jnp.asarray((33, 32), jnp.uint32))
    state = state.replace(literal_masks=literal, ready=state.ready.replace(
        grounded_masks=grounded, support_masks=grounded))
    assert state.clues.count.tolist() == [0]
    assert not bool(jnp.any(state.clues.accepted))
    return game, state


@pytest.mark.jax
def test_public_trash_remains_literal_when_no_convention_group_exists():
    """Keep projection88's exact literal33/32 and public-Trash32/32 categories."""
    # The producer projects the declared current facts through the same narrow
    # boundary contract used by canonical inspection, with no solver witness.
    game, state = _literal_trash_boundary()
    boundary = _boundary_projection(2)(state, game.authority)
    assert boundary.card_note_masks[0, 1, :2, 0].tolist() == [33, 32]
    assert boundary.card_note_masks[0, 1, :2, 8].tolist() == [32, 32]
    assert boundary.complete.card_notes[0, 1, :2, 8].tolist() == [True, True]
    assert not bool(jnp.any(boundary.card_note_masks[..., 1:8]))
    for name in ("literal_grounded_masks", "literal_trash_masks",
                 "route_slots_available", "good_touch_slots_available", "grounding"):
        assert not hasattr(state.ready, name), name
        assert not hasattr(boundary, name), name


def _expired_original_yellow_source(state):
    """Declare the original Y1 response without altering the public dead ledger.

    Args:
        state: Typed literal boundary with original6 known as publicly dead Y1.

    Returns:
        Current state retaining the original Y1 Finesse geometry and stale cache.
    """
    # This intentionally stale original obligation is the component premise.
    # Current projection must remove its present duty while retaining its origin.
    play = records.empty_play_routes(())
    play = records.make_play_routes(
        play.identities.at[0].set(6), play.alive.at[0].set(True),
        play.stage_identity_masks.at[0, 0].set(jnp.uint32(32)),
        play.stage_roles.at[0, 0].set(jnp.uint8(3)),
        play.candidate_ids.at[0, 0, 0].set(6), play.conditional)
    bank = state.clues
    stored = jax.tree.map(lambda table, value: table.at[0, 1, 0].set(value),
                          bank.play_routes, play)
    bank = bank.replace(count=jnp.asarray([1], jnp.int32),
        giver=bank.giver.at[0, 0].set(0), target=bank.target.at[0, 0].set(1),
        kind=bank.kind.at[0, 0].set(1), value=bank.value.at[0, 0].set(2),
        accepted=bank.accepted.at[0, 1, 0].set(True),
        focus_card_ids=bank.focus_card_ids.at[0, 1, 0].set(9), play_routes=stored)
    roles = state.ready.role_masks.at[0, 1, 1, 1, 0].set(jnp.uint32(32))
    ready = state.ready.ready_masks.at[0, 1, 1, 1, 0].set(jnp.uint32(32))
    roles = roles.at[0, 1, 1, 1, 2].set(jnp.uint32(32))
    ready = ready.at[0, 1, 1, 1, 2].set(jnp.uint32(32))
    return state.replace(clues=bank, ready=state.ready.replace(role_masks=roles, ready_masks=ready))


@pytest.mark.jax
def test_expired_original_yellow_duty_keeps_its_literal_trash_note():
    """Keep projection143's retired meaning/readiness and original literal Trash."""
    # Only the public Y1 stack retires this declared old identity. The original
    # supplier record itself remains intact; replacement membership is unrelated.
    game, state = _literal_trash_boundary()
    state = _expired_original_yellow_source(state)
    original = state.clues.play_routes
    assert state.ready.role_masks[0, 1, 1, 1, (0, 2)].tolist() == [32, 32]
    assert state.ready.ready_masks[0, 1, 1, 1, (0, 2)].tolist() == [32, 32]
    boundary = _boundary_projection(2)(state, game.authority)
    assert int(boundary.card_note_masks[0, 1, 1, 8]) == 32
    assert int(boundary.card_note_masks[0, 1, 1, 2]) == 0
    assert int(boundary.card_note_masks[0, 1, 1, 4]) == 0
    assert int(boundary.ready_masks[0, 1, 1, 0]) == 0
    assert int(boundary.ready_masks[0, 1, 1, 2]) == 0
    assert int(original.stage_identity_masks[0, 1, 0, 0, 0]) == 32
    assert original.candidate_ids[0, 1, 0, 0, 0].tolist() == [6, -1, -1, -1, -1]


@pytest.mark.jax
def test_public_yellow_play_retires_the_other_original_play_permission():
    """Retire an earned Y1 Play after another original Y1 is publicly played."""
    # A real Yellow clue earns Bob's original Y1 meaning and permission. The
    # unrelated Green clue returns Alice's turn without moving either Y1.
    game = scenario_support.Scenario(2, {
        0: (5, 10, 15, 20, 1), 1: (5, 11, 16, 21, 2),
    })
    for action in (11, 12):
        result = game.advance(action)
        assert result.follows.tolist() == [True]
        assert result.violations.tolist() == [False]
        assert result.capacity_overflow.tolist() == [False]
        assert result.unresolved.tolist() == [False]
    assert int(game.state.hand_card_ids[0, 1, 0]) == 5
    assert game.state.ready.role_masks[0, 1, 1, 0, 0].item() == 32
    assert game.state.ready.ready_masks[0, 1, 1, 0, 0].item() == 32

    # Public success retires the old duty even without trusting Alice's play.
    # Bob keeps the same card and its identity; the replacement belongs to Alice.
    result = game.advance(5)
    assert result.capacity_overflow.tolist() == [False]
    assert result.unresolved.tolist() == [False]
    assert game.authority.fireworks.sum(axis=-1).tolist() == [[0, 1, 0, 0, 0]]
    assert int(game.state.hand_card_ids[0, 1, 0]) == 5
    assert game.state.ready.support_masks[0, 1, 1, 0].item() == 32
    assert game.state.ready.role_masks[0, 1, 1, 0, 0].item() == 0
    assert game.state.ready.ready_masks[0, 1, 1, 0, 0].item() == 0
    boundary = _boundary_projection(2)(game.state, game.authority)
    assert boundary.card_note_masks[0, 1, 0, 8].item() == 32
    assert boundary.card_note_masks[0, 1, 0, 2].item() == 0
    assert boundary.ready_masks[0, 1, 0, 0].item() == 0


@pytest.mark.jax
def test_real_literal_known_card_has_identical_inspection_support():
    """Keep projection121's genuine known card and one requested legal play."""
    # Actual Rank1 then Red messages identify Alice's original R1. The redundant
    # intermediary clue is legal public information with no assumed trust.
    game = scenario_support.Scenario(2, {
        0: (0, 5, 10, 15, 20), 1: (1, 6, 11, 16, 21),
    })
    for action in (16, 15, 16, 10):
        result = game.advance(action)
        assert result.capacity_overflow.tolist() == [False]
        assert result.unresolved.tolist() == [False]
    boundary = _boundary_projection(2)(game.state, game.authority)
    assert int(game.state.hand_card_ids[0, 0, 0]) == 0
    assert game.authority.card_knowledge[0, 0, 0].reshape(-1).tolist() == [1.0] + [0.0] * 24
    assert int(game.state.ready.support_masks[0, 0, 0, 0]) == 1
    assert int(boundary.card_note_masks[0, 0, 0, 0]) == 1
    verdict = game.evaluate((5,))
    assert verdict.follows.tolist() == [[True]]
    assert verdict.violations.tolist() == [[False]]
    assert verdict.unresolved.tolist() == verdict.capacity_overflow.tolist() == [[False]]
