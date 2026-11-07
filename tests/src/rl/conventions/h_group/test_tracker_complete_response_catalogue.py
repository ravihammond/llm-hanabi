"""Keep ready Finesse and independent permissions in the complete catalogue."""

from collections import Counter
from functools import partial

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import (
    action_diagnostics, card_rules, discard_rules, knowledge, records)
from rl.conventions.h_group.game_topology import Topology
from rl.conventions.h_group.rule_hierarchy import RuleKind
from tests.src.rl.conventions.h_group import clue_rule_test_support, scenario_support


_prepare = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(2)))


def _declare_original_blue_duty(state, focus=10):
    """Supply the archived source's original B1 response in current records.

    Args:
        state: Real boundary whose original4 is B1.
        focus: Current original B2 focus, independent of its dealt hand position.

    Returns:
        State carrying the declared component relation, without supplied notes.
    """
    # This prior relationship is an explicit component input, not a claim that
    # the incidental setup moves admitted a two-player blind connection.
    bank = state.clues
    group = int(bank.count[0])
    empty = records.empty_play_routes((1, 2))
    route = records.make_play_routes(
        empty.identities.at[..., 0].set(21), empty.alive.at[..., 0].set(True),
        empty.stage_identity_masks.at[..., 0, 0].set(1 << 20),
        empty.stage_roles.at[..., 0, 0].set(3),
        empty.candidate_ids.at[..., 0, 0, 0].set(4), empty.conditional)
    routes = jax.tree.map(lambda table, value: table.at[:, :, group].set(value),
                          bank.play_routes, route)
    bank = bank.replace(count=bank.count.at[0].set(group + 1),
        giver=bank.giver.at[0, group].set(0), target=bank.target.at[0, group].set(1),
        kind=bank.kind.at[0, group].set(0), value=bank.value.at[0, group].set(4),
        touched_card_ids=bank.touched_card_ids.at[0, group, 0].set(focus),
        focus_card_ids=bank.focus_card_ids.at[0, :, group].set(focus),
        accepted=bank.accepted.at[0, :, group].set(True), play_routes=routes)
    return state.replace(clues=bank)


def _complete_legal_response_boundary():
    """Build a real R1 stack beside the source's declared literal knowledge.

    Returns:
        Actual Alice turn with native prepared B1 duty, R1 Trash and known W1.
    """
    # Public moves spend a clue and play Bob's R1. His replacement B2 leaves
    # exactly the original source's five colors and ranks2/5 for actual legality.
    game = scenario_support.Scenario(
        2, {0: (0, 5, 10, 15, 20), 1: (4, 6, 11, 16, 0)}, draws=(21,))
    for action in (13, 9):
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert game.state.hand_card_ids[0, 1].tolist() == [5, 6, 7, 8, 10]

    # Like the historical component, declare knowledge of R1 and W1, plus the
    # old Blue focus's literal color. Every word includes its actual identity.
    state = _declare_original_blue_duty(game.state)
    for owner, slot, original, word in ((0, 0, 0, 1), (0, 3, 3, 1 << 15),
                                        (1, 4, 10, 31 << 20)):
        allowed = ((jnp.uint32(word) >> jnp.arange(25, dtype=jnp.uint32)) & 1)
        game.authority = game.authority.replace(card_knowledge=
            game.authority.card_knowledge.at[0, owner, slot].set(
                allowed.astype(game.authority.card_knowledge.dtype)))
        state = state.replace(literal_masks=state.literal_masks.at[0, original].set(
            jnp.uint32(word)))
    state = state.replace(literal_positive=state.literal_positive.at[0, 10].set(True))
    prepared = _prepare(state, game.authority)
    assert prepared.unresolved.tolist() == [False]
    game.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return game


def _final_turn_response_boundary():
    """Declare a copy-consistent exhausted counterpart of the old final turn.

    Returns:
        Current native B1 duty beside a live R5 and the actor's final public turn.
    """
    # With the deck empty, an R1-only board would make R5 dead, while Red4
    # would make it playable. Red3 plus an actual held R4 keeps Five Save live.
    hands = {0: (0, 5, 3, 15, 20), 1: (4, 6, 11, 16, 21)}
    game = scenario_support.Scenario(2, hands)
    remaining = Counter({identity: (3, 2, 2, 2, 1)[identity % 5]
                         for identity in range(25)})
    remaining.subtract(identity for hand in hands.values() for identity in hand)
    remaining.subtract(range(3))
    assert min(remaining.values()) >= 0
    discarded = tuple(identity for identity in range(25)
                      for _ in range(remaining[identity]))
    assert len(discarded) == 37
    boundary = game.authority
    pile = jax.nn.one_hot(jnp.asarray(discarded, jnp.int32), 25).reshape(1, 37, 5, 5)
    pile = pile.astype(boundary.discard_pile.dtype)
    game.authority = boundary.replace(
        deck=jnp.zeros_like(boundary.deck),
        discard_pile=boundary.discard_pile.at[:, :37].set(pile),
        fireworks=boundary.fireworks.at[0, 0, :3].set(1),
        info_tokens=jnp.zeros_like(boundary.info_tokens).at[0, 0].set(1),
        num_cards_dealt=jnp.full_like(boundary.num_cards_dealt, 50),
        num_cards_discarded=jnp.full_like(boundary.num_cards_discarded, 37),
        remaining_deck_size=jnp.zeros_like(boundary.remaining_deck_size),
        last_round_count=jnp.full_like(boundary.last_round_count, 2),
        score=jnp.full_like(boundary.score, 3))
    assert int(game.authority.player_hands[0, 0, 2].argmax()) == 3
    unavailable = card_rules.dead_mask(game.authority) | card_rules.playable_mask(game.authority)
    assert not bool(unavailable[0] & (1 << 4))

    # These are declared public/component premises, not a fabricated replay.
    # Native preparation, followed by the real final event, owns every result.
    for owner, slot, word in ((0, 0, 1), (0, 3, 1 << 15), (1, 4, 31 << 20)):
        bits = (jnp.uint32(word) & (jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32))) != 0
        game.authority = game.authority.replace(card_knowledge=
            game.authority.card_knowledge.at[0, owner, slot].set(
                bits.astype(game.authority.card_knowledge.dtype)))
    state = game.operations.initialize(game.authority)
    state = _declare_original_blue_duty(state, focus=9)
    state = state.replace(literal_positive=state.literal_positive.at[0, 9].set(True))
    prepared = _prepare(state, game.authority)
    assert prepared.unresolved.tolist() == [False]
    game.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return game


@pytest.mark.jax
@pytest.mark.parametrize("final_turn", (False, True), ids=("ordinary", "final-turn"))
def test_ready_finesse_allows_independent_cards_and_protective_clues(final_turn):
    """Permit B1 beside ordinary choices, including a final-turn Five Save.

    Args:
        final_turn: The ordinary or final exhausted-deck response control.
    """
    # Both controls keep ordinary cards; only the final board qualifies the Save.
    game = _final_turn_response_boundary() if final_turn else _complete_legal_response_boundary()
    _, _, legal = scenario_support._actor_inputs(game.authority, game.environment)
    expected_legal = [True] * 15 + [False, True, False, False, True, False]
    assert legal.tolist() == expected_legal
    assert game.authority.fireworks.sum(-1).tolist() == [[3 if final_turn else 1, 0, 0, 0, 0]]
    result = game.evaluate(tuple(range(21)))
    _, diagnostic = clue_rule_test_support.inspect_clue(game, 19)
    allowed = jnp.asarray([0, 8, 9])
    assert result.follows[0, allowed].tolist() == [True] * 3
    assert result.violations[0, allowed].tolist() == [False] * 3
    assert bool(result.follows[0, 19]) is final_turn
    assert bool(result.violations[0, 19]) is not final_turn
    # An out-of-order discard and a played-out R1 still violate their own rules.
    assert result.violations[0, jnp.asarray([1, 5])].tolist() == [True, True]
    assert not bool((result.follows | result.violations)[0, ~legal.astype(jnp.bool_)].any())
    assert result.capacity_overflow.tolist() == result.unresolved.tolist() == [[False] * 21]

    # The same original facts explain each independent following action.
    actions = jnp.asarray([[0, 8]], jnp.int32)
    facts = card_rules.prepare_plays(game.state, game.authority, actions,
                                     jnp.ones((1, 2), jnp.bool_), Topology.standard(2))
    assert int(game.state.ready.support_masks[0, 0, 0, 0]) == 1
    assert facts.known.tolist() == [[False, True]]
    discarded = discard_rules.prepare_discards(
        game.state, game.authority, actions, jnp.ones((1, 2), jnp.bool_), Topology.standard(2))
    assert discarded.known.tolist() == [[True, False]]
    names = action_diagnostics.ACTION_FACT_NAMES
    for name in ("five_save_meaning", "save_principle"):
        assert diagnostic.facts[..., names.index(name)].tolist() == [final_turn], name
    assert diagnostic.rule_violations[..., RuleKind.FOCUSED_CLUE].tolist() == [not final_turn]
    assert diagnostic.rule_violations[..., RuleKind.FINESSE_RESPONSE].tolist() == [False]
    selected = game.advance(9)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.state.revealed_identities[0, 4]) == 20
    if final_turn:
        assert bool(game.authority.terminal[0])
        assert int(game.authority.last_round_count[0]) == 3
        assert int(game.authority.num_cards_dealt[0]) == 50
        assert game.state.hand_card_ids[0, 0].tolist() == [0, 1, 2, 3, -1]
