"""Keep independent outside evidence when recipient interpretations simplify."""

from functools import partial

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import authority, knowledge, records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import clue_rule_test_support, scenario_support


_PREPARE_TWO = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(2)))
_CONTEXT_TWO = jax.jit(partial(knowledge.prepare_context, topology=Topology.standard(2)))


def _independent_outside_boundary():
    """Earn an outside Rank1 fact before adding the source's private bad inputs.

    Returns:
        Alice's real turn with an independently known original1 Green1.
    """
    # Actual Red1 creates the public predecessor. Bob's real Rank1 clue then
    # gives Alice independently playable evidence unrelated to his later Twos.
    game = scenario_support.Scenario(2, {
        0: (0, 10, 15, 20, 12), 1: (1, 6, 11, 24, 23),
    }, draws=(3,))
    played = game.advance(5)
    assert played.capacity_overflow.tolist() == played.unresolved.tolist() == [False]
    given = game.advance(15)
    assert given.follows.tolist() == [True] and given.violations.tolist() == [False]
    assert given.capacity_overflow.tolist() == given.unresolved.tolist() == [False]
    assert int(game.authority.cur_player_idx[0].argmax()) == 0
    assert int(game.state.hand_card_ids[0, 0, 0]) == 1
    return game


def _retain_private_recipient_pairs(game):
    """Declare only Bob's old R2/R3, R2/R4 and R2/R5 identity restrictions.

    Args:
        game: Genuine public boundary with independently earned Alice evidence.
    """
    # Source semantic_examples611 deliberately supplies private recipient
    # constraints. They are current retired identity records, never false public
    # literal clues or a fabricated permission cache for another observer.
    state, bank = game.state, game.state.clues
    old, first = bank.play_routes, int(bank.count[0])
    identities, alive = old.identities, old.alive
    for offset, pair in enumerate(((1, 2), (1, 3), (1, 4))):
        group, original = first + offset, 5 + offset
        identities = identities.at[0, 1, group, :2].set(jnp.asarray(pair, jnp.int8))
        alive = alive.at[0, 1, group, :2].set(True)
        bank = bank.replace(giver=bank.giver.at[0, group].set(0),
            target=bank.target.at[0, group].set(1),
            focus_card_ids=bank.focus_card_ids.at[0, 1, group].set(original),
            accepted=bank.accepted.at[0, 1, group].set(True))
    routes = records.make_play_routes(identities, alive, old.stage_identity_masks,
        old.stage_roles, old.candidate_ids, old.conditional)
    routes = routes.replace(retired=old.retired.at[0, 1, first:first + 3, :2].set(True))
    state = state.replace(clues=bank.replace(count=bank.count.at[0].add(3),
                                            play_routes=routes))
    prepared = _PREPARE_TWO(state, game.authority)
    assert prepared.unresolved.tolist() == [False]
    assert prepared.ready.support_masks[0, 1, 1, :3].tolist() == [6, 10, 18]
    game.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)


@pytest.mark.jax
def test_recipient_hall_failure_simplifies_without_erasing_outside_evidence():
    """Keep a clue usable when the recipient's old private meanings conflict."""
    # The private constraints fit before Rank2. Independent actual Rank1
    # evidence remains positive, preventing blanket fact erasure from passing.
    game = _independent_outside_boundary()
    _retain_private_recipient_pairs(game)
    names = ("support_masks", "good_touch_masks", "role_masks", "ready_masks")
    outside = {name: getattr(game.state.ready, name)[0, 0, 0, 0].tolist() for name in names}
    assert outside["good_touch_masks"] != 0
    assert outside["role_masks"][0] != 0 and outside["ready_masks"][0] != 0
    players, actions, legal = clue_rule_test_support._clue_request(game, 16)
    clue = authority.decode_clue(game.state, game.authority, actions, legal,
                                Topology.standard(players))
    assert (int(clue.giver[0]), int(clue.target[0]), int(clue.kind[0]),
            int(clue.value[0])) == (0, 1, 1, 1)
    assert clue.touched_card_ids.tolist() == [[5, 6, 7, -1, -1]]
    group = int(game.state.clues.count[0])
    selected = game.advance(16)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    assert selected.capacity_overflow.tolist() == [False]
    assert game.state.clues.accepted[0, :, group].tolist() == [True, True]

    # Three contextual R2 cards cannot fit two copies. Ordinary card reasoning
    # remains possible, and the independent outside observer keeps its evidence.
    context = _CONTEXT_TWO(game.state, game.authority)
    assert bool(context.physical.feasible.all())
    assert context.feasible.tolist() == [[[True, True], [True, True]]]
    assert game.state.ready.simplified.tolist() == [[[False, False], [True, True]]]
    assert (game.state.ready.support_masks[0, 1].tolist()
            == game.state.ready.grounded_masks[0, 1].tolist())
    for name in names:
        assert getattr(game.state.ready, name)[0, 0, 0, 0].tolist() == outside[name], name
    assert int(game.state.hand_card_ids[0, 0, 0]) == 1
    assert not bool(game.state.ready.good_touch_masks[0, 1].any())
    assert not bool(game.state.ready.role_masks[0, 1].any())
    result = game.evaluate((5,))
    assert result.follows.tolist() == [[False]]
    assert result.violations.tolist() == [[True]]
    assert result.unresolved.tolist() == [[False]]
    assert result.capacity_overflow.tolist() == [[False]]
