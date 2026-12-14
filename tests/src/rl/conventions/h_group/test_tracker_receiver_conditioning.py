"""Recompute receiver consequences while considering a correcting clue."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import authority, card_rules, conditioning, knowledge
from rl.conventions.h_group import receiver_decisions
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    catalogue_for,
    inspect_scenario_report,
)


def _last_white_one_game():
    """Reach a false reservation of the last W1 through real public actions.

    Returns:
        Alice's actual boundary and its completed public action history.
    """
    # Four public plays establish every One except White. Alice then discards
    # two W1 copies, so Cathy's wrong W1 focus excludes her real side copy.
    game = scenario_support.Scenario(
        3,
        {0: (0, 20, 15, 15, 4),
         1: (5, 9, 11, 17, 22),
         2: (10, 16, 1, 15, 20)},
        draws=(18, 6, 19, 21, 12, 17),
    )
    history = []
    for action in (5, 5, 5, 5, 29, 29, 0, 29, 29, 0, 20, 29):
        update = game.advance(action)
        history.append(action)
        assert update.unresolved.tolist() == [False]
        assert update.capacity_overflow.tolist() == [False]
        if len(history) == 11:
            assert update.violations.tolist() == [True]

    # Verify the arranged premises before asking for any new conditioner field.
    assert game.authority.fireworks.sum(-1).tolist() == [[1, 1, 1, 0, 1]]
    assert int(game.authority.discard_pile.sum(axis=1)[0, 3, 0]) == 2
    assert int(jnp.argmax(game.authority.cur_player_idx[0])) == 0
    return game, history


@partial(jax.jit, static_argnames=("actor_only",))
def _condition_white(state, before, actor_only=True):
    """Consider White through either existing conditioning profile.

    Args:
        state: Tracker returned by the actual public history.
        before: Matching authority before Alice chooses her correcting clue.
        actor_only: Whether to request Alice's column or every observer.

    Returns:
        Production conditioned facts without applying a public transition.
    """
    # The candidate supplies positive and negative literals to the affected
    # receiver scope, while the caller retains its original decision boundary.
    topology = Topology.standard(3)
    observers = jnp.asarray([[0]], jnp.int32) if actor_only else None
    original = knowledge.prepare_context(
        state, before, topology, observer_ids=observers)
    clue = authority.decode_clue(
        state, before, jnp.asarray([18]), jnp.asarray([True]), topology)
    return conditioning.condition_prepared(state, before, clue, topology, original)


@pytest.mark.jax
@pytest.mark.parametrize("actor_only", (True, False), ids=("actor_only", "all_observers"))
def test_candidate_correction_releases_the_receivers_reservation(actor_only):
    """Release the mistaken W1 promise while evaluating a correcting clue.

    Args:
        actor_only: Whether the actual caller needs only the giver's column.
    """
    # The candidate is evaluated against a genuine returned boundary. It must
    # leave that boundary untouched while withdrawing its old W1 reservation.
    game, history = _last_white_one_game()
    original = game.state
    saved = tuple(np.asarray(word).copy() for word in jax.tree.leaves(original))
    changed = _condition_white(original, game.authority, actor_only)
    facts = original.ready
    if actor_only:
        facts = jax.tree.map(lambda word: word[:, :1], facts)
    facts = facts.replace(support_masks=changed.support_masks,
                          grounded_masks=changed.grounded_masks, receiver=changed.receiver)
    decision = receiver_decisions.current(
        facts, card_rules.dead_mask(game.authority), card_rules.playable_mask(game.authority),
        card_rules.remaining_copies(game.authority))
    white_one, blue_one = 1 << 15, 1 << 20
    assert int(decision.good_touch_masks[0, 0, 2, 2]) == white_one
    assert int(decision.duplicated_masks[0, 0, 2, 2]) & white_one == 0
    assert int(decision.support_masks[0, 0, 2, 3]) & white_one == 0
    assert int(decision.support_masks[0, 0, 2, 3]) & blue_one != 0
    for actual, expected in zip(jax.tree.leaves(original), saved):
        np.testing.assert_array_equal(actual, expected)

    # The same selected White clue must work through the canonical public path.
    update = game.advance(18)
    history.append(18)
    assert update.follows.tolist() == [True]
    assert update.unresolved.tolist() == [False]
    report = inspect_scenario_report(game, history, catalogue_for(3))
    cathy = next(hand for hand in report.snapshot["hands"] if hand["seat"] == 2)
    assert "W2" in cathy["cards"][0]["meanings"]["play"]
    assert cathy["cards"][2]["meanings"]["prompt"] == ["W1"]
    assert cathy["cards"][2]["ready"]["prompt"] == ["W1"]
