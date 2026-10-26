"""Preserve old independent meanings when a new scoped meaning cannot fit."""

from functools import partial

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import knowledge, records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support


_prepare = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(2)))


def _retain_private_red_identities(state):
    """Declare only Bob's original counterfactual retired Red2/3/4 identities.

    Args:
        state: Returned genuine history containing an independent Yellow Play.

    Returns:
        Same public literal ledger with an explicit private component premise.
    """
    # The original archived guard excludes the actual R1. It cannot be honest
    # public literal evidence; current observer-local identity records express
    # that supplied premise without altering anyone else's real public clues.
    bank = state.clues
    slot = int(bank.count[0])
    old = bank.play_routes
    routes = records.make_play_routes(
        old.identities.at[0, 1, slot, :3].set(jnp.asarray((1, 2, 3), jnp.int8)),
        old.alive.at[0, 1, slot, :3].set(True), old.stage_identity_masks,
        old.stage_roles, old.candidate_ids, old.conditional)
    routes = routes.replace(retired=routes.retired.at[0, 1, slot, :3].set(True))
    bank = bank.replace(count=bank.count.at[0].set(slot + 1),
        giver=bank.giver.at[0, slot].set(0), target=bank.target.at[0, slot].set(1),
        focus_card_ids=bank.focus_card_ids.at[0, 1, slot].set(5),
        accepted=bank.accepted.at[0, 1, slot].set(True), play_routes=routes)
    return state.replace(clues=bank)


def _private_nonplayable_red_boundary():
    """Keep the real Yellow Play beside Bob's declared private retired identity.

    Returns:
        Alice's actual Red-clue boundary and the genuine older Yellow group.
    """
    # Yellow teaches only Bob's original Y1. His next incidental legal Rank5
    # advances the actual actor without positively touching his original R1.
    game = scenario_support.Scenario(2, {
        0: (1, 7, 12, 18, 24), 1: (0, 5, 13, 17, 22)})
    old_group = int(game.state.clues.count[0])
    assert game.advance(11).follows.tolist() == [True]
    incidental = game.advance(19)
    assert incidental.capacity_overflow.tolist() == incidental.unresolved.tolist() == [False]
    state = _retain_private_red_identities(game.state)
    projected = _prepare(state, game.authority)
    assert projected.unresolved.tolist() == [False]
    game.state = state.replace(ready=projected.ready, unresolved=projected.unresolved)
    assert not bool(game.state.literal_positive[0, 5])
    return game, old_group


@pytest.mark.jax
def test_new_red_meaning_does_not_erase_the_recipient_previous_yellow_play():
    """Keep private identity evidence and a genuine independent old Play."""
    # The archived fallback uses a counterfactual private interpretation.
    # Supply that premise as current retired identity records, keeping the
    # independent Yellow Play and actual incoming Red event genuinely produced.
    game, old_group = _private_nonplayable_red_boundary()
    facts = game.state.ready
    assert game.state.unresolved.tolist() == [False]
    assert facts.support_masks[0, 1, 1, :2].tolist() == [14, 32]
    assert facts.good_touch_masks[0, 1, 1, :2].tolist() == [0, 32]
    assert facts.role_masks[0, 1, 1, 0].tolist() == [0] * 6
    assert int(facts.role_masks[0, 1, 1, 1, 0]) == 32

    # The giver can justify Red1 from her own legitimate view. That verdict
    # cannot turn Bob's incompatible private Red2/3/4 into a new Red1 promise.
    group = int(game.state.clues.count[0])
    selected = game.advance(10)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.state.literal_masks[0, 5]) == 31
    assert game.state.hand_card_ids[0, 1, :2].tolist() == [5, 6]
    bank = game.state.clues
    assert int(bank.play_routes.masks[0, 0, group]) == 1
    assert int(bank.play_routes.masks[0, 1, group]) == 0
    assert int(bank.save_routes.masks[0, 1, group]) == 0
    assert not bool(bank.touch_masks[0, 1, group].any())
    assert bool(bank.accepted[0, 1, old_group])
    assert int(bank.play_routes.masks[0, 1, old_group]) == 32
    facts = game.state.ready
    assert facts.support_masks[0, 1, 1, :2].tolist() == [14, 32]
    assert facts.good_touch_masks[0, 1, 1, :2].tolist() == [0, 32]
    assert facts.role_masks[0, 1, 1, 0].tolist() == [0] * 6
    assert int(facts.role_masks[0, 1, 1, 1, 0]) == 32
    assert game.evaluate((5,)).follows.tolist() == [[False]]
