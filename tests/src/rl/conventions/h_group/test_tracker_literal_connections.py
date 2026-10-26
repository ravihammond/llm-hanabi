"""Reuse literally known suppliers without promising another useful copy."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import knowledge
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import (
    assertion_support, clue_rule_test_support, scenario_support,
)


def _literal_red_suppliers(both_known):
    """Prepare the original literal premises without inventing useful promises.

    Args:
        both_known: Know both original R1 copies or leave the second R1/R3.

    Returns:
        Actual Alice boundary with declared literal inputs and derived facts.
    """
    # Sources362/421 supplied these exact public literals before any accepted
    # clue. Keep those premises explicit; no stored Good Touch or role is set.
    game = scenario_support.Scenario(3, {
        0: (2, 8, 13, 18, 23), 1: (0, 0, 12, 17, 22),
        2: (1, 6, 11, 16, 21)})
    words = jnp.asarray((1, 1 if both_known else 5), jnp.uint32)
    allowed = ((words[:, None] >> jnp.arange(25, dtype=jnp.uint32)) & 1).astype(
        game.authority.card_knowledge.dtype)
    game.authority = game.authority.replace(
        card_knowledge=game.authority.card_knowledge.at[0, 1, :2].set(allowed),
        colors_revealed=game.authority.colors_revealed.at[0, 1, :2, 0].set(1))
    state = game.state.replace(
        literal_masks=game.state.literal_masks.at[0, 5:7].set(words),
        literal_positive=game.state.literal_positive.at[0, 5:7].set(True))
    prepared = jax.jit(knowledge.prepare_ready, static_argnames=("topology",))(
        state, game.authority, topology=Topology.standard(3))
    assert prepared.unresolved.tolist() == [False]
    game.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return game


@pytest.mark.jax
@pytest.mark.parametrize("both_known", (False, True), ids=("ambiguous-copy", "known-copies"))
def test_known_red_supplier_never_promises_its_other_original_copy(both_known):
    """Use known R1 for R2 while preserving each original's own permission.

    Args:
        both_known: Original ambiguous-copy control or two known R1 suppliers.
    """
    # A connected Red clue can use the first known R1. That cannot turn the
    # second card's remaining R3 possibility into a permission to play it.
    game = _literal_red_suppliers(both_known)
    if not both_known:
        assertion_support.assert_card_facts(
            game.state, 0, 6, grounded=5, support=5, play=0)
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, 15)
    assert diagnostic.meaning_identities[0, 1].item() == 2
    selected = game.advance(15)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name).tolist()
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]

    # Exact literal copies remain independently playable and duplicated without
    # a useful reservation. The ambiguous original retains its own wider word.
    assert game.state.hand_card_ids[0, 1, :2].tolist() == [5, 6]
    if not both_known:
        assertion_support.assert_card_facts(
            game.state, 0, 6, grounded=5, support=5, play=0)
        return
    for observer in (0, 1):
        for card in (5, 6):
            assertion_support.assert_card_facts(
                game.state, observer, card, grounded=1, support=1, play=1,
                good_touch=0, prompt=0, finesse=0, duplicated=1, ready_play=1)
