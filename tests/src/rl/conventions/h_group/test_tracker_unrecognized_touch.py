"""Preserve independent useful touches without inventing a focused response."""

from functools import partial

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import knowledge, provenance
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support


_PREPARE = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(3)))


def _unrecognized_rank_three_boundary():
    """Declare private supplier interpretations beside independently clean Threes.

    Returns:
        Alice's actual turn with differently interpreted old Red suppliers.
    """
    game = scenario_support.Scenario(3, {
        0: (3, 8, 13, 18, 23), 1: (0, 1, 9, 14, 19),
        2: (2, 7, 12, 17, 22),
    })
    # The old color clues are literal Red. Alice and Cathy retain the real
    # R1/R2 suppliers; Bob privately believes R4/R5, which remain physically
    # possible in his concealed hand. Only native records are supplied here.
    state, bank = game.state, game.state.clues
    words = jnp.asarray(((1, 2), (8, 16), (1, 2)), jnp.uint32)
    ids = jnp.asarray((5, 6), jnp.int32)
    bank = bank.replace(
        count=bank.count.at[0].set(1), giver=bank.giver.at[0, 0].set(0),
        target=bank.target.at[0, 0].set(1),
        touched_card_ids=bank.touched_card_ids.at[0, 0, :2].set(ids),
        accepted=bank.accepted.at[0, :, 0].set(True),
        touch_masks=bank.touch_masks.at[0, :, 0, :2].set(words),
        touch_strength=bank.touch_strength.at[0, :, 0, :2].set(2),
        touch_dependencies=bank.touch_dependencies.at[0, :, 0, :2].set(
            provenance.card_bits(ids)))
    state = state.replace(clues=bank,
        literal_masks=state.literal_masks.at[0, ids].set(31),
        literal_positive=state.literal_positive.at[0, ids].set(True))
    game.authority = game.authority.replace(
        card_knowledge=game.authority.card_knowledge.at[0, 1, :2].set(
            (jnp.arange(25) < 5).astype(game.authority.card_knowledge.dtype)),
        colors_revealed=game.authority.colors_revealed.at[0, 1, :2, 0].set(1))
    prepared = _PREPARE(state, game.authority)
    assert prepared.unresolved.tolist() == [False]
    game.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return game


@pytest.mark.jax
def test_unrecognized_focus_keeps_only_its_independently_clean_touch():
    """Keep useful Threes when Bob cannot explain Alice's delayed Red3 meaning."""
    game = _unrecognized_rank_three_boundary()
    assert game.state.ready.support_masks[0, 1, 1, :2].tolist() == [8, 16]
    group = int(game.state.clues.count[0])

    # Alice can connect R1/R2 to Cathy's R3. Bob lacks both predecessors, so
    # he has no supported Play or Save route; all touched Threes are still
    # independently clean, with no existing promised duplicate or public Trash.
    update = game.advance(27)
    assert update.follows.tolist() == [True]
    assert update.unresolved.tolist() == [False]
    bank = game.state.clues
    assert int(bank.play_masks[0, 0, group]) & (1 << 2)
    assert int(bank.focus_masks[0, 1, group]) == 0
    assert not bool(bank.side_reserved_masks[0, 1, group].any())
    assert not bool(bank.side_reserved_dependencies[0, 1, group].any())
    threes = sum(1 << (5 * color + 2) for color in range(5))
    assert int(bank.touch_masks[0, 1, group, 0]) == threes
    assert not bool(game.state.ready.role_masks[0, 1, 2, 0].any())
