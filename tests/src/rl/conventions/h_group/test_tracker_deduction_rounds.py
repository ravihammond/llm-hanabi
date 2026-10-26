"""Keep four original SELF deductions ahead of each foreign scope's reading."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import knowledge, records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import record_support, scenario_support


_PREPARE_CONTEXT = jax.jit(partial(
    knowledge.prepare_context, topology=Topology.standard(2)))


def _reverse_chain_records(state):
    """Declare four ordered local clauses and the original final Prompt pin.

    Args:
        state: Two occupied component frames sharing the same original card IDs.

    Returns:
        Native clue records, with the pin accepted only in the first game.
    """
    # Source constraint_workspace246 supplies component relationships directly.
    # Each two-alternative clause keeps its own Red/Yellow focus and supplier;
    # no product of separate clues or fabricated public admission is claimed.
    bank, old = state.clues, state.clues.play_routes
    identities, alive = old.identities, old.alive
    masks, roles, originals = old.stage_identity_masks, old.stage_roles, old.candidate_ids
    for group, rank in enumerate((4, 3, 2, 1)):
        identities = identities.at[:, 0, group, :2].set(jnp.asarray((rank, rank + 5), jnp.int8))
        alive = alive.at[:, 0, group, :2].set(True)
        words = jnp.asarray((1 << (rank - 1), 1 << (rank + 4)), jnp.uint32)
        masks = masks.at[:, 0, group, :2, 0].set(words)
        roles = roles.at[:, 0, group, :2, 0].set(1)
        originals = originals.at[:, 0, group, :2, 0, 0].set(rank - 1)

    # The still-held R2 focus has an expired role, while its original R1 Prompt
    # remains a relation. Retirement must not add a second useful R2 promise.
    routes = records.make_play_routes(
        identities.at[:, 0, 4, 0].set(1), alive.at[:, 0, 4, 0].set(True),
        masks.at[:, 0, 4, 0, 0].set(1), roles.at[:, 0, 4, 0, 0].set(2),
        originals.at[:, 0, 4, 0, 0, 0].set(0), old.conditional)
    routes = routes.replace(retired=routes.retired.at[:, 0, 4, 0].set(True))
    accepted = bank.accepted.at[:, 0, :4].set(True).at[0, 0, 4].set(True)
    return bank.replace(count=jnp.full((2,), 5, jnp.int32),
        giver=bank.giver.at[:, :4].set(1).at[:, 4].set(0),
        target=bank.target.at[:, :4].set(0).at[:, 4].set(1),
        focus_card_ids=bank.focus_card_ids.at[:, 0, :5].set(
            jnp.asarray((4, 3, 2, 1, 5), jnp.int32)),
        accepted=accepted, play_routes=routes)


def _reverse_chain_boundaries():
    """Keep each declared domain compatible with one genuine standard deal.

    Returns:
        Two native component states and matching physically dealt authorities.
    """
    # Both Red and Yellow remain ordinary possibilities for Alice's five ranks.
    # Bob's known R2 and Green cards consume only their actual standard copies.
    dealt = scenario_support.arranged_authority(
        2, {0: (0, 1, 2, 3, 4), 1: (1, 10, 11, 12, 13)})
    boundary = jax.tree.map(lambda value: jnp.stack((value, value)), dealt)
    words = jnp.asarray((33, 66, 132, 264, 528, 2, 1024, 2048, 4096, 8192), jnp.uint32)
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    literal = ((words[:, None] & bits) != 0).reshape((2, 5, 25))
    boundary = boundary.replace(card_knowledge=jnp.broadcast_to(
        literal, boundary.card_knowledge.shape).astype(boundary.card_knowledge.dtype))
    state = record_support.prepared_state(2, batch_size=2)
    state = state.replace(literal_masks=state.literal_masks.at[:, :10].set(words))
    return state.replace(clues=_reverse_chain_records(state)), boundary


@pytest.mark.jax
def test_four_self_rounds_preserve_order_before_each_foreign_scope_consumes_them():
    """Retain the bounded chain using current SELF-before-foreign order."""
    # The reversed group order makes each SELF round expose only one more rank.
    # A neighboring game retains the same payload but rejects the final R1 pin.
    state, boundary = _reverse_chain_boundaries()
    assert state.clues.focus_card_ids[:, 0, :5].tolist() == [[4, 3, 2, 1, 5]] * 2
    assert state.clues.accepted[:, 0, :5].tolist() == [[True] * 5, [True] * 4 + [False]]
    assert state.clues.play_routes.retired[:, 0, 4, 0].tolist() == [True, True]
    assert state.clues.play_routes.candidate_ids[0, 0, :5, 0, 0, 0].tolist() == [3, 2, 1, 0, 0]
    context = _PREPARE_CONTEXT(
        state, boundary, observer_ids=jnp.zeros((2, 1), jnp.int32))
    expected = np.asarray(((1, 66, 132, 264, 528), (1, 2, 132, 264, 528),
                           (1, 2, 4, 264, 528), (1, 2, 4, 8, 528)), np.uint32)
    assert context.self_support.shape[:3] == (4, 2, 1)
    np.testing.assert_array_equal(context.self_support[:, 0, 0, :5], expected)
    untouched = np.asarray((33, 66, 132, 264, 528), np.uint32)
    np.testing.assert_array_equal(context.self_support[:, 1, 0, :5],
                                  np.broadcast_to(untouched, (4, 5)))

    # Foreign consumes the current fourth SELF result before its own local
    # joins. That reveals R5 there, while SELF gets no fifth promotion itself.
    assert context.support[0, 0, 0, :5].tolist() == [1, 2, 4, 8, 528]
    assert context.support[0, 0, 1, :5].tolist() == [1, 2, 4, 8, 16]
    assert context.support[1, 0, :, :5].tolist() == [untouched.tolist()] * 2
    assert context.feasible.tolist() == [[[True, True]]] * 2
    assert context.inputs.ground[0, 0, 0, :5].tolist() == untouched.tolist()
    assert state.literal_masks[:, :5].tolist() == [untouched.tolist()] * 2
