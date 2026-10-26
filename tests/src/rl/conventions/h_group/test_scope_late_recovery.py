"""Keep public knowledge usable after the final useful-copy calculation."""

from functools import partial

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import knowledge, records
from rl.conventions.h_group.game_topology import Topology
from rl.conventions.h_group.hsm_types import CardNoteKind
from tests.src.rl.conventions.h_group import record_support, scenario_support


_CONTEXT = jax.jit(partial(knowledge.prepare_context, topology=Topology.standard(2)))


def _three_useful_pairs_boundary():
    """Supply three ambiguous useful promises that fit the physical copies.

    Returns:
        A real deal with original touch records and physically valid literals.
    """
    # Three cards can physically occupy the two R2 and two Y2 copies. They
    # cannot all be distinct useful cards, even though no domain is singleton.
    game = scenario_support.Scenario(
        2, {0: (1, 1, 6, 10, 15), 1: (2, 3, 4, 11, 16)})
    words = jnp.asarray((66, 66, 66, 1024, 32768, 4, 8, 16, 2048, 65536),
                        jnp.uint32)
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    literal = ((words[:, None] & bits) != 0).reshape((1, 2, 5, 25))
    game.authority = game.authority.replace(
        card_knowledge=literal.astype(game.authority.card_knowledge.dtype))
    state = game.state.replace(literal_masks=game.state.literal_masks.at[0, :10].set(words))
    empty = (0, 0, 0, 0, 0)
    plan = record_support.touch_only_plan(
        state, ((66, 66, 66, 0, 0), empty), ((2, 2, 2, 0, 0), empty))
    game.state = records.insert(state, plan, plan.classification.follows)
    return game


@pytest.mark.jax
def test_late_useful_copy_conflict_preserves_grounded_plays_and_complete_notes():
    """Withdraw three competing promises only when their useful cohort fails."""
    game = _three_useful_pairs_boundary()
    context = _CONTEXT(game.state, game.authority)
    assert bool(context.physical.feasible.all())
    assert bool(context.feasible.all())
    assert context.support[0, 0, 0, :3].tolist() == [66, 66, 66]

    # The ordinary semantic graph can fit all three cards. The final useful
    # graph must discover the conflict and return settled physical knowledge.
    projected = knowledge.project_ready(context, game.state.clues, Topology.standard(2))
    assert projected.unresolved.tolist() == [False]
    assert not bool(context.simplified.any())
    assert projected.ready.simplified.tolist() == [[[True, True], [False, False]]]
    assert (projected.ready.support_masks[0, 0].tolist()
            == projected.ready.grounded_masks[0, 0].tolist())
    assert not bool(projected.ready.good_touch_masks[0, 0].any())
    assert not bool(projected.ready.required_masks[0, 0].any())
    game.state = game.state.replace(ready=projected.ready, unresolved=projected.unresolved)

    # Alice's ambiguous Two remains unplayable, while her literal G1 still
    # follows. Inspection must not recreate the discarded useful suppliers.
    actions = game.evaluate((5, 8))
    assert actions.follows.tolist() == [[False, True]]
    assert actions.violations.tolist() == [[True, False]]
    assert actions.unresolved.tolist() == [[False, False]]
    report = game.inspect_cards()
    assert bool(report.complete.card_notes.all())
    assert bool(report.complete.ready.all())
    assert report.card_note_masks[0, 0, :3, CardNoteKind.GOOD_TOUCH].tolist() == [0, 0, 0]
