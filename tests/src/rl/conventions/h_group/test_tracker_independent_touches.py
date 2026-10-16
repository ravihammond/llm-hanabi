"""Keep independent touch charges separate from rejected focus proposals."""

from functools import partial

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import knowledge, records, scope_records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import record_support, scenario_support


_context = jax.jit(partial(knowledge.prepare_context, topology=Topology.standard(2)))


def _independent_red_touch_context(strong):
    """Supply the original two R1 touches and an incompatible G2 proposal.

    Args:
        strong: Whether the second independent touch promises a useful copy.

    Returns:
        Declared component state, shared knowledge and rejected focus views.
    """
    # Two physical R1 copies fit. Only the first is already promised useful;
    # their distinct original IDs prevent one card supplying both premises.
    game = scenario_support.Scenario(2, {
        0: (0, 0, 1, 6, 10), 1: (2, 3, 4, 7, 11)})
    words = jnp.asarray((1, 1, 66, 96, 1024, 4, 8, 16, 128, 2048), jnp.uint32)
    state = game.state.replace(literal_masks=game.state.literal_masks.at[0, :10].set(words))
    for masks, strengths in (((1, 0, 0, 0, 0), (2, 0, 0, 0, 0)),
                              ((0, 1, 0, 0, 0), (0, 2 if strong else 1, 0, 0, 0))):
        plan = record_support.touch_only_plan(state, (masks,) * 2, (strengths,) * 2)
        state = records.insert(state, plan, plan.classification.follows)
    game.state = state
    context = _context(state, game.authority)

    # Rejection of the separately proposed G2 focus does not select or erase
    # the touch-only records above. No incoming focus answer is supplied.
    scope = knowledge.select_inputs(context.inputs, (0, 0, 0))
    proposal = records.empty_play_routes(())
    proposal = records.make_play_routes(
        proposal.identities.at[0].set(11), proposal.alive.at[0].set(True),
        proposal.stage_identity_masks, proposal.stage_roles,
        proposal.candidate_ids, proposal.conditional)
    rejected = scope_records.views(proposal, records.empty_save_routes(()),
        jnp.int32(2), scope.raw, scope.original_dependencies, scope)
    return game, context, rejected


@pytest.mark.jax
@pytest.mark.parametrize("strong,expected", ((False, True), (True, False)))
def test_absent_focus_meanings_preserve_the_independent_original_touch(strong, expected):
    """Retain weak evidence without inventing a second useful Red1.

    Args:
        strong: Whether the new original touch makes another useful promise.
        expected: Hand-worked compatibility beside the existing useful Red1.
    """
    # The source supplies independent touch premises, rather than a publicly
    # admissible G2 clue touching R1. Keep that distinction at the current seam.
    game, context, rejected = _independent_red_touch_context(strong)
    assert not bool(rejected.possible.any())
    assert not bool(game.state.clues.play_routes.alive.any())
    assert not bool(game.state.clues.save_routes.alive.any())
    assert context.base.raw[0, 0, :3].tolist() == [1, 1, 66]
    assert context.base.strong[0, 0, :3].tolist() == [True, strong, False]
    assert bool(context.feasible[0, 0, 0]) is expected
    assert context.support[0, 0, 0, :3].tolist() == (
        [1, 1, 66] if expected else [0, 0, 0])
