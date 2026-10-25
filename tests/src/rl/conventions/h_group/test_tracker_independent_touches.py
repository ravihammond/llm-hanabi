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
@pytest.mark.parametrize("strong", (False, True), ids=("weak-side", "conflicting-promises"))
def test_absent_focus_meanings_preserve_the_independent_original_touch(strong):
    """Keep independent weak evidence and simplify conflicting useful promises.

    Args:
        strong: Whether the new original touch makes another useful promise.
    """
    # The source supplies independent touch premises, rather than a publicly
    # admissible G2 clue touching R1. Keep that distinction at the current seam.
    game, context, rejected = _independent_red_touch_context(strong)
    assert not bool(rejected.possible.any())
    assert not bool(game.state.clues.play_routes.alive.any())
    assert not bool(game.state.clues.save_routes.alive.any())
    assert context.base.raw[0, 0, :3].tolist() == [1, 1, 66]
    assert context.base.strong[0, 0, :3].tolist() == [True, strong, False]
    assert bool(context.physical.feasible.all())
    assert bool(context.feasible.all())
    assert bool(context.simplified[0, 0, 0]) is strong
    assert context.support[0, 0, 0, :3].tolist() == [1, 1, 66]

    # Impossible useful-copy promises withdraw together. Their physically
    # possible original cards and immutable records still survive for later
    # reconsideration; a rejected unrelated focus supplies no repair evidence.
    result = knowledge.project_ready(context, game.state.clues, Topology.standard(2))
    assert result.unresolved.tolist() == [False]
    assert bool(result.ready.simplified[0, 0, 0]) is strong
    if strong:
        assert bool((context.support[0, 0, 0] == context.inputs.ground[0, 0, 0]).all())
        assert not bool(context.dependencies[0, 0, 0].any())
        assert not bool(context.sources.masks[0, 0, 0].any())
        for field in ("good_touch_masks", "role_masks", "ready_masks", "required_masks"):
            assert not bool(getattr(result.ready, field)[0, 0, 0].any())
    else:
        assert not bool(context.simplified.any())
        # Each literal singleton independently supplies an R1, even though
        # only one has a mandatory useful promise. Both can be duplicated
        # without losing their retained positive evidence or requiring repair.
        assert context.base.positive[0, 0, :2].tolist() == [1, 1]
        assert result.ready.duplicated_masks[0, 0, 0, :2].tolist() == [1, 1]
        assert result.ready.good_touch_masks[0, 0, 0, :2].tolist() == [0, 0]
        assert not bool(result.ready.role_masks[0, 0, 0, :2].any())
    assert game.state.clues.touch_masks[0, 0, :2, :2].tolist() == [[1, 0], [0, 1]]
    assert game.state.clues.touch_strength[0, 0, :2, :2].tolist() == [
        [2, 0], [0, 2 if strong else 1]]
