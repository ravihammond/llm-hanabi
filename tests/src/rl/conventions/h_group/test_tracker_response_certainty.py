"""Keep an unproved competing explanation separate from an established excuse."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import knowledge, records, scope_records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support


_context = jax.jit(partial(knowledge.prepare_context, topology=Topology.standard(2)))
_project = jax.jit(partial(knowledge.project_ready, topology=Topology.standard(2)))


def _original_uncertified_nonresponse_group(conditional):
    """Keep original responder0 and the separate uncertain connector3.

    Args:
        conditional: Give the nonresponse sibling its unproved PlayY1 window.

    Returns:
        One accepted native group retaining both original explanation records.
    """
    # The old Two Save could carry a supplier stage. Current Save records
    # intentionally cannot. This explicit SPLIT preserves the certification law
    # with a Y2 Play sibling, retaining original3 and no extra candidate cards.
    bank = records.empty(1, Topology.standard(2))
    old = bank.play_routes
    candidates = old.candidate_ids.at[0, :, 0, 0, 0, :2].set(
        jnp.asarray((0, 1), jnp.int32))
    candidates = candidates.at[0, :, 0, 1, 0, 0].set(3 if conditional else -1)
    routes = records.make_play_routes(
        old.identities.at[0, :, 0, :2].set(jnp.asarray((1, 6), jnp.int8)),
        old.alive.at[0, :, 0, :2].set(True),
        old.stage_identity_masks.at[0, :, 0, 0, 0].set(1)
            .at[0, :, 0, 1, 0].set(32 if conditional else 0),
        old.stage_roles.at[0, :, 0, 0, 0].set(3)
            .at[0, :, 0, 1, 0].set(1 if conditional else 0),
        candidates, old.conditional.at[0, :, 0, 1, 0].set(conditional))
    return bank.replace(
        count=bank.count.at[0].set(1), giver=bank.giver.at[0, 0].set(0),
        target=bank.target.at[0, 0].set(1),
        kind=bank.kind.at[0, 0].set(1), value=bank.value.at[0, 0].set(1),
        touched_card_ids=bank.touched_card_ids.at[0, 0, 0].set(5),
        focus_card_ids=bank.focus_card_ids.at[0, :, 0].set(5),
        accepted=bank.accepted.at[0, :, 0].set(True), play_routes=routes)


def _original_uncertified_nonresponse_boundary(conditional):
    """Produce native facts from the original uncertain connector premises.

    Args:
        conditional: Keep the sibling's unproved original PlayY1 requirement.

    Returns:
        Genuine physical game and its actual prepared original reader context.
    """
    # Both original R1 responders physically exist. Alice's actual Y1 on3
    # prevents visible truth from refuting the supplied uncertain Y1/G1 domain.
    # Bob's already marked original5 leaves the unrelated R5 original6 on Chop.
    # Alice sees direct Y2 on5, so no required Fin can veto the unrelated Save;
    # Bob's own hidden focus still retains the original R2/Y2 alternatives.
    game = scenario_support.Scenario(
        2, {0: (0, 0, 12, 5, 15), 1: (6, 4, 13, 18, 23)})
    words = jnp.asarray((33, 1, 4096, 1056, 32768,
                         66, 16, 8192, 262144, 8388608), jnp.uint32)
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    membership = ((words[:, None] & bits) != 0).reshape((1, 2, 5, 25))
    game.authority = game.authority.replace(
        card_knowledge=membership.astype(game.authority.card_knowledge.dtype),
        ranks_revealed=game.authority.ranks_revealed.at[0, 1, 0, 1].set(1))
    state = game.state.replace(
        literal_masks=game.state.literal_masks.at[0, :10].set(words),
        literal_positive=game.state.literal_positive.at[0, 5].set(True),
        clues=_original_uncertified_nonresponse_group(conditional))
    context = _context(state, game.authority)
    produced = _project(context, state.clues)
    assert produced.unresolved.tolist() == [False]
    game.state = state.replace(ready=produced.ready, unresolved=produced.unresolved)
    return game, context


@pytest.mark.jax
@pytest.mark.parametrize("conditional", (True, False),
                         ids=("unproved-connector", "direct-sibling"))
def test_unproved_nonresponse_sibling_cannot_excuse_an_original_possible_finesse(conditional):
    """Preserve the possible duty unless its alternative is established.

    Args:
        conditional: The same-focus sibling retains an unproved connector3.
    """
    # These are explicitly supplied original local records, not a claim that a
    # public clue admitted a staged Save. Production computes every ready fact.
    game, context = _original_uncertified_nonresponse_boundary(conditional)
    assert int(game.authority.player_hands[0, 1, 0].argmax()) == 6
    scope = knowledge.select_inputs(context.inputs, (0, 1, 0))
    assert bool(context.feasible[0, 1, 0])
    assert scope.raw[jnp.asarray((0, 1, 3, 5))].tolist() == [33, 1, 1056, 66]
    routes, saves, focus, accepted = scope_records.group_at(game.state.clues, 0, 1, 0)
    assert bool(accepted) and int(focus) == 5
    assert routes.candidate_ids[0, 0].tolist() == [0, 1, -1, -1, -1]
    assert int(routes.candidate_ids[1, 0, 0]) == (3 if conditional else -1)
    local = scope_records.views(routes, saves, focus, context.support[0, 1, 0],
                                context.dependencies[0, 1, 0], scope)
    assert local.possible[:2].tolist() == [True, True]
    assert bool(local.certified[1]) is not conditional
    assert int(game.state.ready.ready_masks[0, 1, 0, 0, 2]) == 0

    # The original incomplete certificate is a separate consumer premise. A
    # conditional stage does not automatically produce operational unresolved.
    # The real Five clue changes only unrelated6; it cannot explain away Fin0
    # when its frozen original verdict lacks permission to learn from the pass.
    assert game.state.hand_card_ids[0, 1, :2].tolist() == [5, 6]
    assert bool(game.state.literal_positive[0, 5])
    original = game.state
    game.state = original.replace(unresolved=jnp.asarray([conditional]))
    preview = game.evaluate((19,))
    selected = game.advance(19)
    assert selected.follows.tolist() == [not conditional]
    assert selected.violations.tolist() == selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [conditional]
    for name in ("follows", "violations", "unresolved", "capacity_overflow"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    after = game.state
    assert after.clues.play_routes.alive[0, 1, 0, :2].tolist() == [conditional, True]
    assert after.literal_masks[0, jnp.asarray((0, 1, 3, 5, 6))].tolist() == [33, 1, 1056, 66, 16]
    assert bool(after.literal_positive[0, 6])
    for name in ("candidate_ids", "record_ids", "stage_roles", "conditional"):
        np.testing.assert_array_equal(
            getattr(after.clues.play_routes, name)[0, :, 0],
            getattr(original.clues.play_routes, name)[0, :, 0])
    for name in ("focus_card_ids", "giver", "target", "accepted"):
        np.testing.assert_array_equal(
            getattr(after.clues, name)[..., 0], getattr(original.clues, name)[..., 0])
