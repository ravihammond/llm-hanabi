"""Keep retained dead identities separate from an independently useful connector."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import knowledge, records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import (
    clue_rule_test_support, record_support, scenario_support)


def _retained_red_source(established):
    """Prepare the source's identity-only or independently useful Red evidence.

    Args:
        established: Retain an independent strong R1/R2 touch beside identity.

    Returns:
        Natural Alice turn with genuine public R1 and declared original evidence.
    """
    # Public progress comes from a real R1 play and actual partner clues. The
    # archive's older Red literal and R1/R2 evidence remain explicit components.
    game = scenario_support.Scenario(3, {
        0: (0, 1, 7, 12, 17), 1: (6, 8, 13, 18, 23),
        2: (5, 10, 15, 20, 2)}, draws=(22,))
    for action in (5, 11, 11):
        update = game.advance(action)
        assert update.capacity_overflow.tolist() == update.unresolved.tolist() == [False]
    assert game.authority.fireworks.sum(-1).tolist() == [[1, 0, 0, 0, 0]]
    assert int(game.authority.cur_player_idx[0].argmax()) == 0
    allowed = (jnp.arange(25) < 5).astype(game.authority.card_knowledge.dtype)
    game.authority = game.authority.replace(
        card_knowledge=game.authority.card_knowledge.at[0, 0, 0].set(allowed),
        colors_revealed=game.authority.colors_revealed.at[0, 0, 0, 0].set(1))
    state = game.state.replace(
        literal_masks=game.state.literal_masks.at[0, 1].set(31),
        literal_positive=game.state.literal_positive.at[0, 1].set(True))

    # Both retired meanings retain identity3 without making a new useful role.
    # Only the separate original strong touch restores the live useful promise.
    plan = record_support.touch_only_plan(state, (3, 0, 0, 0, 0),
                                          (2 if established else 0, 0, 0, 0, 0))
    empty = plan.play_routes
    routes = records.make_play_routes(
        empty.identities.at[..., :2].set(jnp.asarray((0, 1), jnp.int8)),
        empty.alive.at[..., :2].set(True), empty.stage_identity_masks,
        empty.stage_roles, empty.candidate_ids, empty.conditional)
    routes = routes.replace(retired=routes.retired.at[..., :2].set(True))
    plan = plan.replace(focus_card_ids=jnp.full((1, 3), 1, jnp.int32), play_routes=routes)
    state = records.insert(state, plan, jnp.ones(1, jnp.bool_))
    prepared = jax.jit(knowledge.prepare_ready, static_argnames=("topology",))(
        state, game.authority, topology=Topology.standard(3))
    assert prepared.unresolved.tolist() == [False]
    game.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return game


@pytest.mark.jax
@pytest.mark.parametrize("established", (False, True), ids=("identity-only", "live-useful"))
def test_retained_dead_red_one_needs_an_independent_live_red_two_connection(established):
    """Reuse useful R2 for R3 without erasing the retained dead R1 identity.

    Args:
        established: Original independent useful evidence, or identity alone.
    """
    # Source established_connections36 asks for a connection from the giver's
    # own uncertain hand. Concealed physical R2 cannot replace her knowledge.
    game = _retained_red_source(established)
    assert int(game.state.hand_card_ids[0, 0, 0]) == 1
    assert int(game.state.literal_masks[0, 1]) == 31
    assert int(game.state.ready.support_masks[0, 0, 0, 0]) == 3
    assert int(game.state.ready.good_touch_masks[0, 0, 0, 0]) == (2 if established else 0)
    verdict, diagnostic = clue_rule_test_support.inspect_clue(game, 15)
    assert int(diagnostic.meaning_identities[0, 1]) == (4 if established else 0)
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]

    # A candidate question must leave the earlier identity and literal intact.
    assert int(game.state.ready.support_masks[0, 0, 0, 0]) == 3
    assert int(game.state.literal_masks[0, 1]) == 31
