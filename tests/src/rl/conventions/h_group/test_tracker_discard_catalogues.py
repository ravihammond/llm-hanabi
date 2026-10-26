"""Keep discard and clue recipients stable across public action requests."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import authority
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import clue_rule_test_support, scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import catalogue_for


def _original_three_recipient_boundary():
    """Reach the source's acting Cathy after a real Red clue reaches Alice.

    Returns:
        Genuine three-player boundary with unchanged original hands and IDs.
    """
    # This fixture supplied a prior Red literal on Alice's original1. Two real
    # clue turns earn that same mark without rewriting the current actor.
    game = scenario_support.Scenario(3, {
        0: (9, 0, 12, 18, 23), 1: (3, 5, 13, 17, 22),
        2: (1, 7, 11, 16, 21)})
    for action, expected, slot, touched in (
            (18, (0, 2, 0, 3), 3, 13), (15, (1, 0, 0, 0), 1, 1)):
        players, actions, legal = clue_rule_test_support._clue_request(game, action)
        clue = authority.decode_clue(game.state, game.authority, actions, legal,
                                    Topology.standard(players))
        assert (int(clue.giver[0]), int(clue.target[0]), int(clue.kind[0]),
                int(clue.value[0])) == expected
        assert clue.touched_card_ids.tolist() == [[touched if index == slot else -1
                                                   for index in range(5)]]
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.authority.cur_player_idx[0].argmax()) == 2
    assert game.state.hand_card_ids[0].tolist() == [list(range(5)), list(range(5, 10)),
                                                  list(range(10, 15))]
    assert bool(game.state.literal_positive[0, 1])
    assert not bool(game.state.literal_positive[0, 10])
    # The incidental White2 has no visible W1 connection or off-Chop Save.
    # It must not protect Bob's Y1 before his actual queried Yellow/Rank1 clues.
    assert not bool(game.state.clues.accepted[0, :, 0].any())
    assert not bool(game.state.ready.role_masks[0, :, 1, 1].any())
    assert not bool(game.state.ready.good_touch_masks[0, :, 1, 1].any())
    return game


@pytest.mark.jax
def test_original_clue_recipients_survive_full_narrow_and_reversed_requests():
    """Keep the original recipient, tempo and Early Game results in every order."""
    # The five original requests mix Chop with clues to two different hands.
    # The actual cyclic decoder, rather than action-width position, names them.
    game = _original_three_recipient_boundary()
    chosen = (0, 10, 16, 20, 25)
    for action, target in ((10, 0), (16, 1), (20, 0), (25, 1)):
        _, actions, legal = clue_rule_test_support._clue_request(game, action)
        clue = authority.decode_clue(game.state, game.authority, actions, legal,
                                    Topology.standard(3))
        assert (int(clue.giver[0]), int(clue.target[0])) == (2, target)
    _, _, legal = scenario_support._actor_inputs(game.authority, game.environment)
    canonical = catalogue_for(3)(game.state, game.authority, legal[None].astype(jnp.bool_))
    full = game.evaluate(tuple(range(Topology.standard(3).action_count)))
    narrow = game.evaluate(chosen)
    reversed_result = game.evaluate(tuple(reversed(range(Topology.standard(3).action_count))))
    assert narrow.follows.tolist() == [[False, True, True, True, True]]
    assert narrow.violations.tolist() == [[True, False, False, False, False]]
    assert canonical.evidence.minimum_value[0, jnp.asarray((20, 25))].tolist() == [False, True]
    assert canonical.evidence.early_game_active.tolist() == [True]
    assert canonical.evidence.actions_available.tolist() == [True]
    assert bool(canonical.evidence.chop[0, 0])
    assert not bool(canonical.evidence.known_trash[0, 0])
    for expected, actual, reordered, inspected in zip(jax.tree.leaves(full),
            jax.tree.leaves(narrow), jax.tree.leaves(reversed_result),
            jax.tree.leaves(canonical.result), strict=True):
        assert jnp.array_equal(expected[:, jnp.asarray(chosen)], actual)
        assert jnp.array_equal(expected, reordered[:, ::-1])
        assert jnp.array_equal(expected, inspected)
    assert not bool(full.capacity_overflow.any())
    assert not bool(full.unresolved.any())
