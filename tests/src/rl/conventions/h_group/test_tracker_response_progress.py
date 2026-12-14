"""Preserve established original responses across genuine public refusals."""

import copy

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import HSM
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    assert_runtime_complete,
    runtime_for,
)


_selected_response = jax.jit(HSM(Topology.standard(5)).step_selected)


def _seed_one_response_boundary():
    """Reach the real shared response boundary without supplying card facts.

    Returns:
        Canonical runtime retaining Cathy's original ambiguous rank-three clue.
    """
    # Replaying actual moves gives both consumers exactly the same original
    # facts. Incidental setup verdicts supply no assumed convention compliance.
    runtime = runtime_for(5)
    runtime.reset(1)
    for action in (28, 4, 21, 45, 7):
        runtime.advance(action)
        assert_runtime_complete(runtime)
    return runtime


def _mixed_response_events():
    """Advance the real response and Save separately before batching those events.

    Returns:
        Original batched operation arguments and complete singleton update results.
    """
    # Holder copies share immutable initial arrays, while each actual public
    # transition returns its own authority, tracker state and selected feedback.
    runtime = _seed_one_response_boundary()
    state = runtime.state
    before = jax.tree.map(lambda value: value[None], runtime.authority)
    games = [copy.copy(runtime), copy.copy(runtime)]
    updates, afters = [], []
    for game, action in zip(games, (7, 42), strict=True):
        feedback = game.advance(action)
        assert_runtime_complete(game)
        after = jax.tree.map(lambda value: value[None], game.authority)
        update = _selected_response(state, before, after,
            jnp.asarray([action], jnp.int32), jnp.ones(1, bool), jnp.zeros(1, bool))
        assert update.follows.tolist() == [feedback["follows"]]
        assert update.violations.tolist() == [feedback["violations"]]
        for actual, expected in zip(jax.tree.leaves(update.next_state),
                                    jax.tree.leaves(game.state), strict=True):
            np.testing.assert_array_equal(actual, expected)
        updates.append(update)
        afters.append(after)

    # Only the leading game dimension changes. Each lane keeps its actual
    # reveal or clue event and the independently returned original-card state.
    arguments = (
        jax.tree.map(lambda value: jnp.repeat(value, 2, axis=0), state),
        jax.tree.map(lambda value: jnp.repeat(value, 2, axis=0), before),
        jax.tree.map(lambda *values: jnp.concatenate(values, axis=0), *afters),
        jnp.asarray((7, 42), jnp.int32), jnp.ones(2, bool), jnp.zeros(2, bool),
    )
    expected = jax.tree.map(lambda *values: jnp.concatenate(values, axis=0), *updates)
    return arguments, expected


@pytest.mark.jax
def test_prerequisite_order_rejects_reverse_green_four_and_keeps_ordinary_fives() -> None:
    """Reject late Green4 while preserving the independent ordinary Five readings."""
    # Emily's Green3 lets Alice act before Donald's Green4, so the strict window
    # excludes that response. Yellow and White keep their ordinary meanings.
    # Replay the actual history without assuming convention compliance.
    runtime = runtime_for(5)
    runtime.reset(0)
    actions = (
        28, 7, 9, 4, 14, 46, 4, 12, 5, 26, 16, 5, 0, 7, 4, 23, 31, 6, 2,
        7, 29, 7, 5, 2, 13, 0, 20, 7, 2, 32, 1, 47, 4, 4, 5, 1, 4, 0,
    )
    for action in actions[:31]:
        runtime.advance(action)
        assert_runtime_complete(runtime)

    five = runtime.snapshot()["actions"][47]
    assert five["follows"] is False
    assert five["violations"] is True
    assert five["finesse_route"] is False
    assert runtime.advance(47) == {"follows": False, "violations": True}
    assert_runtime_complete(runtime)
    group = int(runtime.state.clues.count[0]) - 1
    routes = runtime.state.clues.play_routes
    for observer in (0, 1, 3):
        identities = np.asarray(routes.identities[0, observer, group])
        alive = np.asarray(routes.alive[0, observer, group])
        assert identities[alive].tolist() == [9, 19]
        assert not bool((routes.stage_roles[0, observer, group] == 3).any())
        assert not bool(runtime.state.clues.accepted[0, observer, group])

    # The rejected Green connection must not later manufacture Donald's duty.
    # His original Green4 stays held while his otherwise valid clue is allowed.
    for action in actions[32:]:
        runtime.advance(action)
        assert_runtime_complete(runtime)
    report = runtime.snapshot()
    assert report["observer_seat"] == 3
    original = next(card for card in report["hands"][3]["cards"] if card["card_id"] == 36)
    assert original["physical_identity"] == "G4"
    assert original["meanings"]["finesse"] == []
    assert original["ready"]["finesse"] == []
    clue = report["actions"][8]
    assert clue["legal"] is True
    assert clue["follows"] is True
    assert clue["rules"]["finesse_response"]["violations"] is False
    assert runtime.advance(8) == {"follows": True, "violations": False}
    assert_runtime_complete(runtime)


@pytest.mark.jax
def test_emily_keeps_both_threes_after_the_untrusted_original_red_response() -> None:
    """Keep Emily's unresolved meanings without trusting Alice's violating play."""
    # The real prefix leaves Cathy unable to distinguish Red3/White3.
    # Emily can see the actual White3, while modeling Cathy's concealed hand.
    runtime = _seed_one_response_boundary()
    threes = (1 << 2) | (1 << 17)
    assert int(runtime.state.hand_card_ids[0, 2, 2]) == 10
    assert int(np.argmax(runtime.authority.player_hands[2, 2])) == 17
    assert int(runtime.state.ready.role_masks[0, 4, 2, 2, 0]) == threes
    assert int(runtime.state.ready.role_masks[0, 2, 2, 2, 0]) == threes
    assert int(runtime.state.hand_card_ids[0, 0, 3]) == 3

    # The protected seed-one authority rejects Alice7 at this exact boundary.
    # Its physical success may reveal Red2, but cannot create trusted evidence.
    report = runtime.inspect()
    assert report.observer_seat == 0
    red = report.snapshot["actions"][7]
    assert red["legal"] is True
    assert red["follows"] is False
    assert red["violations"] is True
    assert runtime.advance(7) == {
        "follows": red["follows"], "violations": red["violations"],
    }
    assert_runtime_complete(runtime)
    assert int(runtime.state.revealed_identities[0, 3]) == 1
    assert int(runtime.authority.fireworks[0].sum()) == 2
    assert int(runtime.state.hand_card_ids[0, 2, 2]) == 10

    # Preserve the original Emily checks. The old extra Cathy singleton relied
    # on trusting this violation and conflicts with the protected seed-one rules.
    # Genuine trusted Red resolution has its separate observer-counterfactual test.
    for observer in (4, 2):
        assert int(runtime.state.ready.role_masks[0, observer, 2, 2, 0]) == threes
        assert int(runtime.state.ready.good_touch_masks[0, observer, 2, 2]) == threes


@pytest.mark.jax
def test_original_response_and_new_save_keep_their_own_batched_game() -> None:
    """Match complete independent updates for an R2 response and a Five Save."""
    # This fixture mixes these exact two physical events from the same boundary.
    # Protected seed one rejects Alice7, so its success supplies public facts only;
    # the accepted Save42 passes Red and leaves Cathy's White3 explanation.
    arguments, expected = _mixed_response_events()
    actual = _selected_response(*arguments)
    assert actual.follows.tolist() == [False, True]
    assert actual.violations.tolist() == [True, False]
    assert actual.capacity_overflow.tolist() == [False, False]
    assert actual.unresolved.tolist() == [False, False]
    assert actual.next_state.hand_card_ids[:, 2, 2].tolist() == [10, 10]
    assert actual.next_state.revealed_identities[:, 3].tolist() == [1, -1]
    threes, white_three = (1 << 2) | (1 << 17), 1 << 17
    assert actual.next_state.ready.role_masks[:, 2, 2, 2, 0].tolist() == [threes, white_three]
    assert actual.next_state.ready.good_touch_masks[:, 2, 2, 2].tolist() == [threes, white_three]
    for found, wanted in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(found, wanted)

    # Reversing the games must reverse every returned update leaf, including
    # feedback, clue records, original IDs and all observer-specific facts.
    reversed_result = _selected_response(*jax.tree.map(lambda value: value[::-1], arguments))
    reversed_expected = jax.tree.map(lambda value: value[::-1], expected)
    for found, wanted in zip(jax.tree.leaves(reversed_result),
                             jax.tree.leaves(reversed_expected), strict=True):
        np.testing.assert_array_equal(found, wanted)
