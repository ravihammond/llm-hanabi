"""Carry the canonical tracker through maintained histories to real game-over."""

import numpy as np
import pytest

from tests.support.hgroup_benchmark import runtime as public_runtime


@pytest.fixture(scope="module")
def complete_game_runtime():
    """Share public tracker operations across the three runtime game histories.

    Returns:
        A real environment driver and the canonical selected-update tracker.
    """
    # The environment deals each seed independently. Only public action IDs are
    # read from the maintained histories; captured semantic answers never enter.
    return public_runtime.JaxRuntime(public_runtime.operations())


@pytest.mark.jax
@pytest.mark.parametrize("seed", (0, 1, 2))
def test_selected_production_carries_every_original_to_real_game_over(
        complete_game_runtime, seed):
    """Advance every real turn and permanently remove its departing originals.

    Args:
        complete_game_runtime: Canonical tracker with reusable JAX operations.
        seed: Maintained public history, including its fixed terminal extension.
    """
    # Fixed complete public histories keep physical outcomes reproducible.
    runtime = complete_game_runtime
    history = public_runtime.public_histories()[seed]
    runtime.reset(seed)
    removed = set()
    hand_size = runtime.driver.environment.hand_size
    assert int(runtime.driver.authority.turn) == 0

    # Each selected operation consumes the previous returned state. Check the
    # departing original before the genuine reveal, shift and possible draw.
    for turn, action in enumerate(history["actions"], start=1):
        before = runtime.driver.authority
        actor = int(np.argmax(before.cur_player_idx))
        if action < 2 * hand_size:
            original = int(runtime.state.hand_card_ids[0, actor, action % hand_size])
            assert original >= 0
            removed.add(original)
        result = runtime.advance(action)
        assert int(runtime.driver.authority.turn) == int(before.turn) + 1 == turn
        assert not bool(result.capacity_overflow[0])
        assert not bool(result.unresolved[0])
        statuses = (result.follows[0], result.violations[0], result.unresolved[0])
        assert sum(bool(value) for value in statuses) <= 1
        assert removed.isdisjoint(np.asarray(runtime.state.hand_card_ids).ravel())

    # The final boundary belongs to the actual engine, rather than a replay
    # prefix or reconstructed convention state. Original ID geometry stays fixed.
    assert bool(runtime.driver.authority.terminal)
    assert len(history["actions"]) >= 4
    assert int(runtime.driver.authority.turn) == len(history["actions"])
    assert runtime.state.hand_card_ids.shape == (1, 5, 4)
    assert removed
