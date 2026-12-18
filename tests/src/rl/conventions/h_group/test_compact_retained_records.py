"""Keep the bounded original-card bank compact without losing stable IDs."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import HSM, anchor_slots, hsm_types, lifecycle, records, stage_words
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group.scenario_support import (
    Scenario, arranged_authority,
)
from tests.src.rl.conventions.h_group.record_support import prepared_state


@pytest.mark.jax
def test_original_positions_follow_removals_and_freeze_inactive_games():
    """Keep original evidence after a shift and distinguish matching reveals."""
    # The first two games lose Bob's second card. The third game stays frozen.
    # A fifth candidate already left the board with a matching public reveal.
    state = prepared_state(5, 3)
    state = state.replace(revealed_identities=state.revealed_identities.at[:, 49].set(10))
    original = records.empty_play_routes((3, 1, 1))
    ids = jnp.asarray([5, 6, 7, 8, 49], jnp.int8)
    original = original.replace(
        candidate_ids=jnp.broadcast_to(ids, original.candidate_ids.shape),
        stage_identity_masks=jnp.full_like(original.stage_identity_masks, 1 << 10))
    routes = anchor_slots.locate(stage_words.pack(original), state)
    event = hsm_types.PublicCardEvent(
        actor=jnp.ones(3, jnp.int32), slot=jnp.ones(3, jnp.int32),
        card_id=jnp.array([5, 5, -1]), identity=jnp.array([10, 11, -1]),
        drawn_card_id=jnp.array([20, -1, -1]), active=jnp.array([True, True, False]),
        successful=jnp.zeros(3, jnp.bool_))

    # Later originals move one position. Neither Cathy's first slot nor the
    # earlier reveal can be consumed by Bob's replacement.
    moved = jax.jit(anchor_slots.move)(routes, event)
    shifts = 6 * jnp.arange(5, dtype=jnp.uint32)
    positions = (moved.frame[:, 0, 0, 0, 0, None] >> shifts) & 31
    np.testing.assert_array_equal(positions, [
        [31, 6, 7, 9, 31], [0, 6, 7, 9, 31], [6, 7, 8, 9, 31]])
    np.testing.assert_array_equal(moved.candidate_ids, original.candidate_ids)


@pytest.mark.jax
def test_initialized_tracker_uses_signed_bytes_for_original_card_records():
    """Allocate all 64 retained groups with compact absent-card sentinels."""
    # The real deal enters the public initializer, so the assertion covers the
    # state carried by training rather than an isolated allocation helper.
    authority = jax.tree.map(
        lambda value: value[None], arranged_authority(5, {}))
    state = jax.jit(HSM(Topology.standard(5)).initialize)(authority)
    routes = state.clues.play_routes

    # Both fields retain every original slot; only their integer width changes.
    assert routes.candidate_ids.shape == (1, 5, 64, 5, 4, 5)
    assert routes.fulfilled_by.shape == (1, 5, 64, 5, 4)
    assert routes.candidate_ids.dtype == jnp.int8
    assert routes.fulfilled_by.dtype == jnp.int8
    np.testing.assert_array_equal(routes.candidate_ids, -1)
    np.testing.assert_array_equal(routes.fulfilled_by, -1)
    assert routes.candidate_ids.nbytes + routes.fulfilled_by.nbytes == 38_400


@pytest.mark.jax
@pytest.mark.parametrize("dtype", (jnp.int8, jnp.int32))
def test_prospective_response_preserves_supplied_original_id_dtype(dtype):
    """Keep compact and legacy record inputs stable across a clue pass.

    Args:
        dtype: Retained ID width supplied by the component caller.
    """
    # A prospective clue has an int32 absent event ID. That wider event must
    # not widen retained answers, even when no original stage answers the clue.
    state = prepared_state(2)
    routes = state.clues.play_routes
    routes = routes.replace(
        candidate_ids=routes.candidate_ids.astype(dtype),
        fulfilled_by=routes.fulfilled_by.astype(dtype).at[0, 0, 0, 0, 0].set(
            49))
    state = state.replace(clues=state.clues.replace(play_routes=routes))
    authority = jax.tree.map(
        lambda value: value[None], arranged_authority(2, {}))
    result = lifecycle.pass_clue_response(
        state, authority, jnp.asarray([True]), Topology.standard(2))

    # Historical original IDs and absence sentinels survive the same operation.
    assert result.clues.play_routes.fulfilled_by.dtype == dtype
    np.testing.assert_array_equal(result.clues.play_routes.fulfilled_by,
                                  routes.fulfilled_by)
    np.testing.assert_array_equal(result.clues.play_routes.candidate_ids,
                                  routes.candidate_ids)


@pytest.mark.jax
@pytest.mark.parametrize("dtype", (jnp.int8, jnp.int32))
def test_reset_clears_only_selected_game_and_preserves_original_id_width(dtype):
    """Reset one compact or legacy bank without changing its neighbor.

    Args:
        dtype: Original-card width supplied by this component caller.
    """
    # Include both endpoint IDs and absence in each game before resetting one.
    topology = Topology.standard(5)
    bank = records.empty(2, topology)
    routes = bank.play_routes
    routes = routes.replace(
        candidate_ids=routes.candidate_ids.astype(dtype).at[
            :, 0, 0, 0, 0, :3].set(jnp.asarray([-1, 0, 49], dtype)),
        fulfilled_by=routes.fulfilled_by.astype(dtype).at[:, 0, 0, 0, 0].set(
            49))
    bank = bank.replace(count=jnp.asarray([1, 2]), play_routes=routes)
    cleared = records.reset(bank, jnp.asarray([True, False]), topology)

    # Every continuing field must remain exact, including the highest stable ID.
    assert cleared.count.tolist() == [0, 2]
    assert cleared.play_routes.candidate_ids.dtype == dtype
    assert cleared.play_routes.fulfilled_by.dtype == dtype
    fresh = records.empty(1, topology)
    for actual, original, empty in zip(
        jax.tree.leaves(cleared), jax.tree.leaves(bank), jax.tree.leaves(fresh),
    ):
        np.testing.assert_array_equal(actual[0], empty[0])
        np.testing.assert_array_equal(actual[1], original[1])


@pytest.mark.jax
def test_public_mixed_reset_and_inactive_lane_are_permutation_equivariant():
    """Reset one real game while preserving its inactive neighbor exactly."""
    # Retain one actual public clue before combining the two singleton copies.
    game = Scenario(2, {0: (0, 5, 10, 15, 20), 1: (1, 6, 11, 16, 21)})
    game.advance(16)
    assert game.state.clues.count.tolist() == [1]
    state, before = jax.tree.map(
        lambda value: jnp.repeat(value, 2, axis=0),
        (game.state, game.authority))
    fresh = jax.tree.map(
        lambda value: value[None],
        arranged_authority(2, {}, roster_by_seat=(1, 0)))
    after = jax.tree.map(lambda new, old: jnp.concatenate((new, old)),
                         fresh, game.authority)
    machine = HSM(Topology.standard(2))
    selected = jax.jit(machine.step_selected)
    arguments = (state, before, after, jnp.asarray([20, 20]),
                 jnp.asarray([False, False]), jnp.asarray([True, False]))
    result = selected(*arguments)
    initialized = jax.jit(machine.initialize)(fresh)

    # An explicit reset replaces every field; an inactive lane keeps every
    # original field, regardless of where it sits in the caller's batch.
    assert result.next_state.clues.count.tolist() == [0, 1]
    for actual, reset, retained in zip(jax.tree.leaves(result.next_state),
                                       jax.tree.leaves(initialized),
                                       jax.tree.leaves(game.state)):
        np.testing.assert_array_equal(actual[0], reset[0])
        np.testing.assert_array_equal(actual[1], retained[0])
    moved = selected(*jax.tree.map(lambda value: value[::-1], arguments))
    for actual, expected in zip(
        jax.tree.leaves(moved), jax.tree.leaves(result),
    ):
        np.testing.assert_array_equal(actual, expected[::-1])
