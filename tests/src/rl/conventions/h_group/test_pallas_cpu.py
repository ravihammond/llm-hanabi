# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check the CPU interpreter on the same kernels that training dispatches."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import matching, workers

pytestmark = [pytest.mark.jax, pytest.mark.skipif(
    jax.default_backend() != "cpu", reason="Requires the CPU Pallas interpreter")]


def test_parallel_schedule_on_cpu(monkeypatch):
    """Keep bounded verification as the default and preserve every frozen row."""
    # A fresh trace can run the training layout with all games in one grid.
    monkeypatch.delenv("HSM_PALLAS_INTERPRET", raising=False)
    assert not workers.parallel_tiles()
    monkeypatch.setenv("HSM_PALLAS_INTERPRET", "1")
    assert workers.parallel_tiles()
    active = jnp.arange(1024) % 3 != 0
    hands = jnp.arange(1024 * 20, dtype=jnp.int32).reshape(1024, 5, 4)
    saved = jnp.bitwise_not(hands)
    restore = jax.jit(workers._restore_games)
    inputs = active, (hands,), (saved,)
    assert "pallas_call[" in str(jax.make_jaxpr(restore)(*inputs))
    result = restore(*inputs)
    np.testing.assert_array_equal(result[0], jnp.where(active[:, None, None], hands, saved))


@pytest.mark.parametrize("width", [4, 8])
def test_cpu_interpreter_preserves_matching(monkeypatch, width):
    """Compare physical support and unit evidence for ordinary and joint hands."""
    # Include collisions, empty capacity, hidden slots and competing witnesses.
    rng = np.random.default_rng(width)
    shape = (48, width)
    choices = 1 << rng.integers(0, 8, (*shape, 3), dtype=np.uint32)
    choices[:16, :, 1:] = 0
    copies = rng.integers(0, 4, (48, 25), dtype=np.int32)
    proof = rng.integers(0, 1 << 26, (*shape, 2), dtype=np.uint32)
    ids = np.broadcast_to(np.arange(width, dtype=np.int32), shape)
    inputs = np.bitwise_or.reduce(choices, 2), rng.random(shape) < 0.92, copies, ids, proof

    def compute(domains, active, stock, cards, evidence):
        """Solve both jobs from the same randomized physical frame."""
        # The unit pass also checks the identity of every chosen witness.
        return (matching.support(domains, active, stock),
                matching.required(domains, active, cards, evidence))

    monkeypatch.delenv("HSM_PALLAS_INTERPRET", raising=False)
    expected = jax.jit(jax.vmap(compute))(*inputs)
    monkeypatch.setenv("HSM_PALLAS_INTERPRET", "1")
    # Trace a distinct callable so a cached CPU graph cannot prove equivalence.
    run = jax.jit(jax.vmap(lambda *args: compute(*args)))
    assert "pallas_call[" in str(jax.make_jaxpr(run)(*inputs))
    jax.tree.map(np.testing.assert_array_equal, expected, run(*inputs))


def test_fifth_hand_survives_padded_clue_writes(monkeypatch):
    """Keep the fourth other player's visible sources and literal restrictions."""
    from types import SimpleNamespace

    from rl.conventions.h_group import (
        authority, card_rules, clue_hand_kernel, conditioning, receiver_projection,
        record_geometry, storage)
    from rl.conventions.h_group.game_topology import Topology
    from tests.src.rl.conventions.h_group import record_support, scenario_support

    # A rank clue to seat four exposes collisions with the final four real
    # columns of a twenty-card hand when a warp has twelve padding lanes.
    monkeypatch.setenv("HSM_PALLAS_INTERPRET", "1")
    board = scenario_support._batch(scenario_support.arranged_authority(5, {}))
    state = storage.trim(record_support.prepared_state(5))
    receiver = receiver_projection.empty(state.ready.grounded_masks.shape)
    state = state.replace(ready=state.ready.replace(receiver=receiver))
    clue = authority.decode_clue(
        state, board, jnp.array([47]), jnp.array([True]), Topology.standard(5))
    assert int(clue.target[0]) == 4 and bool(clue.active[0])
    seats = jnp.arange(5)[None, :]
    geometry = record_geometry.prepare(state, seats)
    original = SimpleNamespace(geometry=geometry, concealed=None)
    facts = state.ready
    after = conditioning.ConditionedSupport(
        facts.support_masks, None, None, facts.required_masks, ~facts.simplified, facts.simplified)
    hand = clue_hand_kernel.prepare(
        state, board, clue, after, seats, card_rules.dead_mask(board),
        card_rules.remaining_copies(board), original)
    physical = authority.pack_identities(board.player_hands)
    actor = int(clue.giver[0])
    for sources in hand[:2]:
        np.testing.assert_array_equal(sources[0, actor, 4], physical[0, 4])

    # Touched positions must keep the named rank. Other positions exclude it.
    limit = hand[8][2]
    expected = jnp.where(clue.touched, clue.identity_mask[:, None], ~clue.identity_mask[:, None])
    np.testing.assert_array_equal(limit[0, actor, 4], expected[0])


def test_alternative_permissions_include_last_slot(monkeypatch):
    """Keep the final card's donor eligibility, proof and support in actor queries."""
    from types import SimpleNamespace

    from jax.experimental import pallas as pl

    from rl.conventions.h_group import knowledge, pallas_backend, witness_kernel

    # The last card is eligible. Twelve masked lanes must leave it intact.
    monkeypatch.setenv("HSM_PALLAS_INTERPRET", "1")
    prior = jnp.ones((1, 20), jnp.uint32)
    fields = dict(
        raw=prior * 3, ground=prior.at[:, 0].set(3),
        bits=jnp.ones((1, 20, 2), jnp.uint32), strong=prior != 0,
        owned=jnp.arange(20)[None, :] < 4, hidden=prior != 0,
        dead=jnp.zeros(1, jnp.uint32), playable=jnp.ones(1, jnp.uint32))
    claims = knowledge.prepare_self_import(SimpleNamespace(**fields), prior)
    expected = claims, fields["raw"] & fields["ground"]

    def read(inputs, words, result, output):
        """Publish every card in a single real actor program."""
        # Use the same padded row as an actual discard question.
        row = pl.program_id(0)
        witness_kernel._permissions(SimpleNamespace(**inputs), words, None, row, result, output)

    outputs = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), expected)
    actual = pallas_backend.call(read, grid=(1,), out_shape=outputs)(fields, prior)
    jax.tree.map(np.testing.assert_array_equal, actual, expected)
