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
    """Keep generic CPU batches bounded and preserve every frozen row."""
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


def test_requested_owners_publish_only_consumed_hands(monkeypatch):
    """Check every requested and deferred address in one mixed game batch."""
    from types import SimpleNamespace

    from rl.conventions.h_group import consumers, requested_owner

    # The current actor sees every target for an early discard. A play or
    # later discard needs only the moving hand, while a clue needs all hands.
    monkeypatch.setenv("HSM_PALLAS_INTERPRET", "1")
    rows = jnp.arange(1024)
    actor = rows % 5
    early = (rows % 7) < 4
    state = SimpleNamespace(early_game=jnp.broadcast_to(early[:, None], (1024, 5)))
    active = actor[:, None] == jnp.arange(5)
    board = SimpleNamespace(cur_player_idx=active)
    actions = rows % 48
    query = consumers.request(state, board, actions)
    expected = (actions >= 8)[:, None, None] | active[:, None, :]
    alternatives = ((actions < 4) & early)[:, None, None]
    expected = expected | (alternatives & active[:, :, None])
    keep = np.asarray(expected).ravel()
    order = np.concatenate((np.flatnonzero(keep), keep.size + np.flatnonzero(~keep)[::-1]))

    # The rank of every retained slot addresses its original physical hand.
    result = jax.jit(requested_owner.addresses)(query)
    np.testing.assert_array_equal(result, order)
    assert requested_owner.addresses(None) is None


def test_deferred_visibility_keeps_new_observation_proof():
    """An unmarked supplier uses its observation and a marked one its own ID."""
    from types import SimpleNamespace

    from rl.conventions.h_group import clue_sources, projection_gate, provenance

    # Recording an observation changes the visible evidence without granting
    # an independent pooled supplier at either of these positions.
    cards = jnp.arange(20)[None, :]
    zero = jnp.zeros_like(cards, jnp.uint32)
    bits = provenance.card_bits(cards)
    facts = SimpleNamespace(
        raw=zero + 31, ground=zero + 4, dead=zero[:, 0], playable=zero[:, 0],
        positive=zero, strong=zero != 0, hidden=cards < 4, owned=cards < 4,
        bits=bits, original_dependencies=jnp.stack((zero, zero), -1))
    original = jax.tree.map(lambda x: x[None], clue_sources.empty(20))
    evidence = original._replace(
        masks=original.masks.at[0, 8:10].set(4),
        dependencies=original.dependencies.at[0, 8:10, 0].set(1024))
    observed = clue_sources.choose(original, evidence, require_same=False)
    marked = zero.at[0, 9].set(4)

    def qualify(visible):
        """Apply the actual hand lookup to one layout of the source fields."""
        # Both layouts use the original supplier for ordinary permissions.
        frame = SimpleNamespace(
            support=facts.ground, proof=facts.original_dependencies,
            targets=jnp.arange(4)[None, :], qualified=(facts, (original, visible)))
        fields, _ = projection_gate.qualify(frame, 0, jnp.arange(32) % 20)
        return fields

    full = (jnp.where(marked != 0, facts.ground, observed.masks),
            jnp.where((marked != 0)[..., None], bits, observed.dependencies))
    deferred = qualify((marked, observed.masks, observed.dependencies))
    for expected, actual in zip(qualify(full), deferred, strict=True):
        np.testing.assert_array_equal(expected, actual)
    np.testing.assert_array_equal(deferred[4][8:10], [0, 0])
    np.testing.assert_array_equal(deferred[6][8:10], [4, 4])
    np.testing.assert_array_equal(deferred[7][8:10, 0], [1024, 512])


def test_revision_schedule_tracks_seats_and_escalates_stale_readers():
    """Keep each changed seat distinct until a full reconstruction is needed."""
    from types import SimpleNamespace
    from rl.conventions.h_group import changed_reader

    # The final game supplies two seats. Each must retain its own physical
    # observer number even though the original clue ledger is shared.
    size = 10
    acting = jnp.arange(size) % 5
    valid = jnp.ones(size, bool)
    snapshot = SimpleNamespace(valid=valid, giver=acting)
    physical = SimpleNamespace(feasible=jnp.ones((size, 5), bool))
    marks = jnp.zeros((size, 5), bool).at[9, [1, 4]].set(True)
    branch, rows = changed_reader.schedule(snapshot, physical, acting, marks, marks.any(-1))
    assert int(branch) == 1
    np.testing.assert_array_equal(rows[:2], [46, 49])
    np.testing.assert_array_equal(rows[2:], np.full(38, 50))

    # The last spare slot is usable. Overflow, a stale giver, invalid prior
    # or a failed physical frame must all force the complete path.
    for count, expected in [(0, 0), (40, 1), (41, 2)]:
        changed = (jnp.arange(50) < count).reshape(size, 5)
        branch, _ = changed_reader.schedule(snapshot, physical, acting, changed, changed.any(-1))
        assert int(branch) == expected

    stale = acting.at[9].set(0)
    assert int(changed_reader.schedule(snapshot, physical, stale, marks, marks.any(-1))[0]) == 2
    snapshot.valid = valid.at[9].set(False)
    assert int(changed_reader.schedule(snapshot, physical, acting, marks, marks.any(-1))[0]) == 2
    snapshot.valid = valid
    physical.feasible = physical.feasible.at[9, 2].set(False)
    assert int(changed_reader.schedule(snapshot, physical, acting, marks, marks.any(-1))[0]) == 2


def test_spare_questions_keep_selected_rows_and_queue_overflow(monkeypatch):
    """Return only the questions with real destinations as already answered."""
    from rl.conventions.h_group import jobs

    # The last donor needs several questions. Real clues consume all but
    # three rows, so the next wave must retain its unanswered suffix.
    monkeypatch.setenv("HSM_PALLAS_INTERPRET", "1")
    size = 256
    active = jnp.arange(size) == size - 1
    possible = active[:, None] & (jnp.arange(40) % 3 == 0)
    for slots in ([], [2, 129, 255], list(range(size))):
        reserved = np.ones(size, bool)
        reserved[slots] = False
        (rows, codes, used), seen = jobs._schedule(possible, active, jnp.asarray(reserved))
        np.testing.assert_array_equal(rows[reserved], np.flatnonzero(reserved))
        assert not np.any(np.asarray(used)[reserved])
        answered = np.zeros_like(possible, dtype=bool)
        answered[np.asarray(rows[used]), np.asarray(codes[used])] = True
        assert answered.sum() == int(used.sum()) == min(len(slots), int(possible.sum()))
        assert np.all(~answered | np.asarray(possible))
        np.testing.assert_array_equal(seen, answered)


def test_donor_handoff_preserves_game_axis_in_partial_tiles(monkeypatch):
    """Keep each tile batch-first when the outer caller has twelve games."""
    from types import SimpleNamespace
    from rl.conventions.h_group import donor_handoff, preview_history

    # A five-game tile within a twelve-game request cannot keep a time-first
    # table across the outer scan. Check that it uses the ordinary capture.
    monkeypatch.setenv("HSM_PALLAS_INTERPRET", "1")
    donor = jnp.arange(5)
    captured = preview_history.empty(5, 5, 4)
    context = SimpleNamespace(physical=object())

    def capture(source, actors, *, keep_index):
        """Represent the tile's complete ordinary capture before joining it."""
        # This test covers the boundary between the two layouts.
        assert source is context and actors is donor and keep_index
        return captured

    monkeypatch.setattr(preview_history, "capture", capture)
    result = donor_handoff.save(context, donor, True, jnp.ones(5, bool), 12)
    assert result.physical is context.physical
    assert result.stages.support is captured.stages.support
    assert result.stages.support.shape[0] == 5


def test_reader_addresses_follow_each_side_of_the_clue():
    """Bind the four forward and four reverse hands to the correct seats."""
    from rl.conventions.h_group import reader_index

    # The second game wraps clockwise past seat four. Reverse questions
    # consume the partner's frozen donor while looking at the original target.
    seat = jnp.array([0, 3])
    game, column, observer, owner = reader_index._position(seat, jnp.arange(8, 16), True)
    np.testing.assert_array_equal(game, jnp.ones(8))
    np.testing.assert_array_equal(column, observer)
    np.testing.assert_array_equal(observer, [3, 3, 3, 3, 4, 0, 1, 2])
    np.testing.assert_array_equal(owner, [4, 0, 1, 2, 3, 3, 3, 3])


def test_uncontested_import_rejects_each_source_of_conflict():
    """Require another pass on contested copies, paired choices or a writer."""
    from types import SimpleNamespace

    from rl.conventions.h_group import uncontested

    # Two identities start with positive capacity and an unopposed pair.
    # Each following mutation independently destroys the early exit.
    scope = SimpleNamespace(
        hidden=jnp.ones((1, 20), dtype=bool),
        capacity=jnp.ones((1, 25), dtype=jnp.int32),
        strong=jnp.zeros((1, 20), dtype=bool),
        dead=jnp.zeros(1, dtype=jnp.uint32),
        cards=jnp.arange(20)[None],
        owned=SimpleNamespace(seat=jnp.int32(3)),
    )
    words = jnp.full(32, 4, dtype=jnp.uint32).at[0].set(3)
    assert uncontested.quiet(scope, 0, words, 0, 0)
    assert not uncontested.quiet(scope, 0, words, 8, 0)
    assert not uncontested.quiet(scope, 0, words, 0, 2)
    assert not uncontested.quiet(scope, 0, words.at[1].set(1), 0, 0)
    assert not uncontested.quiet(scope, 0, words.at[1].set(0), 0, 0)
    scope.capacity = scope.capacity.at[0, 1].set(0)
    assert not uncontested.quiet(scope, 0, words, 0, 0)


def test_public_five_player_step_interprets_training_kernels(monkeypatch):
    """Trace the public selected move used for a laptop replay on one game."""
    from rl.conventions.h_group import HGroupRuntime
    from tests.src.rl.conventions.h_group import scenario_support as games

    # The protected command uses the public HSM entry point with no overrides.
    # Checking the traced calls catches a dispatch regression even when the
    # bounded implementation would have produced exactly the same verdict.
    monkeypatch.delenv("HSM_PALLAS_INTERPRET", raising=False)
    authority = games._batch(games.arranged_authority(5, {}))
    runtime = HGroupRuntime.from_environment(games.environment(5))
    state = jax.eval_shape(runtime.initialize, authority)
    legal = jnp.ones(1, dtype=bool)
    step = jax.make_jaxpr(runtime.hsm.step_selected)(
        state, authority, authority, jnp.zeros(1, jnp.int32), legal, ~legal)

    calls = {}
    pending = [step.jaxpr]
    while pending:
        graph = pending.pop()
        for equation in graph.eqns:
            if equation.primitive.name == "pallas_call":
                name = equation.params["name_and_src_info"].name
                calls[name] = equation.params["interpret"]
        pending.extend(jax.core.subjaxprs(graph))
    assert {"hsm_four_self", "hsm_four_foreign", "hsm_owner_roles"} <= calls.keys()
    assert all(calls.values())
    assert not workers.parallel_tiles()
