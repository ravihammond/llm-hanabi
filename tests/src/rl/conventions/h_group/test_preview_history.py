# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check preview evidence through reset, missed responses and training adapters."""

from types import SimpleNamespace
from unittest.mock import Mock


import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import HGroupRuntime, HGroupTrainingState
from rl.conventions.h_group import clue_rules, knowledge, preview_history, records
from rl.conventions.h_group import lane_stages, stage_slots, support_rules
from rl.conventions.h_group import record_geometry, response_preview, stage_words, storage, workers
from rl.conventions.h_group.turn_carry import Carry
from tests.src.rl.conventions.h_group import scenario_support


def _deal(visible_five):
    """Give the other player a unique five in an otherwise unchanged deal.

    Args:
        visible_five: Physical identity of the other player's first card.

    Returns:
        A batched two-player authority with seat zero acting first.
    """
    # Moving this visible singleton changes the acting player's ordinary
    # possibilities even though the new game uses exactly the same card IDs.
    hands = {0: (0, 5, 10, 15, 20), 1: (visible_five, 1, 6, 11, 16)}
    authority = scenario_support.arranged_authority(2, hands)
    return jax.tree.map(lambda value: value[None], authority)


@pytest.mark.jax
def test_reset_replaces_preview_donors_for_the_same_giver():
    """Restore only the new deal's hands, certificates and SELF snapshots."""
    # A single CPU game normally omits the training workspace. Supply the
    # empty carry explicitly to exercise the same capture used by a GPU batch.
    before, after = _deal(4), _deal(9)
    runtime = HGroupRuntime.from_environment(scenario_support.environment(2))
    initial = HGroupTrainingState.initialize(runtime, before)
    assert initial.history is None
    initial = initial.replace(history=preview_history.empty(1, 2, 5))

    @jax.jit
    def restart(state, deal):
        """Supply a new deal after the old game's final selected play."""
        # The old hand determines the verdict. Only the new deal can provide
        # evidence to the following preview.
        yes = jnp.asarray([True])
        return state.advance(runtime, deal, jnp.asarray([5]), yes, yes)

    previous, _ = restart(initial, before)
    current, update = restart(previous, after)
    assert current.history.valid.tolist() == [True]
    np.testing.assert_array_equal(previous.history.giver, current.history.giver)
    assert not np.array_equal(previous.history.support, current.history.support)

    # A new game has no accepted records. Its complete public result must
    # match a fresh deal, and the private donors must reflect those hands.
    fresh = runtime.initialize(after)
    jax.tree.map(np.testing.assert_array_equal, update.next_state, fresh)
    np.testing.assert_array_equal(current.history.support, fresh.ready.support_masks)

    # Call the shared preview explicitly so the small test also exercises
    # restoration of the four stage-first arrays from the game-first carry.
    unchanged = jnp.zeros((1, 2), bool), jnp.asarray([True])
    context = knowledge.prepare_context(
        current.hsm_state, after, runtime.topology, changes=unchanged,
        history=current.history)
    restored = preview_history.capture(context, current.history.giver)
    jax.tree.map(np.testing.assert_array_equal, restored, current.history)


@pytest.mark.jax
def test_shared_preview_refreshes_invalid_givers_and_passed_windows():
    """Replace three stale rows and leave the first game untouched by padding."""
    # Establish a valid four-game reference using the cold-start path. Both
    # calls use the same shapes and the ordinary production preparation.
    first = scenario_support.arranged_authority(2, {1: (4, 1, 6, 11, 16)})
    other = scenario_support.arranged_authority(2, {1: (9, 1, 6, 11, 16)})
    games = jax.tree.map(lambda *values: jnp.stack(values), first, other, other, other)
    runtime = HGroupRuntime.from_environment(scenario_support.environment(2))
    state = runtime.initialize(games)
    giver = jnp.argmax(games.cur_player_idx, -1).astype(jnp.int32)
    active = jnp.ones(4, bool)
    unchanged = jnp.zeros((4, 2), bool)

    def preview(history, changed):
        """Read every hand and the four original SELF stages after the pass."""
        # The same projection is used to save and compare every donor field.
        context = knowledge.prepare_context(
            state, games, runtime.topology, changes=(changed, active),
            history=history)
        return preview_history.capture(context, giver)

    empty = preview_history.empty(4, 2, 5)
    fresh = preview(empty, unchanged)
    assert fresh.valid.tolist() == [True] * 4
    assert not np.array_equal(fresh.support[0], fresh.support[-1])

    # The second game has a changed response. The third expects another
    # giver, and the last lacks a valid capture. All have empty donor words,
    # so a missed refresh would be visible in both final and staged hands.
    stale = workers.select_lanes(jnp.arange(4) == 0, fresh, empty)
    stale = stale._replace(giver=giver.at[2].set(1 - giver[2]),
                           valid=jnp.arange(4) != 3)
    restored = preview(stale, unchanged.at[1, 0].set(True))
    jax.tree.map(np.testing.assert_array_equal, restored, fresh)


@pytest.mark.jax
def test_response_preview_requires_the_same_cursor_and_a_covered_game():
    """Use predicted evidence only in the exact observer and game that passed."""
    # The first two games have proposed responses. A padded third row must
    # never overwrite the game that fell outside the prediction workspace.
    runtime = HGroupRuntime.from_environment(scenario_support.environment(2))
    physical = jax.tree.map(lambda value: jnp.repeat(value, 3, axis=0), _deal(4))
    state = runtime.initialize(physical)
    routes = state.clues.play_routes
    batch = jnp.arange(6)
    facts = jax.tree.map(lambda value: value[batch % 3], state.ready)
    facts = facts.replace(support_masks=facts.support_masks.at[3:].set(31))
    readings = knowledge.KnowledgeResult(facts, jnp.zeros(6, bool))
    donors = preview_history.empty(6, 2, 5)
    donors = donors._replace(
        giver=jnp.zeros(6, jnp.int32), valid=jnp.ones(6, bool),
        support=donors.support.at[3:].set(15))

    # The new ready hand vetoes a cursor change in game one. It must
    # refresh its own evidence just like the uncovered game two.
    predicted = routes.cursor.at[1, 0, 0, 0, 0].set(1)
    extra = jnp.array([0, 1, 3]), routes.alive, predicted
    actual, history = response_preview.split((readings, donors), extra, active_size=3)
    changed = jnp.zeros((3, 2), bool).at[:, 0].set(True)
    selected, stale, ready = response_preview.resolve(
        history, state, changed, physical, actual.ready)

    np.testing.assert_array_equal(stale, changed.at[0].set(False))
    np.testing.assert_array_equal(selected.support[:, 0, 0, 0], [15, 0, 0])
    expected = state.ready.support_masks.at[0, 0].set(31)
    np.testing.assert_array_equal(ready.support_masks, expected)


def test_response_preview_keeps_independent_observers_and_prior_withdrawals():
    """A sibling cursor mismatch must not discard a valid observer prediction."""
    # The first game keeps both simplifications. The second loses an earlier
    # withdrawal, so its first observer must recover with the correct premise.
    runtime = HGroupRuntime.from_environment(scenario_support.environment(2))
    physical = jax.tree.map(lambda value: jnp.repeat(value, 2, axis=0), _deal(4))
    state = runtime.initialize(physical)
    routes = state.clues.play_routes
    facts = jax.tree.map(lambda value: value[jnp.arange(4) % 2], state.ready)
    facts = facts.replace(simplified=facts.simplified.at[:3, 0, 1].set(True))
    readings = knowledge.KnowledgeResult(facts, jnp.zeros(4, bool))
    donors = preview_history.empty(4, 2, 5)
    donors = donors._replace(
        valid=jnp.ones(4, bool), giver=jnp.zeros(4, jnp.int32),
        support=donors.support.at[2:].set(15),
        stages=donors.stages._replace(support=donors.stages.support.at[2:].set(19)),
    )
    predicted = routes.cursor.at[0, 1, 0, 0, 0].set(1)
    extra = jnp.array([0, 1]), routes.alive, predicted
    actual, history = response_preview.split((readings, donors), extra, active_size=2)
    selected, stale, _ = response_preview.resolve(
        history, state, jnp.ones((2, 2), bool), physical, actual.ready)

    np.testing.assert_array_equal(stale, [[False, True], [True, False]])
    np.testing.assert_array_equal(selected.support[..., 0, 0], [[15, 0], [0, 15]])
    for stage in range(4):
        np.testing.assert_array_equal(
            selected.stages.support[:, :, stage, 0], [[19, 0], [0, 19]])


def test_adapter_retains_original_positional_selected_call():
    """Use the same six arguments for an adapter without a training history."""
    # A compatible runtime may use its own tracker type and know nothing
    # about observer hands. Its public update still supplies the next state.
    runtime = Mock()
    before, after, tracker, next_tracker = object(), object(), object(), object()
    runtime.initialize.return_value = tracker
    runtime.step_selected.return_value = SimpleNamespace(next_state=next_tracker)
    initial = HGroupTrainingState.initialize(runtime, before)
    actions, legal, reset = object(), object(), object()
    state, update = initial.advance(runtime, after, actions, legal, reset)

    runtime.step_selected.assert_called_once_with(
        tracker, before, after, actions, legal, reset)
    assert state.history is None
    assert state.hsm_state is next_tracker
    assert update.next_state is next_tracker


@pytest.mark.jax
def test_last_five_player_clue_survives_publication_and_partial_reset():
    """Keep clue forty and refuse an extra write before resetting one game."""
    # Give the two games the same final vacant slot. Ordinary public readers
    # should see exactly what a direct write into their larger bank produces.
    deal = scenario_support.arranged_authority(5, {})
    games = jax.tree.map(lambda field: jnp.stack((field, field)), deal)
    runtime = HGroupRuntime.from_environment(scenario_support.environment(5))
    state = runtime.initialize(games)
    count = jnp.full((2,), 39, jnp.int32)
    state = state.replace(clues=state.clues.replace(count=count))
    plan = clue_rules.empty_plan(2, runtime.topology).replace(giver=jnp.array([2, 3]))
    active = jnp.ones(2, bool)
    full = records.insert(state, plan, active)
    compact = records.insert(storage.trim(state), plan, active)
    assert records.capacity(compact.clues) == 40
    alias = storage.History(count, jnp.arange(2), compact.clues)
    assert records.capacity(alias) == 40
    jax.tree.map(np.testing.assert_array_equal, storage.publish(compact), full)

    # The original ordinal is a count of real events, even at overflow. The
    # record itself must remain intact until the authority starts a new game.
    extra = records.insert(compact, plan, jnp.array([True, False]))
    np.testing.assert_array_equal(extra.capacity_overflow, [True, False])
    assert extra.clues.giver[:, 39].tolist() == [2, 3]
    reset = jnp.array([True, False])
    bank = records.reset(extra.clues, reset, runtime.topology)
    restored = compact.replace(clues=bank)
    packed = Carry.pack(restored, response_preview.empty(restored))
    current, history = packed.unpack()
    assert not history.valid.any()
    expected = records.reset(full.clues, reset, runtime.topology)
    jax.tree.map(np.testing.assert_array_equal, storage.publish(current).clues, expected)


@pytest.mark.jax
def test_packed_history_can_refresh_under_the_serial_schedule(monkeypatch):
    """Keep fresh and reused windows interchangeable on CPU."""
    # A private training layout can be inspected on the small-tile reader.
    # This traces both sides of the validity gate, including a stale actor.
    monkeypatch.setattr(workers, "parallel_tiles", lambda: False)
    runtime = HGroupRuntime.from_environment(scenario_support.environment(5))
    physical = scenario_support.arranged_authority(5, {})
    batched = jax.tree.map(
        lambda value: jax.ShapeDtypeStruct((2,) + value.shape, value.dtype), physical)
    tracker = jax.eval_shape(lambda game: storage.trim(runtime.initialize(game)), batched)
    seats = jnp.broadcast_to(jnp.arange(5), (2, 5))

    def refresh(state):
        """Trace one complete five-player forecast after a cold start."""
        # The committed record has the original labels for every observer.
        snapshot = response_preview.empty(state).committed
        return record_geometry.reuse(state, seats, snapshot, jax.nn.one_hot(jnp.arange(2), 5))

    result = jax.eval_shape(refresh, tracker)
    assert result.readings is None
    assert result.routes.wait_masks.dtype == jnp.uint16
    assert result.focus_position.shape == (2, 5, 40)


@pytest.mark.jax
def test_all_outside_predecessors_round_trip_for_each_required_identity():
    """Keep ranks one through four in every other colour without sign loss."""
    # A Prompt can wait on any earlier rank of a different colour. Test the
    # full sixteen bits as well as each individual rank and every empty slot.
    identities = jnp.arange(25, dtype=jnp.uint32)
    required = jnp.uint32(1) << identities
    ranks = jnp.where(identities % 5 < 4, required, 0)
    outside = jnp.where(identities[:, None] // 5 != identities // 5, ranks, 0)
    words = jnp.concatenate((outside, jnp.bitwise_or.reduce(outside, axis=-1)[:, None]), -1)
    compact = storage.encode(required, words)
    assert compact.dtype == jnp.uint16
    np.testing.assert_array_equal(storage.decode(required, compact), words)


@pytest.mark.jax
def test_sparse_touches_keep_chronology_and_original_witnesses(monkeypatch):
    """Match the complete CPU walk across rejected touches and retired Saves."""
    # A touch admitted by the first clue blocks the incompatible second one.
    # An observer who rejected the first clue must be free to accept the next.
    deal = scenario_support.arranged_authority(5, {})
    runtime = HGroupRuntime.from_environment(scenario_support.environment(5))
    state = storage.trim(runtime.initialize(jax.tree.map(lambda x: x[None], deal)))
    bank = state.clues
    card = state.hand_card_ids[0, 0, 0]
    groups = jnp.array([0, 32, 39])
    touches = (0, slice(None), groups, 2)
    accepted = bank.accepted.at[0, :, groups].set(True).at[0, 1, 0].set(False)
    saves = bank.save_routes
    last = (0, slice(None), 39, 0)
    saves = saves.replace(
        identities=saves.identities.at[last].set(0), kinds=saves.kinds.at[last].set(5),
        alive=saves.alive.at[last].set(True), retired=saves.retired.at[last].set(True))

    # All three original slots name the same stable card. An inadmissible
    # touch retains receiver belief but contributes no dependency or promise.
    bank = bank.replace(
        count=jnp.array([40]), accepted=accepted, save_routes=saves,
        focus_card_ids=bank.focus_card_ids.at[0, :, 39].set(card),
        touched_card_ids=bank.touched_card_ids.at[0, groups, 2].set(card),
        touch_masks=bank.touch_masks.at[touches].set(jnp.uint32([3, 4, 1])[:, None]),
        touch_belief_masks=bank.touch_belief_masks.at[touches].set(jnp.uint32([1, 4, 8])[:, None]),
        touch_strength=bank.touch_strength.at[touches].set(2),
        touch_dependencies=bank.touch_dependencies.at[touches + (1,)].set(
            jnp.uint32([1, 2, 4])[:, None]))
    state = state.replace(clues=bank)
    observers = jnp.arange(5)[None]
    expected = jax.jit(knowledge._base_facts)(state, observers)
    monkeypatch.setattr(workers, "parallel_tiles", lambda: True)
    geometry = jax.jit(record_geometry.prepare)(state, observers)
    actual = jax.jit(knowledge._base_facts)(state, observers, geometry)
    jax.tree.map(np.testing.assert_array_equal, actual, expected)
    np.testing.assert_array_equal(actual.raw[0, :2, 0], [1, 0])
    np.testing.assert_array_equal(actual.belief[0, :2, 0], [13, 12])
    np.testing.assert_array_equal(actual.dependencies[0, :2, 0, 1], [5, 2])


@pytest.mark.jax
def test_packed_play_updates_keep_original_windows_and_equivalence_labels():
    """Round-trip the last physical card and a withdrawn five-slot response."""
    # The fifth original is still a witness after the cursor passes it. It
    # must also survive future writes to the neighboring status fields.
    routes = records.empty_play_routes((2,))
    cards = jnp.array([0, 31, 32, 48, 49], jnp.int8)
    routes = routes.replace(
        identities=routes.identities.at[0, 4].set(24),
        record_ids=routes.record_ids.at[0, 4].set(4),
        alive=routes.alive.at[0, 4].set(True),
        evidence_allowed=routes.evidence_allowed.at[0, 4].set(True),
        conditional=routes.conditional.at[0, 4, 3].set(True),
        stage_roles=routes.stage_roles.at[0, 4, 3].set(3),
        candidate_ids=routes.candidate_ids.at[0, 4, 3].set(cards),
        candidate_enabled=routes.candidate_enabled.at[0, 4, 3].set(31),
        stage_identity_masks=routes.stage_identity_masks.at[0, 4, 3].set(1 << 24))
    packed = stage_words.pack(routes)
    jax.tree.map(np.testing.assert_array_equal, packed.unpack(), routes)

    # A public correction can change membership, completion and retirement.
    # The original label and every untouched stage remain frozen throughout.
    changes = dict(
        alive=routes.alive.at[0, 4].set(False),
        retired=routes.retired.at[0, 4].set(True),
        cursor=routes.cursor.at[0, 4, 3].set(5),
        fulfilled_by=routes.fulfilled_by.at[0, 4, 3].set(49),
        candidate_enabled=routes.candidate_enabled.at[0, 4, 3].set(63),
        done=routes.done.at[0, 4, 3].set(True),
        stage_retired=routes.stage_retired.at[0, 4, 3].set(True))
    expected = routes.replace(**changes)
    changed = packed.replace(**changes)
    jax.tree.map(np.testing.assert_array_equal, changed.unpack(), expected)
    restored = changed.replace(fulfilled_by=routes.fulfilled_by, cursor=routes.cursor)
    expected = expected.replace(fulfilled_by=routes.fulfilled_by, cursor=routes.cursor)
    jax.tree.map(np.testing.assert_array_equal, restored.unpack(), expected)


@pytest.mark.jax
def test_window_readers_follow_concealed_aliases_and_keep_visible_words():
    """Read a changed original twice while retaining a visible high identity."""
    # Two attempts point to the same concealed card. An earlier reply can
    # narrow that card without changing either the lookup or the visible one.
    cards = jnp.arange(20)
    indices = jnp.array([0, 1, 2, 3, 8, 9, 10, 20])
    geometry = lane_stages.prepare(indices, cards)
    positions = jnp.array([[0, 9, 19, 9], [19, 0, 9, 0]], dtype=jnp.int8)
    support = jnp.full(20, 7, dtype=jnp.uint32).at[19].set(1 << 24)
    route = SimpleNamespace(cursor=jnp.array([0, 1], jnp.uint8))
    candidates = record_geometry.RouteGeometry(
        positions, jnp.array([15, 15], jnp.uint8))
    windows = stage_slots._prepare(route, support, geometry, candidates)

    # Visible positions follow the concealed slots. Consumption must affect
    # both aliases but leave other visible and concealed cards independent.
    read = jax.jit(jax.vmap(stage_slots._read, in_axes=(0, None, None)))
    before = support[indices]
    after = before.at[5].set(2).at[0].set(4)
    original = read(windows[0], before, jnp.uint32(0))
    np.testing.assert_array_equal(original.address, [1, 32, 1 << 27, 32])
    np.testing.assert_array_equal(original.domain, [7, 7, 1 << 24, 7])
    np.testing.assert_array_equal(original.valid, [True, True, True, True])
    spent = read(windows[0], after, jnp.uint32(32))
    np.testing.assert_array_equal(spent.valid, [True, False, True, False])
    updated = read(windows[1], after, jnp.uint32(0))
    np.testing.assert_array_equal(updated.domain, [1 << 24, 4, 2, 4])
    np.testing.assert_array_equal(updated.valid, [False, True, True, True])


@pytest.mark.jax
def test_packed_copy_totals_do_not_carry_between_colours():
    """Check every rank and colour up to twenty overlapping promises."""
    # Even contradictory hands must keep counts distinct. Include an empty
    # hand, a full one and a different count in every neighbouring field.
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    expected = jnp.stack((jnp.zeros(25, int), jnp.full(25, 20), jnp.arange(25) % 21))
    members = jnp.arange(20)[None, :, None] < expected[:, None]
    donors = jnp.sum(jnp.where(members, bits, 0), -1)
    actual = jax.jit(jax.vmap(support_rules._copy_counts))(donors)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.jax
def test_preview_places_original_hands_in_permuted_observer_columns():
    """Keep the concealed giver evidence when owner and observer coincide."""
    # Each of the five givers has a different observer order. Give every
    # owner, slot and frozen round an address that exposes a wrong broadcast.
    seats = jnp.arange(5)
    columns = (seats[:, None] + seats[None, :] + 1) % 5
    giver = 4 - seats
    empty = preview_history.empty(5, 5, 4)

    def tags(field):
        """Give each entry a distinct nonzero word in its original layout."""
        # Source flags alternate so both true and false entries are checked.
        values = jnp.arange(field.size).reshape(field.shape) + 1
        return (values % 2 if field.dtype == bool else values).astype(field.dtype)

    owner = tags(empty.support)
    hidden = jax.tree.map(tags, empty.concealed)
    hidden = hidden._replace(support=hidden.support + 1000)
    stages = jax.tree.map(tags, empty.stages)
    snapshot = empty._replace(support=owner, concealed=hidden, stages=stages)
    ground = jnp.full((5, 5, 5, 20), 9999, jnp.uint32)
    inputs = SimpleNamespace(ground=ground, original_dependencies=jnp.stack((ground, ground), -1))
    physical = SimpleNamespace(feasible=jnp.ones((5, 5), bool))
    data = None, physical, snapshot.base, inputs, None, columns
    context = preview_history._restore(snapshot, data, giver)

    # In the shared slot the concealed hand wins. Every other owned hand
    # and each observer's four rounds must survive a fresh capture.
    saved = preview_history.capture(context, giver)
    shared = (columns == giver[:, None])[..., None] & (seats == giver[:, None, None])
    expected = jnp.where(shared[..., None], hidden.support[:, :, None], owner)
    np.testing.assert_array_equal(saved.support, expected)
    jax.tree.map(np.testing.assert_array_equal, saved.concealed, hidden)
    jax.tree.map(np.testing.assert_array_equal, saved.stages, stages)
