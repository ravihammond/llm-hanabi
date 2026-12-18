# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check preview evidence through reset, missed responses and training adapters."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
import numpy as np
import pytest

from rl.conventions.h_group import HGroupRuntime, HGroupTrainingState
from rl.conventions.h_group import index_kernel, jobs, knowledge, preview_history, prompt_waits, records
from rl.conventions.h_group import prospective, record_geometry, storage, workers
from rl.conventions.h_group import supplier_kernel
from rl.conventions.h_group.turn_carry import Carry
from tests.src.rl.conventions.h_group import scenario_support


@pytest.mark.jax
@pytest.mark.parametrize("live", [0, 3, 8])
def test_inactive_games_retain_all_original_fields(monkeypatch, live):
    """Keep every field in the correct row across live and finished games."""
    # Interleave active games so copying a contiguous prefix would be visible.
    monkeypatch.setattr(pl, "pallas_call", partial(pl.pallas_call, interpret=True))
    active = (jnp.arange(8) * 3) % 8 < live
    hands = jnp.arange(8 * 5 * 4, dtype=jnp.int8).reshape(8, 5, 4)
    current = (hands, (jnp.arange(8, dtype=jnp.uint32), active))
    previous = jax.tree.map(jnp.bitwise_not, current)

    # The ordinary elementwise choice is independent of the aliased kernel.
    expected = workers.select_lanes(active, current, previous)
    result = workers._restore_games(active, current, previous)
    for original, updated in zip(jax.tree.leaves(expected), jax.tree.leaves(result), strict=True):
        np.testing.assert_array_equal(original, updated)


@pytest.mark.jax
@pytest.mark.parametrize("count", [0, 1, 4, 5, 8])
def test_response_rows_never_overwrite_a_previous_game(monkeypatch, count):
    """Exercise empty, sparse and dense responses with interleaved idle games."""
    # Interpret the same Pallas program so a masked lane still has to keep
    # its destination separate from a neighbouring game's position.
    monkeypatch.setattr(pl, "pallas_call", partial(pl.pallas_call, interpret=True))
    active = (jnp.arange(16) % 2 == 0) & (jnp.arange(16) < 2 * count)
    case, rows = preview_history._affected_rows(active, 4)
    expected = np.flatnonzero(active).tolist()[:4]
    assert int(case) == int(count > 0) + int(count > 4)
    assert rows.tolist() == expected + [16] * (4 - len(expected))


@pytest.mark.jax
@pytest.mark.parametrize("live", [0, 1, 3, 12, 16])
def test_clue_assignment_matches_ordinary_game_order(monkeypatch, live):
    """Keep every question in its original game, even between idle positions."""
    # Make holes within the clue rows and between occupied games. A full
    # queue must still grant at least one slot to every game with a question.
    pending = (jnp.arange(40)[None, :] + jnp.arange(16)[:, None]) % 3 == 0
    pending &= ((jnp.arange(16) * 7) % 16 < live)[:, None]
    ordinary = jobs._pack_alternatives(pending)
    monkeypatch.setattr(pl, "pallas_call", partial(pl.pallas_call, interpret=True))
    assigned = jobs._assign_alternatives(pending)
    jax.tree.map(np.testing.assert_array_equal, assigned, ordinary)


@pytest.mark.jax
def test_changed_clue_rows_cover_departures_new_focus_and_resets():
    """Invalidate exactly the records whose inputs changed in each game."""
    # A supplier left group zero. In the same game a response advanced group
    # one and a new clue referred to the same focus as group two.
    table = jnp.zeros((3, 1, 5, 8), jnp.uint32).at[0, 0, 0, 3].set(8)
    moved = jnp.zeros((3, 2), jnp.uint32).at[0, 1].set(8)
    progress = jnp.zeros((3, 1, 5, 5), jnp.bool_).at[0, 0, 1, 4].set(True)
    history = index_kernel.Transition(
        SimpleNamespace(table=table), jnp.array([True, True, False]),
        jnp.array([4, 3, 1]), moved, progress)

    # The second game reset. The third has no valid previous index, so
    # every position must be initialized, even in the unused suffix.
    focus = jnp.array([[[1, 7, 4, 5, 4]], [[-1] * 5], [[2, -1, -1, -1, -1]]])
    current = SimpleNamespace(lengths=jnp.array([5, 0, 1]), focus=focus)
    changed = index_kernel._changes(history, current)
    np.testing.assert_array_equal(
        changed[:, 0], [[1, 1, 1, 0, 1], [1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])


@pytest.mark.jax
def test_compact_stages_restore_original_windows_and_attempts():
    """Read the same field from one attempt and from the full public stage."""
    # The last slot and the first slot both need to survive a cursor move.
    # The separate flag byte distinguishes a missing attempt from position zero.
    slots = jnp.array([[0, 19, 3, 16], [19, 0, 0, 0]], jnp.uint32)
    flags = jnp.array([255, 1], jnp.uint32)
    positions = flags
    for index in range(4):
        positions |= slots[:, index] << jnp.uint32(8 + 5 * index)

    # The last identity, all eleven status bits and the high cursor bit each
    # sit at a field boundary. None may change its neighbouring field.
    words = jnp.array([25 | (2047 << 5) | (65535 << 16), 0], jnp.uint32)
    program = record_geometry.PackedProgram(jnp.uint16(0), words)
    waits = jnp.arange(10, dtype=jnp.uint16).reshape(2, 5)
    routes = record_geometry.PackedRoutes(positions, waits)
    group = record_geometry.GroupGeometry(routes, None, None, None, None, program)
    restored = record_geometry.unpack_geometry(group)

    # A kernel loads a single attempt. A general JAX reader expands the group.
    assert int(routes.positions[0, 1]) == 19
    np.testing.assert_array_equal(restored.routes.positions, slots)
    np.testing.assert_array_equal(restored.routes.flags, flags)
    np.testing.assert_array_equal(restored.routes.wait_masks, waits[:, :4])
    np.testing.assert_array_equal(restored.program.stage_identity_masks, [1 << 24, 0])
    np.testing.assert_array_equal(restored.program.stage_words, [2047, 0])
    np.testing.assert_array_equal(restored.program.window_words, [65535, 0])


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
def test_pass_refreshes_only_the_changed_observer_and_its_donors():
    """Advance a single cursor and preserve every other observer's decisions."""
    # The changed game is in the middle. Extra sparse slots must never write
    # the first or last game's original permissions.
    runtime = HGroupRuntime.from_environment(scenario_support.environment(2))
    physical = jax.tree.map(lambda value: jnp.repeat(value, 3, axis=0), _deal(4))
    state = runtime.initialize(physical)
    giver = jnp.argmax(physical.cur_player_idx, -1).astype(jnp.int32)
    context = knowledge.prepare_context(state, physical, runtime.topology)
    history = preview_history.capture(context, giver)
    stale = history._replace(support=history.support.at[1].set(0))

    # A passed cursor invalidates the second game's first observer. Mark all
    # previous hand words so that an unintended refresh is visible as well.
    routes = state.clues.play_routes
    cursor = routes.cursor.at[1, 0, 0, 0, 0].set(1)
    hand = jnp.full_like(state.ready.support_masks, 31)
    passed = state.replace(
        ready=state.ready.replace(support_masks=hand),
        clues=state.clues.replace(play_routes=routes.replace(cursor=cursor)))
    changed = prospective.changed_observers(state, passed, state.unresolved)

    def project(current, bank):
        """Compute permissions from the freshly repaired observer scopes."""
        # Use exactly the same projection as a real response.
        return knowledge.project_ready(current, bank, runtime.topology)

    context, ready = knowledge.prepare_context(
        passed, physical, runtime.topology, changes=(changed, jnp.ones(3, bool)),
        history=stale, project_pass=project)

    # All donor evidence in that game is current, but the other observer's
    # original permissions remain untouched.
    expected = hand.at[1, 0].set(state.ready.support_masks[1, 0])
    np.testing.assert_array_equal(ready.support_masks, expected)
    restored = preview_history.capture(context, giver)
    jax.tree.map(np.testing.assert_array_equal, restored, history)


@pytest.mark.jax
def test_every_predecessor_round_trips_in_the_private_layout():
    """Check every original colour, required rank and encodable predecessor."""
    # For each required identity, cover the four lower ranks of every other
    # colour both independently and all together. Include the absent stage.
    identities = jnp.arange(25)
    bits = jnp.uint32(1) << identities.astype(jnp.uint32)
    permitted = (identities[:, None] // 5 != identities[None, :] // 5)
    permitted &= identities[None, :] % 5 < 4
    words = jnp.where(permitted, bits[None, :], 0)
    words = jnp.concatenate((words, words.sum(1, keepdims=True)), axis=1)
    masks = jnp.pad(bits, (0, 1))
    words = jnp.pad(words, ((0, 1), (0, 0)))

    packed = storage.encode(masks, words)
    assert packed.dtype == jnp.uint16
    np.testing.assert_array_equal(packed[:-1, -1], 65535)
    np.testing.assert_array_equal(storage.decode(masks, packed), words)

    # The GPU reader decodes one attempted predecessor at a time. Exercise
    # both intact and lost evidence with the same colours and predecessor bits.
    for sources in (words, jnp.zeros_like(words)):
        arguments = (words << 1, masks[:, None], jnp.zeros_like(words))
        direct = prompt_waits.attempt(*arguments, words, sources)
        restored = prompt_waits.attempt(*arguments, packed, sources)
        jax.tree.map(np.testing.assert_array_equal, restored, direct)


@pytest.mark.jax
def test_grouped_training_rows_keep_permissions_and_evidence_together():
    """Select a new game without changing any field belonging to its neighbor."""
    # Give the two boards different hands and distinguish their histories too.
    runtime = HGroupRuntime.from_environment(scenario_support.environment(2))
    games = jax.tree.map(lambda a, b: jnp.concatenate((a, b)), _deal(4), _deal(3))
    initial = runtime.initialize(games)
    history = preview_history.empty(2, 2, 5)
    previous = initial, history
    updated = (initial.replace(unresolved=jnp.ones_like(initial.unresolved)),
               history._replace(giver=jnp.array([0, 1]), valid=jnp.ones(2, bool)))
    keep = jnp.array([True, False])

    def select(old, new):
        """Apply the training mask to grouped rows before reading the next turn."""
        # The same mask must govern small flags, large records and donor proofs.
        return workers.select_lanes(keep, Carry.pack(*new), Carry.pack(*old)).unpack()

    expected = workers.select_lanes(keep, updated, previous)
    jax.tree.map(np.testing.assert_array_equal, jax.jit(select)(previous, updated), expected)


@pytest.mark.jax
def test_grouped_repairs_preserve_native_records_and_drop_padding():
    """Patch one game without confusing its row with another game's fields."""
    # Share a short integer block between permissions and evidence. The large
    # ledger should stay in its original shape across both batch widths.
    ledger = jnp.arange(3 * 8 * 80, dtype=jnp.uint32).reshape(3, 8, 80)
    permissions = jnp.arange(3, dtype=jnp.uint32)
    proof = jnp.arange(6, dtype=jnp.uint32).reshape(3, 2)
    original = Carry.pack((permissions, ledger), (proof, permissions > 0))
    assert ledger.shape in [block.shape for block in original.blocks]

    # The second update carries a real value but has no destination. It
    # must never overwrite either the repaired game or the last game.
    repair = Carry.pack((permissions[:2], ledger[:2]), (proof[:2], permissions[:2] > 0))
    updated = original.replace_rows(jnp.array([1, 3]), repair).unpack()
    expected = jax.tree.map(lambda field: field[jnp.array([0, 0, 2])], original.unpack())
    jax.tree.map(np.testing.assert_array_equal, updated, expected)


@pytest.mark.jax
def test_packed_responses_keep_candidate_positions_and_progress():
    """Check every prerequisite identity, including empty and retired stages."""
    # The first five candidates include a gap, both ID limits and a later
    # answer. Advancing the cursor must never renumber these original cards.
    routes = records.empty_play_routes((2,))
    shape = routes.stage_roles.shape
    labels = jnp.arange(routes.stage_roles.size).reshape(shape) % 26
    bits = jnp.uint32(1) << jnp.maximum(labels - 1, 0).astype(jnp.uint32)
    candidates = jnp.array([49, -1, 0, 32, 47], jnp.int8)
    original = routes.replace(
        stage_identity_masks=jnp.where(labels == 0, 0, bits),
        stage_roles=(labels % 4).astype(jnp.uint8),
        candidate_ids=jnp.broadcast_to(candidates, routes.candidate_ids.shape),
        candidate_enabled=jnp.where(labels % 3 == 0, 0, 29).astype(jnp.uint8),
        cursor=(labels % 6).astype(jnp.uint8),
        conditional=(labels % 3 == 2),
        done=(labels % 2 == 0),
        stage_retired=(labels % 5 == 1),
        fulfilled_by=jnp.where(labels % 2 == 0, 49, -1).astype(jnp.int8))

    # The public decoder and individual GPU stage reader must agree exactly.
    packed = storage.pack_routes(original)
    jax.tree.map(np.testing.assert_array_equal, storage.unpack_routes(packed), original)
    reader = storage.read_routes(packed)
    for slot in range(5):
        np.testing.assert_array_equal(
            reader.candidate_ids[..., slot], original.candidate_ids[..., slot])
    np.testing.assert_array_equal(reader.stage_identity_masks[...], original.stage_identity_masks)
    np.testing.assert_array_equal(reader.fulfilled_by[...], original.fulfilled_by)


@pytest.mark.jax
def test_group_order_keeps_original_positions_across_both_words():
    """Visit each accepted clue once, including the last two game columns."""
    # Leave the first and several middle groups unused. Resetting the low
    # word must not shift any of the positions in the high word.
    groups = jnp.uint32((1 << 31) | 2), jnp.uint32(1 | (1 << 6) | (1 << 7))

    def append(group, state):
        """Keep the original group index at its chronological position."""
        # Record the order so repeated and skipped visits are both observable.
        history, index = state
        return history.at[index].set(group), index + 1

    initial = jnp.full(5, -1, jnp.int32), jnp.int32(0)
    result, visits = supplier_kernel.chronological(groups, 5, append, initial)
    assert result.tolist() == [1, 31, 32, 38, 39]
    assert int(visits) == 5
    empty, visits = supplier_kernel.chronological(groups, 0, append, initial)
    assert empty.tolist() == [-1] * 5
    assert int(visits) == 0


@pytest.mark.jax
def test_public_identity_is_independent_of_active_clue_permissions():
    """Keep all public identities and the no-reveal marker beside live claims."""
    # Set every positive identity bit and toggle retention independently.
    # Neither field should change what a public reveal proves.
    faces = jnp.arange(26, dtype=jnp.uint32)
    flags = ((faces & 1) << jnp.uint32(31)) | jnp.uint32((1 << 25) - 1)
    packed = (faces << jnp.uint32(25)) | flags
    expected = jnp.uint32(1) << faces
    np.testing.assert_array_equal(record_geometry._public_identity(packed), expected)


@pytest.mark.jax
def test_permissions_preserve_each_rank_and_colour_reading():
    """Keep ten independent permissions on the original clue's line."""
    # Put all ten clues in different games. Assign a different subset of
    # the five eligible identities to every reading and projection.
    games = jnp.arange(10)
    clues = SimpleNamespace(kinds=(games // 5)[:, None], values=(games % 5)[:, None])
    colour = games[:, None] % 5
    offsets = jnp.arange(5)
    ids = jnp.where(games[:, None] < 5, colour * 5 + offsets, offsets * 5 + colour)
    bits = jnp.uint32(1) << ids.astype(jnp.uint32)
    patterns = (0, 1, 2, 4, 8, 16, 31, 21, 10, 19)
    masks = tuple(jnp.where((pattern >> offsets) & 1, bits, 0).sum(1) for pattern in patterns)

    # Reading any one field must leave its neighbours out of the result.
    packed = index_kernel._permissions(clues, (games, 0, 0), masks)
    for number, expected in enumerate(masks):
        actual = record_geometry._permission(packed[number // 5], number)
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.jax
def test_packed_training_ledger_preserves_originals_and_reset_padding():
    """Check that compact rows publish the ordinary tracker before and after reset."""
    # Put a retained wait in the last reserved column of just one game.
    # Both a shared and an observer-specific field must survive publication.
    authority = scenario_support.arranged_authority(5, {})
    games = jax.tree.map(lambda value: jnp.stack((value, value)), authority)
    runtime = HGroupRuntime.from_environment(scenario_support.environment(5))
    initial = runtime.initialize(games)
    bank = initial.clues
    slot = storage.GROUPS - 1
    key = 0, 4, slot, 2, 3
    routes = bank.play_routes
    masks = routes.stage_identity_masks.at[key].set(1 << 12)
    # Only the focus has an extra supplier. One other touched card has no
    # retained meaning, and two reservations share the same original proof.
    observer = 0, 4, slot
    ids = jnp.array([0, 32, 49, 1], jnp.int8)
    touch_proof = jnp.array([[1, 0], [8, 1], [0, 1 << 17], [0, 0]], jnp.uint32)
    side_proof = jnp.array([[8, 1], [0, 0], [8, 1], [0, 0]], jnp.uint32)
    bank = bank.replace(
        touched_card_ids=bank.touched_card_ids.at[0, slot].set(ids),
        focus_card_ids=bank.focus_card_ids.at[observer].set(32),
        touch_masks=bank.touch_masks.at[observer].set(jnp.array([1, 2, 4, 0], jnp.uint32)),
        touch_dependencies=bank.touch_dependencies.at[observer].set(touch_proof),
        side_reserved_masks=bank.side_reserved_masks.at[observer].set(
            jnp.array([8, 0, 8, 0], jnp.uint32)),
        side_reserved_dependencies=bank.side_reserved_dependencies.at[observer].set(side_proof))
    waits = bank.prompt_waits
    words = waits.required_masks.at[(*key, 3)].set((1 << 23) | 1)
    # Keep both ends of the card and identity ranges. The high eighteen
    # reader bits end exactly where the first compact card label begins.
    sources = 0, 4, slot, slice(0, 2)
    waits = waits.replace(
        card_ids=waits.card_ids.at[sources].set(jnp.array([0, 49], jnp.int8)),
        source_masks=waits.source_masks.at[sources].set(jnp.array([1, 1 << 24], jnp.uint32)),
        source_proof=waits.source_proof.at[sources].set(
            jnp.array([[1, 0], [0xFFFFFFFF, 0x3FFFF]], jnp.uint32)))
    bank = bank.replace(count=bank.count.at[0].set(storage.GROUPS),
                        giver=bank.giver.at[0, slot].set(2),
                        play_routes=routes.replace(stage_identity_masks=masks),
                        prompt_waits=waits.replace(required_masks=words))
    full = initial.replace(clues=bank)
    private = storage.trim(full)
    jax.tree.map(np.testing.assert_array_equal, storage.publish(private), full)

    # Resetting the other game must leave that wait intact. Then clear both.
    for reset, expected in (([False, True], full), ([True, True], initial)):
        cleared = records.reset(private.clues, jnp.asarray(reset), runtime.topology)
        published = storage.publish(private.replace(clues=cleared))
        jax.tree.map(np.testing.assert_array_equal, published, expected)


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
