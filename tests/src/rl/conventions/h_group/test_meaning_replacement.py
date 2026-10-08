# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Retire superseded meanings without losing their valid card identities."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import semantic_model
from tests.src.rl.conventions.h_group import established_play_test_support
from tests.src.rl.conventions.h_group import semantic_test_fixtures

_profile_actions = jax.jit(
    semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
)
_step_selected = jax.jit(h_group.HSM.step_selected, static_argnums=(0,))
_evaluate_actions = jax.jit(h_group.HSM.evaluate_actions, static_argnums=(0,))


def _clue_update(machine, state, before, *, action, rank=None, color=None):
    """Apply one arranged clue boundary through the public selected update.

    Args:
        machine: HSM configured for this boundary's player count.
        state: Convention state before the selected clue.
        before: Authority boundary aligned with the convention state.
        action: Canonical action ID for the acting player's clue.
        rank: Zero-based rank of a rank clue to player one.
        color: Zero-based color of a color clue to player one.

    Returns:
        The resulting authority boundary and successful selected update.
    """
    # Update literal knowledge before asking the HSM to retain the clue.
    after = semantic_test_fixtures.after_clue(
        before, target=1, rank=rank, color=color,
    )
    update = _step_selected(
        machine, state, before, after, jnp.asarray([action]),
        jnp.asarray([True]), jnp.asarray([False]),
    )
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]
    return after, update


def _overlapping_save_boundary(save_class):
    """Choose a save family whose delayed Plays overlap its Save identities.

    Args:
        save_class: Five, Two, or rank-based Critical Save example.

    Returns:
        HSM, boundary, clue rank, note kind, and expected identity masks.
    """
    # Reuse the independent established-connection fixtures for all save ranks.
    if save_class != "two":
        return established_play_test_support._delayed_save_boundary(save_class)
    machine, before = (
        established_play_test_support._unknown_established_one_boundary()
    )
    return (
        machine, before, 1, hsm_types.CardNoteKind.TWO_SAVE,
        (1 << 6) | (1 << 11), (1 << 1) | (1 << 16) | (1 << 21),
        (1 << 1) | (1 << 21),
    )


def _assert_no_focus_save(state):
    """Check returned storage contains no live Save for Bob's first card.

    Args:
        state: Public selected update's next convention state.
    """
    # A retired meaning must leave storage as well as the visible card notes.
    focus_id = state.hand_card_ids[0, 1, 0]
    save_routes = (
        (state.route_variant_bits[0] != 0)
        & (state.route_focus_card_id[0] == focus_id)
        & ((state.route_final_kind[0] & hsm_types.ROUTE_KIND_MASK)
           == int(hsm_types.RouteKind.SAVE))
    )
    assert not bool(jnp.any(save_routes))


@pytest.mark.jax
@pytest.mark.parametrize("save_class", ["five", "two", "critical"])
def test_repeated_clue_retires_save_without_losing_delayed_plays(save_class):
    """Replace an overlapping Save while keeping its delayed colors.

    Args:
        save_class: Save family whose meanings overlap delayed Plays.
    """
    # Bob's known lower rank supplies colors that his initial Save protects.
    machine, before, rank, kind, ready, delayed, saved = (
        _overlapping_save_boundary(save_class)
    )
    after, first = _clue_update(
        machine, machine.initialize(before), before, rank=rank, action=20 + rank,
    )
    original = _profile_actions(
        first.next_state, after, jnp.asarray([[5]]), jnp.asarray([[True]]),
        machine.topology,
    )
    original_focus = original.evidence.card_note_masks[0, 1, 0]
    assert int(original_focus[int(kind)]) == saved
    assert int(original_focus[int(hsm_types.CardNoteKind.PLAY)]) == ready | delayed

    # At a later unchanged boundary Cathy repeats the rank on the same focus.
    later = after.replace(cur_player_idx=jax.nn.one_hot(2, 3)[None])
    last, second = _clue_update(
        machine, first.next_state, later, rank=rank, action=25 + rank,
    )
    profiled = _profile_actions(
        second.next_state, last, jnp.asarray([[5]]), jnp.asarray([[True]]),
        machine.topology,
    )
    focus = profiled.evidence.card_note_masks[0, 1, 0]
    assert int(focus[int(kind)]) == 0
    assert int(focus[int(hsm_types.CardNoteKind.PLAY)]) == ready | delayed
    assert int(profiled.evidence.ready_masks[0, 1, 0, 0]) == ready
    assert profiled.result.follows.tolist() == [[False]]
    _assert_no_focus_save(second.next_state)


def _color_critical_boundary():
    """Arrange a critical red four connected through Cathy's known red three.

    Returns:
        A three-player HSM and authority before a color-based Critical Save.
    """
    # Keep the red supplier outside Bob's hand so repeated red still focuses R4.
    machine = h_group.HSM(game_topology.Topology.standard(3))
    before = semantic_test_fixtures.authority_boundary(
        3, {0: (5, 10, 15, 20, 6), 1: (3, 11, 16, 21, 7),
            2: (2, 12, 17, 22, 8)},
        fireworks=(2, 0, 0, 0, 0),
    )
    before = before.replace(
        discard_pile=before.discard_pile.at[0, 0, 0, 3].set(1),
        card_knowledge=before.card_knowledge.at[0, 2, 0].set(jax.nn.one_hot(2, 25)),
        ranks_revealed=before.ranks_revealed.at[0, 2, 0, 2].set(1),
    )
    return machine, before


@pytest.mark.jax
def test_repeated_color_clue_retires_overlapping_critical_save():
    """Replace a color-based Critical Save without losing its connected Play."""
    # The first red clue permits both the delayed red four and its protection.
    machine, before = _color_critical_boundary()
    after, first = _clue_update(
        machine, machine.initialize(before), before, color=0, action=10,
    )
    original = _profile_actions(
        first.next_state, after, jnp.asarray([[5]]), jnp.asarray([[True]]),
        machine.topology,
    )
    kind = int(hsm_types.CardNoteKind.CRITICAL_SAVE)
    assert int(original.evidence.card_note_masks[0, 1, 0, kind]) == 1 << 3

    # Cathy can justify the repeated Play with her literally known supplier.
    later = after.replace(cur_player_idx=jax.nn.one_hot(2, 3)[None])
    last, second = _clue_update(
        machine, first.next_state, later, color=0, action=15,
    )
    profiled = _profile_actions(
        second.next_state, last, jnp.asarray([[5]]), jnp.asarray([[True]]),
        machine.topology,
    )
    focus = profiled.evidence.card_note_masks[0, 1, 0]
    assert int(focus[kind]) == 0
    # Cathy's known useful R3 excludes a duplicate R3 through Good Touch.
    assert int(focus[int(hsm_types.CardNoteKind.PLAY)]) == 1 << 3
    assert int(profiled.evidence.ready_masks[0, 1, 0, 0]) == 0
    assert profiled.result.follows.tolist() == [[False]]

    _assert_no_focus_save(second.next_state)


@pytest.mark.jax
def test_equivalent_reclues_do_not_accumulate_live_groups():
    """Keep repeated current Play explanations within the same live storage."""
    # First establish the original ambiguity and then resolve its Save meaning.
    machine, before, rank, kind, ready, delayed, _ = (
        established_play_test_support._delayed_save_boundary("five")
    )
    after, first = _clue_update(
        machine, machine.initialize(before), before, rank=rank, action=24,
    )
    later = after.replace(cur_player_idx=jax.nn.one_hot(2, 3)[None])
    last, second = _clue_update(
        machine, first.next_state, later, rank=rank, action=29,
    )
    active = second.next_state.route_variant_bits[0] != 0
    original_rows = int(jnp.sum(active))
    original_groups = len(set(second.next_state.route_group_id[0][active].tolist()))

    # The same accepted clue adds no knowledge and must not consume more rows.
    state = second.next_state
    for _ in range(3):
        later = last.replace(cur_player_idx=jax.nn.one_hot(2, 3)[None])
        last, update = _clue_update(machine, state, later, rank=rank, action=29)
        state = update.next_state
        active = state.route_variant_bits[0] != 0
        assert int(jnp.sum(active)) == original_rows
        assert len(set(state.route_group_id[0][active].tolist())) == original_groups

    # Reusing storage must preserve complete current identity and ready sets.
    profiled = _profile_actions(
        state, last, jnp.asarray([[5]]), jnp.asarray([[True]]), machine.topology,
    )
    focus = profiled.evidence.card_note_masks[0, 1, 0]
    assert int(focus[int(kind)]) == 0
    assert int(focus[int(hsm_types.CardNoteKind.PLAY)]) == ready | delayed
    assert int(profiled.evidence.ready_masks[0, 1, 0, 0]) == ready


@pytest.mark.jax
@pytest.mark.parametrize(
    "observer, expected_play", [(0, 98304), (1, 32768), (2, 32768)],
    ids=["giver", "recipient", "third"],
)
def test_incidental_color_retouch_preserves_five_save(observer, expected_play):
    """Preserve a saved side card when a later clue focuses a different card.

    Args:
        observer: Seat whose model of the recipient is inspected.
        expected_play: Independently expected focus identities in that view.
    """
    # Bob's W5 starts on chop while his W1 remains available for a later Play.
    machine = h_group.HSM(game_topology.Topology.standard(3))
    before = semantic_test_fixtures.authority_boundary(
        3, {0: (0, 1, 2, 3, 0), 1: (19, 15, 6, 11, 21),
            2: (5, 10, 20, 7, 12)},
        fireworks=(0, 0, 0, 0, 0),
    )
    after, first = _clue_update(
        machine, machine.initialize(before), before, rank=4, action=24,
    )

    # White focuses the newly touched W1 and only adds color to the saved W5.
    later = after.replace(cur_player_idx=jax.nn.one_hot(2, 3)[None])
    last, second = _clue_update(
        machine, first.next_state, later, color=3, action=18,
    )
    inspected = last.replace(cur_player_idx=jax.nn.one_hot(observer, 3)[None])
    profiled = _profile_actions(
        second.next_state, inspected, jnp.asarray([[5]]), jnp.asarray([[True]]),
        machine.topology,
    )
    notes = profiled.evidence.card_note_masks[0, 1]
    assert int(notes[0, int(hsm_types.CardNoteKind.FIVE_SAVE)]) == 1 << 19
    # Alice cannot exclude her own hidden W1 Finesse supporting a delayed W2;
    # the other observers see her red hand and retain only the immediate W1.
    assert int(notes[1, int(hsm_types.CardNoteKind.PLAY)]) == expected_play

    # The compatible protection remains present in the current returned state.
    state = second.next_state
    focus_id = state.hand_card_ids[0, 1, 0]
    saves = (state.route_focus_card_id[0] == focus_id) & (
        (state.route_final_kind[0] & hsm_types.ROUTE_KIND_MASK)
        == int(hsm_types.RouteKind.SAVE)
    )
    assert bool(jnp.any(saves & (state.route_variant_bits[0] != 0)))


def _two_save_at_route_capacity(known_ranks):
    """Fill two route slots with a real accepted Play-or-Two-Save clue.

    Args:
        known_ranks: Whether Alice knows her higher ranks exclude a one Finesse.

    Returns:
        HSM, later authority boundary, and state before Cathy's repeated clue.
    """
    # The initial Play-or-Save group occupies both available route rows.
    machine = h_group.HSM(game_topology.Topology.standard(3), route_capacity=2)
    before = semantic_test_fixtures.authority_boundary(
        3, {0: (2, 8, 13, 18, 23), 1: (6, 4, 9, 14, 19),
            2: (3, 7, 12, 17, 22)},
        fireworks=(0, 1, 1, 0, 0),
    )
    # Known higher ranks remove Alice's extra hidden-one interpretations.
    if known_ranks:
        ranks = jnp.asarray([2, 3, 3, 3, 3])
        before = before.replace(
            card_knowledge=before.card_knowledge.at[0, 0].set(
                jnp.arange(25)[None] % 5 == ranks[:, None]
            ),
            ranks_revealed=before.ranks_revealed.at[0, 0, jnp.arange(5), ranks].set(1),
        )
    after, first = _clue_update(
        machine, machine.initialize(before), before, rank=1, action=21,
    )
    assert int(jnp.sum(first.next_state.route_variant_bits != 0)) == 2
    later = after.replace(cur_player_idx=jax.nn.one_hot(2, 3)[None])
    return machine, later, first.next_state


@pytest.mark.jax
def test_reclue_reuses_superseded_rows_at_route_capacity():
    """Accept a focused re-clue when reclaimed storage fits its live meaning."""
    # Every observer excludes extra hidden connections, so all current Plays fit.
    machine, later, state = _two_save_at_route_capacity(known_ranks=True)

    # Candidate classification must account for the rows that replacement frees.
    candidate = _evaluate_actions(
        machine, state, later, jnp.asarray([[26]]),
        jnp.asarray([[True]]),
    )
    assert candidate.capacity_overflow.tolist() == [[False]]
    assert candidate.follows.tolist() == [[True]]

    # Committing the same accepted clue leaves only its shared current Play.
    last, second = _clue_update(
        machine, state, later, rank=1, action=26,
    )
    assert int(jnp.sum(second.next_state.route_variant_bits != 0)) == 1
    _assert_no_focus_save(second.next_state)
    profiled = _profile_actions(
        second.next_state, last, jnp.asarray([[5]]), jnp.asarray([[True]]),
        machine.topology,
    )
    focus = profiled.evidence.card_note_masks[0, 1, 0]
    assert int(focus[int(hsm_types.CardNoteKind.PLAY)]) == (1 << 6) | (1 << 11)
    assert profiled.result.follows.tolist() == [[True]]


def _assert_meaning_records_unchanged(actual, expected):
    """Check an atomic failure retains every current semantic record.

    Args:
        actual: Returned state after the overflowing selected update.
        expected: Original convention state before the selected clue.
    """
    # Public facts can advance, but incomplete meanings cannot replace old data.
    for name in expected.__dataclass_fields__:
        if name.startswith(("route_", "good_touch_")):
            assert jnp.array_equal(getattr(actual, name), getattr(expected, name))


@pytest.mark.jax
def test_other_observer_replacement_overflow_preserves_shared_records():
    """Roll back all meanings when another observer's accepted clues do not fit."""
    # Cathy sees Alice's higher cards, so Cathy's own repeated clue fits one row.
    machine, before, state = _two_save_at_route_capacity(known_ranks=False)
    candidate = _evaluate_actions(
        machine, state, before, jnp.asarray([[26]]), jnp.asarray([[True]]),
    )
    assert candidate.capacity_overflow.tolist() == [[False]]
    assert candidate.follows.tolist() == [[True]]
    assert state.capacity_overflow.tolist() == [False]

    # Alice can infer hidden-one connections; storing every observer overflows.
    after = semantic_test_fixtures.after_clue(before, target=1, rank=1)
    update = _step_selected(
        machine, state, before, after, jnp.asarray([26]),
        jnp.asarray([True]), jnp.asarray([False]),
    )
    assert update.capacity_overflow.tolist() == [True]
    assert update.next_state.capacity_overflow.tolist() == [True]
    assert update.follows.tolist() == [False]
    assert update.violations.tolist() == [False]
    _assert_meaning_records_unchanged(update.next_state, state)


def _saved_five_with_insufficient_replacement_space():
    """Retain an earlier Save before a re-clue needs four distinct Play routes.

    Returns:
        HSM, current authority, and retained convention state with two slots.
    """
    # The earlier rank clue was a pure Save before the current stacks developed.
    original, authority, *_ = (
        established_play_test_support._delayed_save_boundary("five")
    )
    machine = h_group.HSM(original.topology, route_capacity=2)
    before = semantic_test_fixtures.after_clue(
        authority, target=1, rank=4, next_player=2,
    )
    state = machine.initialize(before)
    focus = state.hand_card_ids[0, 1, 0]
    fives = sum(1 << identity for identity in (4, 9, 14, 19, 24))

    # Preserve that current protection; no history or incoming Play is installed.
    state = state.replace(
        route_variant_bits=state.route_variant_bits.at[0, 0].set(7),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(focus),
        route_group_id=state.route_group_id.at[0, 0].set(0),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(fives),
        route_final_kind=state.route_final_kind.at[0, 0].set(
            int(hsm_types.RouteKind.SAVE) | hsm_types.SAVE_FIVE_FLAG
        ),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(7),
        good_touch_card_id=state.good_touch_card_id.at[0, 0].set(focus),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(fives),
    )
    return machine, before, state


@pytest.mark.jax
def test_replacement_overflow_preserves_all_existing_meaning_records():
    """Reject an oversized replacement without committing partial meanings."""
    # One immediate union and three distinct connections cannot fit two rows.
    machine, before, state = _saved_five_with_insufficient_replacement_space()
    candidate = _evaluate_actions(
        machine, state, before, jnp.asarray([[29]]), jnp.asarray([[True]]),
    )
    assert candidate.capacity_overflow.tolist() == [[True]]
    assert candidate.follows.tolist() == [[False]]
    assert candidate.violations.tolist() == [[False]]
    assert state.capacity_overflow.tolist() == [False]

    # The real clue may update public knowledge, but cannot commit half a meaning.
    after = semantic_test_fixtures.after_clue(before, target=1, rank=4)
    update = _step_selected(
        machine, state, before, after, jnp.asarray([29]),
        jnp.asarray([True]), jnp.asarray([False]),
    )
    assert update.capacity_overflow.tolist() == [True]
    assert update.next_state.capacity_overflow.tolist() == [True]
    assert update.follows.tolist() == [False]
    assert update.violations.tolist() == [False]
    _assert_meaning_records_unchanged(update.next_state, state)


def _split_direct_alternative(state, identities):
    """Re-encode a direct Play as equivalent single-identity alternatives.

    Args:
        state: Returned public state containing one direct Play identity union.
        identities: The two single-identity masks composing that union.

    Returns:
        An equivalent state with two alternatives in the original clue group.
    """
    # Membership merging can leave an equivalent group split across mask rows.
    selected = (
        (state.route_variant_bits[0] != 0)
        & (state.route_identity_mask[0] == identities[0] | identities[1])
        & (state.route_prerequisite_count[0] == 0)
        & (state.route_final_kind[0] == int(hsm_types.RouteKind.PLAY))
    )
    assert int(jnp.sum(selected)) == 1
    source = int(jnp.argmax(selected))
    destination = int(jnp.argmax(state.route_variant_bits[0] == 0))
    fields = {
        name: getattr(state, name).at[0, destination].set(getattr(state, name)[0, source])
        for name in state.__dataclass_fields__ if name.startswith("route_")
    }

    # Only the mask partition changes; complete prescriptions stay attached.
    fields["route_identity_mask"] = fields["route_identity_mask"].at[
        0, source
    ].set(identities[0]).at[0, destination].set(identities[1])
    return candidate_storage.update(state, **fields)


@pytest.mark.jax
def test_equivalent_mask_partitions_do_not_preserve_redundant_groups():
    """Coalesce equivalent groups despite different identity-mask partitions."""
    # Establish the same current Play group used by the ordinary re-clue case.
    machine, before, rank, _, ready, delayed, _ = (
        established_play_test_support._delayed_save_boundary("five")
    )
    after, first = _clue_update(
        machine, machine.initialize(before), before, rank=rank, action=24,
    )
    later = after.replace(cur_player_idx=jax.nn.one_hot(2, 3)[None])
    last, second = _clue_update(
        machine, first.next_state, later, rank=rank, action=29,
    )
    original_rows = int(jnp.sum(second.next_state.route_variant_bits != 0))
    split = _split_direct_alternative(second.next_state, (1 << 9, 1 << 14))
    before_reclue = _profile_actions(
        split, last, jnp.asarray([[5]]), jnp.asarray([[True]]), machine.topology,
    )
    play = int(hsm_types.CardNoteKind.PLAY)
    assert int(before_reclue.evidence.card_note_masks[0, 1, 0, play]) == ready | delayed
    assert int(before_reclue.evidence.ready_masks[0, 1, 0, 0]) == ready

    # Repeating the same prescription must recognize the complete old union.
    later = last.replace(cur_player_idx=jax.nn.one_hot(2, 3)[None])
    after, update = _clue_update(machine, split, later, rank=rank, action=29)
    state = update.next_state
    active = state.route_variant_bits[0] != 0
    focus = state.hand_card_ids[0, 1, 0]
    focused = active & (state.route_focus_card_id[0] == focus)
    assert len(set(state.route_group_id[0][focused].tolist())) == 1
    assert int(jnp.sum(active)) == original_rows
    profiled = _profile_actions(
        state, after, jnp.asarray([[5]]), jnp.asarray([[True]]), machine.topology,
    )
    assert int(profiled.evidence.card_note_masks[0, 1, 0, play]) == ready | delayed
    assert int(profiled.evidence.ready_masks[0, 1, 0, 0]) == ready
