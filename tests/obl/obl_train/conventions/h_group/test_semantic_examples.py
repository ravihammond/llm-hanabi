# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check concrete clue, play, Save, and discard examples.

Build fixed hands and apply selected actions or inspect their classifications.
Compare stored meanings and observer views as clues restrict cards, reveals
remove possibilities, and plays clear completed routes.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group import authority as authority_lib
from obl.obl_train.conventions.h_group import game_topology
from obl.obl_train.conventions.h_group import hsm_types
from obl.obl_train.conventions.h_group import semantic_model
from tests.obl.obl_train.conventions.h_group import (
    semantic_test_fixtures as semantic_cases,
)


@pytest.fixture
def double_chop_twos() -> tuple[h_group.HSM, object, object]:
    """Build two yellow-two chops with different side-card knowledge.

    Place a yellow two followed by a red two in each other player's hand. Give
    Bob exact knowledge of the red two and initialize the three-player HSM so
    the tests can compare clean and bad-side-touch Saves.

    Returns:
        A tuple containing the HSM, the one-game authority state, and the
        initialized HSM state.
    """
    authority = semantic_cases.authority_boundary(
        3,
        {
            0: (0, 5, 10, 15, 20),
            1: (6, 1, 2, 13, 19),
            2: (6, 1, 12, 18, 24),
        },
        fireworks=(0, 0, 0, 0, 0),
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    known_r2 = jax.nn.one_hot(1, 25, dtype=jnp.float32)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 1, 1].set(known_r2),
        ranks_revealed=authority.ranks_revealed.at[0, 1, 1, 1].set(1),
    )
    return machine, authority, machine.initialize(authority)


@pytest.mark.jax
def test_duplicate_green_three_clues_violate_documented_good_touch() -> None:
    """Check that touching both green threes violates Good Touch.

    Put two playable green threes in the recipient's hand and evaluate both the
    green and rank-three clues. Require each clue to violate without a follow
    result or capacity overflow.
    """
    authority = semantic_cases.boundary(
        (12, 18, 12, 1, 17), fireworks=(0, 0, 2, 0, 0)
    )
    topology = game_topology.Topology.standard(2)
    machine = h_group.HSM(topology)

    result = machine.evaluate_actions(
        machine.initialize(authority),
        authority,
        jnp.asarray([[12, 17]], dtype=jnp.int32),
        jnp.ones((1, 2), dtype=jnp.bool_),
    )

    assert result.follows.tolist() == [[False, False]]
    assert result.violations.tolist() == [[True, True]]
    assert result.capacity_overflow.tolist() == [[False, False]]


@pytest.mark.jax
def test_double_chop_twos_allow_clean_and_side_bad_saves(
    double_chop_twos: tuple[h_group.HSM, object, object],
) -> None:
    """Check two Saves with clean and bad side touches.

    Compare rank-two clues to the two yellow-two chops and require both Saves to
    follow despite different Good Touch results. Apply the clue with the bad
    side touch and require a two-Save route without Good Touch records.

    Args:
        double_chop_twos: Fixture containing the HSM, authority, and state with
            two yellow-two chops and different red-two knowledge.
    """
    machine, authority, state = double_chop_twos
    actions = jnp.asarray([[21, 26]], dtype=jnp.int32)
    profiled = semantic_model.evaluate_actions_profiled(
        state,
        authority,
        actions,
        jnp.ones_like(actions, dtype=jnp.bool_),
        machine.topology,
    )

    assert tuple(
        int(jnp.argmax(authority.player_hands[0, player, 0]))
        for player in (1, 2)
    ) == (6, 6)
    assert profiled.evidence.focus_slot.tolist() == [[0, 0]]
    assert profiled.evidence.focus_card_id.tolist() == [[5, 10]]
    assert profiled.evidence.two_save_meaning.tolist() == [[True, True]]
    assert profiled.evidence.save_principle.tolist() == [[True, True]]
    assert profiled.evidence.good_touch.tolist() == [[True, False]]
    assert profiled.result.follows.tolist() == [[True, True]]
    assert profiled.result.violations.tolist() == [[False, False]]

    clue = machine.step_selected(
        state,
        authority,
        semantic_cases.after_clue(authority, next_player=1, target=2, rank=1),
        jnp.asarray([26], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    cathy_y2 = int(state.hand_card_ids[0, 2, 0])
    active_save = (
        (clue.next_state.route_variant_bits[0] != 0)
        & (
            clue.next_state.route_final_kind[0] & hsm_types.ROUTE_KIND_MASK
            == int(hsm_types.RouteKind.SAVE)
        )
        & (clue.next_state.route_final_kind[0] & hsm_types.SAVE_TWO_FLAG != 0)
        & (clue.next_state.route_focus_card_id[0] == cathy_y2)
    )

    assert clue.follows.tolist() == [True]
    assert clue.violations.tolist() == [False]
    assert bool(jnp.any(active_save))
    assert not bool(jnp.any(clue.next_state.good_touch_variant_bits))


def _assert_later_literal_trash_discard(machine, after, state) -> None:
    """Check a discard after literal knowledge makes the card Trash.

    Give Bob's first card exact red-one knowledge and mark red one as played.
    Match the observer guard to that identity, then require discarding the card
    to follow without a violation.

    Args:
        machine: HSM used to evaluate the later discard.
        after: Authority state with Bob as the current player.
        state: HSM state whose Bob-view first-slot guard is narrowed for the
            check.
    """
    known_red_one = jax.nn.one_hot(0, 25, dtype=jnp.float32)
    later = after.replace(
        card_knowledge=after.card_knowledge.at[0, 1, 0].set(known_red_one),
        fireworks=after.fireworks.at[0, 0, 0].set(1),
    )
    later_state = state.replace(
        variant_guard_masks=state.variant_guard_masks.at[0, 1, 0].set(1)
    )
    later_result = machine.evaluate_actions(
        later_state,
        later,
        jnp.asarray([[0]], dtype=jnp.int32),
        jnp.asarray([[True]]),
    )

    assert later_result.follows.tolist() == [[True]]
    assert later_result.violations.tolist() == [[False]]


@pytest.mark.jax
def test_accepted_violating_clue_blocks_duplicate_two_save(
    double_chop_twos: tuple[h_group.HSM, object, object],
) -> None:
    """Check that an accepted bad clue can block a later two Save.

    Apply a violating yellow clue and require its literal color mark without
    stored route or Good Touch meanings. Check the later clue violations and
    absent two Save, then verify that subsequent literal Trash can still be
    discarded.

    Args:
        double_chop_twos: Fixture containing the HSM, authority, and state with
            yellow-two chops in both other hands.
    """
    machine, authority, state = double_chop_twos
    after = semantic_cases.after_clue(
        authority, next_player=1, target=1, color=1
    )
    clue = machine.step_selected(
        state,
        authority,
        after,
        jnp.asarray([11], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    assert clue.follows.tolist() == [False]
    assert clue.violations.tolist() == [True]
    assert int(after.colors_revealed[0, 1, 0, 1]) == 1
    assert not bool(jnp.any(clue.next_state.good_touch_variant_bits))
    assert not bool(jnp.any(clue.next_state.route_variant_bits))

    actions = jnp.asarray([[11, 21]], dtype=jnp.int32)
    profiled = semantic_model.evaluate_actions_profiled(
        clue.next_state,
        after,
        actions,
        jnp.ones_like(actions, dtype=jnp.bool_),
        machine.topology,
    )

    assert profiled.result.follows.tolist() == [[False, False]]
    assert profiled.result.violations.tolist() == [[True, True]]
    assert not bool(profiled.evidence.two_save_meaning[0, 1])
    assert not bool(profiled.evidence.save_principle[0, 1])

    _assert_later_literal_trash_discard(machine, after, clue.next_state)


@pytest.mark.jax
def test_known_playable_card_follows_without_a_route() -> None:
    """Check a play supported by literal rank-one knowledge.

    Restrict the actor's first card to the five ones while every firework is
    empty. Evaluate its play from the initialized state and require a follow
    result without a violation.
    """
    authority = semantic_cases.authority_boundary(
        2,
        {0: (0, 6, 12, 18, 24)},
        fireworks=(0, 0, 0, 0, 0),
    )
    rank_ones = (jnp.arange(25) % 5 == 0).astype(jnp.float32)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(rank_ones)
    )
    topology = game_topology.Topology.standard(2)
    machine = h_group.HSM(topology)

    result = machine.evaluate_actions(
        machine.initialize(authority),
        authority,
        jnp.asarray([[topology.hand_size]], dtype=jnp.int32),
        jnp.asarray([[True]]),
    )

    assert result.follows.tolist() == [[True]]
    assert result.violations.tolist() == [[False]]


@pytest.mark.jax
def test_playable_chop_clue_licenses_play_and_blocks_discard() -> None:
    """Check the response to a rank-one clue on chop.

    Apply the clue to the recipient's playable first card. Require the clue and
    the card's play to follow, while discarding the same clued card violates.
    """
    authority = semantic_cases.boundary(
        (0, 24, 23, 22, 21), fireworks=(0, 0, 0, 0, 0)
    )
    topology = game_topology.Topology.standard(2)
    machine = h_group.HSM(topology)
    after = semantic_cases.after_clue(authority, target=1, rank=0)
    clue = machine.step_selected(
        machine.initialize(authority),
        authority,
        after,
        jnp.asarray([15], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )

    response = machine.evaluate_actions(
        clue.next_state,
        after,
        jnp.asarray([[0, 5]], dtype=jnp.int32),
        jnp.ones((1, 2), dtype=jnp.bool_),
    )

    assert clue.follows.tolist() == [True]
    assert clue.violations.tolist() == [False]
    assert response.follows.tolist() == [[False, True]]
    assert response.violations.tolist() == [[True, False]]


@pytest.mark.jax
def test_projection_exposes_grounded_good_touch_and_play_notes() -> None:
    """Check card-note masks after a direct rank-one clue.

    Apply the clue and project the recipient's first-card play. Compare the
    note-array shapes and require all five ones in Grounded, Good Touch, Play,
    and ready-Play masks, with no Trash identities.
    """
    authority = semantic_cases.boundary(
        (0, 24, 23, 22, 21), fireworks=(0, 0, 0, 0, 0)
    )
    topology = game_topology.Topology.standard(2)
    machine = h_group.HSM(topology)
    after = semantic_cases.after_clue(authority, target=1, rank=0)
    clue = machine.step_selected(
        machine.initialize(authority),
        authority,
        after,
        jnp.asarray([15], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    views, _ = authority_lib.project_safe_actions(
        clue.next_state,
        after,
        jnp.asarray([[topology.hand_size]], dtype=jnp.int32),
        topology,
        variant_limit=2,
    )
    notes = views.card_notes.masks[0, 1, 1, 0]
    rank_ones = sum(1 << identity for identity in range(0, 25, 5))

    assert views.card_notes.masks.shape == (1, 2, 2, 5, 9)
    assert views.card_notes.ready_masks[..., 0].shape == (1, 2, 2, 5)
    assert int(notes[int(hsm_types.CardNoteKind.GROUNDED)]) == rank_ones
    assert int(notes[int(hsm_types.CardNoteKind.GOOD_TOUCH)]) == rank_ones
    assert int(notes[int(hsm_types.CardNoteKind.PLAY)]) == rank_ones
    assert int(notes[int(hsm_types.CardNoteKind.TRASH)]) == 0
    assert int(views.card_notes.ready_masks[0, 1, 1, 0, 0]) == rank_ones


@pytest.mark.jax
def test_trash_is_relative_to_each_modeled_owner() -> None:
    """Check that a promised copy gives different owners different Trash.

    Promise one of Cathy's rank-one cards and project the hands from Alice's
    view. Keep red one possible in the checked Bob and Cathy cards, but mark it
    Trash only for Bob.
    """
    authority = semantic_cases.authority_boundary(
        3,
        {
            0: (1, 6, 11, 16, 21),
            1: (0, 2, 7, 12, 17),
            2: (0, 0, 3, 8, 13),
        },
        fireworks=(0, 0, 0, 0, 0),
    )
    rank_ones = jnp.asarray(
        [identity % 5 == 0 for identity in range(25)], dtype=jnp.float32
    )
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 2, :2].set(rank_ones),
        ranks_revealed=authority.ranks_revealed.at[0, 2, :2, 0].set(1),
    )
    topology = game_topology.Topology.standard(3)
    machine = h_group.HSM(topology)
    state = machine.initialize(authority)
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, 0].set(
            state.hand_card_ids[0, 2, 0]
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(
            sum(1 << identity for identity in range(0, 25, 5))
        ),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(7),
    )
    views, _ = authority_lib.project_safe_actions(
        state,
        authority,
        jnp.asarray([[0]], dtype=jnp.int32),
        topology,
        all_outer=True,
        variant_limit=3,
    )
    red_one = 1 << 0
    bob = views.card_notes.masks[0, 0, 1, 0]
    cathy = views.card_notes.masks[0, 0, 2, 2]

    assert int(bob[int(hsm_types.CardNoteKind.GROUNDED)]) & red_one
    assert int(cathy[int(hsm_types.CardNoteKind.GROUNDED)]) & red_one
    assert int(bob[int(hsm_types.CardNoteKind.TRASH)]) & red_one
    assert not int(cathy[int(hsm_types.CardNoteKind.TRASH)]) & red_one


@pytest.mark.jax
def test_outside_observer_stores_recipient_self_good_touch_support() -> None:
    """Check that an outside view keeps the recipient's uncertain meaning.

    Give Bob a rank-one clue while Cathy becomes the actor, then inspect Cathy's
    view of Bob's focus. Require all five ones in Grounded, Good Touch, Play,
    and the stored Good Touch record.
    """
    authority = semantic_cases.authority_boundary(
        3,
        {
            0: (1, 6, 11, 16, 21),
            1: (20, 2, 7, 12, 17),
            2: (0, 5, 10, 15, 20),
        },
        fireworks=(0, 0, 0, 0, 0),
    )
    topology = game_topology.Topology.standard(3)
    machine = h_group.HSM(topology)
    after = semantic_cases.after_clue(
        authority, next_player=2, target=1, rank=0
    )
    update = machine.step_selected(
        machine.initialize(authority),
        authority,
        after,
        jnp.asarray([20], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    views, _ = authority_lib.project_safe_actions(
        update.next_state,
        after,
        jnp.asarray([[0]], dtype=jnp.int32),
        topology,
        all_outer=True,
        variant_limit=3,
    )
    rank_ones = sum(1 << identity for identity in range(0, 25, 5))
    notes = views.card_notes.masks[0, 2, 1, 0]
    focus = int(update.next_state.hand_card_ids[0, 1, 0])
    fact = (update.next_state.good_touch_card_id[0] == focus) & (
        update.next_state.good_touch_variant_bits[0] & jnp.uint32(1 << 2) != 0
    )

    assert update.follows.tolist() == [True]
    assert int(notes[int(hsm_types.CardNoteKind.GROUNDED)]) == rank_ones
    assert int(notes[int(hsm_types.CardNoteKind.GOOD_TOUCH)]) == rank_ones
    assert int(notes[int(hsm_types.CardNoteKind.PLAY)]) == rank_ones
    assert (
        int(
            jnp.bitwise_or.reduce(
                update.next_state.good_touch_identity_mask[0, fact]
            )
        )
        == rank_ones
    )


@pytest.mark.jax
def test_outside_observer_stores_recipient_self_two_save_support() -> None:
    """Check the recipient's full rank-two Save possibilities.

    Apply a rank-two clue to a yellow-two chop and project the result from both
    observers. Require the outside observer's two-Save note to retain every
    rank-two identity.
    """
    authority = semantic_cases.authority_boundary(
        2,
        {0: (0, 5, 10, 15, 20), 1: (6, 2, 8, 14, 24)},
        fireworks=(0, 0, 0, 0, 0),
    )
    topology = game_topology.Topology.standard(2)
    machine = h_group.HSM(topology)
    after = semantic_cases.after_clue(authority, target=1, rank=1)
    update = machine.step_selected(
        machine.initialize(authority),
        authority,
        after,
        jnp.asarray([16], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    views, _ = authority_lib.project_safe_actions(
        update.next_state,
        after,
        jnp.asarray([[0]], dtype=jnp.int32),
        topology,
        all_outer=True,
        variant_limit=2,
    )
    rank_twos = sum(1 << identity for identity in range(1, 25, 5))

    assert update.follows.tolist() == [True]
    assert (
        int(
            views.card_notes.masks[
                0, 0, 1, 0, int(hsm_types.CardNoteKind.TWO_SAVE)
            ]
        )
        == rank_twos
    )


@pytest.mark.jax
def test_selected_clue_splits_distinct_outer_play_and_save_meanings() -> None:
    """Check separate Play and Save views for a rank-two clue.

    Clue a red-two chop while only red one is played. Require two recipient
    variants whose guard masks cover every two, with red two ready to play and
    the other twos kept as two-Save possibilities.
    """
    authority = semantic_cases.boundary(
        (1, 24, 23, 22, 20), fireworks=(1, 0, 0, 0, 0)
    )
    topology = game_topology.Topology.standard(2)
    machine = h_group.HSM(topology)
    after = semantic_cases.after_clue(authority, target=1, rank=1)
    clue = machine.step_selected(
        machine.initialize(authority),
        authority,
        after,
        jnp.asarray([16], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    state = clue.next_state
    bob_variants = jnp.nonzero(state.variant_outer[0] == 1, size=2)[0]
    rank_twos = sum(1 << identity for identity in range(1, 25, 5))

    assert clue.follows.tolist() == [True]
    assert int(jnp.sum(state.variant_outer[0] == 1)) == 2
    assert (
        int(
            jnp.bitwise_or.reduce(state.variant_guard_masks[0, bob_variants, 0])
        )
        == rank_twos
    )
    views, _ = authority_lib.project_safe_actions(
        state,
        after,
        jnp.asarray([[topology.hand_size]], dtype=jnp.int32),
        topology,
    )
    note_masks = views.card_notes.masks[0, bob_variants, 1, 0]
    assert sorted(
        views.card_notes.ready_masks[0, bob_variants, 1, 0, 0].tolist()
    ) == [
        0,
        1 << 1,
    ]
    assert int(
        jnp.bitwise_or.reduce(
            note_masks[:, int(hsm_types.CardNoteKind.TWO_SAVE)]
        )
    ) == rank_twos ^ (1 << 1)


@pytest.mark.jax
def test_literal_clue_constraints_precede_semantic_focus_partitioning() -> None:
    """Check literal rank constraints before choosing clue meanings.

    Give three recipient slots masks that can force too many red twos after a
    rank-two clue. Apply the clue and require one surviving view with yellow two
    in the focus and red two in the other two slots.
    """
    authority = semantic_cases.boundary(
        (1, 11, 16, 22, 23), fireworks=(1, 0, 0, 0, 0)
    )
    topology = game_topology.Topology.standard(2)
    machine = h_group.HSM(topology)
    state = machine.initialize(authority)
    red_two = jnp.uint32(1 << 1)
    yellow_two = jnp.uint32(1 << 6)
    guards = state.variant_guard_masks[0, 1]
    guards = guards.at[0].set(red_two | yellow_two)
    guards = guards.at[1].set(red_two | jnp.uint32(1 << 2))
    guards = guards.at[2].set(red_two | jnp.uint32(1 << 3))
    state = state.replace(
        variant_guard_masks=state.variant_guard_masks.at[0, 1].set(guards)
    )

    update = machine.step_selected(
        state,
        authority,
        semantic_cases.after_clue(authority, target=1, rank=1),
        jnp.asarray([16], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    bob = jnp.nonzero(update.next_state.variant_outer[0] == 1, size=2)[0]

    assert int(jnp.sum(update.next_state.variant_outer[0] == 1)) == 1
    assert int(update.next_state.variant_guard_masks[0, bob[0], 0]) == int(
        yellow_two
    )
    assert update.next_state.variant_guard_masks[0, bob[0], 1:3].tolist() == [
        int(red_two),
        int(red_two),
    ]


@pytest.mark.jax
def test_accepted_violating_clue_retracts_jointly_impossible_variant() -> None:
    """Check that a bad clue still removes an impossible recipient view.

    Give three recipient slots red-two alternatives and attach route and Good
    Touch memberships to that view. Apply the violating rank-two clue and
    require the impossible view and both memberships to be removed without
    overflow.
    """
    authority = semantic_cases.boundary(
        (1, 6, 11, 24, 23), fireworks=(2, 2, 2, 2, 2)
    )
    topology = game_topology.Topology.standard(2)
    machine = h_group.HSM(topology)
    state = machine.initialize(authority)
    red_two = jnp.uint32(1 << 1)
    guards = state.variant_guard_masks[0, 1]
    guards = guards.at[0].set(red_two | jnp.uint32(1 << 2))
    guards = guards.at[1].set(red_two | jnp.uint32(1 << 3))
    guards = guards.at[2].set(red_two | jnp.uint32(1 << 4))
    bob_bit = jnp.uint32(1 << 1)
    state = state.replace(
        variant_guard_masks=state.variant_guard_masks.at[0, 1].set(guards),
        good_touch_card_id=state.good_touch_card_id.at[0, 0].set(
            state.hand_card_ids[0, 1, 0]
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(
            red_two
        ),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(
            bob_bit
        ),
        route_variant_bits=state.route_variant_bits.at[0, 0].set(bob_bit),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(
            state.hand_card_ids[0, 1, 4]
        ),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(1 << 23),
        route_final_kind=state.route_final_kind.at[0, 0].set(
            int(hsm_types.RouteKind.PLAY)
        ),
    )

    update = machine.step_selected(
        state,
        authority,
        semantic_cases.after_clue(authority, target=1, rank=1),
        jnp.asarray([16], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )

    assert update.violations.tolist() == [True]
    assert int(update.next_state.variant_outer[0, 1]) == -1
    assert not bool(update.next_state.good_touch_variant_bits[0, 0] & bob_bit)
    assert not bool(update.next_state.route_variant_bits[0, 0] & bob_bit)
    assert not bool(update.next_state.capacity_overflow[0])


@pytest.mark.jax
def test_recipient_contradiction_preserves_outside_observer() -> None:
    """Check that contradictory recipient knowledge spares an outside view.

    Restrict three recipient cards to alternatives that become too many red twos
    after the clue. Apply the rank-two clue and require only the recipient
    variant to become inactive.
    """
    authority = semantic_cases.boundary(
        (1, 6, 11, 24, 23), fireworks=(2, 2, 2, 2, 2)
    )
    alternatives = ((1, 2), (1, 3), (1, 4))
    knowledge = authority.card_knowledge
    for slot, identities in enumerate(alternatives):
        domain = sum(
            (jax.nn.one_hot(identity, 25) for identity in identities),
            jnp.zeros((25,)),
        )
        knowledge = knowledge.at[0, 1, slot].set(domain)
    authority = authority.replace(card_knowledge=knowledge)
    topology = game_topology.Topology.standard(2)
    machine = h_group.HSM(topology)

    update = machine.step_selected(
        machine.initialize(authority),
        authority,
        semantic_cases.after_clue(authority, target=1, rank=1),
        jnp.asarray([16], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )

    assert int(update.next_state.variant_outer[0, 0]) == 0
    assert int(update.next_state.variant_outer[0, 1]) == -1
    assert not bool(update.next_state.capacity_overflow[0])


@pytest.mark.jax
def test_selected_reveal_retracts_variant_excluded_by_exact_grounding() -> None:
    """Check that a reveal respects the joint card-copy limits.

    Restrict two slots to red two and let the first slot also contain red five.
    Discard the first physical red two and require the actor variant to be
    removed because that reveal exceeds its available red-two copies.
    """
    red_two = 1
    red_five = 4
    authority = semantic_cases.authority_boundary(
        2,
        {0: (red_two, red_two, red_two, 8, 9), 1: (10, 11, 12, 13, 14)},
        fireworks=(0, 0, 0, 0, 0),
    )
    topology = game_topology.Topology.standard(2)
    machine = h_group.HSM(topology)
    state = machine.initialize(authority)
    guards = state.variant_guard_masks[0, 0]
    guards = guards.at[0].set((1 << red_two) | (1 << red_five))
    guards = guards.at[1:3].set(jnp.uint32(1 << red_two))
    guards = guards.at[3:].set(jnp.uint32(0))
    hand_ids = state.hand_card_ids.at[0, 0, 3:].set(jnp.int8(-1))
    state = state.replace(
        hand_card_ids=hand_ids,
        variant_guard_masks=state.variant_guard_masks.at[0, 0].set(guards),
    )

    update = machine.step_selected(
        state,
        authority,
        semantic_cases.after_discard(authority),
        jnp.asarray([0], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )

    assert int(update.next_state.variant_outer[0, 0]) == -1
    assert not bool(update.next_state.capacity_overflow[0])


@pytest.mark.jax
def test_grounded_clue_contradiction_retains_literal_observer_frame() -> None:
    """Check that a conflicting Play meaning leaves literal knowledge.

    Restrict the recipient's focus to nonplayable red cards and give a red clue
    that follows from the giver's position. Keep the recipient variant and guard
    mask while adding no route or Good Touch membership for that view.
    """
    authority = semantic_cases.boundary(
        (0, 24, 23, 22, 21), fireworks=(0, 0, 0, 0, 0)
    )
    topology = game_topology.Topology.standard(2)
    machine = h_group.HSM(topology)
    state = machine.initialize(authority)
    red_nonplayable = sum(1 << identity for identity in (1, 2, 3))
    state = state.replace(
        variant_guard_masks=state.variant_guard_masks.at[0, 1, 0].set(
            red_nonplayable
        )
    )

    update = machine.step_selected(
        state,
        authority,
        semantic_cases.after_clue(authority, target=1, color=0),
        jnp.asarray([10], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    recipient_bit = jnp.uint32(1 << 1)

    assert update.follows.tolist() == [True]
    assert int(update.next_state.variant_outer[0, 1]) == 1
    assert (
        int(update.next_state.variant_guard_masks[0, 1, 0]) == red_nonplayable
    )
    assert not bool(
        jnp.any(update.next_state.route_variant_bits & recipient_bit)
    )
    assert not bool(
        jnp.any(update.next_state.good_touch_variant_bits & recipient_bit)
    )


@pytest.mark.jax
def test_early_game_chop_discard_is_vetoed_while_a_play_clue_remains() -> None:
    """Check that an available Play clue blocks an early chop discard.

    Place a playable red one behind the recipient's chop while the fireworks are
    empty. Evaluate the actor's chop discard and require a violation without a
    follow result.
    """
    authority = semantic_cases.boundary(
        (24, 0, 23, 22, 21), fireworks=(0, 0, 0, 0, 0)
    )
    machine = h_group.HSM(game_topology.Topology.standard(2))

    result = machine.evaluate_actions(
        machine.initialize(authority),
        authority,
        jnp.asarray([[0]], dtype=jnp.int32),
        jnp.asarray([[True]]),
    )

    assert result.follows.tolist() == [[False]]
    assert result.violations.tolist() == [[True]]


@pytest.mark.jax
def test_real_chop_discard_ends_public_early_game() -> None:
    """Check that an accepted unclued chop discard ends early game.

    Build an opening position and apply the actor's first-card discard. Require
    the resulting public early-game flag to be false.
    """
    authority = semantic_cases.boundary(
        (24, 23, 22, 21, 19), fireworks=(0, 0, 0, 0, 0)
    )
    machine = h_group.HSM(game_topology.Topology.standard(2))

    update = machine.step_selected(
        machine.initialize(authority),
        authority,
        semantic_cases.after_discard(authority),
        jnp.asarray([0], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )

    assert update.next_state.early_game_active.tolist() == [False]


@pytest.mark.parametrize(
    ("discard_kind", "follows", "violates"),
    (("known_trash", True, False), ("clued", False, True)),
)
@pytest.mark.jax
def test_literal_clues_determine_whether_discards_end_early_game(
    discard_kind: str, follows: bool, violates: bool
) -> None:
    """Check how literal card marks affect the early-game flag.

    Discard either an unclued card known to be Trash or a card carrying a
    rank-clue mark. Compare the action classification and require early game to
    remain active only for the clued-card case.

    Args:
        discard_kind: Case to construct: known_trash for an unclued redundant
            card, or clued for a rank-marked card.
        follows: Expected follow flag for the selected discard.
        violates: Expected violation flag for the selected discard.
    """
    fireworks = (1, 0, 0, 0, 0) if discard_kind == "known_trash" else (0,) * 5
    authority = semantic_cases.boundary(
        (24, 23, 22, 21, 19), fireworks=fireworks
    )
    if discard_kind == "known_trash":
        red_one = jax.nn.one_hot(0, 25, dtype=jnp.float32)
        authority = authority.replace(
            card_knowledge=authority.card_knowledge.at[0, 0, 0].set(red_one)
        )
    else:
        authority = authority.replace(
            ranks_revealed=authority.ranks_revealed.at[0, 0, 0, 0].set(1)
        )
    machine = h_group.HSM(game_topology.Topology.standard(2))
    state = machine.initialize(authority)
    if discard_kind == "known_trash":
        state = state.replace(
            route_variant_bits=state.route_variant_bits.at[0, 0].set(1),
            route_focus_card_id=state.route_focus_card_id.at[0, 0].set(1),
            route_identity_mask=state.route_identity_mask.at[0, 0].set(1 << 5),
            route_final_kind=state.route_final_kind.at[0, 0].set(
                int(hsm_types.RouteKind.PROMPT)
            ),
        )

    update = machine.step_selected(
        state,
        authority,
        semantic_cases.after_discard(authority),
        jnp.asarray([0], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )

    assert update.follows.tolist() == [follows]
    assert update.violations.tolist() == [violates]
    assert update.next_state.early_game_active.tolist() == [
        discard_kind == "clued"
    ]


@pytest.mark.jax
def test_prompt_can_be_proven_across_multiple_hidden_candidates() -> None:
    """Check a Prompt supported by several uncertain hidden cards.

    Give the actor three rank-clued cards that can each be red, yellow, or green
    two. Evaluate the red clue to a red three with red one played and require
    the Prompt clue to follow.
    """
    authority = semantic_cases.boundary(
        (2, 6, 11, 22, 21), fireworks=(1, 0, 0, 0, 0)
    )
    required_two = (
        semantic_cases.card(1)
        + semantic_cases.card(6)
        + semantic_cases.card(11)
    )
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, :3].set(
            jnp.broadcast_to(required_two.reshape(25), (3, 25))
        )
    )
    machine = h_group.HSM(game_topology.Topology.standard(2))
    state = machine.initialize(authority)
    authority = authority.replace(
        ranks_revealed=authority.ranks_revealed.at[0, 0, :3, 1].set(1)
    )
    state = machine.initialize(authority)

    result = machine.evaluate_actions(
        state,
        authority,
        jnp.asarray([[10]], dtype=jnp.int32),
        jnp.asarray([[True]]),
    )

    assert result.follows.tolist() == [[True]]
    assert result.violations.tolist() == [[False]]


def _install_waiting_play(state: hsm_types.HSMState) -> hsm_types.HSMState:
    """Add a Play route that waits for another player's red one.

    Set physical card zero as a red-two focus for variant zero. Add one
    prerequisite using player one's physical card five as a red-one Play
    candidate.

    Args:
        state: HSM state whose first route row is replaced with the waiting
            Play.

    Returns:
        A replaced state containing the red-two route and its single red-one
        prerequisite.
    """
    prerequisite_masks = state.route_prerequisite_identity_masks
    state = state.replace(
        route_variant_bits=state.route_variant_bits.at[0, 0].set(1),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(0),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(1 << 1),
        route_final_kind=state.route_final_kind.at[0, 0].set(
            int(hsm_types.RouteKind.PLAY)
        ),
        route_candidate_card_ids=state.route_candidate_card_ids.at[
            0, 0, 0, 0
        ].set(5),
        route_candidate_counts=state.route_candidate_counts.at[0, 0, 0].set(1),
        route_prerequisite_identity_masks=prerequisite_masks.at[0, 0, 0].set(1),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 0, 0].set(
            int(hsm_types.RouteKind.PLAY)
        ),
        route_prerequisite_owners=state.route_prerequisite_owners.at[
            0, 0, 0
        ].set(1),
        route_prerequisite_count=state.route_prerequisite_count.at[0, 0].set(1),
    )
    return state


@pytest.mark.jax
def test_waiting_play_meaning_is_not_a_current_response() -> None:
    """Check that a waiting Play note does not allow an immediate play.

    Install a red-two Play route that still needs another player's red one.
    Require the focus to retain its Play note with an empty ready mask and
    classify its immediate play as a violation.
    """
    authority = semantic_cases.boundary(
        (0, 23, 22, 21, 19), fireworks=(0, 0, 0, 0, 0)
    )
    topology = game_topology.Topology.standard(2)
    machine = h_group.HSM(topology)
    state = machine.initialize(authority)
    state = _install_waiting_play(state)
    views, _ = authority_lib.project_safe_actions(
        state,
        authority,
        jnp.asarray([[topology.hand_size]], dtype=jnp.int32),
        topology,
    )

    result = machine.evaluate_actions(
        state,
        authority,
        jnp.asarray([[topology.hand_size]], dtype=jnp.int32),
        jnp.asarray([[True]]),
    )

    assert (
        int(
            views.card_notes.masks[0, 0, 0, 0, int(hsm_types.CardNoteKind.PLAY)]
        )
        == 1 << 1
    )
    assert int(views.card_notes.ready_masks[0, 0, 0, 0, 0]) == 0
    assert result.follows.tolist() == [[False]]
    assert result.violations.tolist() == [[True]]


@pytest.mark.jax
def test_play_meaning_moves_stable_card_and_reclaims_compact_storage() -> None:
    """Check hand IDs and record cleanup after a clued card is played.

    Clue the recipient's red one, compare both observers' ready notes, and play
    the card. Require the remaining physical IDs to shift together and all
    routes and Good Touch memberships for the removed focus to clear.
    """
    authority = semantic_cases.boundary(
        (0, 24, 23, 22, 21), fireworks=(0, 0, 0, 0, 0)
    )
    topology = game_topology.Topology.standard(2)
    machine = h_group.HSM(topology)
    after_clue = semantic_cases.after_clue(authority, target=1, rank=0)
    clue = machine.step_selected(
        machine.initialize(authority),
        authority,
        after_clue,
        jnp.asarray([15], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    views, _ = authority_lib.project_safe_actions(
        clue.next_state,
        after_clue,
        jnp.asarray([[topology.hand_size]], dtype=jnp.int32),
        topology,
        all_outer=True,
    )
    observer_notes = views.card_notes.ready_masks[0, :2, 1, 0, 0]

    play = machine.step_selected(
        clue.next_state,
        after_clue,
        semantic_cases.after_play(after_clue, color=0, rank=0),
        jnp.asarray([topology.hand_size], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )

    assert observer_notes.tolist() == [1_082_401, 1_082_401]
    assert int(jnp.sum(clue.next_state.route_variant_bits != 0)) == 2
    assert play.follows.tolist() == [True]
    assert play.next_state.hand_card_ids[0, 1].tolist() == [6, 7, 8, 9, -1]
    assert not bool(jnp.any(play.next_state.route_variant_bits))
    removed_fact = play.next_state.good_touch_card_id == topology.hand_size
    assert not bool(
        jnp.any(play.next_state.good_touch_variant_bits[removed_fact])
    )
