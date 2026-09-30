# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve a clue recipient's simultaneous Play and Save alternatives."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import action_projection
from rl.conventions.h_group import authority as authority_lib
from rl.conventions.h_group import clue_knowledge
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import recipient_grounding
from rl.conventions.h_group import semantic_model
from tests.src.rl.conventions.h_group import semantic_test_fixtures

_profile_actions = jax.jit(
    semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
)


@pytest.mark.jax
@pytest.mark.parametrize("active", [False, True], ids=["inactive", "active"])
@pytest.mark.parametrize("minimum", [0, 1], ids=["no-minimum", "required-copy"])
def test_nonclue_recipient_witness_matches_the_complete_repair(active, minimum):
    """Keep exact recipient support and witness when a card action adds no clue.

    Args:
        active: Whether the action is enabled for each observer's query.
        minimum: Useful-copy lower bound requiring the ordinary seeded repair.
    """
    # All three observers include both shared-owner and distinct-owner frames.
    machine, authority = _immediate_two_boundary()
    views, actions = authority_lib.project_safe_actions(
        machine.initialize(authority), authority, jnp.asarray([[5]]),
        machine.topology, all_outer=True, variant_limit=3,
    )
    pre = clue_knowledge.prepare_clue_evidence(
        action_projection.build_pre(views, actions, jnp.asarray([[active]]))
    )
    grounding = action_projection.action_grounding(views, pre, (1, 1))
    rows = jnp.arange(pre.active.size)
    identity = grounding.recipient_matching[:, 0].astype(jnp.int32)
    grounding = grounding.replace(
        recipient_promised=grounding.recipient_promised.at[:, 0].set(bool(minimum)),
        recipient_promise_minimums=grounding.recipient_promise_minimums.at[
            rows, identity
        ].set(minimum),
    )

    # The unoptimized matcher is the oracle, including inactive sentinels and
    # the deterministic witness chosen when a useful-copy minimum needs seeding.
    hand_size = machine.topology.hand_size
    expected = copy_grounding.repair_grounding(
        grounding.recipient_domains, grounding.recipient_valid,
        grounding.recipient_capacities, pre.active & grounding.recipient_feasible,
        grounding.recipient_matching, max_repairs=hand_size,
        promised=grounding.recipient_promised,
        promise_capacities=grounding.recipient_promise_capacities,
        promise_minimums=grounding.recipient_promise_minimums,
    )
    actual, masks, overflow = jax.jit(recipient_grounding.prepare_literal_recipient)(
        pre, grounding
    )
    assert all(jnp.array_equal(left, right) for left, right in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected)
    ))
    same = pre.target_player == pre.view.outer_observer
    assert jnp.array_equal(masks, jnp.where(
        same[:, None], expected.identity_masks[:, :hand_size],
        expected.identity_masks[:, hand_size:],
    ))
    assert not bool(jnp.any(overflow))


def _immediate_two_boundary():
    """Place a playable Y2 on chop without established connecting cards.

    Returns:
        A three-player HSM and authority state before the rank-two clue.
    """
    # Yellow and green twos are ready; the other colors still need their ones.
    authority = semantic_test_fixtures.authority_boundary(
        3,
        {
            0: (2, 8, 13, 18, 23),
            1: (6, 4, 9, 14, 19),
            2: (3, 7, 12, 17, 22),
        },
        fireworks=(0, 1, 1, 0, 0),
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    return machine, authority


@pytest.mark.jax
def test_visible_playable_two_retains_recipient_two_save():
    """Recognize Play and two Save together from the giver's classification."""
    # Seeing Y2 must not erase the recipient's possible R2, W2, or B2 saves.
    machine, authority = _immediate_two_boundary()
    result = _profile_actions(
        machine.initialize(authority),
        authority,
        jnp.asarray([[21]], dtype=jnp.int32),
        jnp.asarray([[True]]),
        machine.topology,
    )

    assert result.result.follows.tolist() == [[True]]
    assert result.result.capacity_overflow.tolist() == [[False]]
    assert result.evidence.play_meaning.tolist() == [[True]]
    assert result.evidence.two_save_meaning.tolist() == [[True]]


@pytest.mark.jax
@pytest.mark.parametrize(
    "observer", [0, 1, 2], ids=["giver", "recipient", "third"]
)
def test_stored_play_and_save_alternatives_preserve_recipient_uncertainty(
    observer,
):
    """Keep both meanings through advancement without authorizing an early play.

    Args:
        observer: Seat whose public profiler view is inspected after the clue.
    """
    # Store the accepted clue before inspecting the recipient from each seat.
    machine, authority = _immediate_two_boundary()
    after = semantic_test_fixtures.after_clue(authority, target=1, rank=1)
    update = machine.step_selected(
        machine.initialize(authority),
        authority,
        after,
        jnp.asarray([21]),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]

    # Changing the inspected actor changes visibility, not the stored clue.
    inspected = after.replace(cur_player_idx=jax.nn.one_hot(observer, 3)[None])
    result = _profile_actions(
        update.next_state,
        inspected,
        jnp.asarray([[5]]),
        jnp.asarray([[True]]),
        machine.topology,
    )
    focus = result.evidence.card_note_masks[0, 1, 0]
    assert int(focus[int(hsm_types.CardNoteKind.PLAY)]) == (1 << 6) | (1 << 11)
    assert int(focus[int(hsm_types.CardNoteKind.TWO_SAVE)]) == (
        (1 << 1) | (1 << 16) | (1 << 21)
    )
    if observer == 1:
        assert result.result.follows.tolist() == [[False]]
        assert result.result.violations.tolist() == [[True]]


@pytest.mark.jax
def test_ready_play_subset_does_not_override_an_unplayable_save():
    """Hold a card whose retained clue group includes an unplayable Save."""
    # This retained-state fixture represents one unsplit Play-or-Save group.
    machine, authority = _immediate_two_boundary()
    after = semantic_test_fixtures.after_clue(authority, target=1, rank=1)
    state = machine.initialize(after)
    focus = state.hand_card_ids[0, 1, 0]
    state = state.replace(
        route_variant_bits=state.route_variant_bits.at[0, :2].set(7),
        route_focus_card_id=state.route_focus_card_id.at[0, :2].set(focus),
        route_group_id=state.route_group_id.at[0, :2].set(0),
        route_identity_mask=state.route_identity_mask.at[0, :2].set(
            jnp.asarray(
                [(1 << 6) | (1 << 11), (1 << 1) | (1 << 16) | (1 << 21)],
                dtype=jnp.uint32,
            )
        ),
        route_final_kind=state.route_final_kind.at[0, :2].set(
            jnp.asarray(
                [
                    int(hsm_types.RouteKind.PLAY),
                    int(hsm_types.RouteKind.SAVE) | hsm_types.SAVE_TWO_FLAG,
                ],
                dtype=jnp.int8,
            )
        ),
    )

    # Public classification must consider the complete owner support.
    result = _profile_actions(
        state,
        after,
        jnp.asarray([[5]]),
        jnp.asarray([[True]]),
        machine.topology,
    )
    assert result.result.capacity_overflow.tolist() == [[False]]
    assert result.result.follows.tolist() == [[False]]
    assert result.result.violations.tolist() == [[True]]


@pytest.mark.jax
def test_shared_clue_meanings_fit_one_route_per_distinct_prescription():
    """Store identical observer prescriptions without exhausting tiny capacity."""
    # Three observers agree on these two meanings; membership can share the rows.
    original, authority = _immediate_two_boundary()
    machine = h_group.HSM(original.topology, route_capacity=2)
    after = semantic_test_fixtures.after_clue(authority, target=1, rank=1)
    update = machine.step_selected(
        machine.initialize(authority), authority, after,
        jnp.asarray([21]), jnp.asarray([True]), jnp.asarray([False]),
    )
    assert update.capacity_overflow.tolist() == [False]
    assert update.follows.tolist() == [True]

    # Shared storage must retain every observer's original recipient meanings.
    for observer in range(3):
        inspected = after.replace(cur_player_idx=jax.nn.one_hot(observer, 3)[None])
        result = _profile_actions(
            update.next_state, inspected, jnp.asarray([[5]]),
            jnp.asarray([[True]]), machine.topology,
        )
        focus = result.evidence.card_note_masks[0, 1, 0]
        assert int(focus[int(hsm_types.CardNoteKind.PLAY)]) == (1 << 6) | (1 << 11)
        assert int(focus[int(hsm_types.CardNoteKind.TWO_SAVE)]) == (
            (1 << 1) | (1 << 16) | (1 << 21)
        )


def _other_save_boundary(case):
    """Arrange distinct immediate and protective identities for a save class.

    Args:
        case: Five Save, rank Critical Save, or color Critical Save example.

    Returns:
        Authority, clue parameters, action ID, evidence name, note kind, and
        the independently specified Play and Save identity masks.
    """
    # Keep missing critical identities out of visible hands in every example.
    if case == "five":
        authority = semantic_test_fixtures.authority_boundary(
            3,
            {
                0: (0, 1, 2, 3, 15),
                1: (9, 22, 23, 7, 12),
                2: (16, 17, 18, 20, 21),
            },
            fireworks=(0, 4, 4, 0, 0),
        )
        return (
            authority,
            {"rank": 4},
            24,
            "five_save_meaning",
            hsm_types.CardNoteKind.FIVE_SAVE,
            (1 << 9) | (1 << 14),
            (1 << 4) | (1 << 19) | (1 << 24),
        )
    color = case == "critical_color"
    authority = semantic_test_fixtures.authority_boundary(
        3,
        {
            0: (0, 4, 10, 15, 20),
            1: (1 if color else 8, 7, 12, 17, 22),
            2: (6, 11, 16, 21, 24),
        },
        fireworks=(1, 0, 0, 0, 0) if color else (0, 3, 3, 0, 0),
    )
    authority = authority.replace(
        discard_pile=authority.discard_pile.at[0, 0, 0, 3].set(1)
    )
    return (
        authority,
        {"color": 0} if color else {"rank": 3},
        10 if color else 23,
        "critical_save_meaning",
        hsm_types.CardNoteKind.CRITICAL_SAVE,
        (1 << 1) if color else (1 << 8) | (1 << 13),
        1 << 3,
    )


@pytest.mark.jax
@pytest.mark.parametrize("case", ["five", "critical_rank", "critical_color"])
def test_other_save_classes_keep_immediate_play_through_advancement(case):
    """Retain separate accepted Play and Save sets for rank and color clues.

    Args:
        case: Representative save class and applicable clue type.
    """
    # Classification and advancement consume the same accepted interpretation.
    before, clue, action, flag, kind, play_mask, save_mask = (
        _other_save_boundary(case)
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(before)
    profiled = _profile_actions(
        state,
        before,
        jnp.asarray([[action]]),
        jnp.asarray([[True]]),
        machine.topology,
    )
    assert profiled.result.follows.tolist() == [[True]]
    assert profiled.evidence.play_meaning.tolist() == [[True]]
    assert getattr(profiled.evidence, flag).tolist() == [[True]]

    after = semantic_test_fixtures.after_clue(before, target=1, **clue)
    update = machine.step_selected(
        state,
        before,
        after,
        jnp.asarray([action]),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    retained = _profile_actions(
        update.next_state,
        after,
        jnp.asarray([[5]]),
        jnp.asarray([[True]]),
        machine.topology,
    )
    focus = retained.evidence.card_note_masks[0, 1, 0]
    assert update.capacity_overflow.tolist() == [False]
    assert int(focus[int(hsm_types.CardNoteKind.PLAY)]) == play_mask
    assert int(focus[int(kind)]) == save_mask


@pytest.mark.jax
def test_independent_reclue_removes_save_alternatives_without_changing_rank():
    """Let a later non-chop Play clue constrain an earlier Play-or-Save group."""
    # The first clue protects chop and allows all twos through Play or Save.
    machine, before = _immediate_two_boundary()
    after = semantic_test_fixtures.after_clue(before, target=1, rank=1)
    first = machine.step_selected(
        machine.initialize(before),
        before,
        after,
        jnp.asarray([21]),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    assert first.follows.tolist() == [True]

    # At a later clue boundary Cathy repeats the same rank to the same card.
    # It is already clued, so its new meaning cannot be a chop Save.
    later = after.replace(cur_player_idx=jax.nn.one_hot(2, 3)[None])
    last = semantic_test_fixtures.after_clue(
        later, target=1, rank=1, next_player=1
    )
    second = machine.step_selected(
        first.next_state,
        later,
        last,
        jnp.asarray([26]),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    assert second.follows.tolist() == [True]
    assert second.capacity_overflow.tolist() == [False]

    # Literal rank support did not change: the second convention group narrows it.
    profiled = _profile_actions(
        second.next_state,
        last,
        jnp.asarray([[5]]),
        jnp.asarray([[True]]),
        machine.topology,
    )
    focus = profiled.evidence.card_note_masks[0, 1, 0]
    assert int(focus[int(hsm_types.CardNoteKind.GROUNDED)]) == sum(
        1 << identity for identity in (1, 6, 11, 16, 21)
    )
    assert int(focus[int(hsm_types.CardNoteKind.TWO_SAVE)]) == 0
    assert int(focus[int(hsm_types.CardNoteKind.PLAY)]) == (1 << 6) | (1 << 11)
    assert profiled.result.follows.tolist() == [[True]]


@pytest.mark.jax
@pytest.mark.parametrize(
    "duplicate_slot", [0, 1], ids=["double_chop", "off_chop"]
)
def test_recipient_two_save_keeps_duplicate_chop_rules(duplicate_slot):
    """Allow a known duplicate only when that duplicate is also on chop.

    Args:
        duplicate_slot: Cathy's R2 slot, on chop at zero and off chop at one.
    """
    # Use four players and keep the duplicate known even in Cathy's own frame.
    before = semantic_test_fixtures.authority_boundary(
        4,
        {
            0: (2, 8, 13, 18),
            1: (6, 4, 14, 19),
            2: (3, 7, 12, 17),
            3: (0, 10, 15, 20),
        },
        fireworks=(0, 1, 1, 0, 0),
    )
    before = before.replace(
        player_hands=before.player_hands.at[0, 2, duplicate_slot].set(
            semantic_test_fixtures.card(1)
        ),
        card_knowledge=before.card_knowledge.at[0, 2, duplicate_slot].set(
            jax.nn.one_hot(1, 25)
        ),
    )
    machine = h_group.HSM(game_topology.Topology.standard(4))
    after = semantic_test_fixtures.after_clue(before, target=1, rank=1)
    update = machine.step_selected(
        machine.initialize(before),
        before,
        after,
        jnp.asarray([24]),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]

    # The red Save branch follows duplicate eligibility; other colors survive.
    result = _profile_actions(
        update.next_state,
        after,
        jnp.asarray([[4]]),
        jnp.asarray([[True]]),
        machine.topology,
    )
    expected = (1 << 16) | (1 << 21) | ((1 << 1) if duplicate_slot == 0 else 0)
    focus = result.evidence.card_note_masks[0, 1, 0]
    assert int(focus[int(hsm_types.CardNoteKind.TWO_SAVE)]) == expected


def _ineligible_save_boundary(case):
    """Keep an immediate Play while making the Save geometry or clue ineligible.

    Args:
        case: Existing Save rule that rules out protection in this example.

    Returns:
        A three-player HSM, authority boundary, and selected clue ID.
    """
    # Color clues cannot communicate ordinary two or five Saves.
    machine, before = _immediate_two_boundary()
    if case == "five_color":
        before, *_ = _other_save_boundary("five")
    if case in ("two_color", "five_color"):
        return machine, before, 11
    if case == "off_chop":
        hands = before.player_hands.at[0, 1, 0].set(
            semantic_test_fixtures.card(4)
        )
        hands = hands.at[0, 1, 1].set(semantic_test_fixtures.card(6))
        return machine, before.replace(player_hands=hands), 21

    # A literally known trash card removes the need for a chop Save.
    before = before.replace(
        player_hands=before.player_hands.at[0, 1, 1].set(
            semantic_test_fixtures.card(5)
        ),
        card_knowledge=before.card_knowledge.at[0, 1, 1].set(
            jax.nn.one_hot(5, 25)
        ),
        ranks_revealed=before.ranks_revealed.at[0, 1, 1, 0].set(1),
    )
    return machine, before, 21


@pytest.mark.jax
@pytest.mark.parametrize(
    "case", ["two_color", "five_color", "off_chop", "known_trash"]
)
def test_recipient_alternatives_do_not_bypass_save_eligibility(case):
    """Preserve Save exclusions while the compatible ordinary Play remains.

    Args:
        case: Clue-type, focus-position, or known-Trash exclusion.
    """
    # Recipient uncertainty must not invent an ineligible Save interpretation.
    machine, before, action = _ineligible_save_boundary(case)
    profiled = _profile_actions(
        machine.initialize(before),
        before,
        jnp.asarray([[action]]),
        jnp.asarray([[True]]),
        machine.topology,
    )
    assert profiled.result.follows.tolist() == [[True]]
    assert profiled.result.capacity_overflow.tolist() == [[False]]
    assert profiled.evidence.play_meaning.tolist() == [[True]]
    assert profiled.evidence.two_save_meaning.tolist() == [[False]]
    assert profiled.evidence.five_save_meaning.tolist() == [[False]]
    assert profiled.evidence.critical_save_meaning.tolist() == [[False]]


@pytest.mark.jax
def test_recipient_save_does_not_reserve_an_impossible_outer_copy():
    """Model Bob's possible R2 Save while still accepting Cathy's actual R2."""
    # Both chops could be R2 to Bob, but Alice physically sees Bob's Y2.
    machine, before = _immediate_two_boundary()
    before = before.replace(
        player_hands=before.player_hands.at[0, 2, 0].set(semantic_test_fixtures.card(1))
    )
    after = semantic_test_fixtures.after_clue(before, target=1, rank=1)
    first = machine.step_selected(
        machine.initialize(before), before, after, jnp.asarray([21]),
        jnp.asarray([True]), jnp.asarray([False]),
    )
    modeled = _profile_actions(
        first.next_state, after, jnp.asarray([[5]]),
        jnp.asarray([[True]]), machine.topology,
    )
    assert int(modeled.evidence.card_note_masks[
        0, 1, 0, int(hsm_types.CardNoteKind.TWO_SAVE)
    ]) & (1 << 1)

    # At Alice's next clue boundary the actual R2 is still useful and saveable.
    later = after.replace(cur_player_idx=jax.nn.one_hot(0, 3)[None])
    second = _profile_actions(
        first.next_state, later, jnp.asarray([[26]]),
        jnp.asarray([[True]]), machine.topology,
    )
    assert second.result.follows.tolist() == [[True]]
    assert second.result.violations.tolist() == [[False]]
    assert second.result.capacity_overflow.tolist() == [[False]]
    assert second.evidence.two_save_meaning.tolist() == [[True]]
