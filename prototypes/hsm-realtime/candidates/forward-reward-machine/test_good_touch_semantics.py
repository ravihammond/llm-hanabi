"""Exact Good Touch behavior through the public reward-machine seam."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from good_touch_semantics import project_good_touch
from meaning_state import MeaningKind
from reward_machine import ActionKind, HGroupRewardMachine
from reward_types import RouteKind
from test_reward_machine import _initial_state, _turn_evidence


RANK_TWO_MASK = sum(1 << identity for identity in (1, 6, 11, 16, 21))
RANK_FIVE_MASK = sum(1 << identity for identity in (4, 9, 14, 19, 24))


@pytest.mark.jax
def test_possible_hidden_duplicate_is_a_good_touch_violation() -> None:
    """A saved 2 that could match a visible play target forbids its clue."""

    state = _initial_state().replace(
        fireworks=_initial_state().fireworks.at[0, 1].set(1),
        hand_card_ids=_initial_state().hand_card_ids.at[0, 1, 0].set(1),
        card_valid=_initial_state().card_valid.at[0, 1].set(True),
        card_zone=_initial_state().card_zone.at[0, 1].set(1),
        card_owner=_initial_state().card_owner.at[0, 1].set(1),
        card_slot=_initial_state().card_slot.at[0, 1].set(0),
        literal_identity_masks=_initial_state()
        .literal_identity_masks.at[0, 0, 0]
        .set(jnp.uint32(RANK_TWO_MASK))
        .at[0, 1, 1]
        .set(jnp.uint32(RANK_TWO_MASK)),
        literal_gotten=_initial_state().literal_gotten.at[0, 0].set(True),
    )
    evidence = _turn_evidence(
        turn=0,
        actor=0,
        kind=ActionKind.REVEAL_RANK,
        target=1,
        focus=1,
        focus_mask=1 << 6,
        touched_card=1,
        clue_value=1,
        visible_masks={0: RANK_TWO_MASK, 1: 1 << 6},
    )
    evidence = evidence.replace(
        post_action=evidence.post_action.replace(fireworks=state.fireworks)
    )
    machine = HGroupRewardMachine(route_capacity=8)

    result = machine.update(machine.initialize(state), evidence, jnp.asarray([29]))

    assert result.follows.tolist() == [False]
    assert result.violates.tolist() == [True]
    play_route = result.next_summary.route_active & (
        result.next_summary.route_kind == int(RouteKind.PLAY)
    )
    assert not jnp.any(play_route).item()


@pytest.mark.jax
def test_one_copy_rank_five_cannot_form_a_hidden_duplicate() -> None:
    """The visible rank-5 copy makes that same hidden identity infeasible."""

    state = _initial_state().replace(
        fireworks=_initial_state().fireworks.at[0, 0].set(4),
        hand_card_ids=_initial_state().hand_card_ids.at[0, 1, 0].set(1),
        card_valid=_initial_state().card_valid.at[0, 1].set(True),
        card_zone=_initial_state().card_zone.at[0, 1].set(1),
        card_owner=_initial_state().card_owner.at[0, 1].set(1),
        card_slot=_initial_state().card_slot.at[0, 1].set(0),
        literal_identity_masks=_initial_state()
        .literal_identity_masks.at[0, 0, 0]
        .set(jnp.uint32(RANK_FIVE_MASK))
        .at[0, 1, 1]
        .set(jnp.uint32(RANK_FIVE_MASK)),
        literal_gotten=_initial_state().literal_gotten.at[0, 0].set(True),
    )
    evidence = _turn_evidence(
        turn=0,
        actor=0,
        kind=ActionKind.REVEAL_RANK,
        target=1,
        focus=1,
        focus_mask=1 << 4,
        touched_card=1,
        clue_value=4,
        visible_masks={0: RANK_FIVE_MASK, 1: 1 << 4},
    )
    summary = HGroupRewardMachine(route_capacity=8).initialize(state)

    projection = project_good_touch(summary, evidence.pre_action)

    assert projection.follow.tolist() == [True]
    assert projection.violation.tolist() == [False]


@pytest.mark.jax
def test_projection_is_hand_local_and_includes_the_focus_note() -> None:
    """Projection state is bounded by hand size and covers every new touch."""

    state = _initial_state().replace(
        hand_card_ids=_initial_state().hand_card_ids.at[0, 1, 0].set(1),
        card_valid=_initial_state().card_valid.at[0, 1].set(True),
        card_zone=_initial_state().card_zone.at[0, 1].set(1),
        card_owner=_initial_state().card_owner.at[0, 1].set(1),
        card_slot=_initial_state().card_slot.at[0, 1].set(0),
        literal_identity_masks=_initial_state()
        .literal_identity_masks.at[0, 1, 1]
        .set(jnp.uint32((1 << 25) - 1)),
    )
    evidence = _turn_evidence(
        turn=0,
        actor=0,
        kind=ActionKind.REVEAL_COLOR,
        target=1,
        focus=1,
        focus_mask=1,
        touched_card=1,
        clue_value=0,
        visible_masks={1: 1},
    )
    summary = HGroupRewardMachine(route_capacity=8).initialize(state)

    projection = project_good_touch(summary, evidence.pre_action)

    assert projection.side_bad_by_card.shape == (1, 5)
    assert projection.known_trash_by_card.shape == (1, 5)
    assert projection.useful_identity_masks.shape == (1, 2, 5)
    assert int(projection.useful_identity_masks[0, 0, 0]) != 0


@pytest.mark.jax
def test_save_uses_exact_rank_five_copy_feasibility() -> None:
    """An impossible hidden duplicate cannot suppress a valid chop Save."""

    state = _initial_state().replace(
        fireworks=_initial_state().fireworks.at[0, 0].set(4),
        hand_card_ids=_initial_state().hand_card_ids.at[0, 1, 0].set(1),
        card_valid=_initial_state().card_valid.at[0, 1].set(True),
        card_zone=_initial_state().card_zone.at[0, 1].set(1),
        card_owner=_initial_state().card_owner.at[0, 1].set(1),
        card_slot=_initial_state().card_slot.at[0, 1].set(0),
        literal_identity_masks=_initial_state()
        .literal_identity_masks.at[0, 0, 0]
        .set(jnp.uint32(RANK_FIVE_MASK))
        .at[0, 1, 1]
        .set(jnp.uint32(RANK_FIVE_MASK)),
        literal_gotten=_initial_state().literal_gotten.at[0, 0].set(True),
    )
    evidence = _turn_evidence(
        turn=0,
        actor=0,
        kind=ActionKind.REVEAL_RANK,
        target=1,
        focus=1,
        focus_mask=1 << 4,
        touched_card=1,
        clue_value=4,
        visible_masks={0: RANK_FIVE_MASK, 1: 1 << 4},
    ).replace(
        post_action=_turn_evidence(
            turn=0, actor=0, kind=ActionKind.REVEAL_RANK
        ).post_action.replace(fireworks=state.fireworks)
    )
    machine = HGroupRewardMachine(route_capacity=8)

    result = machine.update(machine.initialize(state), evidence, jnp.asarray([32]))

    save_route = result.next_summary.route_active & (
        result.next_summary.route_kind == int(RouteKind.SAVE)
    )
    assert jnp.any(save_route).item()


@pytest.mark.jax
def test_accepted_good_touch_stores_source_local_focus_note() -> None:
    """Each accepted Source owns retractable recipient and outside masks."""

    state = _initial_state().replace(
        hand_card_ids=_initial_state().hand_card_ids.at[0, 1, 0].set(1),
        card_valid=_initial_state().card_valid.at[0, 1].set(True),
        card_zone=_initial_state().card_zone.at[0, 1].set(1),
        card_owner=_initial_state().card_owner.at[0, 1].set(1),
        card_slot=_initial_state().card_slot.at[0, 1].set(0),
        literal_identity_masks=_initial_state()
        .literal_identity_masks.at[0, 1, 1]
        .set(jnp.uint32((1 << 25) - 1)),
    )
    evidence = _turn_evidence(
        turn=0,
        actor=0,
        kind=ActionKind.REVEAL_COLOR,
        target=1,
        focus=1,
        focus_mask=1,
        touched_card=1,
        clue_value=0,
        visible_masks={1: 1},
    )
    machine = HGroupRewardMachine(route_capacity=8)

    result = machine.update(machine.initialize(state), evidence, jnp.asarray([8]))
    source = int(jnp.argmax(result.next_summary.source_active[0]))

    assert int(result.next_summary.source_recipient[0, source]) == 1
    assert bool(result.next_summary.source_good_touch_accepted[0, source])
    assert int(result.next_summary.source_note_card_ids[0, source, 0]) == 1
    assert int(result.next_summary.source_recipient_note_masks[0, source, 0]) != 0
    assert int(result.next_summary.source_outside_note_masks[0, source, 0]) == 1
    focus_notes = result.next_summary.meaning_identity_masks[
        0, :, 1, int(MeaningKind.GOOD_TOUCH)
    ]
    assert int(focus_notes[1]) != 0
    assert focus_notes[jnp.asarray([0, 2, 3, 4])].tolist() == [1, 1, 1, 1]


@pytest.mark.jax
def test_source_note_retracts_when_its_stable_card_leaves() -> None:
    """Card movement removes source-local and consolidated Good Touch notes."""

    state = _initial_state().replace(
        hand_card_ids=_initial_state().hand_card_ids.at[0, 1, 0].set(1),
        card_valid=_initial_state().card_valid.at[0, 1].set(True),
        card_zone=_initial_state().card_zone.at[0, 1].set(1),
        card_owner=_initial_state().card_owner.at[0, 1].set(1),
        card_slot=_initial_state().card_slot.at[0, 1].set(0),
        literal_identity_masks=_initial_state()
        .literal_identity_masks.at[0, 1, 1]
        .set(jnp.uint32((1 << 25) - 1)),
    )
    clue = _turn_evidence(
        turn=0,
        actor=0,
        kind=ActionKind.REVEAL_COLOR,
        target=1,
        focus=1,
        focus_mask=1,
        touched_card=1,
        clue_value=0,
        visible_masks={1: 1},
    )
    machine = HGroupRewardMachine(route_capacity=8)
    first = machine.update(machine.initialize(state), clue, jnp.asarray([8]))
    play = _turn_evidence(
        turn=1,
        actor=1,
        kind=ActionKind.PLAY,
        card_id=1,
        revealed_identity=0,
        play_successful=True,
    )

    second = machine.update(first.next_summary, play, jnp.asarray([4]))

    assert not jnp.any(second.next_summary.source_active).item()
    assert jnp.all(second.next_summary.source_note_card_ids == -1).item()
    assert jnp.all(
        second.next_summary.meaning_identity_masks[
            0, :, 1, int(MeaningKind.GOOD_TOUCH)
        ]
        == 0
    ).item()


def test_source_local_notes_stay_inside_the_memory_budget() -> None:
    """Five source-local arrays add 3,008 bytes and keep state below 20 KiB."""

    summary = HGroupRewardMachine(route_capacity=64).initialize(_initial_state())
    source_fields = (
        summary.source_recipient,
        summary.source_good_touch_accepted,
        summary.source_note_card_ids,
        summary.source_recipient_note_masks,
        summary.source_outside_note_masks,
    )
    source_bytes = sum(value.size * value.dtype.itemsize for value in source_fields)
    total_bytes = sum(
        value.size * value.dtype.itemsize
        for value in jax.tree_util.tree_leaves(summary)
    )

    assert source_bytes == 3_008
    assert total_bytes == 15_461
    assert total_bytes < 20 * 1_024
