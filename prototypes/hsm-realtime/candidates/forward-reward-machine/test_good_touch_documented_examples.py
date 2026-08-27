"""Good Touch regressions transcribed from the four documented questions."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from meaning_state import MeaningKind
from reward_machine import ActionKind, HGroupRewardMachine
from test_reward_machine import _initial_state, _turn_evidence


def _install_hand(
    state: object, player: int, identities: tuple[int, ...]
) -> tuple[object, dict[int, int]]:
    """Install one exact visible hand while preserving owner uncertainty."""

    visible: dict[int, int] = {}
    for slot, identity in enumerate(identities):
        card = player * 5 + slot + 1
        state = state.replace(
            hand_card_ids=state.hand_card_ids.at[0, player, slot].set(card),
            card_valid=state.card_valid.at[0, card].set(True),
            card_zone=state.card_zone.at[0, card].set(1),
            card_owner=state.card_owner.at[0, card].set(player),
            card_slot=state.card_slot.at[0, card].set(slot),
            literal_identity_masks=state.literal_identity_masks.at[
                0, player, card
            ].set(jnp.uint32((1 << 25) - 1)),
        )
        visible[card] = 1 << identity
    return state, visible


def _clue(
    *,
    state: object,
    kind: ActionKind,
    value: int,
    focus: int,
    touched: tuple[int, ...],
    visible: dict[int, int],
) -> object:
    """Build accepted clue evidence with all documented literal touches."""

    evidence = _turn_evidence(
        turn=0,
        actor=0,
        kind=kind,
        target=1,
        focus=focus,
        focus_mask=visible[focus],
        touched_card=focus,
        clue_value=value,
        visible_masks=visible,
    )
    touched_mask = evidence.pre_action.touched_card_mask
    for card in touched:
        touched_mask = touched_mask.at[0, card].set(True)
    return evidence.replace(
        pre_action=evidence.pre_action.replace(touched_card_mask=touched_mask),
        post_action=evidence.post_action.replace(
            fireworks=state.fireworks,
            discard_counts=state.discard_counts,
        ),
    )


@pytest.mark.jax
def test_question_one_rejects_blue_and_keeps_rank_three_good_touch_note() -> None:
    """Q1 rejects Trash blue 2 and records red/white 3 on the clean side card."""

    state = _initial_state().replace(
        fireworks=jnp.asarray([[1, 4, 5, 1, 2]], dtype=jnp.int8)
    )
    state, visible = _install_hand(state, 1, (22, 21, 10, 2, 15))
    machine = HGroupRewardMachine(route_capacity=8)
    summary = machine.initialize(state)
    blue = machine.update(
        summary,
        _clue(
            state=state,
            kind=ActionKind.REVEAL_COLOR,
            value=4,
            focus=6,
            touched=(6, 7),
            visible=visible,
        ),
        jnp.asarray([12]),
    )
    rank_three = machine.update(
        summary,
        _clue(
            state=state,
            kind=ActionKind.REVEAL_RANK,
            value=2,
            focus=6,
            touched=(6, 9),
            visible=visible,
        ),
        jnp.asarray([30]),
    )
    side_notes = rank_three.next_summary.meaning_identity_masks[
        0, :, 9, int(MeaningKind.GOOD_TOUCH)
    ]

    assert blue.violates.tolist() == [True]
    assert rank_three.follows.tolist() == [True]
    assert int(side_notes[1]) == (1 << 2) | (1 << 17)
    assert side_notes[jnp.asarray([0, 2, 3, 4])].tolist() == [4, 4, 4, 4]


@pytest.mark.jax
def test_question_two_rejects_red_and_records_play_plus_two_save() -> None:
    """Q2 chooses rank 2 and keeps the documented red/yellow meanings."""

    state = _initial_state().replace(
        fireworks=jnp.asarray([[1, 0, 0, 3, 3]], dtype=jnp.int8)
    )
    state, bob_visible = _install_hand(state, 1, (1, 20, 3, 19, 15))
    state, cathy_visible = _install_hand(state, 2, (12, 3, 2, 16, 11))
    state = state.replace(
        literal_gotten=state.literal_gotten.at[0, 11].set(True)
        .at[0, 12]
        .set(True)
        .at[0, 13]
        .set(True)
    )
    visible = bob_visible | cathy_visible
    machine = HGroupRewardMachine(route_capacity=8)
    summary = machine.initialize(state)
    red = machine.update(
        summary,
        _clue(
            state=state,
            kind=ActionKind.REVEAL_COLOR,
            value=0,
            focus=6,
            touched=(6, 8),
            visible=visible,
        ),
        jnp.asarray([8]),
    )
    rank_two = machine.update(
        summary,
        _clue(
            state=state,
            kind=ActionKind.REVEAL_RANK,
            value=1,
            focus=6,
            touched=(6,),
            visible=visible,
        ),
        jnp.asarray([29]),
    )
    notes = rank_two.next_summary.meaning_identity_masks[0, 1, 6]

    assert red.violates.tolist() == [True]
    assert rank_two.follows.tolist() == [True]
    assert int(notes[int(MeaningKind.PLAY_READY)]) == 1 << 1
    assert int(notes[int(MeaningKind.SAVE)]) & (1 << 6)


@pytest.mark.jax
def test_question_three_rejects_both_clues_for_possible_self_duplicate() -> None:
    """Q3 treats the saved unknown 2 as a feasible duplicate world."""

    rank_two_mask = sum(1 << identity for identity in (1, 6, 11, 16, 21))
    state = _initial_state().replace(
        fireworks=jnp.asarray([[0, 1, 1, 0, 0]], dtype=jnp.int8),
        literal_identity_masks=_initial_state()
        .literal_identity_masks.at[0, 0, 0]
        .set(jnp.uint32(rank_two_mask)),
        literal_gotten=_initial_state().literal_gotten.at[0, 0].set(True),
    )
    state, visible = _install_hand(state, 1, (17, 19, 22, 17, 6))
    visible[0] = rank_two_mask
    machine = HGroupRewardMachine(route_capacity=8)
    summary = machine.initialize(state)
    yellow = machine.update(
        summary,
        _clue(
            state=state,
            kind=ActionKind.REVEAL_COLOR,
            value=1,
            focus=10,
            touched=(10,),
            visible=visible,
        ),
        jnp.asarray([9]),
    )
    rank_two = machine.update(
        summary,
        _clue(
            state=state,
            kind=ActionKind.REVEAL_RANK,
            value=1,
            focus=10,
            touched=(10,),
            visible=visible,
        ),
        jnp.asarray([29]),
    )

    assert yellow.violates.tolist() == [True]
    assert rank_two.violates.tolist() == [True]


@pytest.mark.jax
def test_question_four_rejects_color_and_rank_duplicate_clues() -> None:
    """Q4 rejects either clue while both physical green 3 copies are touched."""

    state = _initial_state().replace(
        fireworks=_initial_state().fireworks.at[0, 2].set(2)
    )
    state, visible = _install_hand(state, 1, (12, 18, 12, 1, 17))
    machine = HGroupRewardMachine(route_capacity=8)
    summary = machine.initialize(state)
    green = machine.update(
        summary,
        _clue(
            state=state,
            kind=ActionKind.REVEAL_COLOR,
            value=2,
            focus=6,
            touched=(6, 8),
            visible=visible,
        ),
        jnp.asarray([10]),
    )
    rank_three = machine.update(
        summary,
        _clue(
            state=state,
            kind=ActionKind.REVEAL_RANK,
            value=2,
            focus=6,
            touched=(6, 8, 10),
            visible=visible,
        ),
        jnp.asarray([30]),
    )

    assert green.violates.tolist() == [True]
    assert rank_three.violates.tolist() == [True]
