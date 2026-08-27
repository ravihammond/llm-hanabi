"""Observer-relative card-note behavior for the forward reward machine."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from meaning_state import MeaningKind
from reward_machine import ActionKind, HGroupRewardMachine
from test_reward_machine import _clue_evidence, _initial_state, _turn_evidence


@pytest.mark.jax
def test_accepted_play_clue_writes_every_live_observer_note() -> None:
    """All observers record what the recipient ought to infer for the focus."""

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
    machine = HGroupRewardMachine(route_capacity=8)

    result = machine.update(
        machine.initialize(state),
        _clue_evidence(),
        jnp.asarray([8]),
    )
    notes = result.next_summary.meaning_identity_masks[
        0, :, 1, int(MeaningKind.PLAY_READY)
    ]

    assert result.follows.tolist() == [True]
    assert notes.tolist() == [1, 1, 1, 1, 1]


@pytest.mark.jax
def test_recipient_note_retains_more_possibilities_than_outside_observers() -> None:
    """Recipient literal uncertainty differs from observers who see the card."""

    state = _initial_state().replace(
        fireworks=jnp.ones((1, 5), dtype=jnp.int8),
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
        kind=ActionKind.REVEAL_RANK,
        target=1,
        focus=1,
        focus_mask=1 << 1,
        touched_card=1,
        clue_value=1,
        visible_masks={1: 1 << 1},
    ).replace(
        post_action=_turn_evidence(
            turn=0, actor=0, kind=ActionKind.REVEAL_RANK
        ).post_action.replace(fireworks=jnp.ones((1, 5), dtype=jnp.int8))
    )
    result = HGroupRewardMachine(route_capacity=8).update(
        HGroupRewardMachine(route_capacity=8).initialize(state),
        evidence,
        jnp.asarray([29]),
    )
    notes = result.next_summary.meaning_identity_masks[
        0, :, 1, int(MeaningKind.PLAY_READY)
    ]

    all_twos = sum(1 << identity for identity in (1, 6, 11, 16, 21))
    assert int(notes[1]) == all_twos
    assert notes[jnp.asarray([0, 2, 3, 4])].tolist() == [2, 2, 2, 2]


@pytest.mark.jax
def test_finesse_obligation_is_visible_in_every_observer_note() -> None:
    """A live blind-play obligation annotates its Stable Card for the table."""

    state = _initial_state()
    for player, slot, card in ((1, 0, 1), (2, 0, 4), (2, 1, 2)):
        state = state.replace(
            hand_card_ids=state.hand_card_ids.at[0, player, slot].set(card),
            card_valid=state.card_valid.at[0, card].set(True),
            card_zone=state.card_zone.at[0, card].set(1),
            card_owner=state.card_owner.at[0, card].set(player),
            card_slot=state.card_slot.at[0, card].set(slot),
            literal_identity_masks=state.literal_identity_masks.at[0, player, card].set(
                jnp.uint32((1 << 25) - 1)
            ),
        )
    evidence = _turn_evidence(
        turn=0,
        actor=0,
        kind=ActionKind.REVEAL_RANK,
        target=2,
        focus=2,
        focus_mask=1 << 1,
        touched_card=2,
        clue_value=1,
        visible_masks={1: 1, 2: 1 << 1, 4: 1 << 24},
    )
    machine = HGroupRewardMachine(route_capacity=8)

    result = machine.update(machine.initialize(state), evidence, jnp.asarray([34]))
    notes = result.next_summary.meaning_identity_masks[
        0, :, 1, int(MeaningKind.FINESSE)
    ]

    assert result.follows.tolist() == [True]
    assert notes.tolist() == [1, 1, 1, 1, 1]


@pytest.mark.jax
def test_new_side_card_receives_a_good_touch_reason() -> None:
    """Recipient keeps future identities while outside observers see the card."""

    state = _initial_state()
    for slot, card in enumerate((1, 2)):
        state = state.replace(
            hand_card_ids=state.hand_card_ids.at[0, 1, slot].set(card),
            card_valid=state.card_valid.at[0, card].set(True),
            card_zone=state.card_zone.at[0, card].set(1),
            card_owner=state.card_owner.at[0, card].set(1),
            card_slot=state.card_slot.at[0, card].set(slot),
            literal_identity_masks=state.literal_identity_masks.at[0, 1, card].set(
                jnp.uint32((1 << 25) - 1)
            ),
        )
    evidence = _clue_evidence().replace(
        pre_action=_clue_evidence().pre_action.replace(
            touched_card_mask=_clue_evidence()
            .pre_action.touched_card_mask.at[0, 2]
            .set(True),
            visible_identity_masks=_clue_evidence()
            .pre_action.visible_identity_masks.at[0, 2]
            .set(jnp.uint32(1 << 1)),
        )
    )
    machine = HGroupRewardMachine(route_capacity=8)

    result = machine.update(machine.initialize(state), evidence, jnp.asarray([8]))
    side_notes = result.next_summary.meaning_identity_masks[
        0, :, 2, int(MeaningKind.GOOD_TOUCH)
    ]

    assert result.follows.tolist() == [True]
    assert side_notes.tolist() == [2, 30, 2, 2, 2]
