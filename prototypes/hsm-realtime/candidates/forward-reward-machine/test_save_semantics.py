"""Complete documented Save Principle predicates and meanings."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from meaning_state import MeaningKind
from reward_machine import ActionKind, HGroupRewardMachine
from reward_types import RouteKind
from test_reward_machine import _initial_state, _turn_evidence


def _recipient_cards(identities: tuple[int, ...]) -> object:
    """Build exact visible recipient cards in slot order."""

    state = _initial_state()
    for slot, identity in enumerate(identities):
        card = slot + 1
        state = state.replace(
            hand_card_ids=state.hand_card_ids.at[0, 1, slot].set(card),
            card_valid=state.card_valid.at[0, card].set(True),
            card_zone=state.card_zone.at[0, card].set(1),
            card_owner=state.card_owner.at[0, card].set(1),
            card_slot=state.card_slot.at[0, card].set(slot),
            literal_identity_masks=state.literal_identity_masks.at[0, 1, card].set(
                jnp.uint32(1 << identity)
            ),
        )
    return state


@pytest.mark.jax
def test_playable_chop_keeps_independent_play_and_save_meanings() -> None:
    """A newly protected playable chop is both Play and Save Principle."""

    machine = HGroupRewardMachine(route_capacity=8)
    result = machine.update(
        machine.initialize(_recipient_cards((0,))),
        _turn_evidence(
            turn=0,
            actor=0,
            kind=ActionKind.REVEAL_RANK,
            target=1,
            focus=1,
            focus_mask=1 << 0,
            touched_card=1,
            clue_value=0,
            visible_masks={1: 1 << 0},
        ),
        jnp.asarray([28]),
    )

    active_kinds = result.next_summary.route_kind[0][
        result.next_summary.route_active[0]
    ].tolist()
    notes = result.next_summary.meaning_identity_masks[0, :, 1]
    assert int(RouteKind.PLAY) in active_kinds
    assert int(RouteKind.SAVE) in active_kinds
    assert jnp.all(notes[:, int(MeaningKind.PLAY_READY)] == 1).item()
    assert jnp.all(notes[:, int(MeaningKind.SAVE)] == 1).item()


@pytest.mark.jax
def test_recipient_known_trash_prevents_save_principle() -> None:
    """A recipient who can discard known Trash does not need a chop Save."""

    state = _recipient_cards((4, 0)).replace(
        fireworks=_recipient_cards((4, 0)).fireworks.at[0, 0].set(1),
        literal_gotten=_recipient_cards((4, 0)).literal_gotten.at[0, 2].set(True),
    )
    machine = HGroupRewardMachine(route_capacity=8)
    result = machine.update(
        machine.initialize(state),
        _turn_evidence(
            turn=0,
            actor=0,
            kind=ActionKind.REVEAL_RANK,
            target=1,
            focus=1,
            focus_mask=1 << 4,
            touched_card=1,
            clue_value=4,
            visible_masks={1: 1 << 4, 2: 1 << 0},
        ).replace(
            post_action=_turn_evidence(
                turn=0,
                actor=0,
                kind=ActionKind.REVEAL_RANK,
            ).post_action.replace(fireworks=state.fireworks)
        ),
        jnp.asarray([32]),
    )

    save = result.next_summary.route_active & (
        result.next_summary.route_kind == int(RouteKind.SAVE)
    )
    assert not jnp.any(save).item()
    assert jnp.all(
        result.next_summary.meaning_identity_masks[0, :, 1, int(MeaningKind.SAVE)] == 0
    ).item()
