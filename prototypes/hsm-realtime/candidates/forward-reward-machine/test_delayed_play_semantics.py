"""Focused delayed-Play convention tests for the forward reward machine."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from meaning_state import MeaningKind
from reward_machine import ActionKind, HGroupRewardMachine
from reward_types import RouteKind
from test_reward_machine import _initial_state, _turn_evidence


def _delayed_play_state(focus_identity: int):
    """Build a non-chop rank-2 focus with a later yellow-1 Prompt."""

    state = _initial_state()
    cards = (
        (1, 0, 3, 24, False),
        (1, 1, 1, focus_identity, False),
        (2, 0, 2, 5, True),
    )
    for player, slot, card, identity, gotten in cards:
        state = state.replace(
            hand_card_ids=state.hand_card_ids.at[0, player, slot].set(card),
            card_valid=state.card_valid.at[0, card].set(True),
            card_zone=state.card_zone.at[0, card].set(1),
            card_owner=state.card_owner.at[0, card].set(player),
            card_slot=state.card_slot.at[0, card].set(slot),
            literal_identity_masks=state.literal_identity_masks.at[0, player, card].set(
                jnp.uint32(1 << identity) if gotten else jnp.uint32((1 << 25) - 1)
            ),
            literal_gotten=state.literal_gotten.at[0, card].set(gotten),
        )
    return state.replace(fireworks=state.fireworks.at[0, 0].set(1))


def _rank_two_clue(state, focus_identity: int):
    """Return a rank-2 clue that preserves the existing red stack."""

    evidence = _turn_evidence(
        turn=0,
        actor=0,
        kind=ActionKind.REVEAL_RANK,
        target=1,
        focus=1,
        focus_mask=1 << focus_identity,
        touched_card=1,
        clue_value=1,
        visible_masks={1: 1 << focus_identity, 2: 1 << 5, 3: 1 << 24},
    )
    return evidence.replace(
        post_action=evidence.post_action.replace(fireworks=state.fireworks)
    )


@pytest.mark.jax
def test_delayed_possibility_defers_an_otherwise_direct_focus_play() -> None:
    """A recipient waits while any identity in the Play note is delayed."""

    state = _delayed_play_state(focus_identity=1)
    machine = HGroupRewardMachine(route_capacity=8)
    clue = machine.update(
        machine.initialize(state),
        _rank_two_clue(state, focus_identity=1),
        jnp.asarray([29]),
    )
    play = _turn_evidence(
        turn=1,
        actor=1,
        kind=ActionKind.PLAY,
        card_id=1,
        revealed_identity=1,
        play_successful=True,
    )
    attempted = machine.update(clue.next_summary, play, jnp.asarray([5]))
    note = (
        clue.next_summary.meaning_identity_masks[0, 1, 1, int(MeaningKind.PLAY_READY)]
        | clue.next_summary.meaning_identity_masks[
            0, 1, 1, int(MeaningKind.PLAY_WAITING)
        ]
    )

    assert clue.follows.tolist() == [True]
    assert int(note) == (1 << 1) | (1 << 6)
    assert attempted.follows.tolist() == [False]
    assert attempted.violates.tolist() == [False]


@pytest.mark.jax
def test_delayed_prompt_can_belong_to_a_player_after_the_recipient() -> None:
    """A later player's gotten connector makes the focus a Delayed Play."""

    state = _delayed_play_state(focus_identity=6)
    machine = HGroupRewardMachine(route_capacity=8)
    clue = machine.update(
        machine.initialize(state),
        _rank_two_clue(state, focus_identity=6),
        jnp.asarray([29]),
    )
    later_prompt = (
        clue.next_summary.route_active
        & (clue.next_summary.route_kind == int(RouteKind.PROMPT))
        & (clue.next_summary.route_owner == 2)
    )

    assert clue.follows.tolist() == [True]
    assert clue.violates.tolist() == [False]
    assert jnp.any(later_prompt).item()
