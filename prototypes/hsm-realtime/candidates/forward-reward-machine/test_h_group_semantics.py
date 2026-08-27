"""Documentation-derived convention tests for the forward reward machine."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from reward_machine import ActionKind, HGroupRewardMachine
from test_reward_machine import _initial_state, _turn_evidence


def _state_with_visible_chop(identity: int) -> object:
    """Add one exact visible card as Player 1's ordinary chop."""

    state = _initial_state()
    return state.replace(
        hand_card_ids=state.hand_card_ids.at[0, 1, 0].set(1),
        card_valid=state.card_valid.at[0, 1].set(True),
        card_zone=state.card_zone.at[0, 1].set(1),
        card_owner=state.card_owner.at[0, 1].set(1),
        card_slot=state.card_slot.at[0, 1].set(0),
        literal_identity_masks=state.literal_identity_masks.at[0, 1, 1].set(
            jnp.uint32((1 << 25) - 1)
        ),
    )


@pytest.mark.jax
def test_early_game_chop_discard_is_vetoed_while_play_clue_remains() -> None:
    """A visible playable chop must be clued before Mid-Game begins."""

    machine = HGroupRewardMachine(route_capacity=8)
    result = machine.update(
        machine.initialize(_state_with_visible_chop(0)),
        _turn_evidence(
            turn=0,
            actor=0,
            kind=ActionKind.DISCARD,
            card_id=0,
            visible_masks={1: 1},
        ),
        jnp.asarray([0]),
    )

    assert result.follows.tolist() == [False]
    assert result.violates.tolist() == [True]
    assert result.next_summary.early_game.tolist() == [False]


@pytest.mark.jax
def test_forced_early_game_chop_discard_follows_and_starts_mid_game() -> None:
    """With no Level-1 clue available, the ordinary chop may be discarded."""

    machine = HGroupRewardMachine(route_capacity=8)
    result = machine.update(
        machine.initialize(_state_with_visible_chop(2)),
        _turn_evidence(
            turn=0,
            actor=0,
            kind=ActionKind.DISCARD,
            card_id=0,
            visible_masks={1: 1 << 2},
        ),
        jnp.asarray([0]),
    )

    assert result.follows.tolist() == [True]
    assert result.violates.tolist() == [False]
    assert result.next_summary.early_game.tolist() == [False]


@pytest.mark.jax
def test_early_game_double_chop_twos_require_one_save() -> None:
    """The visible-copy exception does not permit abandoning both chop 2s."""

    state = _state_with_visible_chop(1)
    state = state.replace(
        hand_card_ids=state.hand_card_ids.at[0, 2, 0].set(2),
        card_valid=state.card_valid.at[0, 2].set(True),
        card_zone=state.card_zone.at[0, 2].set(1),
        card_owner=state.card_owner.at[0, 2].set(2),
        card_slot=state.card_slot.at[0, 2].set(0),
        literal_identity_masks=state.literal_identity_masks.at[0, 2, 2].set(
            jnp.uint32((1 << 25) - 1)
        ),
    )
    machine = HGroupRewardMachine(route_capacity=8)
    result = machine.update(
        machine.initialize(state),
        _turn_evidence(
            turn=0,
            actor=0,
            kind=ActionKind.DISCARD,
            card_id=0,
            visible_masks={1: 1 << 1, 2: 1 << 1},
        ),
        jnp.asarray([0]),
    )

    assert result.follows.tolist() == [False]
    assert result.violates.tolist() == [True]
