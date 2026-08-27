"""Canonical route merging and bounded Source ownership."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from reward_machine import ActionKind, HGroupRewardMachine
from test_connection_lifecycle import _successful_play
from test_reward_machine import _initial_state, _turn_evidence


def _ambiguous_play_state() -> object:
    """Build an unrestricted playable card immediately left of chop."""

    state = _initial_state()
    return state.replace(
        hand_card_ids=state.hand_card_ids.at[0, 1, 0].set(2).at[0, 1, 1].set(1),
        card_valid=state.card_valid.at[0, jnp.asarray([1, 2])].set(True),
        card_zone=state.card_zone.at[0, jnp.asarray([1, 2])].set(1),
        card_owner=state.card_owner.at[0, jnp.asarray([1, 2])].set(1),
        card_slot=state.card_slot.at[0, 1].set(1).at[0, 2].set(0),
        literal_identity_masks=state.literal_identity_masks.at[0, 1, 1]
        .set(jnp.uint32((1 << 25) - 1))
        .at[0, 1, 2]
        .set(jnp.uint32((1 << 25) - 1)),
    )


@pytest.mark.jax
def test_compatible_identity_routes_merge_and_source_is_reclaimed() -> None:
    """Equivalent direct meanings share a route and release their clue Source."""

    machine = HGroupRewardMachine(route_capacity=1)
    clue = _turn_evidence(
        turn=0,
        actor=0,
        kind=ActionKind.REVEAL_RANK,
        target=1,
        focus=1,
        focus_mask=(1 << 0) | (1 << 5),
        touched_card=1,
        clue_value=0,
        visible_masks={1: (1 << 0) | (1 << 5)},
    )
    result = machine.update(
        machine.initialize(_ambiguous_play_state()), clue, jnp.asarray([28])
    )
    summary = result.next_summary

    assert result.follows.tolist() == [True]
    assert result.violates.tolist() == [False]
    assert not bool(summary.overflow[0])
    assert int(jnp.sum(summary.route_active[0])) == 1
    route = int(jnp.argmax(summary.route_active[0]))
    assert int(summary.route_identity_mask[0, route]) == (1 << 0) | (1 << 5)
    assert int(jnp.sum(summary.source_active[0])) == 1

    summary = machine.update(
        summary,
        _successful_play(turn=1, actor=1, card=1, identity=0, color=0, height=1),
        jnp.asarray([5]),
    ).next_summary
    assert bool(summary.route_resolved[0, route])
    assert not bool(jnp.any(summary.source_active[0]))
