"""Multi-step connection and obligation lifecycle behavior."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from reward_machine import ActionKind, HGroupRewardMachine
from reward_types import RouteKind
from test_reward_machine import _initial_state, _turn_evidence


def _multi_owner_state() -> object:
    """Build red 2 and red 3 Prompts owned by different players."""

    state = _initial_state().replace(
        fireworks=_initial_state().fireworks.at[0, 0].set(1)
    )
    cards = (
        (1, 0, 1, 1, True),
        (2, 0, 2, 2, True),
        (3, 0, 4, 24, False),
        (3, 1, 3, 3, False),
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
    return state


def _multi_owner_clue() -> object:
    """Return the red clue focused on Player 3's red 4."""

    return _turn_evidence(
        turn=0,
        actor=0,
        kind=ActionKind.REVEAL_COLOR,
        target=3,
        focus=3,
        focus_mask=1 << 3,
        touched_card=3,
        clue_value=0,
        visible_masks={1: 1 << 1, 2: 1 << 2, 3: 1 << 3, 4: 1 << 24},
    ).replace(
        post_action=_turn_evidence(
            turn=0,
            actor=0,
            kind=ActionKind.REVEAL_COLOR,
            target=3,
            focus=3,
            focus_mask=1 << 3,
            touched_card=3,
            clue_value=0,
            visible_masks={1: 1 << 1, 2: 1 << 2, 3: 1 << 3, 4: 1 << 24},
        ).post_action.replace(fireworks=_multi_owner_state().fireworks)
    )


def _successful_play(
    *, turn: int, actor: int, card: int, identity: int, color: int, height: int
) -> object:
    """Build one accepted successful play with cumulative fireworks."""

    evidence = _turn_evidence(
        turn=turn,
        actor=actor,
        kind=ActionKind.PLAY,
        card_id=card,
        revealed_identity=identity,
        play_successful=True,
    )
    fireworks = jnp.zeros((1, 5), dtype=jnp.int8).at[0, color].set(height)
    return evidence.replace(
        post_action=evidence.post_action.replace(fireworks=fireworks)
    )


def _ambiguous_prompt_state() -> object:
    """Build two gotten rank-one candidates before a focused red 2."""

    state = _initial_state()
    rank_one_mask = sum(1 << identity for identity in (0, 5, 10, 15, 20))
    cards = ((1, 0, 1), (1, 1, 2), (2, 0, 3))
    for player, slot, card in cards:
        state = state.replace(
            hand_card_ids=state.hand_card_ids.at[0, player, slot].set(card),
            card_valid=state.card_valid.at[0, card].set(True),
            card_zone=state.card_zone.at[0, card].set(1),
            card_owner=state.card_owner.at[0, card].set(player),
            card_slot=state.card_slot.at[0, card].set(slot),
            literal_identity_masks=state.literal_identity_masks.at[0, player, card].set(
                jnp.uint32(rank_one_mask if player == 1 else (1 << 1))
            ),
            literal_gotten=state.literal_gotten.at[0, card].set(player == 1),
        )
    return state


def _ambiguous_prompt_clue() -> object:
    """Clue the red 2 through a wrong blue-1 then red-1 Prompt list."""

    return _turn_evidence(
        turn=0,
        actor=0,
        kind=ActionKind.REVEAL_COLOR,
        target=2,
        focus=3,
        focus_mask=1 << 1,
        touched_card=3,
        clue_value=0,
        visible_masks={1: 1 << 0, 2: 1 << 20, 3: 1 << 1},
    )


@pytest.mark.jax
def test_multi_rank_connection_retains_each_owner_and_candidate_list() -> None:
    """A red-4 clue retains ordered red-2 and red-3 Prompt prerequisites."""

    machine = HGroupRewardMachine(route_capacity=8)

    result = machine.update(
        machine.initialize(_multi_owner_state()),
        _multi_owner_clue(),
        jnp.asarray([18]),
    )

    assert result.follows.tolist() == [True]
    assert result.violates.tolist() == [False]
    route = int(jnp.argmax(result.next_summary.route_active[0]))
    assert int(result.next_summary.route_prerequisite_count[0, route]) == 2
    assert result.next_summary.route_prerequisite_owners[0, route, :2].tolist() == [
        1,
        2,
    ]
    assert result.next_summary.route_prerequisite_kinds[0, route, :2].tolist() == [
        int(RouteKind.PROMPT),
        int(RouteKind.PROMPT),
    ]
    assert result.next_summary.route_candidate_card_ids[0, route, 0].tolist() == [
        1,
        -1,
        -1,
        -1,
        -1,
    ]
    assert result.next_summary.route_candidate_card_ids[0, route, 1].tolist() == [
        2,
        -1,
        -1,
        -1,
        -1,
    ]


@pytest.mark.jax
def test_multi_rank_connection_advances_each_prerequisite_then_focus() -> None:
    """Successful public plays advance owners and finally resolve the focus."""

    machine = HGroupRewardMachine(route_capacity=8)
    summary = machine.update(
        machine.initialize(_multi_owner_state()),
        _multi_owner_clue(),
        jnp.asarray([18]),
    ).next_summary
    route = int(jnp.argmax(summary.route_active[0]))

    summary = machine.update(
        summary,
        _successful_play(turn=1, actor=1, card=1, identity=1, color=0, height=2),
        jnp.asarray([4]),
    ).next_summary
    assert int(summary.route_cursor[0, route]) == 1
    assert int(summary.route_owner[0, route]) == 2
    assert int(summary.route_candidate_card_id[0, route]) == 2

    summary = machine.update(
        summary,
        _successful_play(turn=2, actor=2, card=2, identity=2, color=0, height=3),
        jnp.asarray([4]),
    ).next_summary
    assert int(summary.route_kind[0, route]) == int(RouteKind.PLAY)
    assert int(summary.route_owner[0, route]) == 3
    assert int(summary.route_candidate_card_id[0, route]) == 3

    summary = machine.update(
        summary,
        _successful_play(turn=3, actor=3, card=3, identity=3, color=0, height=4),
        jnp.asarray([5]),
    ).next_summary
    assert not bool(summary.route_active[0, route])
    assert bool(summary.route_resolved[0, route])


@pytest.mark.jax
def test_successful_wrong_prompt_advances_candidate_not_prerequisite() -> None:
    """A playable wrong Prompt candidate exposes the next stored candidate."""

    machine = HGroupRewardMachine(route_capacity=8)
    summary = machine.update(
        machine.initialize(_ambiguous_prompt_state()),
        _ambiguous_prompt_clue(),
        jnp.asarray([13]),
    ).next_summary
    route = int(jnp.argmax(summary.route_active[0]))
    assert summary.route_candidate_card_ids[0, route, 0, :2].tolist() == [2, 1]

    summary = machine.update(
        summary,
        _successful_play(turn=1, actor=1, card=2, identity=20, color=4, height=1),
        jnp.asarray([5]),
    ).next_summary
    assert int(summary.route_cursor[0, route]) == 0
    assert int(summary.route_candidate_indices[0, route, 0]) == 1
    assert int(summary.route_candidate_card_id[0, route]) == 1
    assert bool(summary.route_active[0, route])


@pytest.mark.jax
def test_future_prerequisite_disappearing_retracts_relationship() -> None:
    """A future candidate removed before its turn invalidates the route."""

    machine = HGroupRewardMachine(route_capacity=8)
    summary = machine.update(
        machine.initialize(_multi_owner_state()),
        _multi_owner_clue(),
        jnp.asarray([18]),
    ).next_summary
    route = int(jnp.argmax(summary.route_active[0]))

    summary = machine.update(
        summary,
        _turn_evidence(
            turn=1,
            actor=2,
            kind=ActionKind.DISCARD,
            card_id=2,
            revealed_identity=2,
        ),
        jnp.asarray([4]),
    ).next_summary

    assert not bool(summary.route_active[0, route])
    assert bool(summary.route_invalid[0, route])
