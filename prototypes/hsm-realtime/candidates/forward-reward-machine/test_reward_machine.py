"""Behavior tests for the bounded forward H-Group reward machine."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from reward_machine import (
    ActionKind,
    HGroupRewardMachine,
    InitialPublicState,
    PostActionEvidence,
    PreActionEvidence,
    PublicTurnEvidence,
)
from reward_types import ROUTE_PRIORITY_TABLE, RouteKind


def _initial_state() -> InitialPublicState:
    hand_card_ids = jnp.full((1, 5, 5), -1, dtype=jnp.int8)
    hand_card_ids = hand_card_ids.at[0, 0, 0].set(0)
    card_valid = jnp.zeros((1, 50), dtype=jnp.bool_).at[0, 0].set(True)
    card_zone = jnp.zeros((1, 50), dtype=jnp.uint8).at[0, 0].set(1)
    card_owner = jnp.full((1, 50), -1, dtype=jnp.int8).at[0, 0].set(0)
    card_slot = jnp.full((1, 50), -1, dtype=jnp.int8).at[0, 0].set(0)
    literal_masks = jnp.zeros((1, 5, 50), dtype=jnp.uint32)
    literal_masks = literal_masks.at[0, 0, 0].set(jnp.uint32(1))
    return InitialPublicState(
        generation_id=jnp.asarray([7], dtype=jnp.uint32),
        current_player=jnp.asarray([0], dtype=jnp.int8),
        information_tokens=jnp.asarray([8], dtype=jnp.int8),
        life_tokens=jnp.asarray([3], dtype=jnp.int8),
        fireworks=jnp.zeros((1, 5), dtype=jnp.int8),
        discard_counts=jnp.zeros((1, 25), dtype=jnp.int8),
        terminal=jnp.asarray([False]),
        hand_card_ids=hand_card_ids,
        card_valid=card_valid,
        card_zone=card_zone,
        card_owner=card_owner,
        card_slot=card_slot,
        literal_identity_masks=literal_masks,
        literal_gotten=jnp.zeros((1, 50), dtype=jnp.bool_),
    )


def _play_evidence(*, success: bool, revealed_identity: int) -> PublicTurnEvidence:
    pre = PreActionEvidence(
        active=jnp.asarray([True]),
        generation_id=jnp.asarray([7], dtype=jnp.uint32),
        turn=jnp.asarray([0], dtype=jnp.int16),
        actor=jnp.asarray([0], dtype=jnp.int8),
        action_kind=jnp.asarray([int(ActionKind.PLAY)], dtype=jnp.uint8),
        card_id=jnp.asarray([0], dtype=jnp.int8),
        target_player=jnp.asarray([-1], dtype=jnp.int8),
        clue_value=jnp.asarray([-1], dtype=jnp.int8),
        clue_is_color=jnp.asarray([False]),
        touched_card_mask=jnp.zeros((1, 50), dtype=jnp.bool_),
        focus_card_id=jnp.asarray([-1], dtype=jnp.int8),
        focus_visible_identity_mask=jnp.zeros((1,), dtype=jnp.uint32),
        visible_identity_masks=jnp.zeros((1, 50), dtype=jnp.uint32),
    )
    fireworks = jnp.zeros((1, 5), dtype=jnp.int8)
    fireworks = fireworks.at[0, 0].set(int(success))
    post = PostActionEvidence(
        accepted=jnp.asarray([True]),
        next_player=jnp.asarray([1], dtype=jnp.int8),
        information_tokens=jnp.asarray([8], dtype=jnp.int8),
        life_tokens=jnp.asarray([3 if success else 2], dtype=jnp.int8),
        fireworks=fireworks,
        discard_counts=jnp.zeros((1, 25), dtype=jnp.int8),
        terminal=jnp.asarray([False]),
        revealed_identity=jnp.asarray([revealed_identity], dtype=jnp.int8),
        play_successful=jnp.asarray([success]),
        drawn_card_id=jnp.asarray([-1], dtype=jnp.int8),
    )
    return PublicTurnEvidence(pre_action=pre, post_action=post)


def _clue_evidence() -> PublicTurnEvidence:
    touched = jnp.zeros((1, 50), dtype=jnp.bool_).at[0, 1].set(True)
    visible = jnp.zeros((1, 50), dtype=jnp.uint32).at[0, 1].set(jnp.uint32(1))
    return PublicTurnEvidence(
        pre_action=PreActionEvidence(
            active=jnp.asarray([True]),
            generation_id=jnp.asarray([7], dtype=jnp.uint32),
            turn=jnp.asarray([0], dtype=jnp.int16),
            actor=jnp.asarray([0], dtype=jnp.int8),
            action_kind=jnp.asarray([int(ActionKind.REVEAL_COLOR)], dtype=jnp.uint8),
            card_id=jnp.asarray([-1], dtype=jnp.int8),
            target_player=jnp.asarray([1], dtype=jnp.int8),
            clue_value=jnp.asarray([0], dtype=jnp.int8),
            clue_is_color=jnp.asarray([True]),
            touched_card_mask=touched,
            focus_card_id=jnp.asarray([1], dtype=jnp.int8),
            focus_visible_identity_mask=jnp.asarray([1], dtype=jnp.uint32),
            visible_identity_masks=visible,
        ),
        post_action=PostActionEvidence(
            accepted=jnp.asarray([True]),
            next_player=jnp.asarray([1], dtype=jnp.int8),
            information_tokens=jnp.asarray([7], dtype=jnp.int8),
            life_tokens=jnp.asarray([3], dtype=jnp.int8),
            fireworks=jnp.zeros((1, 5), dtype=jnp.int8),
            discard_counts=jnp.zeros((1, 25), dtype=jnp.int8),
            terminal=jnp.asarray([False]),
            revealed_identity=jnp.asarray([-1], dtype=jnp.int8),
            play_successful=jnp.asarray([False]),
            drawn_card_id=jnp.asarray([-1], dtype=jnp.int8),
        ),
    )


def _recipient_card_evidence(kind: ActionKind) -> PublicTurnEvidence:
    return PublicTurnEvidence(
        pre_action=PreActionEvidence(
            active=jnp.asarray([True]),
            generation_id=jnp.asarray([7], dtype=jnp.uint32),
            turn=jnp.asarray([1], dtype=jnp.int16),
            actor=jnp.asarray([1], dtype=jnp.int8),
            action_kind=jnp.asarray([int(kind)], dtype=jnp.uint8),
            card_id=jnp.asarray([1], dtype=jnp.int8),
            target_player=jnp.asarray([-1], dtype=jnp.int8),
            clue_value=jnp.asarray([-1], dtype=jnp.int8),
            clue_is_color=jnp.asarray([False]),
            touched_card_mask=jnp.zeros((1, 50), dtype=jnp.bool_),
            focus_card_id=jnp.asarray([-1], dtype=jnp.int8),
            focus_visible_identity_mask=jnp.zeros((1,), dtype=jnp.uint32),
            visible_identity_masks=jnp.zeros((1, 50), dtype=jnp.uint32),
        ),
        post_action=PostActionEvidence(
            accepted=jnp.asarray([True]),
            next_player=jnp.asarray([2], dtype=jnp.int8),
            information_tokens=jnp.asarray([7], dtype=jnp.int8),
            life_tokens=jnp.asarray([3], dtype=jnp.int8),
            fireworks=jnp.zeros((1, 5), dtype=jnp.int8)
            .at[0, 0]
            .set(int(kind == ActionKind.PLAY)),
            discard_counts=jnp.zeros((1, 25), dtype=jnp.int8),
            terminal=jnp.asarray([False]),
            revealed_identity=jnp.asarray([0], dtype=jnp.int8),
            play_successful=jnp.asarray([kind == ActionKind.PLAY]),
            drawn_card_id=jnp.asarray([-1], dtype=jnp.int8),
        ),
    )


def _turn_evidence(
    *,
    turn: int,
    actor: int,
    kind: ActionKind,
    card_id: int = -1,
    target: int = -1,
    focus: int = -1,
    focus_mask: int = 0,
    touched_card: int = -1,
    clue_value: int | None = None,
    visible_masks: dict[int, int] | None = None,
    revealed_identity: int = -1,
    play_successful: bool = False,
) -> PublicTurnEvidence:
    touched = jnp.zeros((1, 50), dtype=jnp.bool_)
    if touched_card >= 0:
        touched = touched.at[0, touched_card].set(True)
    visible = jnp.zeros((1, 50), dtype=jnp.uint32)
    for visible_card, identity_mask in (visible_masks or {}).items():
        visible = visible.at[0, visible_card].set(jnp.uint32(identity_mask))
    clue_value = (
        1 if kind == ActionKind.REVEAL_RANK and clue_value is None else clue_value
    )
    clue_value = -1 if clue_value is None else clue_value
    safe_identity = max(revealed_identity, 0)
    played_color = safe_identity // 5
    played_height = safe_identity % 5 + 1 if play_successful else 0
    post_fireworks = (
        jnp.zeros((1, 5), dtype=jnp.int8).at[0, played_color].set(played_height)
    )
    return PublicTurnEvidence(
        pre_action=PreActionEvidence(
            active=jnp.asarray([True]),
            generation_id=jnp.asarray([7], dtype=jnp.uint32),
            turn=jnp.asarray([turn], dtype=jnp.int16),
            actor=jnp.asarray([actor], dtype=jnp.int8),
            action_kind=jnp.asarray([int(kind)], dtype=jnp.uint8),
            card_id=jnp.asarray([card_id], dtype=jnp.int8),
            target_player=jnp.asarray([target], dtype=jnp.int8),
            clue_value=jnp.asarray([clue_value], dtype=jnp.int8),
            clue_is_color=jnp.asarray([kind == ActionKind.REVEAL_COLOR]),
            touched_card_mask=touched,
            focus_card_id=jnp.asarray([focus], dtype=jnp.int8),
            focus_visible_identity_mask=jnp.asarray([focus_mask], dtype=jnp.uint32),
            visible_identity_masks=visible,
        ),
        post_action=PostActionEvidence(
            accepted=jnp.asarray([True]),
            next_player=jnp.asarray([(actor + 1) % 5], dtype=jnp.int8),
            information_tokens=jnp.asarray([7], dtype=jnp.int8),
            life_tokens=jnp.asarray([3], dtype=jnp.int8),
            fireworks=post_fireworks,
            discard_counts=jnp.zeros((1, 25), dtype=jnp.int8),
            terminal=jnp.asarray([False]),
            revealed_identity=jnp.asarray([revealed_identity], dtype=jnp.int8),
            play_successful=jnp.asarray([play_successful]),
            drawn_card_id=jnp.asarray([-1], dtype=jnp.int8),
        ),
    )


@pytest.mark.jax
def test_unique_two_save_requires_rank_two_and_protects_chop() -> None:
    """A unique 2 on chop is saved only by the conventional rank-2 clue."""

    state = _initial_state()
    state = state.replace(
        hand_card_ids=state.hand_card_ids.at[0, 1, 0].set(1),
        card_valid=state.card_valid.at[0, 1].set(True),
        card_zone=state.card_zone.at[0, 1].set(1),
        card_owner=state.card_owner.at[0, 1].set(1),
        card_slot=state.card_slot.at[0, 1].set(0),
        literal_identity_masks=state.literal_identity_masks.at[0, 1, 1].set(
            jnp.uint32((1 << 25) - 1)
        ),
    )
    machine = HGroupRewardMachine(route_capacity=8)
    summary = machine.initialize(state)
    rank_save = machine.update(
        summary,
        _turn_evidence(
            turn=0,
            actor=0,
            kind=ActionKind.REVEAL_RANK,
            target=1,
            focus=1,
            focus_mask=1 << 1,
            touched_card=1,
            clue_value=1,
            visible_masks={1: 1 << 1},
        ),
        jnp.asarray([29]),
    )
    color_save = machine.update(
        summary,
        _turn_evidence(
            turn=0,
            actor=0,
            kind=ActionKind.REVEAL_COLOR,
            target=1,
            focus=1,
            focus_mask=1 << 1,
            touched_card=1,
            clue_value=0,
            visible_masks={1: 1 << 1},
        ),
        jnp.asarray([8]),
    )
    discarded = machine.update(
        rank_save.next_summary,
        _turn_evidence(turn=1, actor=1, kind=ActionKind.DISCARD, card_id=1),
        jnp.asarray([0]),
    )

    assert rank_save.follows.tolist() == [True]
    assert rank_save.violates.tolist() == [False]
    assert color_save.follows.tolist() == [False]
    assert color_save.violates.tolist() == [True]
    assert discarded.violates.tolist() == [True]


@pytest.mark.jax
def test_two_save_allows_the_documented_double_chop_exception() -> None:
    """Either copy may be 2-Saved when both visible copies are on chop."""

    state = _initial_state()
    for player, card in ((1, 1), (2, 2)):
        state = state.replace(
            hand_card_ids=state.hand_card_ids.at[0, player, 0].set(card),
            card_valid=state.card_valid.at[0, card].set(True),
            card_zone=state.card_zone.at[0, card].set(1),
            card_owner=state.card_owner.at[0, card].set(player),
            card_slot=state.card_slot.at[0, card].set(0),
            literal_identity_masks=state.literal_identity_masks.at[0, player, card].set(
                jnp.uint32((1 << 25) - 1)
            ),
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
            focus_mask=1 << 1,
            touched_card=1,
            clue_value=1,
            visible_masks={1: 1 << 1, 2: 1 << 1},
        ),
        jnp.asarray([29]),
    )

    assert result.follows.tolist() == [True]
    assert result.violates.tolist() == [False]


@pytest.mark.jax
def test_saved_card_does_not_block_an_ordinary_chop_discard() -> None:
    """Save routes protect their focus without suppressing unrelated actions."""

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
    machine = HGroupRewardMachine(route_capacity=8)
    saved = machine.update(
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
            visible_masks={1: 1 << 4, 2: 1 << 7},
        ),
        jnp.asarray([32]),
    )
    chop_discard = machine.update(
        saved.next_summary,
        _turn_evidence(turn=1, actor=1, kind=ActionKind.DISCARD, card_id=2),
        jnp.asarray([1]),
    )

    assert saved.follows.tolist() == [True]
    assert chop_discard.follows.tolist() == [True]
    assert chop_discard.violates.tolist() == [False]


@pytest.mark.jax
def test_play_license_survives_an_unrelated_valid_clue() -> None:
    """Direct Play meaning licenses the card without becoming a hard response."""

    state = _initial_state()
    for player, card in ((1, 1), (2, 2)):
        state = state.replace(
            hand_card_ids=state.hand_card_ids.at[0, player, 0].set(card),
            card_valid=state.card_valid.at[0, card].set(True),
            card_zone=state.card_zone.at[0, card].set(1),
            card_owner=state.card_owner.at[0, card].set(player),
            card_slot=state.card_slot.at[0, card].set(0),
            literal_identity_masks=state.literal_identity_masks.at[0, player, card].set(
                jnp.uint32((1 << 25) - 1)
            ),
        )
    machine = HGroupRewardMachine(route_capacity=8)
    first = machine.update(
        machine.initialize(state), _clue_evidence(), jnp.asarray([8])
    )
    second = machine.update(
        first.next_summary,
        _turn_evidence(
            turn=1,
            actor=1,
                kind=ActionKind.REVEAL_COLOR,
                target=2,
                focus=2,
                focus_mask=1 << 5,
                touched_card=2,
                clue_value=1,
                visible_masks={2: 1 << 5},
            ),
            jnp.asarray([9]),
    )
    focus_one_active = second.next_summary.route_active & (
        second.next_summary.route_focus_card_id == 1
    )

    assert second.follows.tolist() == [True]
    assert jnp.any(focus_one_active).item()


@pytest.mark.jax
def test_finesse_uses_the_leftmost_unclued_card() -> None:
    """A gotten card is skipped when selecting the Finesse Position."""

    state = _initial_state()
    for player, slot, card in ((1, 0, 1), (1, 1, 3), (2, 0, 2)):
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
    state = state.replace(literal_gotten=state.literal_gotten.at[0, 3].set(True))
    state = state.replace(
        literal_identity_masks=state.literal_identity_masks.at[0, 1, 3].set(
            jnp.uint32(1 << 5)
        )
    )
    machine = HGroupRewardMachine(route_capacity=8)
    clue = machine.update(
        machine.initialize(state),
        _turn_evidence(
            turn=0,
            actor=0,
            kind=ActionKind.REVEAL_RANK,
            target=2,
            focus=2,
            focus_mask=1 << 1,
            touched_card=2,
            clue_value=1,
            visible_masks={1: 1, 2: 1 << 1, 3: 1 << 5},
        ),
        jnp.asarray([34]),
    )
    response = machine.update(
        clue.next_summary,
        _turn_evidence(
            turn=1,
            actor=1,
            kind=ActionKind.PLAY,
            card_id=1,
            revealed_identity=0,
            play_successful=True,
        ),
        jnp.asarray([4]),
    )

    assert clue.follows.tolist() == [True]
    assert response.follows.tolist() == [True]
    assert response.violates.tolist() == [False]


@pytest.mark.jax
def test_prompt_uses_the_leftmost_compatible_clued_card() -> None:
    """Prompt candidates are tried left-to-right, as documented."""

    state = _initial_state()
    for player, slot, card in ((1, 0, 1), (1, 1, 3), (2, 0, 2)):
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
    state = state.replace(
        literal_gotten=state.literal_gotten.at[0, jnp.asarray([1, 3])].set(True)
    )
    machine = HGroupRewardMachine(route_capacity=8)
    clue = machine.update(
        machine.initialize(state),
        _turn_evidence(
            turn=0,
            actor=0,
            kind=ActionKind.REVEAL_RANK,
            target=2,
            focus=2,
            focus_mask=1 << 1,
            touched_card=2,
            clue_value=1,
            visible_masks={1: 1, 2: 1 << 1, 3: 1},
        ),
        jnp.asarray([34]),
    )
    response = machine.update(
        clue.next_summary,
        _turn_evidence(
            turn=1,
            actor=1,
            kind=ActionKind.PLAY,
            card_id=3,
            revealed_identity=0,
            play_successful=True,
        ),
        jnp.asarray([5]),
    )

    assert response.follows.tolist() == [True]
    assert response.violates.tolist() == [False]


@pytest.mark.jax
def test_prompt_response_has_priority_over_finesse_response() -> None:
    """When both responses apply, the Prompt card must be selected."""

    state = _initial_state()
    state = state.replace(
        hand_card_ids=state.hand_card_ids.at[0, 0, 1].set(3),
        card_valid=state.card_valid.at[0, 3].set(True),
        card_zone=state.card_zone.at[0, 3].set(1),
        card_owner=state.card_owner.at[0, 3].set(0),
        card_slot=state.card_slot.at[0, 3].set(1),
    )
    summary = HGroupRewardMachine(route_capacity=4).initialize(state)
    summary = summary.replace(
        route_active=summary.route_active.at[0, :2].set(True),
        route_kind=summary.route_kind.at[0, 0]
        .set(int(RouteKind.FINESSE))
        .at[0, 1]
        .set(int(RouteKind.PROMPT)),
        route_priority=summary.route_priority.at[0, 0]
        .set(ROUTE_PRIORITY_TABLE[int(RouteKind.FINESSE)])
        .at[0, 1]
        .set(ROUTE_PRIORITY_TABLE[int(RouteKind.PROMPT)]),
        route_owner=summary.route_owner.at[0, :2].set(0),
        route_candidate_card_id=summary.route_candidate_card_id.at[0, 0]
        .set(0)
        .at[0, 1]
        .set(3),
    )
    result = HGroupRewardMachine(route_capacity=4).update(
        summary,
        _turn_evidence(
            turn=0,
            actor=0,
            kind=ActionKind.PLAY,
            card_id=3,
            revealed_identity=0,
            play_successful=True,
        ),
        jnp.asarray([5]),
    )

    assert result.follows.tolist() == [True]
    assert result.violates.tolist() == [False]


@pytest.mark.jax
def test_prompt_chain_continues_after_a_different_card_plays() -> None:
    """A successful leftmost candidate keeps prompting until the connector."""

    state = _initial_state()
    for player, slot, card in ((1, 0, 1), (1, 1, 3), (2, 0, 2)):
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
    prompt_domain = jnp.uint32((1 << 0) | (1 << 5))
    state = state.replace(
        literal_identity_masks=state.literal_identity_masks.at[
            0, 1, jnp.asarray([1, 3])
        ].set(prompt_domain),
        literal_gotten=state.literal_gotten.at[0, jnp.asarray([1, 3])].set(True),
    )
    machine = HGroupRewardMachine(route_capacity=8)
    clue = machine.update(
        machine.initialize(state),
        _turn_evidence(
            turn=0,
            actor=0,
            kind=ActionKind.REVEAL_RANK,
            target=2,
            focus=2,
            focus_mask=1 << 1,
            touched_card=2,
            clue_value=1,
            visible_masks={1: 1, 2: 1 << 1, 3: 1 << 5},
        ),
        jnp.asarray([34]),
    )
    first_response = machine.update(
        clue.next_summary,
        _turn_evidence(
            turn=1,
            actor=1,
            kind=ActionKind.PLAY,
            card_id=3,
            revealed_identity=5,
            play_successful=True,
        ),
        jnp.asarray([5]),
    )
    continuing = (
        first_response.next_summary.route_active
        & (first_response.next_summary.route_kind == int(RouteKind.PROMPT))
        & (first_response.next_summary.route_candidate_card_id == 1)
    )

    assert clue.follows.tolist() == [True]
    assert first_response.follows.tolist() == [True]
    assert first_response.violates.tolist() == [False]
    assert jnp.any(continuing).item()


@pytest.mark.jax
def test_duplicate_new_touch_is_a_good_touch_violation() -> None:
    """A clue cannot newly get two copies of the same useful identity."""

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
    evidence = _turn_evidence(
        turn=0,
        actor=0,
        kind=ActionKind.REVEAL_COLOR,
        target=1,
        focus=1,
        focus_mask=1,
        touched_card=1,
        clue_value=0,
        visible_masks={1: 1, 2: 1},
    )
    evidence = evidence.replace(
        pre_action=evidence.pre_action.replace(
            touched_card_mask=evidence.pre_action.touched_card_mask.at[0, 2].set(True)
        )
    )
    result = HGroupRewardMachine(route_capacity=8).update(
        HGroupRewardMachine(route_capacity=8).initialize(state),
        evidence,
        jnp.asarray([8]),
    )

    assert result.follows.tolist() == [False]
    assert result.violates.tolist() == [True]


@pytest.mark.jax
def test_update_classifies_from_pre_action_state_before_applying_outcome() -> None:
    """Post-action evidence changes state but cannot change this action's label."""

    machine = HGroupRewardMachine(route_capacity=8)
    summary = machine.initialize(_initial_state())

    success = machine.update(
        summary, _play_evidence(success=True, revealed_identity=0), jnp.asarray([4])
    )
    failure = machine.update(
        summary, _play_evidence(success=False, revealed_identity=1), jnp.asarray([4])
    )

    assert success.follows.tolist() == [True]
    assert success.violates.tolist() == [False]
    assert failure.follows.tolist() == [True]
    assert failure.violates.tolist() == [False]
    assert (
        success.next_summary.fireworks.tolist()
        != failure.next_summary.fireworks.tolist()
    )


@pytest.mark.jax
def test_direct_play_clue_creates_a_stable_card_prescription() -> None:
    """A recognized clue persists until its recipient follows or contradicts it."""

    machine = HGroupRewardMachine(route_capacity=8)
    state = _initial_state()
    state = state.replace(
        hand_card_ids=state.hand_card_ids.at[0, 1, 0].set(1),
        card_valid=state.card_valid.at[0, 1].set(True),
        card_zone=state.card_zone.at[0, 1].set(1),
        card_owner=state.card_owner.at[0, 1].set(1),
        card_slot=state.card_slot.at[0, 1].set(0),
        literal_identity_masks=state.literal_identity_masks.at[0, 1, 1].set(
            jnp.uint32((1 << 25) - 1)
        ),
    )
    summary = machine.initialize(state)

    clue = machine.update(summary, _clue_evidence(), jnp.asarray([8]))
    followed = machine.update(
        clue.next_summary,
        _recipient_card_evidence(ActionKind.PLAY),
        jnp.asarray([4]),
    )
    contradicted = machine.update(
        clue.next_summary,
        _recipient_card_evidence(ActionKind.DISCARD),
        jnp.asarray([0]),
    )

    assert clue.follows.tolist() == [True]
    assert followed.follows.tolist() == [True]
    assert followed.violates.tolist() == [False]
    assert contradicted.follows.tolist() == [False]
    assert contradicted.violates.tolist() == [True]


@pytest.mark.jax
def test_finesse_response_advances_to_the_focus_play() -> None:
    """An ordered connection cursor preserves both response prescriptions."""

    machine = HGroupRewardMachine(route_capacity=8)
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
    summary = machine.initialize(state)
    clue_evidence = _turn_evidence(
        turn=0,
        actor=0,
        kind=ActionKind.REVEAL_RANK,
        target=2,
        focus=2,
        focus_mask=1 << 1,
        touched_card=2,
        visible_masks={1: 1 << 0, 2: 1 << 1, 4: 1 << 24},
    )
    clue = machine.update(summary, clue_evidence, jnp.asarray([34]))
    finesse_evidence = _turn_evidence(
        turn=1,
        actor=1,
        kind=ActionKind.PLAY,
        card_id=1,
        revealed_identity=0,
        play_successful=True,
    )
    finesse = machine.update(clue.next_summary, finesse_evidence, jnp.asarray([4]))
    skipped = machine.update(
        clue.next_summary,
        _turn_evidence(turn=1, actor=1, kind=ActionKind.DISCARD, card_id=1),
        jnp.asarray([0]),
    )
    focus = machine.update(
        finesse.next_summary,
        _turn_evidence(
            turn=2,
            actor=2,
            kind=ActionKind.PLAY,
            card_id=2,
            revealed_identity=1,
            play_successful=True,
        ),
        jnp.asarray([5]),
    )

    assert clue.follows.tolist() == [True]
    assert finesse.follows.tolist() == [True]
    assert skipped.violates.tolist() == [True]
    assert focus.follows.tolist() == [True]


@pytest.mark.jax
def test_save_route_proves_discard_violation_and_overflow_is_unknown() -> None:
    """Save contradictions are hard evidence; route overflow withholds reward."""

    state = _initial_state()
    state = state.replace(
        hand_card_ids=state.hand_card_ids.at[0, 1, 0].set(1),
        card_valid=state.card_valid.at[0, 1].set(True),
        card_zone=state.card_zone.at[0, 1].set(1),
        card_owner=state.card_owner.at[0, 1].set(1),
        card_slot=state.card_slot.at[0, 1].set(0),
        literal_identity_masks=state.literal_identity_masks.at[0, 1, 1].set(
            jnp.uint32((1 << 25) - 1)
        ),
    )
    machine = HGroupRewardMachine(route_capacity=4)
    summary = machine.initialize(state)
    save = machine.update(
        summary,
        _turn_evidence(
            turn=0,
            actor=0,
            kind=ActionKind.REVEAL_RANK,
            target=1,
            focus=1,
            focus_mask=1 << 4,
            touched_card=1,
            clue_value=4,
            visible_masks={1: 1 << 4},
        ),
        jnp.asarray([32]),
    )
    discarded = machine.update(
        save.next_summary,
        _turn_evidence(turn=1, actor=1, kind=ActionKind.DISCARD, card_id=1),
        jnp.asarray([0]),
    )

    overflow_state = state.replace(
        hand_card_ids=state.hand_card_ids.at[0, 2, 0].set(2),
        card_valid=state.card_valid.at[0, 2].set(True),
        card_zone=state.card_zone.at[0, 2].set(1),
        card_owner=state.card_owner.at[0, 2].set(2),
        card_slot=state.card_slot.at[0, 2].set(0),
        literal_identity_masks=state.literal_identity_masks.at[0, 2, 2].set(
            jnp.uint32((1 << 25) - 1)
        ),
        discard_counts=state.discard_counts.at[0, 1].set(1),
    )
    tiny_machine = HGroupRewardMachine(route_capacity=1)
    overflow = tiny_machine.update(
        tiny_machine.initialize(overflow_state),
        _turn_evidence(
            turn=0,
            actor=0,
            kind=ActionKind.REVEAL_RANK,
            target=2,
            focus=2,
            focus_mask=1 << 1,
            touched_card=2,
            clue_value=1,
            visible_masks={1: 1 << 0, 2: 1 << 1},
        ),
        jnp.asarray([34]),
    )

    assert save.follows.tolist() == [True]
    assert discarded.violates.tolist() == [True]
    assert overflow.follows.tolist() == [False]
    assert overflow.violates.tolist() == [False]
    assert overflow.next_summary.overflow.tolist() == [True]


@pytest.mark.jax
def test_card_transition_compacts_stable_ids_and_registers_the_draw() -> None:
    """Public card movement advances by Stable Card ID without replay history."""

    state = _initial_state()
    state = state.replace(
        hand_card_ids=state.hand_card_ids.at[0, 0, 1].set(3),
        card_valid=state.card_valid.at[0, 3].set(True),
        card_zone=state.card_zone.at[0, 3].set(1),
        card_owner=state.card_owner.at[0, 3].set(0),
        card_slot=state.card_slot.at[0, 3].set(1),
        literal_identity_masks=state.literal_identity_masks.at[0, 0, 3].set(
            jnp.uint32(1 << 7)
        ),
        literal_gotten=state.literal_gotten.at[0, 3].set(True),
    )
    machine = HGroupRewardMachine(route_capacity=4)
    summary = machine.initialize(state)
    evidence = _turn_evidence(
        turn=0,
        actor=0,
        kind=ActionKind.DISCARD,
        card_id=0,
        revealed_identity=2,
    )
    evidence = evidence.replace(
        post_action=evidence.post_action.replace(
            information_tokens=jnp.asarray([8], dtype=jnp.int8),
            discard_counts=evidence.post_action.discard_counts.at[0, 2].set(1),
            drawn_card_id=jnp.asarray([5], dtype=jnp.int8),
        )
    )

    result = machine.update(summary, evidence, jnp.asarray([0]))
    next_summary = result.next_summary

    assert next_summary.hand_card_ids[0, 0].tolist() == [3, 5, -1, -1, -1]
    assert int(next_summary.card_zone[0, 0]) == 2
    assert int(next_summary.card_owner[0, 0]) == -1
    assert int(next_summary.card_slot[0, 3]) == 0
    assert bool(next_summary.card_valid[0, 5])
    assert int(next_summary.literal_identity_masks[0, 0, 0]) == 1 << 2
    assert int(next_summary.literal_identity_masks[0, 0, 5]) == (1 << 25) - 1
    assert not bool(next_summary.literal_gotten[0, 5])


@pytest.mark.jax
def test_discard_uses_known_trash_then_ordinary_chop() -> None:
    """Discard fallback is positive only for a publicly determined target."""

    state = _initial_state()
    state = state.replace(
        hand_card_ids=state.hand_card_ids.at[0, 0, 1].set(3),
        card_valid=state.card_valid.at[0, 3].set(True),
        card_zone=state.card_zone.at[0, 3].set(1),
        card_owner=state.card_owner.at[0, 3].set(0),
        card_slot=state.card_slot.at[0, 3].set(1),
        literal_identity_masks=state.literal_identity_masks.at[0, 0, 3].set(
            jnp.uint32((1 << 25) - 1)
        ),
    )
    machine = HGroupRewardMachine(route_capacity=4)
    summary = machine.initialize(state)
    chop = machine.update(
        summary,
        _turn_evidence(turn=0, actor=0, kind=ActionKind.DISCARD, card_id=0),
        jnp.asarray([0]),
    )
    non_chop = machine.update(
        summary,
        _turn_evidence(turn=0, actor=0, kind=ActionKind.DISCARD, card_id=3),
        jnp.asarray([1]),
    )
    trash_summary = summary.replace(
        fireworks=summary.fireworks.at[0, 0].set(1),
        literal_identity_masks=summary.literal_identity_masks.at[0, 0, 0].set(
            jnp.uint32(1)
        ),
    )
    known_trash = machine.update(
        trash_summary,
        _turn_evidence(turn=0, actor=0, kind=ActionKind.DISCARD, card_id=0),
        jnp.asarray([0]),
    )

    assert chop.follows.tolist() == [True]
    assert non_chop.violates.tolist() == [True]
    assert known_trash.follows.tolist() == [True]


@pytest.mark.jax
def test_update_jit_batches_two_games_and_rejects_action_mismatch() -> None:
    """The primary update keeps a physical game axis and trusts the selected ID."""

    machine = HGroupRewardMachine(route_capacity=4)
    one_state = _initial_state()
    state = jax.tree_util.tree_map(
        lambda value: jnp.concatenate((value, value), axis=0), one_state
    )
    one_evidence = _play_evidence(success=True, revealed_identity=0)
    evidence = jax.tree_util.tree_map(
        lambda value: jnp.concatenate((value, value), axis=0), one_evidence
    )
    summary = machine.initialize(state)

    result = jax.jit(machine.update)(
        summary,
        evidence,
        jnp.asarray([4, 0], dtype=jnp.int32),
    )
    result.follows.block_until_ready()

    assert result.follows.tolist() == [True, False]
    assert result.violates.tolist() == [False, False]
    assert result.next_summary.turn.shape == (2,)
    assert result.next_summary.route_active.shape == (2, 4)
