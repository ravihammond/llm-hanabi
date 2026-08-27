"""Complete observer-legal Trash behavior for the reward machine."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from reward_machine import ActionKind, HGroupRewardMachine
from test_reward_machine import _initial_state, _turn_evidence


@pytest.mark.jax
def test_dead_suit_discard_is_trash_and_does_not_end_early_game() -> None:
    """Exhausting red 1 makes a known red 2 useless before it is played."""

    state = _initial_state().replace(
        discard_counts=_initial_state().discard_counts.at[0, 0].set(3),
        literal_identity_masks=_initial_state()
        .literal_identity_masks.at[0, 0, 0]
        .set(jnp.uint32(1 << 1)),
    )
    evidence = _turn_evidence(
        turn=0,
        actor=0,
        kind=ActionKind.DISCARD,
        card_id=0,
        revealed_identity=1,
    )
    evidence = evidence.replace(
        post_action=evidence.post_action.replace(discard_counts=state.discard_counts)
    )
    machine = HGroupRewardMachine(route_capacity=8)

    result = machine.update(machine.initialize(state), evidence, jnp.asarray([0]))

    assert result.follows.tolist() == [True]
    assert result.violates.tolist() == [False]
    assert result.next_summary.early_game.tolist() == [True]


@pytest.mark.jax
def test_two_exact_gotten_copies_are_known_duplicate_trash() -> None:
    """An observer discards either of two identified clued copies before chop."""

    state = _initial_state().replace(
        hand_card_ids=_initial_state().hand_card_ids.at[0, 0, 1].set(3),
        card_valid=_initial_state().card_valid.at[0, 3].set(True),
        card_zone=_initial_state().card_zone.at[0, 3].set(1),
        card_owner=_initial_state().card_owner.at[0, 3].set(0),
        card_slot=_initial_state().card_slot.at[0, 3].set(1),
        literal_identity_masks=_initial_state()
        .literal_identity_masks.at[0, 0, 3]
        .set(jnp.uint32(1)),
        literal_gotten=_initial_state()
        .literal_gotten.at[0, 0]
        .set(True)
        .at[0, 3]
        .set(True),
    )
    evidence = _turn_evidence(
        turn=0,
        actor=0,
        kind=ActionKind.DISCARD,
        card_id=0,
        visible_masks={0: 1, 3: 1},
        revealed_identity=0,
    )
    machine = HGroupRewardMachine(route_capacity=8)

    result = machine.update(machine.initialize(state), evidence, jnp.asarray([0]))

    assert result.follows.tolist() == [True]
    assert result.violates.tolist() == [False]
    assert result.next_summary.early_game.tolist() == [True]


@pytest.mark.jax
def test_dead_suit_side_touch_is_a_good_touch_violation() -> None:
    """A playable focus cannot license a new side card stranded in a dead suit."""

    state = _initial_state().replace(
        fireworks=_initial_state().fireworks.at[0, 1].set(1),
        discard_counts=_initial_state().discard_counts.at[0, 0].set(3),
        literal_identity_masks=_initial_state()
        .literal_identity_masks.at[0, 0, 0]
        .set(jnp.uint32(1 << 10)),
    )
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
        kind=ActionKind.REVEAL_RANK,
        target=1,
        focus=1,
        focus_mask=1 << 6,
        touched_card=1,
        clue_value=1,
        visible_masks={1: 1 << 6, 2: 1 << 1},
    )
    evidence = evidence.replace(
        pre_action=evidence.pre_action.replace(
            touched_card_mask=evidence.pre_action.touched_card_mask.at[0, 2].set(True)
        ),
        post_action=evidence.post_action.replace(
            fireworks=state.fireworks,
            discard_counts=state.discard_counts,
        ),
    )
    machine = HGroupRewardMachine(route_capacity=8)

    result = machine.update(machine.initialize(state), evidence, jnp.asarray([29]))

    assert result.follows.tolist() == [False]
    assert result.violates.tolist() == [True]


@pytest.mark.jax
def test_dead_suit_chop_cannot_receive_a_save_meaning() -> None:
    """A rank-2 clue cannot Save a red 2 after the red stack is dead."""

    state = _initial_state().replace(
        hand_card_ids=_initial_state().hand_card_ids.at[0, 1, 0].set(1),
        card_valid=_initial_state().card_valid.at[0, 1].set(True),
        card_zone=_initial_state().card_zone.at[0, 1].set(1),
        card_owner=_initial_state().card_owner.at[0, 1].set(1),
        card_slot=_initial_state().card_slot.at[0, 1].set(0),
        literal_identity_masks=_initial_state()
        .literal_identity_masks.at[0, 1, 1]
        .set(jnp.uint32((1 << 25) - 1)),
        discard_counts=_initial_state().discard_counts.at[0, 0].set(3),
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
    )
    evidence = evidence.replace(
        post_action=evidence.post_action.replace(discard_counts=state.discard_counts)
    )
    machine = HGroupRewardMachine(route_capacity=8)

    result = machine.update(machine.initialize(state), evidence, jnp.asarray([29]))

    assert result.follows.tolist() == [False]
    assert result.violates.tolist() == [True]
    assert not jnp.any(result.next_summary.route_active).item()


@pytest.mark.jax
def test_dead_teammate_chop_is_not_an_early_game_clue() -> None:
    """A dead red 2 does not prevent an ordinary Early Game chop discard."""

    state = _initial_state().replace(
        hand_card_ids=_initial_state().hand_card_ids.at[0, 1, 0].set(1),
        card_valid=_initial_state().card_valid.at[0, 1].set(True),
        card_zone=_initial_state().card_zone.at[0, 1].set(1),
        card_owner=_initial_state().card_owner.at[0, 1].set(1),
        card_slot=_initial_state().card_slot.at[0, 1].set(0),
        literal_identity_masks=_initial_state()
        .literal_identity_masks.at[0, 1, 1]
        .set(jnp.uint32((1 << 25) - 1)),
        discard_counts=_initial_state().discard_counts.at[0, 0].set(3),
    )
    evidence = _turn_evidence(
        turn=0,
        actor=0,
        kind=ActionKind.DISCARD,
        card_id=0,
        visible_masks={1: 1 << 1},
        revealed_identity=0,
    )
    evidence = evidence.replace(
        post_action=evidence.post_action.replace(discard_counts=state.discard_counts)
    )
    machine = HGroupRewardMachine(route_capacity=8)

    result = machine.update(machine.initialize(state), evidence, jnp.asarray([0]))

    assert result.follows.tolist() == [True]
    assert result.violates.tolist() == [False]
    assert result.next_summary.early_game.tolist() == [False]
