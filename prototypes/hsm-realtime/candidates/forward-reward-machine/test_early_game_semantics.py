"""Complete fixed-tensor Early Game clue availability."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from reward_machine import ActionKind, HGroupRewardMachine
from test_reward_machine import _initial_state, _turn_evidence


def _install_card(
    state: object,
    *,
    player: int,
    slot: int,
    card: int,
    literal_mask: int,
    gotten: bool = False,
) -> object:
    """Install one visible card into a synthetic public hand."""

    return state.replace(
        hand_card_ids=state.hand_card_ids.at[0, player, slot].set(card),
        card_valid=state.card_valid.at[0, card].set(True),
        card_zone=state.card_zone.at[0, card].set(1),
        card_owner=state.card_owner.at[0, card].set(player),
        card_slot=state.card_slot.at[0, card].set(slot),
        literal_identity_masks=state.literal_identity_masks.at[0, player, card].set(
            jnp.uint32(literal_mask)
        ),
        literal_gotten=state.literal_gotten.at[0, card].set(gotten),
    )


def _discard_with_visibility(visible_masks: dict[int, int]) -> object:
    """Build Player 0's first ordinary chop discard."""

    return _turn_evidence(
        turn=0,
        actor=0,
        kind=ActionKind.DISCARD,
        card_id=0,
        visible_masks=visible_masks,
    )


@pytest.mark.jax
def test_non_chop_direct_play_clue_blocks_early_game_discard() -> None:
    """Early Game examines playable focus cards beyond teammate chops."""

    state = _install_card(
        _initial_state(), player=1, slot=0, card=1, literal_mask=(1 << 25) - 1
    )
    state = _install_card(state, player=1, slot=1, card=2, literal_mask=(1 << 25) - 1)
    result = HGroupRewardMachine(route_capacity=8).update(
        HGroupRewardMachine(route_capacity=8).initialize(state),
        _discard_with_visibility({1: 1 << 8, 2: 1 << 0}),
        jnp.asarray([0]),
    )

    assert result.follows.tolist() == [False]
    assert result.violates.tolist() == [True]


@pytest.mark.jax
def test_play_connection_blocks_early_game_discard() -> None:
    """A delayed Play through a gotten prerequisite must be extinguished."""

    state = _install_card(
        _initial_state(), player=1, slot=0, card=1, literal_mask=1 << 10, gotten=True
    )
    state = _install_card(state, player=1, slot=1, card=2, literal_mask=(1 << 25) - 1)
    result = HGroupRewardMachine(route_capacity=8).update(
        HGroupRewardMachine(route_capacity=8).initialize(state),
        _discard_with_visibility({1: 1 << 10, 2: 1 << 11}),
        jnp.asarray([0]),
    )

    assert result.follows.tolist() == [False]
    assert result.violates.tolist() == [True]


@pytest.mark.jax
def test_tempo_only_reclue_does_not_block_early_game_discard() -> None:
    """A direct re-clue with no new touch is Tempo, not remaining work."""

    state = _install_card(
        _initial_state(), player=1, slot=0, card=1, literal_mask=1, gotten=True
    )
    result = HGroupRewardMachine(route_capacity=8).update(
        HGroupRewardMachine(route_capacity=8).initialize(state),
        _discard_with_visibility({1: 1}),
        jnp.asarray([0]),
    )

    assert result.follows.tolist() == [True]
    assert result.violates.tolist() == [False]


@pytest.mark.jax
def test_bad_touch_is_not_a_qualifying_early_game_clue() -> None:
    """A clue whose color and rank forms touch Trash cannot block discard."""

    state = _initial_state().replace(
        fireworks=jnp.asarray([[2, 0, 0, 1, 0]], dtype=jnp.int8),
        literal_identity_masks=_initial_state()
        .literal_identity_masks.at[0, 0, 0]
        .set(jnp.uint32((1 << 25) - 1)),
    )
    for slot, card, identity in ((0, 1, 8), (1, 2, 16), (2, 3, 1), (3, 4, 15)):
        state = _install_card(
            state,
            player=1,
            slot=slot,
            card=card,
            literal_mask=(1 << 25) - 1,
        )
    evidence = _discard_with_visibility(
        {1: 1 << 8, 2: 1 << 16, 3: 1 << 1, 4: 1 << 15}
    ).replace(
        post_action=_discard_with_visibility({}).post_action.replace(
            fireworks=state.fireworks
        )
    )
    machine = HGroupRewardMachine(route_capacity=8)

    result = machine.update(machine.initialize(state), evidence, jnp.asarray([0]))

    assert result.follows.tolist() == [True]
    assert result.violates.tolist() == [False]


@pytest.mark.jax
def test_early_game_uses_feasible_hidden_duplicate_semantics() -> None:
    """A possible gotten duplicate disqualifies the same clue as live GTP."""

    rank_two_mask = sum(1 << identity for identity in (1, 6, 11, 16, 21))
    state = _initial_state().replace(
        fireworks=_initial_state().fireworks.at[0, 1].set(1),
        literal_identity_masks=_initial_state()
        .literal_identity_masks.at[0, 0, 0]
        .set(jnp.uint32(rank_two_mask)),
        literal_gotten=_initial_state().literal_gotten.at[0, 0].set(True),
    )
    state = _install_card(
        state,
        player=1,
        slot=0,
        card=1,
        literal_mask=(1 << 25) - 1,
    )
    state = _install_card(
        state,
        player=0,
        slot=1,
        card=5,
        literal_mask=(1 << 25) - 1,
    )
    evidence = _turn_evidence(
        turn=0,
        actor=0,
        kind=ActionKind.DISCARD,
        card_id=5,
        visible_masks={0: rank_two_mask, 1: 1 << 6},
    ).replace(
        post_action=_discard_with_visibility({}).post_action.replace(
            fireworks=state.fireworks
        )
    )
    machine = HGroupRewardMachine(route_capacity=8)

    result = machine.update(machine.initialize(state), evidence, jnp.asarray([1]))

    assert result.follows.tolist() == [True]
    assert result.violates.tolist() == [False]
