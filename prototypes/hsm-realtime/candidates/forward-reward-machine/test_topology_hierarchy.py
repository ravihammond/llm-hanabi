"""Topology and hierarchy behavior for the forward reward machine."""

from __future__ import annotations

from types import SimpleNamespace

import jax.numpy as jnp
import pytest

from archive_adapter import validate_archive_topology
from hierarchy import reduce_hierarchy
from reward_machine import ActionKind, HGroupRewardMachine
from reward_types import RouteKind
from test_reward_machine import _initial_state, _turn_evidence
from topology import TopologySpec


def test_standard_topologies_have_canonical_action_geometry() -> None:
    """Every supported player count exposes its standard static shape."""

    expected = {
        2: (5, 21, 20),
        3: (5, 31, 30),
        4: (4, 39, 38),
        5: (4, 49, 48),
    }

    observed = {
        players: (
            TopologySpec.standard(players).hand_size,
            TopologySpec.standard(players).action_count,
            TopologySpec.standard(players).noop_action_id,
        )
        for players in expected
    }

    assert observed == expected


@pytest.mark.jax
def test_two_player_machine_decodes_the_five_card_play_range() -> None:
    """A two-player play begins after five discard actions, not four."""

    machine = HGroupRewardMachine(
        route_capacity=8,
        topology=TopologySpec.standard(2),
    )
    summary = machine.initialize(_initial_state())
    evidence = _turn_evidence(
        turn=0,
        actor=0,
        kind=ActionKind.PLAY,
        card_id=0,
        revealed_identity=0,
        play_successful=True,
    )

    canonical = machine.update(summary, evidence, jnp.asarray([5]))
    four_card_offset = machine.update(summary, evidence, jnp.asarray([4]))

    assert canonical.follows.tolist() == [True]
    assert canonical.violates.tolist() == [False]
    assert four_card_offset.follows.tolist() == [False]
    assert four_card_offset.violates.tolist() == [False]


@pytest.mark.jax
def test_three_player_wrapped_finesse_uses_the_next_live_seat() -> None:
    """A giver in seat two can finesse seat zero before recipient seat one."""

    state = _initial_state().replace(
        current_player=jnp.asarray([2], dtype=jnp.int8),
    )
    for player, slot, card in ((1, 0, 2), (1, 1, 1)):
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
        actor=2,
        kind=ActionKind.REVEAL_RANK,
        target=1,
        focus=1,
        focus_mask=1 << 1,
        touched_card=1,
        clue_value=1,
        visible_masks={0: 1, 1: 1 << 1, 2: 1 << 24},
    )
    evidence = evidence.replace(
        post_action=evidence.post_action.replace(
            next_player=jnp.asarray([0], dtype=jnp.int8)
        )
    )
    machine = HGroupRewardMachine(
        route_capacity=8,
        topology=TopologySpec.standard(3),
    )

    result = machine.update(machine.initialize(state), evidence, jnp.asarray([26]))
    wrapped_finesse = (
        result.next_summary.route_active
        & (result.next_summary.route_kind == int(RouteKind.FINESSE))
        & (result.next_summary.route_owner == 0)
    )

    assert result.follows.tolist() == [True]
    assert result.violates.tolist() == [False]
    assert jnp.any(wrapped_finesse).item()


@pytest.mark.jax
def test_four_player_machine_decodes_static_rank_clue_geometry() -> None:
    """Four-player rank clues begin after the fifteen-color-action span."""

    state = _initial_state().replace(current_player=jnp.asarray([3], dtype=jnp.int8))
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
    evidence = _turn_evidence(
        turn=0,
        actor=3,
        kind=ActionKind.REVEAL_RANK,
        target=1,
        focus=1,
        focus_mask=1,
        touched_card=1,
        clue_value=0,
        visible_masks={1: 1},
    )
    machine = HGroupRewardMachine(route_capacity=8, topology=TopologySpec.standard(4))

    canonical = machine.update(machine.initialize(state), evidence, jnp.asarray([28]))
    five_player_offset = machine.update(
        machine.initialize(state), evidence, jnp.asarray([33])
    )
    assert canonical.follows.tolist() == [True]
    assert five_player_offset.follows.tolist() == [False]


def test_archive_adapter_rejects_mixed_compiled_topology() -> None:
    """Archive batches must match the machine's separately compiled topology."""

    lane = SimpleNamespace(
        archive=SimpleNamespace(
            num_players=jnp.asarray([4], dtype=jnp.int8),
            hand_size=jnp.asarray([4], dtype=jnp.int8),
        )
    )

    validate_archive_topology(lane, TopologySpec.standard(4))
    with pytest.raises(ValueError, match="player count"):
        validate_archive_topology(lane, TopologySpec.standard(5))


def test_hierarchy_preserves_rule_bits_until_violation_wins() -> None:
    """A Follow from one rule cannot erase another rule's Violation."""

    rule_follow = jnp.asarray(
        [[False, False, False], [True, False, False]],
        dtype=jnp.bool_,
    )
    rule_violation = jnp.asarray(
        [[False, True, False], [False, False, False]],
        dtype=jnp.bool_,
    )

    result = reduce_hierarchy(rule_follow, rule_violation)

    assert result.follows.tolist() == [False, True]
    assert result.violates.tolist() == [True, False]


@pytest.mark.jax
def test_unavoidable_side_bad_touch_is_excused_for_an_urgent_five_save() -> None:
    """The documented Save override excuses an unavoidable side Bad Touch."""

    state = _initial_state().replace(
        discard_counts=_initial_state().discard_counts.at[0, 6].set(2)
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
        focus_mask=1 << 4,
        touched_card=1,
        clue_value=4,
        visible_masks={1: 1 << 4, 2: 1 << 9},
    )
    evidence = evidence.replace(
        pre_action=evidence.pre_action.replace(
            touched_card_mask=evidence.pre_action.touched_card_mask.at[0, 2].set(True)
        ),
        post_action=evidence.post_action.replace(discard_counts=state.discard_counts),
    )
    machine = HGroupRewardMachine(route_capacity=8)

    result = machine.update(machine.initialize(state), evidence, jnp.asarray([32]))

    assert result.follows.tolist() == [True]
    assert result.violates.tolist() == [False]


@pytest.mark.jax
def test_clean_sibling_clue_prevents_side_bad_touch_save_override() -> None:
    """An avoidable side Bad Touch still violates Good Touch."""

    state = _initial_state().replace(
        fireworks=_initial_state().fireworks.at[0, 1].set(1)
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
        focus_mask=1,
        touched_card=1,
        clue_value=0,
        visible_masks={1: 1, 2: 1 << 5},
    )
    evidence = evidence.replace(
        pre_action=evidence.pre_action.replace(
            touched_card_mask=evidence.pre_action.touched_card_mask.at[0, 2].set(True)
        ),
        post_action=evidence.post_action.replace(fireworks=state.fireworks),
    )
    machine = HGroupRewardMachine(route_capacity=8)

    result = machine.update(machine.initialize(state), evidence, jnp.asarray([28]))

    assert result.follows.tolist() == [False]
    assert result.violates.tolist() == [True]
