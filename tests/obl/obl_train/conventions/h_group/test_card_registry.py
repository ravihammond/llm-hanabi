"""Milestone 1 contract tests for stable card identity tracking."""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.obl.obl_train.conventions.h_group.card_registry import CardRegistry
from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import (
    advance_until_deck_empty,
    make_step_case,
    make_two_player_step_case,
    set_info_token_count,
)


@pytest.mark.jax
def test_registry_initializes_deal_order_card_ids_from_reset_state() -> None:
    """Milestone 1 contract: card ids start at the initial deal and must ignore slot identity."""

    case = make_two_player_step_case()
    registry = CardRegistry.from_initial_state(case.state)

    assert registry.hand_card_ids == ((0, 1, 2, 3, 4), (5, 6, 7, 8, 9))
    assert registry.next_card_id == 10
    assert registry.tracked_card(0).owner == 0
    assert registry.tracked_card(0).slot == 0
    assert registry.tracked_card(9).owner == 1
    assert registry.tracked_card(9).slot == 4


@pytest.mark.jax
@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_registry_initializes_deal_order_ids_across_supported_player_counts(num_players: int) -> None:
    """Milestone 1 matrix guard: deal-order ids must remain correct for 5-card and 4-card layouts."""

    case = make_step_case(num_players=num_players)
    registry = CardRegistry.from_initial_state(case.state)

    expected_hand_size = 5 if num_players < 4 else 4
    assert registry.hand_size == expected_hand_size
    assert registry.next_card_id == num_players * expected_hand_size

    expected_card_id = 0
    for player in range(num_players):
        for slot in range(expected_hand_size):
            assert registry.card_at(player, slot) == expected_card_id
            tracked = registry.tracked_card(expected_card_id)
            assert tracked.owner == player
            assert tracked.slot == slot
            expected_card_id += 1


@pytest.mark.jax
def test_registry_updates_after_play_and_draw_with_left_shift_and_append() -> None:
    """Milestone 1 contract: slot compaction must not change surviving card ids."""

    case = make_two_player_step_case()
    registry = CardRegistry.from_initial_state(case.state)
    next_case, transition = case.step(case.codec.encode_play(1))
    updated = registry.apply_transition(transition)

    assert next_case.state.turn == 1
    assert updated.hand_card_ids[0] == (0, 2, 3, 4, 10)
    assert updated.hand_card_ids[1] == (5, 6, 7, 8, 9)
    assert updated.cards[1].zone == "fireworks"
    assert updated.cards[1].public_destination_index == 0
    assert updated.cards[10].zone == "hand"
    assert updated.cards[10].owner == 0
    assert updated.cards[10].slot == 4
    assert updated.next_card_id == 11


@pytest.mark.jax
def test_registry_is_unchanged_for_clue_only_transitions() -> None:
    """Milestone 1 contract: clue transitions do not move physical cards."""

    case = make_two_player_step_case()
    registry = CardRegistry.from_initial_state(case.state)
    _, transition = case.step(case.codec.encode_color_hint(relative_target=1, color_index=0))
    updated = registry.apply_transition(transition)

    assert updated == registry


@pytest.mark.jax
def test_registry_updates_after_discard_and_draw_with_public_destination_tracking() -> None:
    """Milestone 1 contract: discards must preserve stable ids and record public discard position."""

    case = make_two_player_step_case()
    case = case.with_state(set_info_token_count(case.state, 6))
    registry = CardRegistry.from_initial_state(case.state)
    _, transition = case.step(case.codec.encode_discard(3))
    updated = registry.apply_transition(transition)

    assert updated.hand_card_ids[0] == (0, 1, 2, 4, 10)
    assert updated.tracked_card(3).zone == "discard"
    assert updated.tracked_card(3).owner is None
    assert updated.tracked_card(3).slot is None
    assert updated.tracked_card(3).public_destination_index == 0
    assert updated.tracked_card(10).zone == "hand"
    assert updated.tracked_card(10).slot == 4


@pytest.mark.jax
@pytest.mark.parametrize("num_players", [4, 5])
def test_registry_keeps_hand_shape_but_uses_none_when_no_draw_occurs_in_four_card_layouts(num_players: int) -> None:
    """Milestone 1 draw edge case: empty-deck compaction should not fabricate a new stable id."""

    case = advance_until_deck_empty(make_step_case(num_players=num_players))
    registry = CardRegistry.from_initial_state(case.state)
    _, transition = case.step(case.codec.encode_play(0))
    updated = registry.apply_transition(transition)

    assert transition.draw is None
    assert updated.hand_card_ids[transition.actor][-1] is None
    assert updated.next_card_id == registry.next_card_id


@pytest.mark.jax
@pytest.mark.parametrize("num_players", [2, 4])
def test_registry_preserves_existing_card_ids_across_multiple_slot_mutations(num_players: int) -> None:
    """Milestone 1 invariance: repeated compaction should preserve surviving card ids exactly."""

    case = make_step_case(num_players=num_players)
    registry = CardRegistry.from_initial_state(case.state)

    for slot in (1, 0, 0):
        case, transition = case.step(case.codec.encode_play(min(slot, case.layout.hand_size - 1)))
        registry = registry.apply_transition(transition)

    actor = transition.actor
    assert registry.hand_card_ids[actor][-1] is not None
    surviving_ids = [card_id for row in registry.hand_card_ids for card_id in row if card_id is not None]
    assert len(set(surviving_ids)) == len(surviving_ids)
    assert registry.next_card_id == num_players * case.layout.hand_size + 3
    for row in registry.hand_card_ids:
        non_none = [card_id for card_id in row if card_id is not None]
        assert non_none == sorted(non_none)


@pytest.mark.jax
def test_single_turn_trace_keeps_the_played_card_id_attached_to_the_removed_slot_not_the_replacement() -> None:
    """Milestone 1 scenario: the removed slot's card id must survive compaction and replacement correctly."""

    case = make_two_player_step_case()
    registry = CardRegistry.from_initial_state(case.state)

    pre_slot_mapping = registry.hand_card_ids[0]
    assert pre_slot_mapping[1] == 1

    next_case, transition = case.step(case.codec.encode_play(1))
    updated = registry.apply_transition(transition)

    assert next_case.state.turn == 1
    assert updated.tracked_card(1).zone == "fireworks"
    assert updated.tracked_card(1).public_destination_index == 0
    assert updated.hand_card_ids[0][0] == 0
    assert updated.hand_card_ids[0][1] == 2
    assert updated.hand_card_ids[0][2] == 3
    assert updated.hand_card_ids[0][3] == 4
    assert updated.hand_card_ids[0][4] == 10


@pytest.mark.jax
def test_registry_tracks_multiple_seats_acting_consecutively_in_multiplayer() -> None:
    """Milestone 1 matrix guard: card ids must stay stable as different seats act across turns."""

    case = make_step_case(num_players=4)
    registry = CardRegistry.from_initial_state(case.state)

    case, transition_a = case.step(case.codec.encode_play(0))
    registry = registry.apply_transition(transition_a)
    case, transition_b = case.step(case.codec.encode_play(1))
    registry = registry.apply_transition(transition_b)

    assert transition_a.actor == 0
    assert transition_b.actor == 1
    assert registry.tracked_card(0).zone in {"discard", "fireworks"}
    assert registry.tracked_card(5).zone in {"discard", "fireworks"}
    assert len({card_id for row in registry.hand_card_ids for card_id in row if card_id is not None}) == 16


@pytest.mark.jax
def test_registry_validates_card_move_source_slot_metadata() -> None:
    """Milestone 1 hardening: registry updates must reject mismatched source-slot metadata."""

    case = make_two_player_step_case()
    registry = CardRegistry.from_initial_state(case.state)
    _, transition = case.step(case.codec.encode_play(1))
    broken_transition = replace(transition, card_move=replace(transition.card_move, source_slot=0))

    with pytest.raises(ValueError, match="source-slot mismatch"):
        registry.apply_transition(broken_transition)


@pytest.mark.jax
def test_registry_validates_draw_slot_metadata() -> None:
    """Milestone 1 hardening: registry updates must reject mismatched draw-slot metadata."""

    case = make_two_player_step_case()
    registry = CardRegistry.from_initial_state(case.state)
    _, transition = case.step(case.codec.encode_play(1))
    broken_transition = replace(transition, draw=replace(transition.draw, to_slot=3))

    with pytest.raises(ValueError, match="Draw slot mismatch"):
        registry.apply_transition(broken_transition)
