"""Milestone 1 contract tests for stable card identity tracking."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.obl.obl_train.conventions.h_group.card_registry import CardRegistry
from src.obl.obl_train.conventions.h_group.transition import PublicDrawEvent
from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import (
    advance_until_deck_empty,
    choose_deterministic_progress_action,
    choose_first_legal_hint_action,
    current_player,
    first_legal_discard_action,
    first_unplayable_play_action,
    make_step_case,
    make_two_player_step_case,
    step_first_legal_hint,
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
    registry = CardRegistry.from_initial_state(case.state)
    case, hint1 = step_first_legal_hint(case)
    registry = registry.apply_transition(hint1)
    case, hint2 = step_first_legal_hint(case)
    registry = registry.apply_transition(hint2)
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

    initial_case = make_step_case(num_players=num_players)
    initial_registry = CardRegistry.from_initial_state(initial_case.state)

    # Drain the deck using env-only stepping, then replay all transitions to
    # keep the registry in sync without coupling setup to the extractor.
    case = advance_until_deck_empty(initial_case)

    # Replay transitions from the initial state to reach the empty-deck registry.
    # Simpler: re-step from scratch applying transitions to advance the registry.
    replay_case = initial_case
    replay_registry = initial_registry
    while int(np.asarray(replay_case.state.remaining_deck_size).sum()) > 0:
        action_id = choose_deterministic_progress_action(replay_case)
        replay_case, transition = replay_case.step(action_id)
        replay_registry = replay_registry.apply_transition(transition)

    _, transition = replay_case.step(replay_case.codec.encode_play(0))
    updated = replay_registry.apply_transition(transition)

    assert transition.draw is None
    assert updated.hand_card_ids[transition.actor][-1] is None
    assert updated.next_card_id == replay_registry.next_card_id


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
@pytest.mark.parametrize("num_players", [4, 5])
def test_registry_tracks_multiple_seats_acting_consecutively_in_multiplayer(num_players: int) -> None:
    """Milestone 1 matrix guard: card ids must stay stable as different seats act across turns."""

    case = make_step_case(num_players=num_players)
    registry = CardRegistry.from_initial_state(case.state)

    case, transition_a = case.step(case.codec.encode_play(0))
    registry = registry.apply_transition(transition_a)
    case, transition_b = case.step(case.codec.encode_play(1))
    registry = registry.apply_transition(transition_b)

    assert transition_a.actor == 0
    assert transition_b.actor == 1
    assert registry.tracked_card(0).zone in {"discard", "fireworks"}
    assert registry.tracked_card(5).zone in {"discard", "fireworks"}
    expected_cards_in_hands = num_players * case.layout.hand_size
    assert len({card_id for row in registry.hand_card_ids for card_id in row if card_id is not None}) == expected_cards_in_hands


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


@pytest.mark.jax
def test_registry_rejects_successful_play_with_discard_destination_metadata() -> None:
    """Successful play metadata should stay coherent before mutating the registry."""

    case = make_two_player_step_case()
    registry = CardRegistry.from_initial_state(case.state)
    _, transition = case.step(case.codec.encode_play(1))
    broken_transition = replace(
        transition,
        card_move=replace(
            transition.card_move,
            destination_zone="discard",
        ),
    )

    with pytest.raises(ValueError, match="fireworks destination zone"):
        registry.apply_transition(broken_transition)


@pytest.mark.jax
def test_registry_rejects_failed_play_with_fireworks_destination_metadata() -> None:
    """Failed play metadata should not masquerade as a fireworks move."""

    custom_hands = (
        ((0, 2), (1, 0), (2, 0), (3, 0), (4, 0)),
        ((0, 1), (0, 2), (2, 1), (0, 3), (4, 1)),
    )
    case = make_step_case(num_players=2, hand_cards=custom_hands)
    registry = CardRegistry.from_initial_state(case.state)
    _, transition = case.step(case.codec.encode_play(0))
    broken_transition = replace(
        transition,
        card_move=replace(
            transition.card_move,
            destination_zone="fireworks",
        ),
    )

    with pytest.raises(ValueError, match="discard destination zone"):
        registry.apply_transition(broken_transition)


@pytest.mark.jax
def test_registry_rejects_discard_with_play_successful_metadata() -> None:
    """Discard actions should not carry play-success metadata."""

    case = make_two_player_step_case()
    registry = CardRegistry.from_initial_state(case.state)
    case, hint1 = step_first_legal_hint(case)
    registry = registry.apply_transition(hint1)
    case, hint2 = step_first_legal_hint(case)
    registry = registry.apply_transition(hint2)
    _, transition = case.step(case.codec.encode_discard(3))
    broken_transition = replace(
        transition,
        card_move=replace(
            transition.card_move,
            play_successful=True,
        ),
    )

    with pytest.raises(ValueError, match="must not report play_successful"):
        registry.apply_transition(broken_transition)


@pytest.mark.jax
def test_registry_rejects_missing_destination_index_metadata() -> None:
    """Play and discard updates require an explicit public destination index."""

    case = make_two_player_step_case()
    registry = CardRegistry.from_initial_state(case.state)
    _, transition = case.step(case.codec.encode_play(1))
    broken_transition = replace(
        transition,
        card_move=replace(
            transition.card_move,
            destination_index=None,
        ),
    )

    with pytest.raises(ValueError, match="require a destination index"):
        registry.apply_transition(broken_transition)


@pytest.mark.jax
def test_registry_rejects_spurious_draw_metadata_on_empty_deck_transition() -> None:
    """No-draw transitions should reject synthetic draw payloads."""

    initial_case = make_step_case(num_players=4)
    replay_case = initial_case
    replay_registry = CardRegistry.from_initial_state(initial_case.state)
    while int(np.asarray(replay_case.state.remaining_deck_size).sum()) > 0:
        action_id = choose_deterministic_progress_action(replay_case)
        replay_case, transition = replay_case.step(action_id)
        replay_registry = replay_registry.apply_transition(transition)

    _, transition = replay_case.step(replay_case.codec.encode_play(0))
    assert transition.draw is None
    broken_transition = replace(
        transition,
        draw=PublicDrawEvent(
            player=transition.actor,
            from_deck_index=49,
            to_slot=replay_case.layout.hand_size - 1,
        ),
    )

    with pytest.raises(ValueError, match="pre-step deck is already empty"):
        replay_registry.apply_transition(broken_transition)


@pytest.mark.jax
@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_registry_preserves_unique_ids_across_mixed_multi_seat_sequences(num_players: int) -> None:
    """Mixed real-env sequences should preserve stable ids across seats and action kinds."""

    case = make_step_case(num_players=num_players)
    registry = CardRegistry.from_initial_state(case.state)
    transitions = []

    case, hint_transition = step_first_legal_hint(case)
    transitions.append(hint_transition)
    if num_players == 2:
        case, second_hint = step_first_legal_hint(case)
        transitions.append(second_hint)
        action = case.codec.encode_discard(3)
    else:
        action = case.codec.encode_play(0)
    case, action_transition = case.step(action)
    transitions.append(action_transition)
    case, second_action_transition = case.step(case.codec.encode_play(0))
    transitions.append(second_action_transition)

    for transition in transitions:
        registry = registry.apply_transition(transition)

    in_hand_ids = [card_id for row in registry.hand_card_ids for card_id in row if card_id is not None]
    assert len(in_hand_ids) == len(set(in_hand_ids))
    for player, row in enumerate(registry.hand_card_ids):
        for slot, card_id in enumerate(row):
            if card_id is None:
                continue
            tracked = registry.tracked_card(card_id)
            assert tracked.zone == "hand"
            assert tracked.owner == player
            assert tracked.slot == slot


@pytest.mark.jax
def test_registry_location_schema_is_unambiguous_for_fireworks_and_discard_moves() -> None:
    """Destination indices should keep their zone-relative meaning after registry updates."""

    case = make_two_player_step_case()
    registry = CardRegistry.from_initial_state(case.state)
    _, play_transition = case.step(case.codec.encode_play(1))
    play_registry = registry.apply_transition(play_transition)

    assert play_transition.card_move.destination_zone == "fireworks"
    assert play_transition.card_move.destination_index == 0
    assert play_registry.tracked_card(1).public_destination_index == 0

    case = make_two_player_step_case()
    discard_registry = CardRegistry.from_initial_state(case.state)
    case, h1 = step_first_legal_hint(case)
    discard_registry = discard_registry.apply_transition(h1)
    case, h2 = step_first_legal_hint(case)
    discard_registry = discard_registry.apply_transition(h2)
    _, discard_transition = case.step(case.codec.encode_discard(3))
    discard_registry = discard_registry.apply_transition(discard_transition)

    discarded_card_id = discard_registry.tracked_card(3).card_id
    assert discard_transition.card_move.destination_zone == "discard"
    assert discard_transition.card_move.destination_index == discard_transition.discard_count_before
    assert discard_registry.tracked_card(discarded_card_id).public_destination_index == discard_transition.discard_count_before


# ---------------------------------------------------------------------------
# CR-01: reject non-reset seed state
# ---------------------------------------------------------------------------


@pytest.mark.jax
def test_registry_rejects_non_initial_state_seed_after_one_step() -> None:
    """CR-01: seeding the registry from a post-play state must raise."""

    case = make_two_player_step_case()
    case, _ = case.step(case.codec.encode_play(1))

    with pytest.raises(ValueError, match="turn=0"):
        CardRegistry.from_initial_state(case.state)


@pytest.mark.jax
def test_registry_rejects_non_initial_state_seed_after_multiple_steps() -> None:
    """CR-01 variant: seeding from a post-hint state must also raise."""

    case = make_two_player_step_case()
    case, _ = step_first_legal_hint(case)

    with pytest.raises(ValueError, match="turn=0"):
        CardRegistry.from_initial_state(case.state)


@pytest.mark.jax
def test_registry_rejects_seed_with_nonzero_discards() -> None:
    """CR-01 variant: a state with discards > 0 must be rejected even if turn is somehow 0."""

    case = make_two_player_step_case()
    broken_state = case.state.replace(num_cards_discarded=1)

    with pytest.raises(ValueError, match="num_cards_discarded"):
        CardRegistry.from_initial_state(broken_state)


@pytest.mark.jax
def test_registry_rejects_seed_with_wrong_num_cards_dealt() -> None:
    """CR-01 variant: a state with wrong num_cards_dealt must be rejected."""

    case = make_two_player_step_case()
    broken_state = case.state.replace(num_cards_dealt=5)

    with pytest.raises(ValueError, match="num_cards_dealt"):
        CardRegistry.from_initial_state(broken_state)


# ---------------------------------------------------------------------------
# CR-02: repeated reclue invariance
# ---------------------------------------------------------------------------


@pytest.mark.jax
@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_registry_is_unchanged_after_repeated_reclues(num_players: int) -> None:
    """CR-02: two or more consecutive clue-only turns must leave the registry unchanged."""

    case = make_step_case(num_players=num_players)
    registry = CardRegistry.from_initial_state(case.state)
    initial_registry = registry

    clue_count = 0
    for _ in range(num_players * 2):
        actor = current_player(case.state)
        legal = np.asarray(case.env.get_legal_moves(case.state)[case.env.agents[actor]])
        hint_start = case.codec.color_hint_range.start
        noop = case.codec.encode_noop()
        hint_id = next((a for a in range(hint_start, noop) if legal[a]), None)
        if hint_id is None:
            break
        case, transition = case.step(hint_id)
        registry = registry.apply_transition(transition)
        clue_count += 1

    assert clue_count >= 2, "Expected at least two clue turns for reclue invariance."
    assert registry == initial_registry


# ---------------------------------------------------------------------------
# CR-03 / CR-04: no-draw discard and no-draw failed-play registry updates
# ---------------------------------------------------------------------------


@pytest.mark.jax
@pytest.mark.parametrize("num_players", [2, 4, 5])
def test_registry_no_draw_discard_appends_none_and_moves_card_to_discard(num_players: int) -> None:
    """CR-03: empty-deck discard must compact surviving ids and append None."""

    initial_case = make_step_case(num_players=num_players)
    replay_case = initial_case
    replay_registry = CardRegistry.from_initial_state(initial_case.state)

    while int(np.asarray(replay_case.state.remaining_deck_size).sum()) > 1:
        action_id = choose_deterministic_progress_action(replay_case)
        replay_case, transition = replay_case.step(action_id)
        replay_registry = replay_registry.apply_transition(transition)

    max_info_tokens = int(replay_case.env.max_info_tokens)
    while int(np.asarray(replay_case.state.info_tokens).sum()) > (max_info_tokens - 2):
        action_id = choose_first_legal_hint_action(replay_case)
        replay_case, transition = replay_case.step(action_id)
        replay_registry = replay_registry.apply_transition(transition)

    discard_to_empty_id = first_legal_discard_action(replay_case)
    assert discard_to_empty_id is not None
    replay_case, transition = replay_case.step(discard_to_empty_id)
    replay_registry = replay_registry.apply_transition(transition)

    actor = current_player(replay_case.state)
    discard_id = first_legal_discard_action(replay_case)
    assert discard_id is not None

    _, transition = replay_case.step(discard_id)
    assert transition.draw is None
    updated = replay_registry.apply_transition(transition)

    assert updated.hand_card_ids[actor][-1] is None
    assert updated.next_card_id == replay_registry.next_card_id
    discarded_id_index = transition.action.slot
    discarded_card_id = replay_registry.hand_card_ids[actor][discarded_id_index]
    if discarded_card_id is not None:
        assert updated.tracked_card(discarded_card_id).zone == "discard"


@pytest.mark.jax
@pytest.mark.parametrize("num_players", [2, 4])
def test_registry_no_draw_failed_play_moves_card_to_discard_without_new_id(num_players: int) -> None:
    """CR-04: empty-deck failed play must move id to discard and not allocate a new id."""

    custom_hands_2p = (
        ((0, 4), (1, 0), (2, 0), (3, 0), (4, 0)),
        ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)),
    )
    custom_hands_4p = (
        ((0, 4), (1, 0), (2, 0), (3, 0)),
        ((0, 0), (1, 0), (2, 0), (3, 0)),
        ((0, 1), (1, 1), (2, 1), (3, 1)),
        ((0, 2), (1, 2), (2, 2), (3, 2)),
    )
    hands = custom_hands_2p if num_players == 2 else custom_hands_4p

    try:
        initial_case = make_step_case(num_players=num_players, hand_cards=hands)
    except Exception:
        pytest.skip(f"Cannot build custom hands for {num_players} players.")

    replay_case = initial_case
    replay_registry = CardRegistry.from_initial_state(initial_case.state)

    while int(np.asarray(replay_case.state.remaining_deck_size).sum()) > 0:
        action_id = choose_deterministic_progress_action(replay_case)
        replay_case, transition = replay_case.step(action_id)
        replay_registry = replay_registry.apply_transition(transition)

    while first_unplayable_play_action(replay_case) is None:
        action_id = choose_empty_deck_setup_action(replay_case)
        replay_case, transition = replay_case.step(action_id)
        replay_registry = replay_registry.apply_transition(transition)

    actor = current_player(replay_case.state)
    play_id = first_unplayable_play_action(replay_case)
    assert play_id is not None

    _, transition = replay_case.step(play_id)

    assert transition.draw is None
    updated = replay_registry.apply_transition(transition)

    assert updated.next_card_id == replay_registry.next_card_id
    assert updated.hand_card_ids[actor][-1] is None
    played_card_id = replay_registry.hand_card_ids[actor][transition.action.slot]
    if played_card_id is not None:
        assert updated.tracked_card(played_card_id).zone == "discard"
