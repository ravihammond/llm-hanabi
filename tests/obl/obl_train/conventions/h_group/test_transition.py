"""Milestone 1 contract tests for typed public transition extraction."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import (
    build_state,
    default_layout,
    exhaust_deck,
    make_step_case,
    make_two_player_step_case,
)

from src.obl.obl_train.conventions.h_group.action_codec import ActionKind
from src.obl.obl_train.conventions.h_group.transition import (
    PublicCardIdentity,
    extract_public_transition,
)


def test_extract_hint_transition_records_public_target_and_touched_slots() -> None:
    """Milestone 1 contract: hint transitions should describe what happened, not what it means."""

    case = make_two_player_step_case()
    action = case.codec.encode_color_hint(relative_target=1, color_index=0)

    _, transition = case.step(action)

    assert transition.action.kind == ActionKind.REVEAL_COLOR
    assert transition.actor == 0
    assert transition.hint is not None
    assert transition.hint.target_player == 1
    assert transition.hint.relative_target == 1
    assert transition.hint.attribute == "color"
    assert transition.hint.attribute_index == 0
    assert transition.hint.touched_slots == (0, 1, 3)
    assert transition.card_move is None
    assert transition.draw is None
    assert transition.info_tokens_after == transition.info_tokens_before - 1
    assert transition.turn_after == transition.turn_before + 1
    assert transition.next_player == 1
    assert transition.deck_size_after == transition.deck_size_before
    assert transition.discard_count_after == transition.discard_count_before


def test_extract_rank_hint_transition_records_public_target_and_touched_slots() -> None:
    """Milestone 1 contract: rank clues should expose only public clue geometry and turn/resource changes."""

    case = make_two_player_step_case()
    action = case.codec.encode_rank_hint(relative_target=1, rank_index=1)

    _, transition = case.step(action)

    assert transition.action.kind == ActionKind.REVEAL_RANK
    assert transition.hint is not None
    assert transition.hint.attribute == "rank"
    assert transition.hint.attribute_index == 1
    assert transition.hint.touched_slots == (0, 2, 4)
    assert transition.card_move is None
    assert transition.draw is None


def test_extract_play_transition_records_public_card_and_draw_without_leaking_draw_identity() -> None:
    """Milestone 1 risk guard: public play metadata is allowed, replacement-card identity is not."""

    case = make_two_player_step_case()
    action = case.codec.encode_play(1)

    _, transition = case.step(action)

    assert transition.action.kind == ActionKind.PLAY
    assert transition.card_move is not None
    assert transition.card_move.revealed_card == PublicCardIdentity(color=1, rank=0)
    assert transition.card_move.source_slot == 1
    assert transition.card_move.destination_zone == "fireworks"
    assert transition.card_move.destination_index == 0
    assert transition.card_move.play_successful is True
    assert transition.draw is not None
    assert transition.draw.player == 0
    assert transition.draw.from_deck_index == 10
    assert transition.draw.to_slot == 4
    assert transition.score_after == transition.score_before + 1
    assert transition.info_tokens_after == transition.info_tokens_before
    assert transition.life_tokens_after == transition.life_tokens_before
    assert transition.fireworks_total_after == transition.fireworks_total_before + 1
    assert transition.discard_count_after == transition.discard_count_before
    assert transition.deck_size_after == transition.deck_size_before - 1


def test_extract_discard_transition_records_public_card_draw_and_discard_pile_update() -> None:
    """Milestone 1 contract: discards are public card-removal events plus draw and resource deltas."""

    case = make_two_player_step_case()
    state = replace(case.state, info_tokens=np.array([1, 1, 1, 1, 1, 1, 0, 0], dtype=np.int32))
    case = replace(case, state=state)
    action = case.codec.encode_discard(3)

    _, transition = case.step(action)

    assert transition.action.kind == ActionKind.DISCARD
    assert transition.card_move is not None
    assert transition.card_move.revealed_card == PublicCardIdentity(color=3, rank=0)
    assert transition.card_move.source_slot == 3
    assert transition.card_move.destination_zone == "discard"
    assert transition.card_move.destination_index == 0
    assert transition.card_move.play_successful is None
    assert transition.draw is not None
    assert transition.info_tokens_after == transition.info_tokens_before + 1
    assert transition.discard_count_after == transition.discard_count_before + 1
    assert transition.fireworks_total_after == transition.fireworks_total_before
    assert transition.deck_size_after == transition.deck_size_before - 1


def test_extract_failed_play_transition_records_life_loss_and_discard_destination() -> None:
    """Milestone 1 risk guard: failed plays are public failed actions, not semantic events."""

    layout = default_layout(2)
    state = build_state(
        layout,
        hand_cards=[
            [(0, 2), (1, 0), (2, 0), (3, 0), (4, 0)],
            [(0, 1), (0, 2), (2, 1), (0, 3), (4, 1)],
        ],
        draw_cards=[(1, 1), (3, 1)],
    )
    case = replace(make_two_player_step_case(), layout=layout, state=state)
    action = case.codec.encode_play(0)

    _, transition = case.step(action)

    assert transition.action.kind == ActionKind.PLAY
    assert transition.card_move is not None
    assert transition.card_move.revealed_card == PublicCardIdentity(color=0, rank=2)
    assert transition.card_move.destination_zone == "discard"
    assert transition.card_move.destination_index == 0
    assert transition.card_move.play_successful is False
    assert transition.life_tokens_after == transition.life_tokens_before - 1
    assert transition.fireworks_total_after == transition.fireworks_total_before
    assert transition.discard_count_after == transition.discard_count_before + 1
    assert transition.deck_size_after == transition.deck_size_before - 1


def test_extract_transition_is_deterministic_for_same_pre_post_and_action() -> None:
    """Milestone 1 integration guard: event records must be reproducible from raw state alone."""

    case = make_two_player_step_case()
    action = case.codec.encode_play(1)
    next_state, transition_a = case.step(action)
    transition_b = extract_public_transition(case.state, action, next_state, case.codec)

    assert transition_a == transition_b
    assert next_state.turn == transition_a.turn_after


def test_extract_transition_tracks_turn_advancement_without_semantic_interpretation() -> None:
    """Milestone 1 contract: the transition layer should expose turn rotation only as public progression."""

    case = make_two_player_step_case()
    action = case.codec.encode_color_hint(relative_target=1, color_index=0)

    next_state, transition = case.step(action)

    assert transition.actor == 0
    assert transition.next_player == 1
    assert transition.turn_before == 0
    assert transition.turn_after == 1
    assert int(np.flatnonzero(next_state.cur_player_idx)[0]) == transition.next_player


def test_extract_transition_uses_rightmost_slot_for_draw_in_four_player_layout() -> None:
    """Milestone 1 matrix guard: draw placement must respect 4-card hands in 4-5 player games."""

    case = make_step_case(num_players=4)
    action = case.codec.encode_play(0)

    _, transition = case.step(action)

    assert case.layout.hand_size == 4
    assert transition.draw is not None
    assert transition.draw.to_slot == 3


def test_extract_transition_omits_draw_event_when_deck_is_empty() -> None:
    """Milestone 1 draw edge case: a slot can compact without a new public card entering hand."""

    case = make_two_player_step_case()
    case = replace(case, state=exhaust_deck(case.state))
    action = case.codec.encode_play(1)

    _, transition = case.step(action)

    assert transition.card_move is not None
    assert transition.draw is None
    assert transition.deck_size_before == 0
    assert transition.deck_size_after == 0
