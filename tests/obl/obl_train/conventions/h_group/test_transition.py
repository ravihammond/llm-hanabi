"""Milestone 1 contract tests for typed public transition extraction."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pytest

from src.obl.obl_train.conventions.h_group.action_codec import ActionKind
from src.obl.obl_train.conventions.h_group.transition import PublicCardIdentity, extract_public_transition
from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import (
    advance_until_deck_empty,
    current_player,
    make_step_case,
    make_two_player_step_case,
    set_info_token_count,
)


@pytest.mark.jax
def test_extract_color_hint_transition_records_public_target_and_touched_slots() -> None:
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


@pytest.mark.jax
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


@pytest.mark.jax
@pytest.mark.parametrize(
    ("num_players", "relative_target", "color_index", "expected_target"),
    [(3, 2, 2, 2), (5, 4, 4, 4)],
)
def test_extract_hint_transition_supports_far_relative_targets(
    num_players: int,
    relative_target: int,
    color_index: int,
    expected_target: int,
) -> None:
    """Milestone 1 matrix guard: far-target clues must decode correctly in multiplayer games."""

    case = make_step_case(num_players=num_players)
    action = case.codec.encode_color_hint(relative_target=relative_target, color_index=color_index)

    _, transition = case.step(action)

    assert transition.action.kind == ActionKind.REVEAL_COLOR
    assert transition.hint is not None
    assert transition.hint.target_player == expected_target
    assert transition.hint.relative_target == relative_target
    assert transition.hint.touched_slots


@pytest.mark.jax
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


@pytest.mark.jax
def test_extract_discard_transition_records_public_card_draw_and_discard_pile_update() -> None:
    """Milestone 1 contract: discards are public card-removal events plus draw and resource deltas."""

    case = make_two_player_step_case()
    case = case.with_state(set_info_token_count(case.state, 6))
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


@pytest.mark.jax
def test_extract_failed_play_transition_records_life_loss_and_discard_destination() -> None:
    """Milestone 1 risk guard: failed plays are public failed actions, not semantic events."""

    custom_hands = (
        ((0, 2), (1, 0), (2, 0), (3, 0), (4, 0)),
        ((0, 1), (0, 2), (2, 1), (0, 3), (4, 1)),
    )
    case = make_step_case(num_players=2, hand_cards=custom_hands)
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


@pytest.mark.jax
def test_extract_transition_records_rank_five_play_info_token_recovery() -> None:
    """Milestone 1 risk guard: successful rank-5 plays should expose the public info-token recovery."""

    custom_hands = (
        ((0, 4), (1, 0), (2, 0), (3, 0), (4, 0)),
        ((0, 1), (0, 2), (2, 1), (0, 3), (4, 1)),
    )
    case = make_step_case(num_players=2, hand_cards=custom_hands)
    fireworks = np.zeros_like(np.asarray(case.state.fireworks))
    fireworks[0, :4] = 1
    case = case.with_state(case.state.replace(fireworks=fireworks, score=4))
    case = case.with_state(set_info_token_count(case.state, 7))

    _, transition = case.step(case.codec.encode_play(0))

    assert transition.card_move is not None
    assert transition.card_move.destination_zone == "fireworks"
    assert transition.card_move.destination_index == 4
    assert transition.card_move.play_successful is True
    assert transition.info_tokens_after == transition.info_tokens_before + 1
    assert transition.score_after == transition.score_before + 1


@pytest.mark.jax
def test_extract_transition_is_deterministic_for_repeated_real_env_play_steps() -> None:
    """Milestone 1 integration guard: identical env setup plus identical play action yields the same record."""

    case_a = make_two_player_step_case()
    case_b = make_two_player_step_case()

    _, transition_a = case_a.step(case_a.codec.encode_play(1))
    _, transition_b = case_b.step(case_b.codec.encode_play(1))

    assert transition_a == transition_b


@pytest.mark.jax
def test_extract_transition_is_deterministic_for_repeated_real_env_discard_steps() -> None:
    """Milestone 1 integration guard: identical env setup plus identical discard action yields the same record."""

    case_a = make_two_player_step_case()
    case_a = case_a.with_state(set_info_token_count(case_a.state, 6))
    case_b = make_two_player_step_case()
    case_b = case_b.with_state(set_info_token_count(case_b.state, 6))

    _, transition_a = case_a.step(case_a.codec.encode_discard(3))
    _, transition_b = case_b.step(case_b.codec.encode_discard(3))

    assert transition_a == transition_b


@pytest.mark.jax
def test_extract_transition_is_deterministic_for_repeated_real_env_hint_steps() -> None:
    """Milestone 1 integration guard: identical env setup plus identical hint action yields the same record."""

    case_a = make_two_player_step_case()
    case_b = make_two_player_step_case()

    _, transition_a = case_a.step(case_a.codec.encode_color_hint(relative_target=1, color_index=0))
    _, transition_b = case_b.step(case_b.codec.encode_color_hint(relative_target=1, color_index=0))

    assert transition_a == transition_b


@pytest.mark.jax
def test_extract_transition_tracks_turn_advancement_without_semantic_interpretation() -> None:
    """Milestone 1 contract: the transition layer should expose turn rotation only as public progression."""

    case = make_two_player_step_case()
    next_case, transition = case.step(case.codec.encode_color_hint(relative_target=1, color_index=0))

    assert transition.actor == 0
    assert transition.next_player == 1
    assert transition.turn_before == 0
    assert transition.turn_after == 1
    assert current_player(next_case.state) == transition.next_player


@pytest.mark.jax
@pytest.mark.parametrize("num_players", [4, 5])
def test_extract_transition_uses_rightmost_slot_for_draw_in_four_card_layouts(num_players: int) -> None:
    """Milestone 1 matrix guard: draw placement must respect 4-card hands in 4-5 player games."""

    case = make_step_case(num_players=num_players)
    _, transition = case.step(case.codec.encode_play(0))

    assert case.layout.hand_size == 4
    assert transition.draw is not None
    assert transition.draw.to_slot == 3


@pytest.mark.jax
@pytest.mark.parametrize("num_players", [4, 5])
def test_extract_transition_omits_draw_event_once_the_real_env_deck_is_empty(num_players: int) -> None:
    """Milestone 1 draw edge case: the no-draw turn should come through the real env interface."""

    case = advance_until_deck_empty(make_step_case(num_players=num_players))
    next_case, transition = case.step(case.codec.encode_play(0))

    assert transition.card_move is not None
    assert transition.draw is None
    assert transition.deck_size_before == 0
    assert transition.deck_size_after == 0
    assert transition.turn_after == transition.turn_before + 1
    assert current_player(next_case.state) == transition.next_player


@pytest.mark.jax
def test_extract_transition_rejects_malformed_post_hand_geometry() -> None:
    """Milestone 1 hardening: malformed pre/post hand deltas must fail loudly."""

    case = make_two_player_step_case()
    action = case.codec.encode_play(1)
    next_case, _ = case.step(action)
    broken_hand = np.asarray(next_case.state.player_hands).copy()
    broken_hand[0, 0] = broken_hand[0, 1]
    broken_state = next_case.state.replace(player_hands=broken_hand)

    with pytest.raises(ValueError, match="Post-step hand does not match"):
        extract_public_transition(case.state, action, broken_state, case.codec)


@pytest.mark.jax
def test_extract_transition_rejects_malformed_hint_hand_mutation() -> None:
    """Milestone 1 hardening: hint transitions must reject illicit hand mutations."""

    case = make_two_player_step_case()
    action = case.codec.encode_color_hint(relative_target=1, color_index=0)
    next_case, _ = case.step(action)
    broken_hand = np.asarray(next_case.state.player_hands).copy()
    broken_hand[1, 0] = broken_hand[1, 1]
    broken_state = next_case.state.replace(player_hands=broken_hand)

    with pytest.raises(ValueError, match="must not mutate any player's hand"):
        extract_public_transition(case.state, action, broken_state, case.codec)


@pytest.mark.jax
@pytest.mark.parametrize("action_kind", ["hint", "play", "discard", "no_draw"])
def test_public_transition_surface_does_not_expose_hidden_state_payloads(action_kind: str) -> None:
    """Milestone 1 boundary guard: the public transition schema must remain hidden-information-safe."""

    forbidden_keys = {"card_knowledge", "colors_revealed", "ranks_revealed", "drawn_card", "target_card", "player_hands", "deck"}

    if action_kind == "hint":
        case = make_two_player_step_case()
        _, transition = case.step(case.codec.encode_color_hint(relative_target=1, color_index=0))
    elif action_kind == "play":
        case = make_two_player_step_case()
        _, transition = case.step(case.codec.encode_play(1))
    elif action_kind == "discard":
        case = make_two_player_step_case()
        case = case.with_state(set_info_token_count(case.state, 6))
        _, transition = case.step(case.codec.encode_discard(3))
    else:
        case = advance_until_deck_empty(make_step_case(num_players=4))
        _, transition = case.step(case.codec.encode_play(0))

    payload = asdict(transition)
    assert forbidden_keys.isdisjoint(payload.keys())
    if transition.hint is not None:
        assert forbidden_keys.isdisjoint(asdict(transition.hint).keys())
        assert transition.card_move is None
        assert transition.draw is None
    if transition.draw is not None:
        assert forbidden_keys.isdisjoint(asdict(transition.draw).keys())
        assert set(asdict(transition.draw).keys()) == {"player", "from_deck_index", "to_slot"}
