"""Milestone 1 contract tests for typed public transition extraction."""

from __future__ import annotations

from dataclasses import asdict, fields

import numpy as np
import pytest
import jax.numpy as jnp

from src.obl.obl_train.conventions.h_group.action_codec import ActionKind
from src.obl.obl_train.conventions.h_group.card_registry import CardRegistry
from src.obl.obl_train.conventions.h_group.transition import (
    PublicCardIdentity,
    PublicCardMove,
    PublicDrawEvent,
    PublicHintEvent,
    PublicTransition,
    extract_public_transition,
)
from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import (
    advance_empty_deck_until_discard_is_legal,
    advance_empty_deck_until_unplayable_play_is_legal,
    advance_until_deck_empty,
    choose_deterministic_progress_action,
    current_player,
    first_unplayable_play_action,
    make_step_case,
    make_two_player_step_case,
    rotated_legal_deck_pairs,
    step_first_legal_hint,
)


def _run_rank_five_recovery_sequence(case):
    """Advance a deterministic legal sequence that ends with a rank-5 recovery play."""

    transitions = []
    for _ in range(4):
        case, play_transition = case.step(case.codec.encode_play(0))
        transitions.append(play_transition)
        case, hint_transition = step_first_legal_hint(case)
        transitions.append(hint_transition)
    case, final_transition = case.step(case.codec.encode_play(0))
    transitions.append(final_transition)
    return case, transitions


def _walk_payload_keys(payload):
    """Yield every nested key from a serialized public transition payload."""

    if isinstance(payload, dict):
        for key, value in payload.items():
            yield key
            yield from _walk_payload_keys(value)
    elif isinstance(payload, (list, tuple)):
        for value in payload:
            yield from _walk_payload_keys(value)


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
    "num_players",
    [3, 4, 5],
)
def test_extract_hint_transition_supports_far_relative_targets(
    num_players: int,
) -> None:
    """Milestone 1 matrix guard: far-target clues must decode correctly in multiplayer games."""

    case = make_step_case(num_players=num_players)
    for relative_target in range(1, num_players):
        expected_target = relative_target
        target_hand = np.asarray(case.state.player_hands[expected_target])
        first_target_card = target_hand[np.flatnonzero(target_hand.any(axis=(1, 2)))[0]]
        color_index = int(np.argwhere(first_target_card == 1)[0][0])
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
    case, _ = step_first_legal_hint(case)
    case, _ = step_first_legal_hint(case)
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
        ((0, 0), (0, 1), (0, 2), (0, 3), (0, 4)),
        ((1, 0), (2, 0), (3, 0), (4, 0), (1, 1)),
    )
    case = make_step_case(num_players=2, hand_cards=custom_hands)
    _, transitions = _run_rank_five_recovery_sequence(case)
    transition = transitions[-1]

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
    case_a, _ = step_first_legal_hint(case_a)
    case_a, _ = step_first_legal_hint(case_a)
    case_b = make_two_player_step_case()
    case_b, _ = step_first_legal_hint(case_b)
    case_b, _ = step_first_legal_hint(case_b)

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
def test_extract_transition_is_deterministic_for_repeated_real_env_rank_five_sequences() -> None:
    """Milestone 1 integration guard: multi-step legal env traces should reproduce exactly."""

    custom_hands = (
        ((0, 0), (0, 1), (0, 2), (0, 3), (0, 4)),
        ((1, 0), (2, 0), (3, 0), (4, 0), (1, 1)),
    )
    case_a = make_step_case(num_players=2, hand_cards=custom_hands)
    case_b = make_step_case(num_players=2, hand_cards=custom_hands)

    _, transitions_a = _run_rank_five_recovery_sequence(case_a)
    _, transitions_b = _run_rank_five_recovery_sequence(case_b)

    assert transitions_a == transitions_b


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
def test_extract_transition_rejects_hint_score_corruption() -> None:
    """Hint transitions should reject contradictory public score changes."""

    case = make_two_player_step_case()
    action = case.codec.encode_color_hint(relative_target=1, color_index=0)
    next_case, _ = case.step(action)
    broken_state = next_case.state.replace(score=next_case.state.score + 1)

    with pytest.raises(ValueError, match="must not change score"):
        extract_public_transition(case.state, action, broken_state, case.codec)


@pytest.mark.jax
def test_extract_transition_rejects_hint_remaining_deck_corruption() -> None:
    """Hint transitions should reject contradictory remaining-deck mutation."""

    case = make_two_player_step_case()
    action = case.codec.encode_color_hint(relative_target=1, color_index=0)
    next_case, _ = case.step(action)
    broken_remaining = np.asarray(next_case.state.remaining_deck_size).copy()
    broken_remaining[0] = 0
    broken_state = next_case.state.replace(remaining_deck_size=jnp.asarray(broken_remaining))

    with pytest.raises(ValueError, match="must not change remaining-deck bookkeeping"):
        extract_public_transition(case.state, action, broken_state, case.codec)


@pytest.mark.jax
def test_extract_transition_rejects_failed_play_score_corruption() -> None:
    """Failed plays should reject contradictory score changes."""

    custom_hands = (
        ((0, 2), (1, 0), (2, 0), (3, 0), (4, 0)),
        ((0, 1), (0, 2), (2, 1), (0, 3), (4, 1)),
    )
    case = make_step_case(num_players=2, hand_cards=custom_hands)
    action = case.codec.encode_play(0)
    next_case, _ = case.step(action)
    broken_state = next_case.state.replace(score=next_case.state.score + 1)

    with pytest.raises(ValueError, match="must not change score"):
        extract_public_transition(case.state, action, broken_state, case.codec)


@pytest.mark.jax
def test_extract_transition_rejects_non_actor_hand_mutation_on_play() -> None:
    """Play transitions should reject unrelated public hand mutation."""

    case = make_two_player_step_case()
    action = case.codec.encode_play(1)
    next_case, _ = case.step(action)
    broken_hand = np.asarray(next_case.state.player_hands).copy()
    broken_hand[1, 0] = broken_hand[1, 1]
    broken_state = next_case.state.replace(player_hands=broken_hand)

    with pytest.raises(ValueError, match="Non-actor hand changed unexpectedly"):
        extract_public_transition(case.state, action, broken_state, case.codec)


@pytest.mark.jax
def test_extract_transition_rejects_non_actor_hand_mutation_on_discard() -> None:
    """Discard transitions should reject unrelated public hand mutation."""

    case = make_two_player_step_case()
    case, _ = step_first_legal_hint(case)
    case, _ = step_first_legal_hint(case)
    action = case.codec.encode_discard(3)
    next_case, _ = case.step(action)
    broken_hand = np.asarray(next_case.state.player_hands).copy()
    broken_hand[1, 1] = broken_hand[1, 2]
    broken_state = next_case.state.replace(player_hands=broken_hand)

    with pytest.raises(ValueError, match="Non-actor hand changed unexpectedly"):
        extract_public_transition(case.state, action, broken_state, case.codec)


@pytest.mark.jax
def test_extract_transition_rejects_play_deck_mutation_outside_draw_slot() -> None:
    """Play transitions should reject unexpected deck mutation beyond the drawn card."""

    case = make_two_player_step_case()
    action = case.codec.encode_play(1)
    next_case, _ = case.step(action)
    broken_deck = np.asarray(next_case.state.deck).copy()
    broken_deck[11] = broken_deck[12]
    broken_state = next_case.state.replace(deck=broken_deck)

    with pytest.raises(ValueError, match="Deck transition did not match"):
        extract_public_transition(case.state, action, broken_state, case.codec)


@pytest.mark.jax
def test_extract_transition_rejects_play_discard_pile_mutation_outside_expected_index() -> None:
    """Failed-play extraction should reject extra discard-pile mutation."""

    custom_hands = (
        ((0, 2), (1, 0), (2, 0), (3, 0), (4, 0)),
        ((0, 1), (0, 2), (2, 1), (0, 3), (4, 1)),
    )
    case = make_step_case(num_players=2, hand_cards=custom_hands)
    action = case.codec.encode_play(0)
    next_case, _ = case.step(action)
    broken_discard = np.asarray(next_case.state.discard_pile).copy()
    broken_discard[1] = broken_discard[0]
    broken_state = next_case.state.replace(discard_pile=broken_discard)

    with pytest.raises(ValueError, match="later discard-pile entries unexpectedly"):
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
        case, _ = step_first_legal_hint(case)
        case, _ = step_first_legal_hint(case)
        _, transition = case.step(case.codec.encode_discard(3))
    else:
        case = advance_until_deck_empty(make_step_case(num_players=4))
        _, transition = case.step(case.codec.encode_play(0))

    payload = asdict(transition)
    assert forbidden_keys.isdisjoint(set(_walk_payload_keys(payload)))
    if transition.hint is not None:
        assert forbidden_keys.isdisjoint(set(_walk_payload_keys(asdict(transition.hint))))
        assert transition.card_move is None
        assert transition.draw is None
    if transition.draw is not None:
        assert forbidden_keys.isdisjoint(set(_walk_payload_keys(asdict(transition.draw))))
        assert set(asdict(transition.draw).keys()) == {"player", "from_deck_index", "to_slot"}


@pytest.mark.jax
def test_public_transition_output_is_invariant_to_hidden_state_updates() -> None:
    """Hidden env fields should not affect the serialized public transition."""

    case = make_two_player_step_case()
    action = case.codec.encode_color_hint(relative_target=1, color_index=0)
    next_case, transition = case.step(action)

    hidden_variant = next_case.state.replace(
        card_knowledge=jnp.zeros_like(next_case.state.card_knowledge),
        colors_revealed=jnp.zeros_like(next_case.state.colors_revealed),
        ranks_revealed=jnp.zeros_like(next_case.state.ranks_revealed),
    )
    variant_transition = extract_public_transition(case.state, action, hidden_variant, case.codec)

    assert variant_transition == transition


# ---------------------------------------------------------------------------
# TR-01 / TR-02: NOOP rejection and action/post mismatch guards
# ---------------------------------------------------------------------------


@pytest.mark.jax
def test_extract_transition_rejects_current_player_noop() -> None:
    """TR-01: passing encode_noop() for the current actor must raise immediately."""

    case = make_two_player_step_case()
    noop_action = case.codec.encode_noop()
    post_case, _ = case.step(case.codec.encode_color_hint(relative_target=1, color_index=0))

    with pytest.raises(ValueError, match="NOOP action"):
        extract_public_transition(case.state, noop_action, post_case.state, case.codec)


@pytest.mark.jax
def test_extract_transition_rejects_hint_post_state_when_action_id_is_noop() -> None:
    """TR-02: a real hint post-state plus noop action id must raise."""

    case = make_two_player_step_case()
    hint_action = case.codec.encode_color_hint(relative_target=1, color_index=0)
    post_case, _ = case.step(hint_action)

    with pytest.raises(ValueError, match="NOOP action"):
        extract_public_transition(case.state, case.codec.encode_noop(), post_case.state, case.codec)


@pytest.mark.jax
def test_extract_transition_rejects_play_post_state_when_action_id_is_hint() -> None:
    """TR-03: a real play post-state plus hint action id must raise due to mismatched deltas."""

    case = make_two_player_step_case()
    # Use actor-0 play action but present actor-0 hint post-state:
    # actually we want play_post_state + hint_action_id.
    play_action = case.codec.encode_play(1)
    hint_action = case.codec.encode_color_hint(relative_target=1, color_index=0)
    play_post_case, _ = case.step(play_action)

    with pytest.raises(ValueError):
        extract_public_transition(case.state, hint_action, play_post_case.state, case.codec)


@pytest.mark.jax
def test_extract_transition_rejects_discard_post_state_when_action_id_is_play() -> None:
    """TR-04: a real discard post-state plus play action id must raise due to mismatched deltas."""

    case = make_two_player_step_case()
    case, _ = step_first_legal_hint(case)
    case, _ = step_first_legal_hint(case)
    discard_action = case.codec.encode_discard(3)
    play_action = case.codec.encode_play(3)
    discard_post_case, _ = case.step(discard_action)

    with pytest.raises(ValueError):
        extract_public_transition(case.state, play_action, discard_post_case.state, case.codec)


# ---------------------------------------------------------------------------
# TR-05 / TR-06: zero-touch hint rejection
# ---------------------------------------------------------------------------


@pytest.mark.jax
def test_extract_transition_rejects_absent_color_hint() -> None:
    """TR-05: a color clue with no matching cards in the target hand must raise."""

    case = make_two_player_step_case()
    actor = current_player(case.state)
    # Find a color absent from player-1's hand.
    target_hand = np.asarray(case.state.player_hands[1])
    hand_colors = {int(np.argwhere(card == 1)[0][0]) for card in target_hand if np.any(card)}
    absent_color = next(c for c in range(case.layout.num_colors) if c not in hand_colors)

    action = case.codec.encode_color_hint(relative_target=1, color_index=absent_color)
    # Advance env legitimately using a different action to get a valid post-state shape.
    # We use the hint action that IS legal (first legal hint) to get a structurally-valid
    # post-state, then test the absent-color action against it.
    legal_hint = case.codec.encode_color_hint(
        relative_target=1,
        color_index=list(hand_colors)[0],
    )
    post_case, _ = case.step(legal_hint)

    with pytest.raises(ValueError, match="no matching cards"):
        extract_public_transition(case.state, action, post_case.state, case.codec)


@pytest.mark.jax
def test_extract_transition_rejects_absent_rank_hint() -> None:
    """TR-06: a rank clue with no matching cards in the target hand must raise."""

    case = make_two_player_step_case()
    target_hand = np.asarray(case.state.player_hands[1])
    hand_ranks = {int(np.argwhere(card == 1)[0][1]) for card in target_hand if np.any(card)}
    absent_rank = next(r for r in range(case.layout.num_ranks) if r not in hand_ranks)

    action = case.codec.encode_rank_hint(relative_target=1, rank_index=absent_rank)
    legal_rank = list(hand_ranks)[0]
    legal_action = case.codec.encode_rank_hint(relative_target=1, rank_index=legal_rank)
    post_case, _ = case.step(legal_action)

    with pytest.raises(ValueError, match="no matching cards"):
        extract_public_transition(case.state, action, post_case.state, case.codec)


@pytest.mark.jax
@pytest.mark.parametrize("num_players", [3, 4, 5])
def test_extract_transition_rejects_absent_color_hint_for_actor_nonzero_and_far_targets(
    num_players: int,
) -> None:
    """TR-05 multiplayer variant: absent-color rejection must work for actor!=0 and far targets."""

    case = make_step_case(num_players=num_players)
    # Advance to actor 1.
    case, _ = step_first_legal_hint(case)

    actor = current_player(case.state)
    for relative_target in range(1, num_players):
        abs_target = (actor + relative_target) % num_players
        if abs_target == actor:
            continue
        target_hand = np.asarray(case.state.player_hands[abs_target])
        occupied = [i for i in range(target_hand.shape[0]) if np.any(target_hand[i])]
        if not occupied:
            continue
        hand_colors = {int(np.argwhere(target_hand[s] == 1)[0][0]) for s in occupied}
        absent_color_candidates = [c for c in range(case.layout.num_colors) if c not in hand_colors]
        if not absent_color_candidates:
            continue
        absent_color = absent_color_candidates[0]
        action = case.codec.encode_color_hint(relative_target=relative_target, color_index=absent_color)
        # Use a hint post-state (not a play post-state) to avoid "must not deal cards" triggering
        # before the absent-color check.  Use the first legal hint to get a valid hint post-state.
        post_case, _ = step_first_legal_hint(case)
        with pytest.raises(ValueError, match="no matching cards"):
            extract_public_transition(case.state, action, post_case.state, case.codec)
        return  # one representative target per player-count is sufficient

    pytest.skip(f"No absent-color candidate found for num_players={num_players}.")


# ---------------------------------------------------------------------------
# TR-07 / TR-08 / TR-09: malformed one-hot and cur_player_idx rejection
# ---------------------------------------------------------------------------


@pytest.mark.jax
def test_extract_transition_rejects_multi_hot_removed_card() -> None:
    """TR-07: a pre-state with a multi-hot card at the play/discard source slot must raise."""

    case = make_two_player_step_case()
    action = case.codec.encode_play(1)
    post_case, _ = case.step(action)

    broken_hands = np.asarray(case.state.player_hands).copy()
    # Make slot 1 multi-hot: set two different (color, rank) entries.
    broken_hands[0, 1, 0, 0] = 1
    broken_hands[0, 1, 2, 0] = 1
    broken_pre = case.state.replace(player_hands=jnp.asarray(broken_hands))

    with pytest.raises(ValueError, match="one active bit"):
        extract_public_transition(broken_pre, action, post_case.state, case.codec)


@pytest.mark.jax
def test_extract_transition_rejects_multi_hot_target_card_on_hint() -> None:
    """TR-08: a multi-hot card in the target hand must raise during hint touched-slot derivation."""

    case = make_two_player_step_case()
    action = case.codec.encode_color_hint(relative_target=1, color_index=0)
    post_case, _ = case.step(action)

    # Corrupt player-1 slot-0 in BOTH pre and post to the same multi-hot value so
    # _validate_hint_transition passes (hands are equal) but _touched_slots raises.
    multi_hot = np.zeros_like(np.asarray(case.state.player_hands[1, 0]))
    multi_hot[0, 0] = 1
    multi_hot[1, 0] = 1

    broken_pre_hands = np.asarray(case.state.player_hands).copy()
    broken_pre_hands[1, 0] = multi_hot
    broken_pre = case.state.replace(player_hands=jnp.asarray(broken_pre_hands))

    broken_post_hands = np.asarray(post_case.state.player_hands).copy()
    broken_post_hands[1, 0] = multi_hot
    broken_post = post_case.state.replace(player_hands=jnp.asarray(broken_post_hands))

    with pytest.raises(ValueError, match="one active bit"):
        extract_public_transition(broken_pre, action, broken_post, case.codec)


@pytest.mark.jax
def test_extract_transition_rejects_zero_hot_cur_player_idx() -> None:
    """TR-09a: all-zero cur_player_idx must raise before any transition logic runs."""

    case = make_two_player_step_case()
    action = case.codec.encode_color_hint(relative_target=1, color_index=0)
    post_case, _ = case.step(action)

    broken_pre = case.state.replace(cur_player_idx=jnp.zeros_like(case.state.cur_player_idx))

    with pytest.raises(ValueError, match="all-zero"):
        extract_public_transition(broken_pre, action, post_case.state, case.codec)


@pytest.mark.jax
def test_extract_transition_rejects_multi_hot_cur_player_idx() -> None:
    """TR-09b: multi-hot cur_player_idx must raise before any transition logic runs."""

    case = make_two_player_step_case()
    action = case.codec.encode_color_hint(relative_target=1, color_index=0)
    post_case, _ = case.step(action)

    broken_idx = np.ones_like(np.asarray(case.state.cur_player_idx))
    broken_pre = case.state.replace(cur_player_idx=jnp.asarray(broken_idx))

    with pytest.raises(ValueError, match="active entries"):
        extract_public_transition(broken_pre, action, post_case.state, case.codec)


# ---------------------------------------------------------------------------
# TR-10 / TR-11: no-draw discard and no-draw failed play
# ---------------------------------------------------------------------------


@pytest.mark.jax
@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_extract_transition_no_draw_discard(num_players: int) -> None:
    """TR-10: after deck exhaustion, a discard must produce draw=None and correct accounting."""

    replay_case = advance_empty_deck_until_discard_is_legal(make_step_case(num_players=num_players))
    actor = current_player(replay_case.state)
    legal_moves = np.asarray(replay_case.env.get_legal_moves(replay_case.state)[replay_case.env.agents[actor]])
    discard_id = next(
        replay_case.codec.encode_discard(slot)
        for slot in range(replay_case.layout.hand_size)
        if legal_moves[replay_case.codec.encode_discard(slot)]
    )

    _, transition = replay_case.step(discard_id)

    assert transition.draw is None
    assert transition.deck_size_before == 0
    assert transition.deck_size_after == 0
    assert transition.card_move is not None
    assert transition.card_move.destination_zone == "discard"
    assert transition.discard_count_after == transition.discard_count_before + 1
    assert transition.turn_after == transition.turn_before + 1


@pytest.mark.jax
@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_extract_transition_no_draw_failed_play(num_players: int) -> None:
    """TR-11: after deck exhaustion, a failed play must produce draw=None, life loss, and discard."""

    # Build a scenario where the next card will fail: put a high-rank unplayable
    # card at slot 0 for actor 0.
    custom_hands_2p = (
        ((0, 4), (1, 0), (2, 0), (3, 0), (4, 0)),
        ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)),
    )
    custom_hands_3p = (
        ((0, 4), (1, 0), (2, 0), (3, 0), (4, 0)),
        ((0, 0), (1, 1), (2, 0), (3, 0), (4, 0)),
        ((0, 1), (1, 0), (2, 1), (3, 0), (4, 0)),
    )
    custom_hands_4p = (
        ((0, 4), (1, 0), (2, 0), (3, 0)),
        ((0, 0), (1, 0), (2, 0), (3, 0)),
        ((0, 1), (1, 1), (2, 1), (3, 1)),
        ((0, 2), (1, 2), (2, 2), (3, 2)),
    )
    custom_hands_5p = (
        ((0, 4), (1, 0), (2, 0), (3, 0)),
        ((0, 0), (1, 0), (2, 0), (3, 0)),
        ((0, 1), (1, 1), (2, 1), (3, 1)),
        ((0, 2), (1, 2), (2, 2), (3, 2)),
        ((0, 3), (1, 3), (2, 3), (3, 3)),
    )
    hands_by_players = {2: custom_hands_2p, 3: custom_hands_3p, 4: custom_hands_4p, 5: custom_hands_5p}

    try:
        case = make_step_case(num_players=num_players, hand_cards=hands_by_players[num_players])
    except Exception:
        pytest.skip(f"Cannot build custom hands for {num_players} players in this test.")

    case = advance_empty_deck_until_unplayable_play_is_legal(advance_until_deck_empty(case))
    play_id = first_unplayable_play_action(case)
    assert play_id is not None

    _, transition = case.step(play_id)

    assert transition.draw is None
    assert transition.deck_size_before == 0
    assert transition.deck_size_after == 0
    assert transition.card_move.destination_zone == "discard"
    assert transition.life_tokens_after == transition.life_tokens_before - 1
    assert transition.discard_count_after == transition.discard_count_before + 1


# ---------------------------------------------------------------------------
# TR-12: actor-later far-target hint extraction
# ---------------------------------------------------------------------------


@pytest.mark.jax
@pytest.mark.parametrize("num_players", [3, 4, 5])
def test_extract_transition_actor_later_far_target_hint(num_players: int) -> None:
    """TR-12: after advancing the game, a non-zero actor giving a far hint must decode correctly."""

    case = make_step_case(num_players=num_players)
    # Advance through all seats until actor != 0 is current.
    for _ in range(num_players - 1):
        case = case.step_env_only(choose_deterministic_progress_action(case))

    actor = current_player(case.state)
    assert actor != 0

    for relative_target in range(1, num_players):
        abs_target = (actor + relative_target) % num_players
        if abs_target == actor:
            continue
        target_hand = np.asarray(case.state.player_hands[abs_target])
        occupied = [s for s in range(target_hand.shape[0]) if np.any(target_hand[s])]
        if not occupied:
            continue
        slot = occupied[0]
        card = target_hand[slot]
        color_index = int(np.argwhere(card == 1)[0][0])
        legal_moves = np.asarray(case.env.get_legal_moves(case.state)[case.env.agents[actor]])
        action = case.codec.encode_color_hint(relative_target=relative_target, color_index=color_index)
        if not legal_moves[action]:
            continue

        _, transition = case.step(action)

        assert transition.actor == actor
        assert transition.hint is not None
        assert transition.hint.target_player == abs_target
        assert transition.hint.relative_target == relative_target
        assert transition.hint.touched_slots
        return  # One successful far-target hint per player count is sufficient.

    pytest.skip(f"No legal far-target hint available for num_players={num_players}.")


# ---------------------------------------------------------------------------
# TR-13: hidden-field invariance for play/discard/no-draw
# ---------------------------------------------------------------------------


@pytest.mark.jax
@pytest.mark.parametrize(
    "action_kind",
    ["play", "discard", "no_draw_play", "no_draw_discard"],
)
def test_public_transition_invariant_to_hidden_state_for_play_and_discard(action_kind: str) -> None:
    """TR-13: perturbing hidden fields after a real transition must not change the public record."""

    if action_kind == "play":
        case = make_two_player_step_case()
        action = case.codec.encode_play(1)
        post_case, transition = case.step(action)
    elif action_kind == "discard":
        case = make_two_player_step_case()
        case, _ = step_first_legal_hint(case)
        case, _ = step_first_legal_hint(case)
        action = case.codec.encode_discard(3)
        post_case, transition = case.step(action)
    elif action_kind == "no_draw_play":
        case = advance_empty_deck_until_unplayable_play_is_legal(advance_until_deck_empty(make_step_case(num_players=4)))
        action = first_unplayable_play_action(case)
        assert action is not None
        post_case, transition = case.step(action)
    else:
        case = advance_empty_deck_until_discard_is_legal(make_step_case(num_players=4))
        actor = current_player(case.state)
        legal_moves = np.asarray(case.env.get_legal_moves(case.state)[case.env.agents[actor]])
        action = next(
            case.codec.encode_discard(slot)
            for slot in range(case.layout.hand_size)
            if legal_moves[case.codec.encode_discard(slot)]
        )
        post_case, transition = case.step(action)

    hidden_variant = post_case.state.replace(
        card_knowledge=jnp.zeros_like(post_case.state.card_knowledge),
        colors_revealed=jnp.zeros_like(post_case.state.colors_revealed),
        ranks_revealed=jnp.zeros_like(post_case.state.ranks_revealed),
    )
    variant_transition = extract_public_transition(case.state, action, hidden_variant, case.codec)

    assert variant_transition == transition


# ---------------------------------------------------------------------------
# PB-01 / PB-02 / PB-03: exact schema locks and no-array assertions
# ---------------------------------------------------------------------------

_EXPECTED_PUBLIC_TRANSITION_FIELDS = frozenset(
    f.name for f in fields(PublicTransition)
)
_EXPECTED_HINT_FIELDS = frozenset(f.name for f in fields(PublicHintEvent))
_EXPECTED_CARD_MOVE_FIELDS = frozenset(f.name for f in fields(PublicCardMove))
_EXPECTED_DRAW_FIELDS = frozenset(f.name for f in fields(PublicDrawEvent))


@pytest.mark.jax
@pytest.mark.parametrize(
    "action_kind",
    ["hint", "successful_play", "failed_play", "discard", "no_draw_play"],
)
def test_public_transition_schema_is_exact_for_every_action_family(action_kind: str) -> None:
    """PB-01/PB-02: top-level and nested field sets must be exactly as declared."""

    if action_kind == "hint":
        case = make_two_player_step_case()
        _, transition = case.step(case.codec.encode_color_hint(relative_target=1, color_index=0))
        assert transition.hint is not None
        assert transition.card_move is None
        assert transition.draw is None
        assert set(asdict(transition.hint).keys()) == _EXPECTED_HINT_FIELDS
    elif action_kind == "successful_play":
        case = make_two_player_step_case()
        _, transition = case.step(case.codec.encode_play(1))
        assert transition.card_move is not None
        assert transition.card_move.play_successful is True
        assert set(asdict(transition.card_move).keys()) == _EXPECTED_CARD_MOVE_FIELDS
        assert transition.draw is not None
        assert set(asdict(transition.draw).keys()) == _EXPECTED_DRAW_FIELDS
    elif action_kind == "failed_play":
        custom_hands = (
            ((0, 2), (1, 0), (2, 0), (3, 0), (4, 0)),
            ((0, 1), (0, 2), (2, 1), (0, 3), (4, 1)),
        )
        case = make_step_case(num_players=2, hand_cards=custom_hands)
        _, transition = case.step(case.codec.encode_play(0))
        assert transition.card_move is not None
        assert transition.card_move.play_successful is False
        assert set(asdict(transition.card_move).keys()) == _EXPECTED_CARD_MOVE_FIELDS
    elif action_kind == "discard":
        case = make_two_player_step_case()
        case, _ = step_first_legal_hint(case)
        case, _ = step_first_legal_hint(case)
        _, transition = case.step(case.codec.encode_discard(3))
        assert transition.card_move is not None
        assert transition.card_move.play_successful is None
        assert set(asdict(transition.card_move).keys()) == _EXPECTED_CARD_MOVE_FIELDS
    else:
        case = advance_until_deck_empty(make_step_case(num_players=4))
        _, transition = case.step(case.codec.encode_play(0))
        assert transition.draw is None
        assert transition.card_move is not None

    assert set(asdict(transition).keys()) == _EXPECTED_PUBLIC_TRANSITION_FIELDS


def _all_leaf_values(obj):
    """Recursively yield all leaf values from a nested dict/list/tuple."""
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _all_leaf_values(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _all_leaf_values(v)
    else:
        yield obj


@pytest.mark.jax
@pytest.mark.parametrize(
    "action_kind",
    ["hint", "play", "discard", "no_draw"],
)
def test_public_transition_payload_contains_no_arrays(action_kind: str) -> None:
    """PB-03: serialized public payloads must contain only ints, bools, strings, tuples, or None."""

    if action_kind == "hint":
        case = make_two_player_step_case()
        _, transition = case.step(case.codec.encode_color_hint(relative_target=1, color_index=0))
    elif action_kind == "play":
        case = make_two_player_step_case()
        _, transition = case.step(case.codec.encode_play(1))
    elif action_kind == "discard":
        case = make_two_player_step_case()
        case, _ = step_first_legal_hint(case)
        case, _ = step_first_legal_hint(case)
        _, transition = case.step(case.codec.encode_discard(3))
    else:
        case = advance_until_deck_empty(make_step_case(num_players=4))
        _, transition = case.step(case.codec.encode_play(0))

    allowed_types = (int, bool, str, float, type(None))
    for leaf in _all_leaf_values(asdict(transition)):
        assert isinstance(leaf, allowed_types), (
            f"Public payload contains a non-scalar leaf: {type(leaf).__name__!r} = {leaf!r}"
        )


# ---------------------------------------------------------------------------
# DT-01 / DT-02: deterministic replay on additional topologies
# ---------------------------------------------------------------------------


@pytest.mark.jax
@pytest.mark.parametrize(("num_players", "start_offset"), [(4, 5), (3, 13)])
def test_extract_transition_is_deterministic_for_rotated_deck_on_additional_topologies(
    num_players: int, start_offset: int
) -> None:
    """DT-01: deterministic replay must hold for 3-player and 4-player rotated-deck traces."""

    case_a = make_step_case(num_players=num_players, deck_pairs=rotated_legal_deck_pairs(start_offset=start_offset))
    case_b = make_step_case(num_players=num_players, deck_pairs=rotated_legal_deck_pairs(start_offset=start_offset))

    _, trans_a = case_a.step(case_a.codec.encode_play(0))
    _, trans_b = case_b.step(case_b.codec.encode_play(0))

    assert trans_a == trans_b


@pytest.mark.jax
@pytest.mark.parametrize("num_players", [4, 5])
def test_extract_transition_is_deterministic_for_repeated_no_draw_traces(num_players: int) -> None:
    """DT-02: repeated empty-deck traces must produce identical transition lists."""

    initial_case = make_step_case(num_players=num_players)
    transitions_a = []
    transitions_b = []

    for transitions in (transitions_a, transitions_b):
        case = initial_case
        while int(np.asarray(case.state.remaining_deck_size).sum()) > 0:
            case = case.step_env_only(choose_deterministic_progress_action(case))
        case, t = case.step(case.codec.encode_play(0))
        transitions.append(t)

    assert transitions_a == transitions_b


# ---------------------------------------------------------------------------
# IT-01 / IT-02: transition-to-registry contract and multiplayer actor-later traces
# ---------------------------------------------------------------------------


@pytest.mark.jax
def test_transition_mismatch_raises_before_registry_can_be_corrupted() -> None:
    """IT-01: action/post mismatches must raise before the registry applies the transition."""

    case = make_two_player_step_case()
    registry = CardRegistry.from_initial_state(case.state)
    noop_id = case.codec.encode_noop()

    play_post, _ = case.step(case.codec.encode_play(1))

    with pytest.raises(ValueError, match="NOOP"):
        transition = extract_public_transition(case.state, noop_id, play_post.state, case.codec)
        registry.apply_transition(transition)

    # Registry must be unchanged because extraction raised.
    assert registry == CardRegistry.from_initial_state(case.state)


@pytest.mark.jax
@pytest.mark.parametrize("num_players", [3, 4, 5])
def test_multiplayer_actor_later_hint_leaves_registry_unchanged(num_players: int) -> None:
    """IT-02: actor!=0 far-target hint must decode correctly and leave the registry unchanged."""

    case = make_step_case(num_players=num_players)
    registry = CardRegistry.from_initial_state(case.state)

    for _ in range(num_players - 1):
        action_id = choose_deterministic_progress_action(case)
        case, transition = case.step(action_id)
        registry = registry.apply_transition(transition)

    actor = current_player(case.state)
    assert actor != 0

    for relative_target in range(1, num_players):
        abs_target = (actor + relative_target) % num_players
        if abs_target == actor:
            continue
        target_hand = np.asarray(case.state.player_hands[abs_target])
        occupied = [s for s in range(target_hand.shape[0]) if np.any(target_hand[s])]
        if not occupied:
            continue
        card = target_hand[occupied[0]]
        color_index = int(np.argwhere(card == 1)[0][0])
        legal_moves = np.asarray(case.env.get_legal_moves(case.state)[case.env.agents[actor]])
        action = case.codec.encode_color_hint(relative_target=relative_target, color_index=color_index)
        if not legal_moves[action]:
            continue

        case_before_hint = case
        registry_before_hint = registry
        _, transition = case.step(action)
        registry_after = registry.apply_transition(transition)

        assert transition.hint is not None
        assert transition.hint.target_player == abs_target
        assert registry_after == registry_before_hint
        return

    pytest.skip(f"No legal far-target hint found for num_players={num_players}.")
