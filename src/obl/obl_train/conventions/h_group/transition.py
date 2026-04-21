"""Typed public transition extraction for Milestone 1."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np

from .action_codec import ActionKind, DecodedAction, HanabiActionCodec


@dataclass(frozen=True)
class PublicCardIdentity:
    """Publicly revealed card identity."""

    color: int
    rank: int


@dataclass(frozen=True)
class PublicHintEvent:
    """Public metadata for a clue action."""

    target_player: int
    relative_target: int
    attribute: Literal["color", "rank"]
    attribute_index: int
    touched_slots: Tuple[int, ...]


@dataclass(frozen=True)
class PublicCardMove:
    """Public metadata for a card that left a hand because of a play or discard.

    ``destination_index`` uses zone-relative indexing:
    - discard moves store the discard-pile insertion index
    - fireworks moves store the completed rank index
    """

    player: int
    source_slot: int
    revealed_card: Optional[PublicCardIdentity]
    destination_zone: Literal["discard", "fireworks"]
    destination_index: Optional[int]
    play_successful: Optional[bool] = None


@dataclass(frozen=True)
class PublicDrawEvent:
    """Public draw metadata without revealing the drawn card identity."""

    player: int
    from_deck_index: int
    to_slot: int


@dataclass(frozen=True)
class PublicTransition:
    """Public, deterministic, non-semantic transition record."""

    actor: int
    action_id: int
    action: DecodedAction
    turn_before: int
    turn_after: int
    next_player: int
    info_tokens_before: int
    info_tokens_after: int
    life_tokens_before: int
    life_tokens_after: int
    score_before: int
    score_after: int
    fireworks_total_before: int
    fireworks_total_after: int
    discard_count_before: int
    discard_count_after: int
    deck_size_before: int
    deck_size_after: int
    hint: Optional[PublicHintEvent] = None
    card_move: Optional[PublicCardMove] = None
    draw: Optional[PublicDrawEvent] = None


def extract_public_transition(pre_state, action_id: int, post_state, codec: Optional[HanabiActionCodec] = None) -> PublicTransition:
    """Build a typed public-event record from raw pre/post environment state."""

    codec = codec or HanabiActionCodec.from_state(pre_state)
    actor = _current_player_index(pre_state)
    decoded = codec.decode(action_id, actor=actor)

    # The current player must always act.  NOOP is only legal for non-acting
    # seats in multi-agent step calls; it must never represent a real transition.
    if decoded.kind == ActionKind.NOOP:
        raise ValueError(
            f"NOOP action id {action_id} is not a valid transition action for the "
            f"current player (actor={actor}).  Pass the real action id actually taken."
        )

    hand_size = int(pre_state.player_hands.shape[1])

    hint_event = None
    card_move = None
    draw_event = None
    discard_count_before = int(pre_state.num_cards_discarded)
    discard_count_after = int(post_state.num_cards_discarded)
    deck_size_before = _remaining_deck_size(pre_state)
    deck_size_after = _remaining_deck_size(post_state)
    fireworks_total_before = int(np.asarray(pre_state.fireworks).sum())
    fireworks_total_after = int(np.asarray(post_state.fireworks).sum())

    _validate_turn_progression(pre_state, post_state)

    if decoded.kind in (ActionKind.DISCARD, ActionKind.PLAY):
        card_move, draw_event = _extract_card_event(pre_state, post_state, decoded, actor, hand_size)

    if decoded.kind in (ActionKind.REVEAL_COLOR, ActionKind.REVEAL_RANK):
        hint_event = _extract_hint_event(pre_state, post_state, decoded)

    return PublicTransition(
        actor=actor,
        action_id=int(action_id),
        action=decoded,
        turn_before=int(pre_state.turn),
        turn_after=int(post_state.turn),
        next_player=_current_player_index(post_state),
        info_tokens_before=int(np.asarray(pre_state.info_tokens).sum()),
        info_tokens_after=int(np.asarray(post_state.info_tokens).sum()),
        life_tokens_before=int(np.asarray(pre_state.life_tokens).sum()),
        life_tokens_after=int(np.asarray(post_state.life_tokens).sum()),
        score_before=int(pre_state.score),
        score_after=int(post_state.score),
        fireworks_total_before=fireworks_total_before,
        fireworks_total_after=fireworks_total_after,
        discard_count_before=discard_count_before,
        discard_count_after=discard_count_after,
        deck_size_before=deck_size_before,
        deck_size_after=deck_size_after,
        hint=hint_event,
        card_move=card_move,
        draw=draw_event,
    )


def _validate_cur_player_idx(state) -> None:
    """Reject zero-hot and multi-hot cur_player_idx vectors."""
    cur = np.asarray(state.cur_player_idx)
    active = int(np.sum(cur != 0))
    if active == 0:
        raise ValueError("cur_player_idx is all-zero: no active player.")
    if active > 1:
        raise ValueError(f"cur_player_idx has {active} active entries: expected exactly one.")


def _current_player_index(state) -> int:
    """Return the unique active player index from the environment state."""

    _validate_cur_player_idx(state)
    return int(np.flatnonzero(np.asarray(state.cur_player_idx))[0])


def _validate_one_hot_card(card: np.ndarray, context: str = "card") -> None:
    """Reject non-empty public cards that are not exactly one-hot."""
    if not np.any(card):
        return  # Empty slot is allowed for callers that check separately.
    active_bits = int(np.sum(card != 0))
    if active_bits != 1:
        raise ValueError(
            f"Malformed public {context}: expected exactly one active bit, "
            f"got {active_bits}. Cards in the public state must be one-hot."
        )


def _card_identity_from_one_hot(card: np.ndarray) -> Optional[PublicCardIdentity]:
    """Decode a one-hot card tensor into a public ``(color, rank)`` identity."""

    if not np.any(card):
        return None
    _validate_one_hot_card(card, context="card identity")
    color, rank = np.argwhere(card == 1)[0]
    return PublicCardIdentity(color=int(color), rank=int(rank))


def _remaining_deck_size(state) -> int:
    """Return the public remaining-deck size using whichever state field exists."""

    if hasattr(state, "remaining_deck_size"):
        return int(np.asarray(state.remaining_deck_size).sum())
    return int(np.asarray(state.deck).any(axis=(1, 2)).sum())


def _require_slot(decoded: DecodedAction) -> int:
    """Return the required hand slot from a play/discard action."""

    if decoded.slot is None:
        raise ValueError("Expected a slot-bearing action.")
    return int(decoded.slot)


def _touched_slots(target_hand: np.ndarray, decoded: DecodedAction) -> Tuple[int, ...]:
    """Return target-hand slots that match the decoded clue attribute."""

    touched = []
    for slot, card in enumerate(target_hand):
        if not np.any(card):
            continue
        _validate_one_hot_card(card, context=f"target-hand card at slot {slot}")
        if decoded.kind == ActionKind.REVEAL_COLOR:
            card_color = int(np.argmax(card.sum(axis=1)))
            if card_color == decoded.hint_index:
                touched.append(slot)
        else:
            card_rank = int(np.argmax(card.sum(axis=0)))
            if card_rank == decoded.hint_index:
                touched.append(slot)
    return tuple(touched)


def _extract_card_event(pre_state, post_state, decoded: DecodedAction, actor: int, hand_size: int) -> tuple[PublicCardMove, Optional[PublicDrawEvent]]:
    """Extract the public play/discard event plus the optional draw event.

    This helper enforces the Milestone 1 hand-geometry contract: the acting
    player's hand must compact left after removing ``source_slot``, and any draw
    must append exactly one replacement card at the right edge.
    """

    source_slot = _require_slot(decoded)
    _validate_non_actor_hands_unchanged(pre_state, post_state, actor)
    pre_hand = np.asarray(pre_state.player_hands[actor])
    post_hand = np.asarray(post_state.player_hands[actor])
    removed_card = np.asarray(pre_hand[source_slot])
    if not np.any(removed_card):
        raise ValueError(f"Expected a real card in player {actor} slot {source_slot}.")
    revealed_removed_card = _card_identity_from_one_hot(removed_card)
    if revealed_removed_card is None:
        raise ValueError("Removed card identity could not be decoded.")

    draw_event = _extract_draw_event(pre_state, post_state, actor, hand_size)
    expected_draw_card = _expected_draw_card(pre_state, draw_event, removed_card.shape)
    # Hand compaction is part of the public transition contract. The extractor
    # rejects any post-step geometry that does not match "remove slot, shift
    # survivors left, append drawn card or empty padding on the right".
    expected_post_hand = np.append(
        np.delete(pre_hand, source_slot, axis=0),
        expected_draw_card[np.newaxis, :, :],
        axis=0,
    )
    if not np.array_equal(post_hand, expected_post_hand):
        raise ValueError(
            "Post-step hand does not match the expected compaction and draw geometry "
            f"for actor={actor}, slot={source_slot}."
        )
    _validate_deck_transition(pre_state, post_state, draw_event)

    if decoded.kind == ActionKind.DISCARD:
        _validate_discard_transition(pre_state, post_state, actor, removed_card)
        return (
            PublicCardMove(
                player=actor,
                source_slot=source_slot,
                revealed_card=revealed_removed_card,
                destination_zone="discard",
                destination_index=int(pre_state.num_cards_discarded),
                play_successful=None,
            ),
            draw_event,
        )

    card_move = _extract_play_move(pre_state, post_state, actor, source_slot, removed_card, revealed_removed_card)
    return card_move, draw_event


def _extract_draw_event(pre_state, post_state, actor: int, hand_size: int) -> Optional[PublicDrawEvent]:
    """Extract the public draw event implied by dealt-card counters."""

    num_cards_dealt_before = int(pre_state.num_cards_dealt)
    num_cards_dealt_after = int(post_state.num_cards_dealt)
    if num_cards_dealt_after == num_cards_dealt_before:
        return None
    if num_cards_dealt_after != num_cards_dealt_before + 1:
        raise ValueError(
            "Expected num_cards_dealt to stay constant or increase by exactly one, "
            f"got {num_cards_dealt_before} -> {num_cards_dealt_after}."
        )
    return PublicDrawEvent(player=actor, from_deck_index=num_cards_dealt_before, to_slot=hand_size - 1)


def _validate_non_actor_hands_unchanged(pre_state, post_state, actor: int) -> None:
    """Reject public hand mutation outside the acting player's row."""

    pre_hands = np.asarray(pre_state.player_hands)
    post_hands = np.asarray(post_state.player_hands)
    for player in range(pre_hands.shape[0]):
        if player == actor:
            continue
        if not np.array_equal(post_hands[player], pre_hands[player]):
            raise ValueError(f"Non-actor hand changed unexpectedly for player {player}.")


def _expected_draw_card(pre_state, draw_event: Optional[PublicDrawEvent], card_shape: tuple[int, ...]) -> np.ndarray:
    """Return the drawn card tensor or empty padding for no-draw transitions."""

    if draw_event is None:
        return np.zeros(card_shape, dtype=np.asarray(pre_state.player_hands).dtype)
    draw_index = draw_event.from_deck_index
    deck = np.asarray(pre_state.deck)
    if draw_index < 0 or draw_index >= deck.shape[0]:
        raise ValueError(f"Draw index out of range: {draw_index}")
    drawn_card = np.asarray(deck[draw_index])
    if not np.any(drawn_card):
        raise ValueError(f"Expected a non-empty drawn card at deck index {draw_index}.")
    _validate_one_hot_card(drawn_card, context=f"drawn card at deck index {draw_index}")
    return drawn_card


def _validate_deck_transition(pre_state, post_state, draw_event: Optional[PublicDrawEvent]) -> None:
    """Reject deck mutation outside the expected draw behavior."""

    pre_deck = np.asarray(pre_state.deck)
    post_deck = np.asarray(post_state.deck)
    expected_deck = np.array(pre_deck, copy=True)
    if draw_event is not None:
        expected_deck[draw_event.from_deck_index] = np.zeros_like(expected_deck[draw_event.from_deck_index])
    if not np.array_equal(post_deck, expected_deck):
        raise ValueError("Deck transition did not match the expected public draw footprint.")

    pre_remaining = np.asarray(pre_state.remaining_deck_size)
    post_remaining = np.asarray(post_state.remaining_deck_size)
    expected_remaining = np.array(pre_remaining, copy=True)
    if draw_event is not None:
        expected_remaining[-(draw_event.from_deck_index + 1)] = 0
    if not np.array_equal(post_remaining, expected_remaining):
        raise ValueError("Remaining-deck bookkeeping did not match the expected public draw footprint.")


def _extract_play_move(
    pre_state,
    post_state,
    actor: int,
    source_slot: int,
    removed_card: np.ndarray,
    revealed_removed_card: PublicCardIdentity,
) -> PublicCardMove:
    """Extract the public destination metadata for one play action.

    A play is public in exactly two ways: either the card advances fireworks by
    one rank in its color, or it enters the discard pile as a failed play.
    """

    pre_fireworks = np.asarray(pre_state.fireworks)
    post_fireworks = np.asarray(post_state.fireworks)
    firework_delta = post_fireworks - pre_fireworks
    discard_count_before = int(pre_state.num_cards_discarded)
    discard_count_after = int(post_state.num_cards_discarded)

    expected_firework_delta = np.zeros_like(pre_fireworks)
    expected_firework_delta[revealed_removed_card.color, revealed_removed_card.rank] = 1

    if np.array_equal(firework_delta, expected_firework_delta):
        _validate_successful_play(pre_state, post_state, removed_card, revealed_removed_card)
        return PublicCardMove(
            player=actor,
            source_slot=source_slot,
            revealed_card=revealed_removed_card,
            destination_zone="fireworks",
            destination_index=revealed_removed_card.rank,
            play_successful=True,
        )

    if discard_count_after == discard_count_before + 1:
        _validate_failed_play(pre_state, post_state, removed_card)
        return PublicCardMove(
            player=actor,
            source_slot=source_slot,
            revealed_card=revealed_removed_card,
            destination_zone="discard",
            destination_index=discard_count_before,
            play_successful=False,
        )

    raise ValueError("Play transition did not produce a valid fireworks update or discard update.")


def _extract_hint_event(pre_state, post_state, decoded: DecodedAction) -> PublicHintEvent:
    """Extract the public clue payload after validating the post-state delta."""

    target_player = decoded.target_player
    if target_player is None:
        raise ValueError("Hint decoding requires an absolute target player.")
    _validate_hint_transition(pre_state, post_state)
    target_hand = np.asarray(pre_state.player_hands[target_player])
    touched_slots = _touched_slots(target_hand, decoded)
    if not touched_slots:
        attribute_label = "color" if decoded.kind == ActionKind.REVEAL_COLOR else "rank"
        raise ValueError(
            f"Hint action decoded to {attribute_label} index {decoded.hint_index} for "
            f"target player {target_player}, but that player's hand contains no matching "
            f"cards.  This clue is illegal and cannot enter the public event stream."
        )
    attribute: Literal["color", "rank"] = "color" if decoded.kind == ActionKind.REVEAL_COLOR else "rank"
    return PublicHintEvent(
        target_player=target_player,
        relative_target=int(decoded.relative_target),
        attribute=attribute,
        attribute_index=int(decoded.hint_index),
        touched_slots=touched_slots,
    )


def _validate_turn_progression(pre_state, post_state) -> None:
    """Reject post states that do not advance turn count and actor correctly."""

    if int(post_state.turn) != int(pre_state.turn) + 1:
        raise ValueError(f"Turn did not advance by one: {int(pre_state.turn)} -> {int(post_state.turn)}")
    expected_next_player = (_current_player_index(pre_state) + 1) % int(pre_state.player_hands.shape[0])
    actual_next_player = _current_player_index(post_state)
    if actual_next_player != expected_next_player:
        raise ValueError(f"Unexpected next player: expected {expected_next_player}, got {actual_next_player}")


def _validate_hint_transition(pre_state, post_state) -> None:
    """Reject non-public side effects on a clue transition."""

    if int(post_state.num_cards_dealt) != int(pre_state.num_cards_dealt):
        raise ValueError("Hint transitions must not deal cards.")
    if int(post_state.num_cards_discarded) != int(pre_state.num_cards_discarded):
        raise ValueError("Hint transitions must not change the discard pile count.")
    if not np.array_equal(np.asarray(post_state.player_hands), np.asarray(pre_state.player_hands)):
        raise ValueError("Hint transitions must not mutate any player's hand.")
    if not np.array_equal(np.asarray(post_state.discard_pile), np.asarray(pre_state.discard_pile)):
        raise ValueError("Hint transitions must not change the discard pile.")
    if not np.array_equal(np.asarray(post_state.deck), np.asarray(pre_state.deck)):
        raise ValueError("Hint transitions must not change the deck.")
    if not np.array_equal(np.asarray(post_state.remaining_deck_size), np.asarray(pre_state.remaining_deck_size)):
        raise ValueError("Hint transitions must not change remaining-deck bookkeeping.")
    if not np.array_equal(np.asarray(post_state.fireworks), np.asarray(pre_state.fireworks)):
        raise ValueError("Hint transitions must not change fireworks.")
    if int(np.asarray(post_state.life_tokens).sum()) != int(np.asarray(pre_state.life_tokens).sum()):
        raise ValueError("Hint transitions must not change life tokens.")
    if int(post_state.score) != int(pre_state.score):
        raise ValueError("Hint transitions must not change score.")
    expected_info_tokens = int(np.asarray(pre_state.info_tokens).sum()) - 1
    if int(np.asarray(post_state.info_tokens).sum()) != expected_info_tokens:
        raise ValueError("Hint transition info-token delta did not match the public hint action.")


def _validate_discard_transition(pre_state, post_state, actor: int, removed_card: np.ndarray) -> None:
    """Reject discard transitions that violate public Hanabi bookkeeping."""

    if not np.array_equal(np.asarray(post_state.fireworks), np.asarray(pre_state.fireworks)):
        raise ValueError("Discard transitions must not change fireworks.")
    expected_discard_index = int(pre_state.num_cards_discarded)
    if not np.array_equal(np.asarray(post_state.discard_pile[:expected_discard_index]), np.asarray(pre_state.discard_pile[:expected_discard_index])):
        raise ValueError("Discard transition changed earlier discard-pile entries unexpectedly.")
    if not np.array_equal(
        np.asarray(post_state.discard_pile[expected_discard_index + 1 :]),
        np.asarray(pre_state.discard_pile[expected_discard_index + 1 :]),
    ):
        raise ValueError("Discard transition changed later discard-pile entries unexpectedly.")
    if int(np.asarray(post_state.life_tokens).sum()) != int(np.asarray(pre_state.life_tokens).sum()):
        raise ValueError("Discard transitions must not change life tokens.")
    if int(post_state.num_cards_discarded) != int(pre_state.num_cards_discarded) + 1:
        raise ValueError("Discard transitions must increment the discard pile count by one.")
    if not np.array_equal(np.asarray(post_state.discard_pile[expected_discard_index]), removed_card):
        raise ValueError("Discard transition did not place the removed card into the expected discard slot.")
    expected_info_tokens = min(
        int(np.asarray(pre_state.info_tokens).sum()) + 1,
        int(np.asarray(pre_state.info_tokens).shape[0]),
    )
    if int(np.asarray(post_state.info_tokens).sum()) != expected_info_tokens:
        raise ValueError("Discard transition info-token delta did not match the public discard rule.")
    if int(post_state.score) != int(pre_state.score):
        raise ValueError("Discard transitions must not change score.")


def _validate_successful_play(pre_state, post_state, removed_card: np.ndarray, revealed_removed_card: PublicCardIdentity) -> None:
    """Reject successful-play transitions that violate public score/token rules."""

    if int(post_state.num_cards_discarded) != int(pre_state.num_cards_discarded):
        raise ValueError("Successful plays must not change the discard pile count.")
    if not np.array_equal(np.asarray(post_state.discard_pile), np.asarray(pre_state.discard_pile)):
        raise ValueError("Successful plays must not change the discard pile.")
    if int(np.asarray(post_state.life_tokens).sum()) != int(np.asarray(pre_state.life_tokens).sum()):
        raise ValueError("Successful plays must not change life tokens.")
    expected_score = int(pre_state.score) + 1
    if int(post_state.score) != expected_score:
        raise ValueError(f"Successful plays must increase score by one, got {int(pre_state.score)} -> {int(post_state.score)}.")

    pre_fireworks = np.asarray(pre_state.fireworks)
    expected_next_rank = int(pre_fireworks[revealed_removed_card.color].sum())
    if revealed_removed_card.rank != expected_next_rank:
        raise ValueError("Successful play did not match the next required public fireworks rank.")
    expected_info_tokens = int(np.asarray(pre_state.info_tokens).sum())
    is_rank_five = revealed_removed_card.rank == pre_fireworks.shape[1] - 1
    if is_rank_five:
        expected_info_tokens = min(expected_info_tokens + 1, int(np.asarray(pre_state.info_tokens).shape[0]))
    if int(np.asarray(post_state.info_tokens).sum()) != expected_info_tokens:
        raise ValueError("Successful play info-token delta did not match the public completion rule.")


def _validate_failed_play(pre_state, post_state, removed_card: np.ndarray) -> None:
    """Reject failed-play transitions that violate public loss/discard rules."""

    if not np.array_equal(np.asarray(post_state.fireworks), np.asarray(pre_state.fireworks)):
        raise ValueError("Failed plays must not change fireworks.")
    if int(post_state.num_cards_discarded) != int(pre_state.num_cards_discarded) + 1:
        raise ValueError("Failed plays must increment the discard pile count by one.")
    expected_discard_index = int(pre_state.num_cards_discarded)
    if not np.array_equal(np.asarray(post_state.discard_pile[expected_discard_index]), removed_card):
        raise ValueError("Failed play did not place the removed card into the expected discard slot.")
    if not np.array_equal(np.asarray(post_state.discard_pile[:expected_discard_index]), np.asarray(pre_state.discard_pile[:expected_discard_index])):
        raise ValueError("Failed play changed earlier discard-pile entries unexpectedly.")
    if not np.array_equal(
        np.asarray(post_state.discard_pile[expected_discard_index + 1 :]),
        np.asarray(pre_state.discard_pile[expected_discard_index + 1 :]),
    ):
        raise ValueError("Failed play changed later discard-pile entries unexpectedly.")
    expected_life_tokens = int(np.asarray(pre_state.life_tokens).sum()) - 1
    if int(np.asarray(post_state.life_tokens).sum()) != expected_life_tokens:
        raise ValueError("Failed plays must lose exactly one life token.")
    expected_info_tokens = int(np.asarray(pre_state.info_tokens).sum())
    if int(np.asarray(post_state.info_tokens).sum()) != expected_info_tokens:
        raise ValueError("Failed plays must not change info tokens.")
    if int(post_state.score) != int(pre_state.score):
        raise ValueError("Failed plays must not change score.")
