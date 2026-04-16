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
    attribute: str
    attribute_index: int
    touched_slots: Tuple[int, ...]


@dataclass(frozen=True)
class PublicCardMove:
    """Public metadata for a card that left a hand because of a play or discard."""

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

    if decoded.kind in (ActionKind.DISCARD, ActionKind.PLAY):
        source_slot = _require_slot(decoded)
        removed_card = np.asarray(pre_state.player_hands[actor, source_slot])
        revealed_removed_card = _card_identity_from_one_hot(removed_card)
        play_successful = None
        destination_zone: Literal["discard", "fireworks"] = "discard"
        destination_index: Optional[int] = discard_count_before

        if decoded.kind == ActionKind.PLAY:
            play_successful = fireworks_total_after > fireworks_total_before
            if play_successful:
                destination_zone = "fireworks"
                destination_index = revealed_removed_card.rank if revealed_removed_card is not None else None

        if int(post_state.num_cards_dealt) > int(pre_state.num_cards_dealt):
            draw_event = PublicDrawEvent(
                player=actor,
                from_deck_index=int(pre_state.num_cards_dealt),
                to_slot=hand_size - 1,
            )

        card_move = PublicCardMove(
            player=actor,
            source_slot=source_slot,
            revealed_card=revealed_removed_card,
            destination_zone=destination_zone,
            destination_index=destination_index,
            play_successful=play_successful,
        )

    if decoded.kind in (ActionKind.REVEAL_COLOR, ActionKind.REVEAL_RANK):
        target_player = decoded.target_player
        if target_player is None:
            raise ValueError("Hint decoding requires an absolute target player.")
        target_hand = np.asarray(pre_state.player_hands[target_player])
        touched_slots = _touched_slots(target_hand, decoded)
        hint_event = PublicHintEvent(
            target_player=target_player,
            relative_target=int(decoded.relative_target),
            attribute="color" if decoded.kind == ActionKind.REVEAL_COLOR else "rank",
            attribute_index=int(decoded.hint_index),
            touched_slots=touched_slots,
        )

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


def _current_player_index(state) -> int:
    return int(np.flatnonzero(np.asarray(state.cur_player_idx))[0])


def _card_identity_from_one_hot(card: np.ndarray) -> Optional[PublicCardIdentity]:
    if not np.any(card):
        return None
    color, rank = np.argwhere(card == 1)[0]
    return PublicCardIdentity(color=int(color), rank=int(rank))


def _remaining_deck_size(state) -> int:
    if hasattr(state, "remaining_deck_size"):
        return int(np.asarray(state.remaining_deck_size).sum())
    return int(np.asarray(state.deck).any(axis=(1, 2)).sum())


def _require_slot(decoded: DecodedAction) -> int:
    if decoded.slot is None:
        raise ValueError("Expected a slot-bearing action.")
    return int(decoded.slot)


def _touched_slots(target_hand: np.ndarray, decoded: DecodedAction) -> Tuple[int, ...]:
    touched = []
    for slot, card in enumerate(target_hand):
        if not np.any(card):
            continue
        if decoded.kind == ActionKind.REVEAL_COLOR:
            card_color = int(np.argmax(card.sum(axis=1)))
            if card_color == decoded.hint_index:
                touched.append(slot)
        else:
            card_rank = int(np.argmax(card.sum(axis=0)))
            if card_rank == decoded.hint_index:
                touched.append(slot)
    return tuple(touched)
