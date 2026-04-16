"""Shared Milestone 1 fixtures derived from the inspected Hanabi environment contract."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional, Sequence, Tuple

import numpy as np

from src.obl.obl_train.conventions.h_group.action_codec import ActionKind, HanabiActionCodec
from src.obl.obl_train.conventions.h_group.config import HanabiGameLayout
from src.obl.obl_train.conventions.h_group.transition import PublicTransition, extract_public_transition


def default_hand_size(num_players: int) -> int:
    """Mirror ``env.hanabi.HanabiEnv`` hand-size defaults."""

    return 5 if num_players < 4 else 4


def default_layout(num_players: int) -> HanabiGameLayout:
    """Milestone 1 layout helper matching the inspected environment defaults."""

    return HanabiGameLayout(
        num_players=num_players,
        hand_size=default_hand_size(num_players),
        num_colors=5,
        num_ranks=5,
    )


def expected_action_encoding(layout: HanabiGameLayout) -> dict[int, str]:
    """Generate the environment action labels using the formula from ``env/hanabi.py``."""

    encoding: dict[int, str] = {}
    hand_size = layout.hand_size
    color_base = 2 * hand_size
    rank_base = color_base + ((layout.num_players - 1) * layout.num_colors)

    for action_id in range(layout.num_moves):
        if action_id < hand_size:
            encoding[action_id] = f"D{action_id % hand_size}"
        elif action_id < 2 * hand_size:
            encoding[action_id] = f"P{action_id % hand_size}"
        elif action_id < rank_base:
            action_idx = action_id - color_base
            hint_idx = action_idx % layout.num_colors
            target_player = action_idx // layout.num_colors
            encoding[action_id] = f"H{layout.color_map[hint_idx]} to P{target_player + 1} relative"
        elif action_id < layout.num_moves - 1:
            action_idx = action_id - rank_base
            hint_idx = action_idx % layout.num_ranks
            target_player = action_idx // layout.num_ranks
            encoding[action_id] = f"H{hint_idx + 1} to P{target_player + 1} relative"
        else:
            encoding[action_id] = "N"
    return encoding


def card(color: int, rank: int, *, layout: HanabiGameLayout) -> np.ndarray:
    value = np.zeros((layout.num_colors, layout.num_ranks), dtype=np.int32)
    value[color, rank] = 1
    return value


def empty_card(layout: HanabiGameLayout) -> np.ndarray:
    return np.zeros((layout.num_colors, layout.num_ranks), dtype=np.int32)


@dataclass(frozen=True)
class FakeHanabiState:
    """Minimal raw-state stand-in for Milestone 1 tests."""

    deck: np.ndarray
    discard_pile: np.ndarray
    fireworks: np.ndarray
    player_hands: np.ndarray
    info_tokens: np.ndarray
    terminal: bool
    life_tokens: np.ndarray
    card_knowledge: np.ndarray
    colors_revealed: np.ndarray
    ranks_revealed: np.ndarray
    num_cards_dealt: int
    num_cards_discarded: int
    cur_player_idx: np.ndarray
    out_of_lives: bool
    last_round_count: int
    bombed: bool
    remaining_deck_size: np.ndarray
    turn: int
    score: int


@dataclass(frozen=True)
class StepCase:
    """Single-step deterministic trace for Milestone 1 tests."""

    layout: HanabiGameLayout
    state: FakeHanabiState
    codec: HanabiActionCodec

    def step(self, action_id: int) -> Tuple[FakeHanabiState, PublicTransition]:
        next_state = step_fake_state(self.state, action_id, self.codec)
        transition = extract_public_transition(self.state, action_id, next_state, self.codec)
        return next_state, transition


def build_state(layout: HanabiGameLayout, hand_cards: Sequence[Sequence[Tuple[int, int]]], draw_cards: Sequence[Tuple[int, int]]) -> FakeHanabiState:
    """Construct a deterministic fake state that mirrors the relevant raw-state shape."""

    player_hands = np.stack(
        [
            np.stack([card(color, rank, layout=layout) for color, rank in player_hand], axis=0)
            for player_hand in hand_cards
        ],
        axis=0,
    )
    deck_prefix = [card(color, rank, layout=layout) for player_hand in hand_cards for color, rank in player_hand]
    deck_suffix = [card(color, rank, layout=layout) for color, rank in draw_cards]
    while len(deck_prefix) + len(deck_suffix) < 50:
        deck_suffix.append(card(0, 0, layout=layout))
    full_deck = np.stack(deck_prefix + deck_suffix, axis=0)
    dealt = player_hands.shape[0] * player_hands.shape[1]
    deck = full_deck.copy()
    deck[:dealt] = 0
    remaining_deck_size = np.zeros(50, dtype=np.int32)
    remaining_deck_size[:-dealt] = 1

    return FakeHanabiState(
        deck=deck,
        discard_pile=np.zeros_like(full_deck),
        fireworks=np.zeros((layout.num_colors, layout.num_ranks), dtype=np.int32),
        player_hands=player_hands,
        info_tokens=np.ones(8, dtype=np.int32),
        terminal=False,
        life_tokens=np.ones(3, dtype=np.int32),
        card_knowledge=np.ones((layout.num_players, layout.hand_size, layout.num_colors * layout.num_ranks), dtype=np.int32),
        colors_revealed=np.zeros((layout.num_players, layout.hand_size, layout.num_colors), dtype=np.int32),
        ranks_revealed=np.zeros((layout.num_players, layout.hand_size, layout.num_ranks), dtype=np.int32),
        num_cards_dealt=dealt,
        num_cards_discarded=0,
        cur_player_idx=np.eye(layout.num_players, dtype=np.int32)[0],
        out_of_lives=False,
        last_round_count=0,
        bombed=False,
        remaining_deck_size=remaining_deck_size,
        turn=0,
        score=0,
    )


def make_step_case(
    *,
    num_players: int,
    hand_cards: Optional[Sequence[Sequence[Tuple[int, int]]]] = None,
    draw_cards: Optional[Sequence[Tuple[int, int]]] = None,
) -> StepCase:
    """Build a deterministic single-step case for the requested table size."""

    layout = default_layout(num_players=num_players)
    if hand_cards is None:
        hand_cards = default_hand_cards(layout)
    if draw_cards is None:
        draw_cards = default_draw_cards(layout)
    state = build_state(layout, hand_cards=hand_cards, draw_cards=draw_cards)
    codec = HanabiActionCodec(layout)
    return StepCase(layout=layout, state=state, codec=codec)


def make_two_player_step_case() -> StepCase:
    """Deterministic 2-player case for transition and registry tests."""

    return make_step_case(num_players=2)


def default_hand_cards(layout: HanabiGameLayout) -> Tuple[Tuple[Tuple[int, int], ...], ...]:
    """Provide deterministic per-player hands with the correct default hand size."""

    ordered_cards = [
        (0, 0),
        (1, 0),
        (2, 0),
        (3, 0),
        (4, 0),
        (0, 1),
        (0, 2),
        (2, 1),
        (0, 3),
        (4, 1),
        (1, 1),
        (3, 1),
        (2, 2),
        (4, 2),
        (1, 2),
        (3, 2),
        (0, 4),
        (2, 3),
        (4, 3),
        (1, 3),
    ]
    hands = []
    cursor = 0
    for _player in range(layout.num_players):
        next_cursor = cursor + layout.hand_size
        hands.append(tuple(ordered_cards[cursor:next_cursor]))
        cursor = next_cursor
    return tuple(hands)


def default_draw_cards(layout: HanabiGameLayout) -> Tuple[Tuple[int, int], ...]:
    """Provide deterministic draw cards after the dealt prefix."""

    return (
        (1, 4),
        (3, 4),
        (2, 4),
        (4, 4),
        (0, 0),
    )


def step_fake_state(state: FakeHanabiState, action_id: int, codec: HanabiActionCodec) -> FakeHanabiState:
    """Apply the inspected raw-state mutation rules needed by Milestone 1 tests."""

    decoded = codec.decode(action_id, actor=current_player(state))
    actor = current_player(state)

    if decoded.kind in (ActionKind.DISCARD, ActionKind.PLAY):
        slot = decoded.slot
        assert slot is not None
        card_value = state.player_hands[actor, slot]
        color, rank = np.argwhere(card_value == 1)[0]
        fireworks = state.fireworks.copy()
        discard_pile = state.discard_pile.copy()
        info_tokens = state.info_tokens.copy()
        life_tokens = state.life_tokens.copy()
        score_delta = 0
        num_cards_discarded = state.num_cards_discarded

        is_valid_play = int(rank) == int(fireworks[color].sum())
        if decoded.kind == ActionKind.DISCARD:
            infos_remaining = int(info_tokens.sum())
            if infos_remaining < len(info_tokens):
                info_tokens[infos_remaining] = 1
        if decoded.kind == ActionKind.PLAY and is_valid_play:
            fireworks[color, int(rank)] = 1
            score_delta = 1
        else:
            discard_pile[num_cards_discarded] = card_value
            num_cards_discarded += 1
            if decoded.kind == ActionKind.PLAY and not is_valid_play:
                active_lives = int(life_tokens.sum())
                life_tokens[active_lives - 1] = 0

        hand_without_old = np.delete(state.player_hands[actor], slot, axis=0)
        deck = state.deck.copy()
        num_cards_dealt = state.num_cards_dealt
        if num_cards_dealt < len(deck) and np.any(deck[num_cards_dealt]):
            new_card = deck[num_cards_dealt]
            deck[num_cards_dealt] = 0
            num_cards_dealt += 1
        else:
            new_card = empty_card(codec.layout)
        new_hand = np.append(hand_without_old, new_card[np.newaxis, :, :], axis=0)
        player_hands = state.player_hands.copy()
        player_hands[actor] = new_hand

        next_player = (actor + 1) % codec.layout.num_players
        cur_player_idx = np.eye(codec.layout.num_players, dtype=np.int32)[next_player]
        remaining_deck_size = state.remaining_deck_size.copy()
        if num_cards_dealt > state.num_cards_dealt:
            remaining_deck_size[-num_cards_dealt] = 0

        return replace(
            state,
            deck=deck,
            discard_pile=discard_pile,
            fireworks=fireworks,
            player_hands=player_hands,
            info_tokens=info_tokens,
            life_tokens=life_tokens,
            num_cards_dealt=num_cards_dealt,
            num_cards_discarded=num_cards_discarded,
            cur_player_idx=cur_player_idx,
            remaining_deck_size=remaining_deck_size,
            turn=state.turn + 1,
            score=state.score + score_delta,
        )

    if decoded.kind in (ActionKind.REVEAL_COLOR, ActionKind.REVEAL_RANK):
        info_tokens = state.info_tokens.copy()
        info_tokens[int(info_tokens.sum()) - 1] = 0
        next_player = (actor + 1) % codec.layout.num_players
        cur_player_idx = np.eye(codec.layout.num_players, dtype=np.int32)[next_player]
        return replace(
            state,
            info_tokens=info_tokens,
            cur_player_idx=cur_player_idx,
            turn=state.turn + 1,
        )

    next_player = (actor + 1) % codec.layout.num_players
    cur_player_idx = np.eye(codec.layout.num_players, dtype=np.int32)[next_player]
    return replace(state, cur_player_idx=cur_player_idx, turn=state.turn + 1)


def current_player(state: FakeHanabiState) -> int:
    return int(np.flatnonzero(state.cur_player_idx)[0])


def exhaust_deck(state: FakeHanabiState) -> FakeHanabiState:
    """Return a state whose remaining deck is empty for no-draw transition tests."""

    return replace(
        state,
        deck=np.zeros_like(state.deck),
        num_cards_dealt=len(state.deck),
        remaining_deck_size=np.zeros_like(state.remaining_deck_size),
    )
