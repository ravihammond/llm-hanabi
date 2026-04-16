"""Lightweight real-environment helpers for Milestone 1 tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

import numpy as np

from src.obl.obl_train.conventions.h_group.action_codec import HanabiActionCodec
from src.obl.obl_train.conventions.h_group.config import HanabiGameLayout
from src.obl.obl_train.conventions.h_group.transition import PublicTransition, extract_public_transition

CardPair = Tuple[int, int]
HandCards = Sequence[Sequence[CardPair]]

_ORDERED_CARD_PAIRS: Tuple[CardPair, ...] = (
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
    (3, 3),
    (2, 4),
    (4, 4),
    (1, 4),
    (0, 0),
    (2, 0),
    (3, 4),
    (1, 0),
    (4, 2),
    (0, 1),
)


def default_hand_size(num_players: int) -> int:
    """Mirror ``env.hanabi.HanabiEnv`` hand-size defaults."""

    return 5 if num_players < 4 else 4


def default_layout(num_players: int) -> HanabiGameLayout:
    """Static topology helper for tests that do not need a live env instance."""

    return HanabiGameLayout(num_players=num_players, hand_size=default_hand_size(num_players), num_colors=5, num_ranks=5)


def default_hand_cards(layout: HanabiGameLayout) -> Tuple[Tuple[CardPair, ...], ...]:
    """Deterministic hands for the requested table size."""

    hands = []
    cursor = 0
    for _player in range(layout.num_players):
        next_cursor = cursor + layout.hand_size
        hands.append(tuple(_ORDERED_CARD_PAIRS[cursor:next_cursor]))
        cursor = next_cursor
    return tuple(hands)


def alternate_hand_cards(layout: HanabiGameLayout, *, start_offset: int) -> Tuple[Tuple[CardPair, ...], ...]:
    """Topology-preserving alternate hands used for codec invariance tests."""

    rotated = _ORDERED_CARD_PAIRS[start_offset:] + _ORDERED_CARD_PAIRS[:start_offset]
    hands = []
    cursor = 0
    for _player in range(layout.num_players):
        next_cursor = cursor + layout.hand_size
        hands.append(tuple(rotated[cursor:next_cursor]))
        cursor = next_cursor
    return tuple(hands)


def default_draw_cards(layout: HanabiGameLayout) -> Tuple[CardPair, ...]:
    """Deterministic draw cards after the dealt prefix."""

    return (
        (1, 4),
        (3, 4),
        (2, 4),
        (4, 4),
        (0, 0),
        (3, 3),
        (2, 4),
        (1, 1),
        (4, 0),
        (0, 2),
    )


def make_deck_pairs(
    layout: HanabiGameLayout,
    *,
    hand_cards: Optional[HandCards] = None,
    draw_cards: Optional[Sequence[CardPair]] = None,
    filler_card: CardPair = (0, 0),
) -> np.ndarray:
    """Build a deterministic deck prefix from explicit hands and draw cards."""

    hand_cards = hand_cards or default_hand_cards(layout)
    draw_cards = draw_cards or default_draw_cards(layout)
    deck_pairs = [card for player_hand in hand_cards for card in player_hand]
    deck_pairs.extend(draw_cards)
    while len(deck_pairs) < 50:
        deck_pairs.append(filler_card)
    return np.asarray(deck_pairs[:50], dtype=np.int32)


def current_player(state) -> int:
    return int(np.flatnonzero(np.asarray(state.cur_player_idx))[0])


def set_info_token_count(state, num_tokens: int):
    import jax.numpy as jnp

    info_tokens = (jnp.arange(state.info_tokens.shape[0]) < num_tokens).astype(state.info_tokens.dtype)
    return state.replace(info_tokens=info_tokens)


@dataclass(frozen=True)
class StepCase:
    """Deterministic real-env case for Milestone 1 tests."""

    env: Any
    layout: HanabiGameLayout
    state: Any
    codec: HanabiActionCodec

    def with_state(self, state) -> "StepCase":
        return StepCase(env=self.env, layout=self.layout, state=state, codec=self.codec)

    def step(self, action_id: int) -> tuple["StepCase", PublicTransition]:
        import jax

        actor = current_player(self.state)
        actions = {agent: self.codec.encode_noop() for agent in self.env.agents}
        actions[self.env.agents[actor]] = int(action_id)
        _, next_state, _, _, _ = self.env.step_env(jax.random.PRNGKey(0), self.state, actions)
        transition = extract_public_transition(self.state, int(action_id), next_state, self.codec)
        return self.with_state(next_state), transition


def make_step_case(
    *,
    num_players: int,
    hand_cards: Optional[HandCards] = None,
    draw_cards: Optional[Sequence[CardPair]] = None,
) -> StepCase:
    """Create a deterministic real-env test case."""

    from env.hanabi import HanabiEnv

    env = HanabiEnv(num_agents=num_players)
    layout = HanabiGameLayout.from_env(env)
    deck_pairs = make_deck_pairs(layout, hand_cards=hand_cards, draw_cards=draw_cards)
    _, state = env.reset_from_deck_of_pairs(deck_pairs)
    codec = HanabiActionCodec.from_env(env)
    return StepCase(env=env, layout=layout, state=state, codec=codec)


def make_two_player_step_case() -> StepCase:
    return make_step_case(num_players=2)


def advance_until_deck_empty(case: StepCase, *, slot: int = 0) -> StepCase:
    """Advance through real env steps until the deck is empty using safe discard turns."""

    deck_size = int(np.asarray(case.state.deck).shape[0])
    current = case
    while int(current.state.num_cards_dealt) < deck_size:
        current = current.with_state(set_info_token_count(current.state, current.state.info_tokens.shape[0] - 1))
        current, _ = current.step(current.codec.encode_discard(min(slot, current.layout.hand_size - 1)))
    return current
