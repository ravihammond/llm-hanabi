from __future__ import annotations

import jax
from jaxmarl import make
import numpy as np
import pytest

from hanabi_live.adapters.jaxmarl_layout import resolve_seeded_initial_layout
from llm_hanabi.game_seed import key_from_game_seed, keys_from_game_seed_range


def _hands_from_state(state) -> list[list[tuple[int, int]]]:
    hands = []
    for hand in np.asarray(state.player_hands):
        cards = []
        for card in hand:
            flat_index = int(np.argmax(card))
            cards.append(divmod(flat_index, card.shape[1]))
        hands.append(cards)
    return hands


@pytest.mark.jax
def test_game_seed_key_matches_hanabi_live_seeded_layout() -> None:
    env = make("hanabi")
    layout = resolve_seeded_initial_layout(1300, num_players=2)

    _, state = env.reset(key_from_game_seed(1300))

    assert _hands_from_state(state) == [
        layout.deck_order[: env.hand_size],
        layout.deck_order[env.hand_size : 2 * env.hand_size],
    ]
    assert np.asarray(state.seat_order).tolist() == layout.seat_order


@pytest.mark.jax
def test_split_before_reset_does_not_match_game_seed_contract() -> None:
    env = make("hanabi")
    layout = resolve_seeded_initial_layout(1300, num_players=2)
    _runtime_key, old_reset_key = jax.random.split(key_from_game_seed(1300))

    _, state = env.reset(old_reset_key)

    assert _hands_from_state(state) != [
        layout.deck_order[: env.hand_size],
        layout.deck_order[env.hand_size : 2 * env.hand_size],
    ]
    assert np.asarray(state.seat_order).tolist() != layout.seat_order


def test_game_seed_range_uses_consecutive_public_seeds() -> None:
    keys = keys_from_game_seed_range(1300, 3)

    assert np.asarray(keys).tolist() == [
        np.asarray(key_from_game_seed(1300)).tolist(),
        np.asarray(key_from_game_seed(1301)).tolist(),
        np.asarray(key_from_game_seed(1302)).tolist(),
    ]
