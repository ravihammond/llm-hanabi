from __future__ import annotations

import contextlib
import io
from pathlib import Path
from typing import Any

import numpy as np

from hanabi_live import timing
from hanabi_live.layout import (
    SeededInitialLayout,
    assignment_map_from_seat_order,
    validate_seeded_initial_layout,
)


def resolve_seeded_initial_layout(
    seed: int, *, num_players: int
) -> SeededInitialLayout:
    """Resolve a Seeded Initial Layout through active JAXMARL Hanabi."""

    with timing.span("layout.import_jax"):
        import jax

        with contextlib.redirect_stdout(io.StringIO()):
            from jaxmarl.environments.hanabi import Hanabi
        from llm_hanabi.game_seed import key_from_game_seed

    with timing.span("layout.resolve"):
        env = Hanabi(num_agents=num_players, shuffle_player_order=True)
        _, state = env.reset(key_from_game_seed(seed))
        if not hasattr(state, "seat_order"):
            raise RuntimeError(
                "Active JAXMARL Hanabi state does not expose seat_order."
            )

        deck_order = _extract_deck_order(
            state, num_players=num_players, hand_size=env.hand_size
        )
        seat_order = [int(value) for value in np.asarray(state.seat_order).tolist()]
        layout = SeededInitialLayout(
            deck_order=deck_order,
            seat_order=seat_order,
            roster_player_to_seat_id=assignment_map_from_seat_order(seat_order),
        )
        return validate_seeded_initial_layout(layout, num_players=num_players)


def classify_jaxmarl_source() -> tuple[str, str]:
    """Return source class and path for the active JAXMARL import."""

    with contextlib.redirect_stdout(io.StringIO()):
        import jaxmarl

    source = Path(jaxmarl.__file__ or "").resolve()
    path_text = str(source)
    if "third_party/jaxmarl" in path_text:
        return "local-third-party-checkout", path_text
    if "site-packages" in path_text:
        return "installed-package", path_text
    return "other-path", path_text


def _extract_deck_order(
    state: Any, *, num_players: int, hand_size: int
) -> list[tuple[int, int]]:
    player_hands = np.asarray(state.player_hands)
    deck = np.array(np.asarray(state.deck), copy=True)
    dealt_count = num_players * hand_size
    deck[:dealt_count] = player_hands.reshape(dealt_count, deck.shape[1], deck.shape[2])
    return [_one_hot_to_pair(card) for card in deck]


def _one_hot_to_pair(card: Any) -> tuple[int, int]:
    card_array = np.asarray(card)
    flat_index = int(np.argmax(card_array))
    color, rank = divmod(flat_index, card_array.shape[1])
    return color, rank
