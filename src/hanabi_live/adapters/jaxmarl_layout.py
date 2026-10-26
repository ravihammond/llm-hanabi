"""Resolve live layouts through the shared game-seed contract."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

import numpy as np

from hanabi_live import timing
from hanabi_live.layout import (
    SeededInitialLayout,
    assignment_map_from_seat_order,
    validate_seeded_initial_layout,
)
from rl.game.game_layout import extract_deck_order


def resolve_seeded_initial_layout(
    seed: int, *, num_players: int
) -> SeededInitialLayout:
    """Resolve a Seeded Initial Layout through active JAXMARL Hanabi.

    Args:
        seed: Public game seed used by the shared seed contract.
        num_players: Number of physical player seats.

    Returns:
        Validated complete Deck Order, Seat Order, and roster assignments.

    Raises:
        RuntimeError: The active authority does not expose Seat Order.
    ValueError: The resulting initial layout is invalid.
    """

    # Keep dependency loading separate from the measured seed resolution.
    with timing.span("layout.import_jax"):
        import jax

        with contextlib.redirect_stdout(io.StringIO()):
            from jaxmarl.environments.hanabi import Hanabi
        from rl.game.game_seed import key_from_game_seed

    with timing.span("layout.resolve"):
        env = Hanabi(num_agents=num_players, shuffle_player_order=True)
        _, state = env.reset(key_from_game_seed(seed))
        if not hasattr(state, "seat_order"):
            raise RuntimeError(
                "Active JAXMARL Hanabi state does not expose seat_order."
            )

        # Share the dealt-prefix reconstruction with replay and bot consumers.
        deck_order = extract_deck_order(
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
    """Return source class and path for the active JAXMARL import.

    Returns:
        Source classification and resolved path of the active JAXMARL import.
    """

    # Suppress import chatter while reporting the actual installed source path.
    with contextlib.redirect_stdout(io.StringIO()):
        import jaxmarl

    source = Path(jaxmarl.__file__ or "").resolve()
    path_text = str(source)
    if "third_party/jaxmarl" in path_text:
        return "local-third-party-checkout", path_text
    if "site-packages" in path_text:
        return "installed-package", path_text
    return "other-path", path_text
