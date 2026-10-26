"""Shared deck and terminal boundaries used by focused Hanabi.live CLI tests."""

import io
from pathlib import Path

from hanabi_live.layout import CARD_COUNTS_BY_RANK, NUM_COLORS

REPO_ROOT = Path(__file__).resolve().parents[3]


class _TtyStringIO(io.StringIO):
    def isatty(self) -> bool:
        """Report an interactive terminal.

        Returns:
            The fixed response expected by this scenario's caller.
        """
        # Supply the deterministic response expected at this test boundary.
        return True


def _valid_deck() -> list[tuple[int, int]]:
    """Valid deck.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the valid deck behavior used by this scenario.
    deck = []
    for color in range(NUM_COLORS):
        for rank, count in enumerate(CARD_COUNTS_BY_RANK):
            deck.extend((color, rank) for _ in range(count))
    return deck
