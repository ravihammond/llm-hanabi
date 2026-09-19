"""Exercise the Live adapter's seeded JAXMARL layouts and timing boundaries."""

from __future__ import annotations

from collections import Counter

import pytest

from hanabi_live import timing
from hanabi_live.adapters.jaxmarl_layout import resolve_seeded_initial_layout
from hanabi_live.layout import (
    CARD_COUNTS_BY_RANK,
    NUM_COLORS,
    assignment_map_from_seat_order,
)


@pytest.mark.jax
def test_jaxmarl_adapter_resolves_valid_deck_order_and_seat_order() -> None:
    """Resolve the seeded adapter layout with its original deck and seating."""

    # Resolve the fixed seed before checking deck multiplicities and roster seats.
    layout = resolve_seeded_initial_layout(0, num_players=2)

    assert len(layout.deck_order) == 50
    assert Counter(layout.deck_order) == {
        (color, rank): count
        for color in range(NUM_COLORS)
        for rank, count in enumerate(CARD_COUNTS_BY_RANK)
    }
    assert sorted(layout.seat_order) == [0, 1]
    assert layout.roster_player_to_seat_id == assignment_map_from_seat_order(
        layout.seat_order
    )



@pytest.mark.jax
def test_jaxmarl_adapter_reports_import_separately_from_layout_resolution() -> None:
    """Keep adapter import timing separate from layout resolution."""

    # Measure one seeded resolution and always restore the timing recorder.
    timing.enable()
    try:
        resolve_seeded_initial_layout(0, num_players=2)
        timing.mark("operational_ready")
        timing.mark("process.exit")
        report = timing.render()
    finally:
        timing.disable()

    import_offset = report.index("layout.import_jax")
    resolution_offset = report.index("layout.resolve")
    assert import_offset < resolution_offset
