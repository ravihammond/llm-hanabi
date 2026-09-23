# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Replace obsolete meanings throughout a real five-player clue history."""

from rl.hsm_profiler.compiler_configuration import configure_compiler

# Measure the same executable settings as the CLI before JAX initializes.
configure_compiler()

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import hsm_types
from rl.hsm_profiler.runtime import BoundaryRuntime
from tests.src.rl.hsm_profiler import profiler_test_support

PREFIX = (
    28, 7, 9, 4, 14, 46, 4, 12, 5, 26, 16, 5, 0, 7, 4, 23,
    31, 6, 2, 7, 29, 7, 5, 2, 13, 0, 20, 7, 2, 32, 1, 47,
)


@pytest.mark.jax
def test_repeated_five_clue_removes_alices_obsolete_save():
    """Retain the original ambiguity and replace it at the later Play clue."""
    # Follow the reported history through real authority and convention updates.
    runtime = BoundaryRuntime(profiler_test_support.boundary_config())
    reports = {}
    for boundary, action in enumerate(PREFIX, 1):
        runtime.advance(action)
        if boundary in (30, 32):
            reports[boundary] = runtime.inspect()

    before = reports[30].snapshot["hands"][0]["cards"][0]
    after = reports[32].snapshot["hands"][0]["cards"][0]
    assert before["meanings"]["five_save"] == ["G5", "W5"]
    assert after["card_id"] == before["card_id"]
    assert after["meanings"]["five_save"] == []
    assert after["meanings"]["play"] == ["Y5", "G5", "W5"]
    assert after["ready"]["play"] == ["Y5"]

    # The current report and active storage must agree about the removed role.
    alice = next(row for row in reports[32].beliefs
                 if row["seat"] == 0 and row["hand_slot"] == 0)
    assert all(note["label"] != "5 Save" for note in alice["notes"])
    state = runtime.state
    obsolete = (
        (state.route_variant_bits != 0)
        & (state.route_focus_card_id == after["card_id"])
        & ((state.route_final_kind & hsm_types.ROUTE_KIND_MASK)
           == int(hsm_types.RouteKind.SAVE))
    )
    assert not bool(jnp.any(obsolete))
    assert not reports[32].existing_capacity_overflow

    # Measure both executables rather than treating rollout memory as catalogue memory.
    metrics = reports[32].performance
    assert metrics["state_bytes_per_game"] < 6_000
    for stage in ("selected", "catalogue"):
        assert metrics["buffers"][stage]["temporary"] < 700_000
