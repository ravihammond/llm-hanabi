# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Replace obsolete meanings throughout a real five-player clue history."""

from rl.hsm_profiler.compiler_configuration import configure_compiler

# Measure the same executable settings as the CLI before JAX initializes.
configure_compiler()

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import authority
from rl.conventions.h_group import hsm_types
from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler.runtime import BoundaryRuntime
from tests.src.rl.hsm_profiler import profiler_test_support

PREFIX = (
    28, 7, 9, 4, 14, 46, 4, 12, 5, 26, 16, 5, 0, 7, 4, 23,
    31, 6, 2, 7, 29, 7, 5, 2, 13, 0, 20, 7, 2, 32, 1, 47,
)

project_observers = jax.jit(
    authority.project_safe_actions, static_argnames=("topology", "all_outer")
)


def _assert_alices_view_of_bob(runtime: BoundaryRuntime, boundary: int) -> None:
    """Check Bob's ordinary red play from Alice's unchanged perspective.

    Args:
        runtime: Real game replay at the requested decision boundary.
        boundary: Either the boundary before Alice discards or the one after it.
    """
    # Keep the observer fixed even when Bob becomes the actor after the discard.
    assert len(runtime.played_actions) == boundary
    views, _ = project_observers(
        runtime.state, boundary_inspection.batch(runtime.authority),
        runtime.action_ids, runtime.topology, all_outer=True,
    )
    alice = (views.outer_observer[0] == 0) & views.variant_active[0]
    assert bool(jnp.any(alice))
    assert int(runtime.state.hand_card_ids[0, 1, 0]) == 5
    notes = jnp.bitwise_or.reduce(jnp.where(
        alice[:, None], views.card_notes.masks[0, :, 1, 0], 0
    ), axis=0)
    ready = jnp.bitwise_or.reduce(jnp.where(
        alice[:, None], views.card_notes.ready_masks[0, :, 1, 0], 0
    ), axis=0)

    # Both R4 copies are accounted for, so R3 needs no speculative response.
    assert int(notes[int(hsm_types.CardNoteKind.PLAY)]) == 4
    assert int(notes[int(hsm_types.CardNoteKind.FINESSE)]) == 0
    assert ready.tolist() == [4, 0, 0]


def _assert_bobs_reported_play(report) -> None:
    """Keep Bob's resolved red play consistent in snapshot and display.

    Args:
        report: Normal profiler report at Alice's boundary thirty.
    """
    # The later clue must not resurrect a finesse meaning on Bob's original R3.
    assert report.snapshot["observer_seat"] == 0
    bob = report.snapshot["hands"][1]["cards"][0]
    assert bob["card_id"] == 5
    assert bob["meanings"]["play"] == ["R3"]
    assert bob["meanings"]["finesse"] == []
    assert bob["ready"] == {"play": ["R3"], "prompt": [], "finesse": []}
    assert bob["conditions"] == []

    # Display rows come from the same snapshot, without another response label.
    row = next(row for row in report.beliefs
               if row["seat"] == 1 and row["hand_slot"] == 0)
    assert profiler_test_support.note(row, "Play")["possibilities"] == "R3"
    assert not {"Finesse", "Conditional Finesse"}.intersection(
        note["label"] for note in row["notes"]
    )


def _assert_yellow_clue_stays_direct(report, observer: int, action_id: int) -> None:
    """Keep Emily's rank-four-constrained yellow clue immediately playable.

    Args:
        report: Normal profiler report before another clue to Emily.
        observer: Seat giving the clue at this boundary.
        action_id: Canonical yellow clue to Emily from this observer.
    """
    # The existing rank-four clue excludes Y5, so another Y4 cannot delay her play.
    assert report.snapshot["observer_seat"] == observer
    clue = next(action for action in report.snapshot["actions"]
                if action["action_id"] == action_id)
    assert clue["follows"] is True
    assert clue["direct_route"] is True
    assert clue["finesse_route"] is False
    assert clue["meaning_identities"]["immediate_play"] == ["Y4"]
    assert "delayed_play" not in clue["meaning_identities"]


@pytest.mark.jax
def test_repeated_five_clue_removes_alices_obsolete_save():
    """Retain the original ambiguity and replace it at the later Play clue."""
    # Follow the reported history through real authority and convention updates.
    runtime = BoundaryRuntime(profiler_test_support.boundary_config())
    reports = {}
    for boundary, action in enumerate(PREFIX, 1):
        runtime.advance(action)
        # Reusing Bob's B1 as a dependency does not establish new readiness.
        if boundary == 8:
            bob = runtime.inspect().snapshot["hands"][1]["cards"][1]
            assert bob["ready"]["play"] == []
        if boundary in (25, 26):
            _assert_alices_view_of_bob(runtime, boundary)
        if boundary in (10, 11, 12, 30, 32):
            reports[boundary] = runtime.inspect()

    for boundary, observer, action_id in ((10, 0, 24), (11, 1, 19), (12, 2, 14)):
        _assert_yellow_clue_stays_direct(reports[boundary], observer, action_id)
    _assert_bobs_reported_play(reports[30])
    before = reports[30].snapshot["hands"][0]["cards"][0]
    after = reports[32].snapshot["hands"][0]["cards"][0]
    # A ready alternative does not authorize playing the still-ambiguous card.
    play = next(
        action for action in reports[30].actions if action["action_id"] == 4
    )
    assert play["known_playable"] is False
    assert play["follows"] is False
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
        assert metrics["buffers"][stage]["temporary"] < 600_000, (stage, metrics)
