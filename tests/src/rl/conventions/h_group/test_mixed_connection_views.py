# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep recipient connection alternatives safe in each supplier's own view."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import hsm_types
from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler import configuration
from rl.hsm_profiler import runtime as runtime_lib
from tests.src.rl.conventions.h_group import semantic_test_fixtures


@pytest.mark.jax
def test_recipient_play_excludes_a_known_duplicate_prompt_alternative():
    """Remove Bob's hypothetical Y3 when Donald already excludes the needed Y2."""
    # Donald sees Bob's clued Y2 and excludes that duplicate from his own yellow.
    # His model of Bob must respect this deduction, removing the hypothetical
    # Y3 interpretation that would need a Y2 prompt in Donald's hand.
    runtime = runtime_lib.BoundaryRuntime(configuration.parse_args(
        ["--inspect-boundary", "--num-players", "5", "--seed", "0"]
    ))
    for action in (28, 7, 9, 4, 14):
        runtime.advance(action)
    views, _ = semantic_test_fixtures.project_views(
        runtime.state, boundary_inspection.batch(runtime.authority),
        jnp.asarray([[0]], dtype=jnp.int32), runtime.topology, all_outer=True,
        variant_limit=runtime.state.variant_outer.shape[1],
    )
    donald = (views.outer_observer == 3) & views.variant_active
    assert bool(jnp.any(donald))
    notes, _ = semantic_test_fixtures.observer_card_notes(views, 3)
    assert int(notes[1, 0, hsm_types.CardNoteKind.PLAY]) == 1 << 6
    assert int(notes[3, 1, hsm_types.CardNoteKind.GOOD_TOUCH]) == (
        (1 << 7) | (1 << 8) | (1 << 9)
    )
    assert int(notes[3, 1, hsm_types.CardNoteKind.PROMPT]) == 0
    assert not bool(jnp.any(views.capacity_overflow))

    # The later genuine Y4 connection still prompts Donald's original Y3.
    for action in (46, 4, 12):
        runtime.advance(action)
    report = runtime.inspect()
    donald_cards = report.snapshot["hands"][3]["cards"]
    assert donald_cards[1]["meanings"]["good_touch"] == ["Y3"]
    assert donald_cards[1]["ready"]["prompt"] == ["Y3"]
    assert donald_cards[3]["meanings"]["finesse"] == []
    response = next(row for row in report.actions if row["action_id"] == 5)
    assert response["follows"] is True
    assert response["rules"]["prompt_response"]["follows"] is True
    assert report.snapshot["actions_available"] is True
    assert not report.existing_capacity_overflow

    # The delayed Y4 clue is valid while Donald defers his ready Y3 prompt.
    clue = next(row for row in report.actions if row["action_id"] == 9)
    assert clue["follows"] is True
    assert clue["violations"] is False
    assert clue["rules"]["prompt_response"]["violations"] is False
    assert clue["minimum_value"] is False


@pytest.mark.jax
def test_waiting_connector_does_not_extend_the_recipient_fallback():
    """Keep Cathy's actual R2 from implying a second waiting R2 in Bob's hand."""
    # Emily's established R1 already supports the red clue's actual R2 focus.
    runtime = runtime_lib.BoundaryRuntime(configuration.parse_args(
        ["--inspect-boundary", "--num-players", "5", "--seed", "0"]
    ))
    for action in (
        28, 7, 9, 4, 14, 46, 4, 12, 5, 26, 16, 5, 0, 7, 4, 23, 31, 6, 2,
    ):
        runtime.advance(action)
    report = runtime.inspect()
    clue = next(row for row in report.actions if row["action_id"] == 18)

    # The one-rank color contingency cannot expand into a waiting self-supplier.
    assert clue["follows"] is True
    assert clue["finesse_route"] is False
    assert clue["meaning_identities"]["delayed_play"] == ["R2"]
