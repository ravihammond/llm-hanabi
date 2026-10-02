# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep live supported cards when a later clue extends retained connections."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import hsm_types
from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler import configuration
from rl.hsm_profiler import runtime as runtime_lib
from tests.src.rl.conventions.h_group import semantic_test_fixtures as cases


@pytest.mark.jax
def test_original_white_response_keeps_alices_established_focus_meaning():
    """Retained identity handling preserves the original answered white meaning."""
    runtime = runtime_lib.BoundaryRuntime(configuration.parse_args(
        ["--inspect-boundary", "--num-players", "5", "--seed", "1"]
    ))
    for action in (28, 4, 21, 45, 7):
        runtime.advance(action)
    snapshot = runtime.snapshot()
    cathy = next(hand for hand in snapshot["hands"] if hand["seat"] == 2)
    focus = cathy["cards"][2]
    # This is the existing white response boundary; identity retirement must
    # not restore red or yellow explanations already excluded for this observer.
    assert focus["card_id"] == 10
    assert focus["meanings"]["good_touch"] == ["W3"]
    assert focus["meanings"]["play"] == ["W3"]


@pytest.mark.jax
def test_completed_play_plan_does_not_identify_an_unplayed_supplier():
    """An outside W1 play does not establish W1 on Bob's ambiguous rank ones."""
    runtime = runtime_lib.BoundaryRuntime(configuration.parse_args(
        ["--inspect-boundary", "--num-players", "5", "--seed", "1"]
    ))
    for action in (28, 4, 21, 45, 7, 6, 5):
        runtime.advance(action)
    views, _ = cases.project_views(
        runtime.state, boundary_inspection.batch(runtime.authority),
        jnp.asarray([[0]], jnp.int32), runtime.topology, all_outer=True,
        variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    )
    bob = views.variant_active[0] & (views.outer_observer[0] == 1)
    assert int(runtime.state.hand_card_ids[0, 1, 1]) == 7
    assert bool(jnp.any(bob))
    # The old W3 connection considered either of Bob's known playable ones as
    # a possible W1 source. Emily supplied W1 instead; revealing Bob's B1 must
    # not transfer that expired planning condition onto his remaining Y1.
    assert bool(jnp.any(bob & ((views.semantic_identity_masks[0, :, 1, 1] & (1 << 5)) != 0)))


@pytest.mark.jax
def test_rank_four_clue_keeps_bobs_independent_live_yellow_one():
    """A clue to Donald cannot turn Bob's still-playable Y1 into known Trash."""
    runtime = runtime_lib.BoundaryRuntime(configuration.parse_args(
        ["--inspect-boundary", "--num-players", "5", "--seed", "1"]
    ))
    for action in (28, 4, 21, 45, 7, 6, 5, 33, 40, 6, 41):
        runtime.advance(action)
    snapshot = runtime.snapshot()
    bob = next(hand for hand in snapshot["hands"] if hand["seat"] == 1)
    card = bob["cards"][1]
    play = next(action for action in snapshot["actions"] if action["action_id"] == 5)
    assert snapshot["board"]["fireworks"]["Y"] == 0
    assert card["card_id"] == 7
    # Retained public-dead alternatives can defeat strict known playability,
    # but the independently learned live Y1 meaning still permits this play.
    assert {
        "good_touch": card["meanings"]["good_touch"],
        "known_trash": card["known_trash"],
        "follows": play["follows"],
    } == {"good_touch": ["Y1"], "known_trash": False, "follows": True}


@pytest.mark.jax
def test_completed_white_connection_keeps_donalds_live_four_alternative():
    """Cathy's W3 completes the W4 plan without deleting Donald's W4 meaning."""
    # Emily's later G2 response must not turn her view of Donald's actual card
    # into new identity knowledge for Donald himself.
    runtime = runtime_lib.BoundaryRuntime(configuration.parse_args(
        ["--inspect-boundary", "--num-players", "5", "--seed", "1"]
    ))
    for action in (28, 4, 21, 45, 7, 6, 5, 33, 40, 6, 41, 5, 6, 19, 6):
        runtime.advance(action)
    snapshot = runtime.snapshot()
    donald = next(hand for hand in snapshot["hands"] if hand["seat"] == 3)
    card = donald["cards"][1]
    assert snapshot["board"]["fireworks"]["W"] == 3
    assert card["card_id"] == 13
    assert card["meanings"]["good_touch"] == ["G4", "W4"]
    assert card["meanings"]["play"] == ["G4", "W4"]


@pytest.mark.jax
def test_bobs_next_view_keeps_donalds_established_green_four():
    """Preserve Bob's G4-only meaning at the next approved observer boundary."""
    runtime = runtime_lib.BoundaryRuntime(configuration.parse_args(
        ["--inspect-boundary", "--num-players", "5", "--seed", "1"]
    ))
    for action in (28, 4, 21, 45, 7, 6, 5, 33, 40, 6, 41, 5, 6, 19, 6, 19):
        runtime.advance(action)
    snapshot = runtime.snapshot()
    donald = next(hand for hand in snapshot["hands"] if hand["seat"] == 3)
    card = donald["cards"][1]
    assert snapshot["observer_seat"] == 1
    assert snapshot["board"]["fireworks"]["W"] == 3
    assert card["card_id"] == 13
    # The previous canonical boundary belongs to Alice and permits G4/W4.
    # This boundary belongs to Bob; its independently stored meaning is G4.
    assert card["meanings"]["good_touch"] == ["G4"]
    assert card["meanings"]["play"] == ["G4"]
