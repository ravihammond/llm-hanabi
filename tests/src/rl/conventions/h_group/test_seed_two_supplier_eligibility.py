# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep retained Prompt geometry separate from supported supplier membership."""

import jax.numpy as jnp
import pytest

from rl.hsm_profiler import configuration
from rl.hsm_profiler import runtime as runtime_lib

_ACTIONS = (
    9, 4, 13, 14, 7, 26, 7, 37, 26, 5, 4, 26, 6, 9, 1, 5,
    6, 41, 0, 6, 44, 5, 8, 1, 6, 20, 0, 27, 4, 1, 45,
)


def _replay(boundary):
    """Replay one exact seed-two prefix through the production runtime.

    Args:
        boundary: Number of accepted actions to replay.

    Returns:
        Runtime retaining the exact original route geometry at that boundary.
    """
    # Keep every accepted event on the ordinary update path before inspecting it.
    runtime = runtime_lib.BoundaryRuntime(configuration.parse_args(
        ["--inspect-boundary", "--num-players", "5", "--seed", "2"]
    ))
    for action in _ACTIONS[:boundary]:
        runtime.advance(action)
    return runtime


def _cards(snapshot, owner):
    """Read the canonical hand for one player.

    Args:
        snapshot: Canonical boundary snapshot from the production runtime.
        owner: Absolute player seat.

    Returns:
        Ordered canonical card records for that player.
    """
    # Read the public snapshot interface rather than reconstructing card meanings.
    return next(hand["cards"] for hand in snapshot["hands"] if hand["seat"] == owner)


@pytest.mark.jax
def test_trailing_yellow_candidate_cannot_erase_the_confirmed_yellow_three_source():
    """Omitting Bob's Y5 keeps the independent preceding Y3 supplier."""
    runtime = _replay(14)
    state = runtime.state
    snapshot = runtime.snapshot()
    bob = _cards(snapshot, 1)
    assert bob[1]["card_id"] == 6
    assert bob[2]["card_id"] == 7
    assert bob[2]["meanings"]["good_touch"] == ["Y3"]
    route = (state.route_variant_bits[0] != 0) & (state.route_focus_card_id[0] == 23)
    route &= state.route_prerequisite_identity_masks[0, :, 0] == 1 << 7
    original = jnp.all(state.route_candidate_card_ids[0, :, 0, :2] == jnp.asarray([7, 6]), -1)
    # Prefix geometry must remain available even though the trailing card can
    # never supply this stage. Its omission must not erase the actual supplier.
    assert bool(jnp.any(route & original))
    assert "Y3" in bob[1]["meanings"]["duplicated"]
    assert "Y3" not in bob[1]["meanings"]["trash"]


@pytest.mark.jax
def test_green_two_supplier_omission_keeps_the_separate_green_one_stage():
    """Omitting G2 removes its own claim while retaining the preceding G1 claim."""
    runtime = _replay(31)
    state = runtime.state
    snapshot = runtime.snapshot()
    donald = _cards(snapshot, 3)
    assert donald[0]["card_id"] == 15
    assert donald[2]["card_id"] == 32
    assert donald[2]["meanings"]["good_touch"] == ["G1"]
    route = (state.route_variant_bits[0] != 0) & (state.route_focus_card_id[0] == 30)
    route &= state.route_prerequisite_identity_masks[0, :, 0] == 1 << 10
    original = jnp.all(state.route_candidate_card_ids[0, :, :2, :2] == jnp.asarray([
        [32, 15], [32, 15],
    ]), axis=(-1, -2))
    # Both original windows survive, but card 15 is a supported supplier only
    # for the G2 stage. Keeping its G1 position must not grant it a G1 claim.
    assert bool(jnp.any(route & original))
    assert "G1" in donald[0]["meanings"]["duplicated"]
    assert "G1" not in donald[0]["meanings"]["trash"]
