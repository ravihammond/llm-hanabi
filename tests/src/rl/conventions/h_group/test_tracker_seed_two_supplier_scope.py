"""Preserve original supplier membership in the genuine seed-two histories."""

import numpy as np
import pytest

from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    advance_following, original_stage, runtime_for,
)


_ACTIONS = (
    9, 4, 13, 14, 7, 26, 7, 37, 26, 5, 4, 26, 6, 9, 1, 5,
    6, 41, 0, 6, 44, 5, 8, 1, 6, 20, 0, 27, 4, 1, 45,
)


@pytest.fixture(scope="module")
def original_supplier_boundaries():
    """Advance the shared original public history once and retain both scopes.

    Returns:
        Immutable returned tracker states and canonical snapshots at14 and31.
    """
    # Each selected move earns its own facts. The snapshots are observations of
    # those returned states, never captured answers supplied to the tracker.
    runtime = runtime_for(5)
    runtime.reset(2)
    boundaries = {}
    for boundary, action in enumerate(_ACTIONS, start=1):
        advance_following(runtime, (action,))
        if boundary in (14, 31):
            boundaries[boundary] = (runtime.state, runtime.inspect().snapshot)
    return boundaries


@pytest.mark.jax
def test_trailing_original_yellow_five_keeps_the_preceding_yellow_three_supplier(
        original_supplier_boundaries):
    """Keep original7's Y3 separate from trailing original6's duplicate domain.

    Args:
        original_supplier_boundaries: Genuine seed-two states and inspections.
    """
    # Source seed_two_supplier51 keeps [7,6] as historical reader membership.
    # An incompatible trailing candidate cannot erase the independent Y3 fact.
    state, snapshot = original_supplier_boundaries[14]
    bob = snapshot["hands"][1]["cards"]
    assert [bob[slot]["card_id"] for slot in (1, 2)] == [6, 7]
    assert bob[2]["meanings"]["good_touch"] == ["Y3"]
    bank = state.clues
    routes = bank.play_routes
    groups = np.asarray(bank.accepted[0, 0]) & (
        np.asarray(bank.focus_card_ids[0, 0]) == 23)
    lanes = groups[:, None] & np.asarray(routes.alive[0, 0])
    lanes &= np.asarray(routes.stage_identity_masks[0, 0, :, :, 0]) == 128
    originals = np.all(np.asarray(routes.candidate_ids[0, 0, :, :, 0, :2]) == (7, 6), axis=-1)
    assert bool(np.any(lanes & originals))
    assert "Y3" in bob[1]["meanings"]["duplicated"]
    assert "Y3" not in bob[1]["meanings"]["trash"]
    assert state.capacity_overflow.tolist() == state.unresolved.tolist() == [False]


@pytest.mark.jax
def test_original_green_one_and_two_stages_keep_separate_supplier_claims(
        original_supplier_boundaries):
    """Keep both original windows while only original32 independently supplies G1.

    Args:
        original_supplier_boundaries: Genuine seed-two states and inspections.
    """
    # Source seed_two_supplier71 no longer asks a fresh omitted-target solve.
    # The actual original stage records and independent duplicate fact suffice.
    state, snapshot = original_supplier_boundaries[31]
    donald = snapshot["hands"][3]["cards"]
    assert [donald[slot]["card_id"] for slot in (0, 2)] == [15, 32]
    assert donald[2]["meanings"]["good_touch"] == ["G1"]
    for required in (10, 11):
        stage = original_stage(state, 0, 30, 12, required)
        assert stage["candidates"] == (32, 15)
        assert stage["done"] is False
    assert "G1" in donald[0]["meanings"]["duplicated"]
    assert "G1" not in donald[0]["meanings"]["trash"]
    assert state.capacity_overflow.tolist() == state.unresolved.tolist() == [False]
