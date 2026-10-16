# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve observer uncertainty across genuine overlapping clue histories."""

import numpy as np
import pytest

from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    advance_following,
    assert_runtime_complete,
    runtime_for,
)


EARLIER_GREEN_PREFIX = (
    9, 4, 13, 14, 7, 26, 7, 37, 26, 5, 4, 26, 6, 9, 1, 5,
    6, 41, 0, 6, 44, 5, 8, 1, 6, 20, 0, 27, 4, 1,
)


@pytest.mark.jax
def test_earlier_green_clues_keep_play_save_and_observer_uncertainty() -> None:
    """Keep the original Play/Save alternatives distinct in every actor's view."""
    # This fixture follows the same public cards through four genuine actor turns.
    # Each inspection reads the original retained facts before that actor moves.
    runtime = runtime_for(5)
    runtime.reset(2)
    advance_following(runtime, EARLIER_GREEN_PREFIX[:26])
    for boundary, action in zip(range(26, 30), (0, 27, 4, None), strict=True):
        snapshot = runtime.inspect().snapshot
        assert snapshot["boundary"] == boundary
        assert snapshot["observer_seat"] == boundary % 5
        focus_slot, side_slot = (0, 2) if boundary == 29 else (1, 3)
        focus = snapshot["hands"][3]["cards"][focus_slot]
        side = snapshot["hands"][3]["cards"][side_slot]
        assert (focus["card_id"], side["card_id"]) == (15, 32)
        assert focus["meanings"]["good_touch"] == ["G1", "G2"]
        assert focus["meanings"]["play"] == ["G1"]
        assert focus["meanings"]["critical_save"] == ["G2"]
        assert focus["ready"]["play"] == ([] if boundary < 28 else ["G1"])

        # Emily cannot see her own Green3 or saved Blue5. Her view must retain
        # those extra possibilities without broadening another observer's notes.
        expected_side = (["G1", "G2", "G3", "G5"] if boundary == 29
                         else ["G1", "G2", "G5"])
        assert side["meanings"]["good_touch"] == expected_side
        if boundary >= 28:
            blue = snapshot["hands"][1]["cards"]
            assert blue[3]["meanings"]["play"] == ["B1", "B2"]
            expected_blue = (["B1", "B2", "B3", "B5"] if boundary == 29
                             else ["B1", "B2", "B3"])
            assert blue[1]["meanings"]["good_touch"] == expected_blue
        if action is not None:
            advance_following(runtime, (action,))


def green_boundary(boundary: int = 30):
    """Advance the shared original Yellow history into its Green continuation.

    Args:
        boundary: Original public boundary between sixteen and thirty inclusive.

    Returns:
        Actual runtime after complete selected updates at the requested boundary.

    Raises:
        ValueError: The requested boundary is outside the original continuation.
    """
    # The original prefix owns every earlier clue. A fresh public reset reuses
    # executables without borrowing another test's learned convention state.
    if not 16 <= boundary <= 30:
        raise ValueError("Green continuation requires a boundary from 16 to 30.")
    runtime = runtime_for(5)
    runtime.reset(2)
    advance_following(runtime, EARLIER_GREEN_PREFIX[:boundary])
    return runtime


@pytest.mark.jax
def test_giver_keeps_the_original_green_four_out_of_useful_side_touch() -> None:
    """Retain literal G4 while Alice's original positive note excludes it."""
    # This fixture observes the original side card without rebuilding Alice's clue.
    runtime = green_boundary()
    snapshot = runtime.inspect().snapshot
    assert snapshot["boundary"] == 30
    assert snapshot["observer_seat"] == 0
    side = snapshot["hands"][3]["cards"][2]
    assert side["card_id"] == 32
    assert "G4" in side["grounded"]
    assert side["meanings"]["good_touch"] == ["G1", "G2", "G3", "G5"]
    assert_runtime_complete(runtime)


def assert_retouch_reuses_original_play(before, after, incoming_group: int) -> None:
    """Preserve the earlier group while reusing original15 as an established Play.

    Args:
        before: Genuine original clue bank before the accepted Green retouch.
        after: Actual tracker state returned by that selected operation.
        incoming_group: Public ordinal of the newly accepted original clue.
    """
    # Original group11 permits G1 Play on15; new focus32 may be G1 or G2.
    # The G2 alternative borrows that prior Play instead of inventing a Prompt.
    assert before.focus_card_ids[0, :, 11].tolist() == [15] * 5
    assert after.clues.focus_card_ids[0, :, incoming_group].tolist() == [32] * 5
    routes = after.clues.play_routes
    for observer in range(5):
        identities = np.asarray(routes.identities[0, observer, incoming_group])
        alive = np.asarray(routes.alive[0, observer, incoming_group])
        matching = np.flatnonzero(alive & (identities == 11))
        assert matching.shape == (1,)
        index = (0, observer, incoming_group, int(matching[0]), 0)
        assert int(routes.stage_roles[index]) == 1
        assert int(routes.stage_identity_masks[index]) == 1 << 10
        assert routes.candidate_ids[index].tolist() == [15, -1, -1, -1, -1]

    # The accepted turn advances response windows, but cannot rewrite original
    # geometry or source evidence. Progress flags therefore remain independent.
    original_fields = {
        "play_routes": ("identities", "record_ids", "stage_identity_masks",
                        "stage_roles", "candidate_ids", "conditional"),
        "save_routes": ("identities", "kinds"),
    }
    for bank_name, fields in original_fields.items():
        old = getattr(before, bank_name)
        current = getattr(after.clues, bank_name)
        for field in fields:
            assert np.array_equal(np.asarray(getattr(old, field))[0, :, 11],
                                  np.asarray(getattr(current, field))[0, :, 11])
    for field in ("giver", "target", "kind", "value", "touched_card_ids"):
        assert np.array_equal(np.asarray(getattr(before, field))[0, 11],
                              np.asarray(getattr(after.clues, field))[0, 11])
    for field in ("focus_card_ids", "accepted", "touch_masks", "touch_strength",
                  "touch_dependencies", "side_reserved_masks", "side_reserved_dependencies"):
        assert np.array_equal(np.asarray(getattr(before, field))[0, :, 11],
                              np.asarray(getattr(after.clues, field))[0, :, 11])


@pytest.mark.jax
@pytest.mark.parametrize("boundary, action", ((27, 10), (30, 20)))
def test_original_green_retouches_never_create_a_self_prompt(
    boundary: int, action: int,
) -> None:
    """Keep both original giver controls as Direct Play without new Prompt.

    Args:
        boundary: Cathy's or Alice's real turn in the original public history.
        action: That actor's actual repeated Green clue to Donald.
    """
    # This fixture has two independent continuations. Both inspect the original
    # boundary before accepting the retouch and retaining its same-card roles.
    runtime = green_boundary(boundary)
    before = runtime.state.clues
    incoming_group = int(before.count[0])
    clue = runtime.inspect().snapshot["actions"][action]
    assert clue["legal"] is True
    assert clue["meaning_identities"].get("immediate_play", []) == ["G1"]
    assert clue["meaning_identities"].get("delayed_play", []) == ["G2"]
    assert clue["direct_route"] is True
    assert clue["prompt_route"] is False
    assert clue["finesse_route"] is False
    assert clue["follows"] is True
    assert clue["violations"] is False
    advance_following(runtime, (action,))
    assert_retouch_reuses_original_play(before, runtime.state, incoming_group)

    # The new original side focus remains ambiguous Play. The earlier Play
    # dependency does not become a duty to respond to a self-owned connector.
    focus_slot = 3 if boundary == 27 else 2
    donald = runtime.inspect().snapshot["hands"][3]["cards"]
    assert donald[focus_slot]["card_id"] == 32
    assert donald[focus_slot]["meanings"]["play"] == ["G1", "G2"]
    assert all(card["meanings"]["prompt"] == [] for card in donald)


@pytest.mark.jax
def test_original_blue_side_touch_excludes_only_its_duplicate_meaning() -> None:
    """Keep literal B3 on the older card while its useful meaning becomes B2."""
    # This fixture requires the actual new side touch, not another observer's
    # projected consequence used as a substitute for its independent exclusion.
    runtime = green_boundary()
    advance_following(runtime, (45,))
    snapshot = runtime.inspect().snapshot
    assert snapshot["boundary"] == 31
    assert snapshot["observer_seat"] == 1
    bob = snapshot["hands"][1]["cards"]
    assert (bob[1]["card_id"], bob[3]["card_id"]) == (28, 34)
    assert bob[3]["meanings"]["good_touch"] == ["B1"]
    assert "B3" in bob[1]["grounded"]
    assert bob[1]["meanings"]["good_touch"] == ["B2"]
    assert_runtime_complete(runtime)
