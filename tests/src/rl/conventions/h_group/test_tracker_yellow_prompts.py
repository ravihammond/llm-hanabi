# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Retain genuine Yellow Prompt knowledge and original response identities."""

import jax
import jax.numpy as jnp
import pytest

from rl.hsm_profiler import boundary_inspection

from tests.src.rl.conventions.h_group.yellow_prompt_test_support import (
    yellow_prompt_boundary,
)
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    advance_following,
    assert_runtime_complete,
    runtime_for,
)


@pytest.mark.jax
def test_genuine_yellow_prompt_identifies_bobs_original_yellow_cards() -> None:
    """Identify original Y3's current Prompt while preserving original Y5."""
    # This fixture starts at Bob's actual turn after the original accepted history.
    # The shared producer must earn these facts rather than fill a route bank.
    runtime = yellow_prompt_boundary()
    report = runtime.inspect()
    snapshot = report.snapshot
    assert snapshot["boundary"] == 16
    assert snapshot["observer_seat"] == 1
    protected = snapshot["hands"][1]["cards"][1]
    prompted = snapshot["hands"][1]["cards"][2]
    assert (protected["card_id"], prompted["card_id"]) == (6, 7)
    assert protected["meanings"]["good_touch"] == ["Y5"]
    assert prompted["meanings"]["good_touch"] == ["Y3"]
    assert prompted["ready"]["prompt"] == ["Y3"]
    assert report.existing_capacity_overflow is False
    assert_runtime_complete(runtime)


@pytest.fixture(scope="module")
def requested_yellow_actions():
    """Share the actual public requested-action operation for this topology.

    Returns:
        JIT wrapper of the canonical five-player HSM requested-action method.
    """
    # Inspection and selected advancement keep their own production interfaces.
    # This third caller must independently consume the same original boundary.
    return jax.jit(runtime_for(5).machine.evaluate_actions)


@pytest.mark.jax
def test_original_yellow_clue_never_invents_a_higher_prompt() -> None:
    """Keep the original supported Yellow3 clue without a fabricated Yellow4."""
    # This fixture locates the actual colour clue through its canonical description.
    runtime = yellow_prompt_boundary(4)
    report = runtime.inspect()
    assert report.snapshot["observer_seat"] == 4
    action = next(row["action_id"] for row in report.actions
                  if row["description"] == "Clue Yellow to Bob")
    assert action == 14
    clue = report.snapshot["actions"][action]
    assert clue["legal"] is True
    assert clue["meaning_identities"]["delayed_play"] == ["Y3"]
    assert clue["prompt_route"] is False
    assert report.existing_capacity_overflow is False
    assert_runtime_complete(runtime)


@pytest.mark.jax
def test_original_yellow_deductions_survive_every_observer_and_intervening_turn() -> None:
    """Preserve Bob's Y3/Y5 and Emily's Y4 across all original safe scopes."""
    # This fixture reads fixed observer knowledge without changing the acting seat.
    # The two genuine selected moves change Emily's slot, never her original ID.
    runtime = yellow_prompt_boundary(14)
    for boundary, next_action in ((14, 1), (15, 5), (16, None)):
        assert len(runtime.played_actions) == boundary
        assert_runtime_complete(runtime)
        emily_slot = 3 if boundary == 14 else 2
        assert runtime.state.hand_card_ids[0, 1, 1:3].tolist() == [6, 7]
        assert int(runtime.state.hand_card_ids[0, 4, emily_slot]) == 23
        for observer in (1, 4, 0):
            facts = runtime.state.ready
            assert int(facts.good_touch_masks[0, observer, 1, 2]) == 1 << 7
            assert int(facts.good_touch_masks[0, observer, 1, 1]) == 1 << 9
            assert int(facts.good_touch_masks[0, observer, 4, emily_slot]) == 1 << 8
            assert int(facts.role_masks[0, observer, 4, emily_slot, 0]) == 1 << 8
        if next_action is not None:
            advance_following(runtime, (next_action,))

    # The real current observer publishes the same roles while retaining wider
    # literal possibilities for both original hidden-owner modelled cards.
    snapshot = runtime.inspect().snapshot
    assert snapshot["observer_seat"] == 1
    bob = snapshot["hands"][1]["cards"]
    emily = snapshot["hands"][4]["cards"][2]
    assert bob[2]["meanings"]["good_touch"] == ["Y3"]
    assert bob[1]["meanings"]["good_touch"] == ["Y5"]
    assert emily["meanings"]["good_touch"] == ["Y4"]
    assert bob[2]["ready"]["prompt"] == ["Y3"]
    assert bob[2]["grounded"] == ["Y2", "Y3", "Y4", "Y5"]
    assert emily["grounded"] == ["Y2", "Y3", "Y4", "Y5"]


@pytest.mark.jax
def test_original_yellow_response_moves_cards_without_transferring_its_role(
    requested_yellow_actions,
) -> None:
    """Agree across all public callers and leave the replacement unpromised.

    Args:
        requested_yellow_actions: Actual shared canonical requested-action method.
    """
    # This fixture requires an independent narrow classification, not a second
    # read of the catalogue's result. Authority supplies the actual legality.
    runtime = yellow_prompt_boundary()
    before = runtime.inspect().snapshot
    assert before["required_finesse_cards"] == []
    assert before["actions"][6]["follows"] is True
    assert (before["hands"][1]["cards"][2]["card_id"],
            before["hands"][1]["cards"][3]["card_id"]) == (7, 22)
    _, _, legal = boundary_inspection.acting_legal(
        runtime.environment, runtime.authority)
    assert bool(legal[6])
    narrow = requested_yellow_actions(
        runtime.state, boundary_inspection.batch(runtime.authority),
        jnp.asarray([[6]], jnp.int32), legal[None, 6:7].astype(jnp.bool_))
    assert narrow.follows.tolist() == [[True]]
    assert narrow.violations.tolist() == [[False]]
    assert narrow.capacity_overflow.tolist() == [[False]]
    assert narrow.unresolved.tolist() == [[False]]

    # The genuine original Y3 response removes only original7. Original22 moves
    # left and newly drawn original28 receives neither its Prompt nor Good Touch.
    advance_following(runtime, (6,))
    after = runtime.inspect().snapshot
    assert after["observer_seat"] == 2
    bob = after["hands"][1]["cards"]
    assert all(card["card_id"] != 7 for card in bob)
    assert bob[2]["card_id"] == 22
    assert bob[3]["card_id"] == 28
    assert all(card["meanings"]["prompt"] == [] for card in bob)
    assert bob[3]["meanings"]["good_touch"] == []
    assert bob[1]["card_id"] == 6
    assert bob[1]["meanings"]["good_touch"] == ["Y5"]
    emily = after["hands"][4]["cards"][2]
    assert emily["card_id"] == 23
    assert emily["ready"]["play"] == ["Y4"]
