# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check indirect Good Touch through real profiler boundaries."""

import dataclasses

import jax
import jax.numpy as jnp
import pytest

from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler import report_text
from rl.hsm_profiler.runtime import BoundaryRuntime
from tests.src.rl.hsm_profiler import profiler_test_support


@pytest.mark.jax
def test_finesse_respects_the_givers_existing_good_touch() -> None:
    """Reject an indirect duplicate of the giver's possible promised card."""
    # Alice's opening clue gives Bob three protected, unidentified ones.
    config = dataclasses.replace(
        profiler_test_support.boundary_config(num_players=5), seed=1
    )
    runtime = BoundaryRuntime(config, measure=False)
    runtime.advance(28)

    # The W2 focus is useful, but its new W1 connector is unsafe for Bob.
    report = runtime.inspect()
    action = next(
        item for item in report.snapshot["actions"] if item["action_id"] == 26
    )
    assert action["follows"] is False
    assert action["violations"] is True
    assert action["rules"]["good_touch"]["follows"] is False
    assert action["rules"]["good_touch"]["violations"] is True
    assert action["focus_good_touch"] is True
    assert not report.existing_capacity_overflow

    # Training's narrow query must agree with the complete profiler catalogue.
    result = jax.jit(runtime.machine.evaluate_actions)(
        runtime.state,
        boundary_inspection.batch(runtime.authority),
        jnp.asarray([[26]], dtype=jnp.int32),
        jnp.asarray([[True]]),
    )
    assert result.follows.tolist() == [[False]]
    assert result.violations.tolist() == [[True]]
    assert result.capacity_overflow.tolist() == [[False]]

    # A physically legal bad clue still teaches White, but no trusted connection.
    selected = runtime.advance(26)
    assert selected == {"follows": False, "violations": True}
    after = runtime.inspect()
    assert bool(runtime.authority.colors_revealed[0, 2, 3])
    assert after.snapshot["hands"][0]["cards"][2]["meanings"]["play"] == []
    assert after.snapshot["hands"][4]["cards"][3]["meanings"]["finesse"] == []


@pytest.mark.jax
def test_reported_blue_completion_agrees_across_catalogue_training_and_advance():
    """Accept Emily's original blue completion and retain Donald's trash side."""
    # Replay precisely the user's boundary rather than synthesizing its old clues.
    prefix = (
        28, 4, 21, 45, 7, 6, 5, 33, 40, 6, 41, 5, 6, 19, 6, 19, 7, 0,
        7, 23, 7, 6, 0, 7, 29, 7, 0, 35, 5, 4, 2, 19, 0, 7,
    )
    config = dataclasses.replace(
        profiler_test_support.boundary_config(num_players=5), seed=1
    )
    runtime = BoundaryRuntime(config, measure=False)
    for action_id in prefix:
        runtime.advance(action_id)
    report = runtime.inspect()
    action = next(row for row in report.snapshot["actions"] if row["action_id"] == 27)

    # Existing canonical fields carry both independent acceptance facts.
    for flag in ("follows", "finesse_route", "good_touch", "focus_good_touch",
                 "save_principle", "minimum_value"):
        assert action[flag] is True
    assert action["violations"] is False
    assert action["meaning_identities"] == {"delayed_play": ["B5"]}
    assert action["rules"]["good_touch"] == {"follows": True, "violations": False}
    assert not report.existing_capacity_overflow
    assert report.hsm_call_count == 1
    result = jax.jit(runtime.machine.evaluate_actions)(
        runtime.state, boundary_inspection.batch(runtime.authority),
        jnp.asarray([[27]]), jnp.asarray([[True]]),
    )
    assert result.follows.tolist() == [[True]]
    assert result.violations.tolist() == [[False]]
    assert result.capacity_overflow.tolist() == [[False]]

    # The unchanged renderer and real selected action consume those same facts.
    rendered = report_text.render_boundary(report)
    assert "Clue Blue to Donald (27)  ✓ FOLLOWS" in rendered
    assert "Meaning: Play ✓ (delayed B5)" in rendered
    assert "Good Touch ✓, Good Touch Focus ✓, Save Principle ✓" in rendered
    assert runtime.advance(27) == {"follows": True, "violations": False}
    after = runtime.inspect()
    cards = after.snapshot["hands"][3]["cards"]
    assert cards[0]["meanings"]["play"] == ["B5"]
    assert cards[0]["ready"]["play"] == []
    assert cards[2]["meanings"]["good_touch"] == []
    assert cards[2]["meanings"]["play"] == []


@pytest.mark.jax
@pytest.mark.parametrize("boundary,action_id", [(23, 13), (24, 8)])
def test_red_chop_save_preserves_its_good_touch_violation(boundary, action_id):
    """Keep the reported bad side touch while accepting the protected red four.

    Args:
        boundary: Donald's or Emily's decision in the supplied seed-one prefix.
        action_id: That actor's canonical red clue to Alice.
    """
    # Replay the exact shared history; the extra play reaches Emily's decision.
    prefix = (
        28, 4, 21, 45, 7, 6, 5, 33, 40, 6, 41, 5, 6, 19, 6, 19, 7, 0,
        7, 23, 7, 6, 0, 7,
    )
    config = dataclasses.replace(
        profiler_test_support.boundary_config(num_players=5), seed=1
    )
    runtime = BoundaryRuntime(config, measure=False)
    for selected in prefix[:boundary]:
        runtime.advance(selected)
    report = runtime.inspect()
    action = report.snapshot["actions"][action_id]

    # The canonical rule violation remains independent of the final permission.
    assert action["rules"]["good_touch"] == {"follows": False, "violations": True}
    assert action["save_principle"] is True
    assert action["necessary_save_exception"] is True
    assert action["follows"] is True and action["violations"] is False
    sides = {card["card_id"] for card in action["side_bad_touch_cards"]}
    assert sides
    result = jax.jit(runtime.machine.evaluate_actions)(
        runtime.state, boundary_inspection.batch(runtime.authority),
        jnp.asarray([[action_id]]), jnp.asarray([[True]]),
    )
    assert result.follows.tolist() == [[True]]
    assert result.violations.tolist() == [[False]]
    assert result.capacity_overflow.tolist() == [[False]]

    # Real advancement teaches the clue without promising its bad side cards.
    assert runtime.advance(action_id) == {"follows": True, "violations": False}
    after = runtime.inspect()
    for hand in after.snapshot["hands"]:
        for card in hand["cards"]:
            if card["card_id"] in sides:
                assert card["meanings"]["good_touch"] == []
    assert not after.existing_capacity_overflow


@pytest.mark.jax
@pytest.mark.parametrize("action_id,follows", [(17, False), (35, True)])
def test_duplicate_blue_three_removes_save_without_changing_good_touch(action_id, follows):
    """Keep the rank-three exception while removing duplicate Play protection.

    Args:
        action_id: Cathy's blue or rank-three clue to Emily at boundary 27.
        follows: Whether the clue independently satisfies Good Touch.
    """
    # Cathy sees both blue threes, even though Emily cannot see her own cards.
    prefix = (
        28, 4, 21, 45, 7, 6, 5, 33, 40, 6, 41, 5, 6, 19, 6, 19, 7, 0,
        7, 23, 7, 6, 0, 7, 29, 7, 0,
    )
    config = dataclasses.replace(
        profiler_test_support.boundary_config(num_players=5), seed=1
    )
    runtime = BoundaryRuntime(config, measure=False)
    for selected in prefix:
        runtime.advance(selected)
    action = runtime.inspect().snapshot["actions"][action_id]

    # Losing protection does not veto the separate rank-three touch exception.
    assert action["save_principle"] is False
    assert action["rules"]["save_principle"]["follows"] is False
    assert action["rules"]["good_touch"] == {
        "follows": follows, "violations": not follows,
    }
    assert action["follows"] is follows
    assert action["violations"] is not follows
    result = jax.jit(runtime.machine.evaluate_actions)(
        runtime.state, boundary_inspection.batch(runtime.authority),
        jnp.asarray([[action_id]]), jnp.asarray([[True]]),
    )
    assert result.follows.tolist() == [[follows]]
    assert result.violations.tolist() == [[not follows]]
    assert result.capacity_overflow.tolist() == [[False]]

    # Real selected advancement must use the same independent rule verdict.
    assert runtime.advance(action_id) == {
        "follows": follows, "violations": not follows,
    }
    assert not runtime.inspect().existing_capacity_overflow


@pytest.mark.jax
def test_save_uniqueness_preserves_the_resolved_green_three_play():
    """Retain Emily's G3 after Cathy's G2 answers Bob's green finesse."""
    # Bob's clue has G2/G3 alternatives whose Save eligibility can differ.
    prefix = (
        28, 7, 9, 4, 14, 46, 4, 12, 5, 26, 16, 5, 0, 7, 4, 23, 31, 6,
        2, 7, 29, 7, 5, 2, 13, 0, 20, 7, 2,
    )
    config = profiler_test_support.boundary_config(num_players=5)
    runtime = BoundaryRuntime(config, measure=False)
    for selected in prefix:
        runtime.advance(selected)

    # Different protection flags must not break the linked Play interpretation.
    action = runtime.inspect().snapshot["actions"][5]
    assert action["known_playable"] is True
    assert action["follows"] is True
    assert action["violations"] is False
    assert runtime.advance(5) == {"follows": True, "violations": False}
    assert not runtime.inspect().existing_capacity_overflow
