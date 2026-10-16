"""Reuse an established Play before adding the next original Prompt stage."""

import pytest

from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    advance_following, runtime_for,
)


def _original_established_yellow_boundary():
    """Replay the original public history establishing Y2 before Y3 and Y4.

    Returns:
        Genuine next Bob boundary after Alice's accepted original Y4 clue.
    """
    # Reset the actual environment, then retain only returned selected states.
    # No stored identity or permission is supplied to the connection producer.
    runtime = runtime_for(5)
    runtime.reset(0)
    advance_following(runtime, (28, 7, 9, 4, 14, 46))
    return runtime


def _original_established_blue_boundary():
    """Select the original Blue clue after Bob answers his established Y2.

    Returns:
        Genuine Donald boundary and the frozen preceding Blue clue preview.
    """
    # The shared six-move history has already earned Bob's Y2 permission.
    # His real response leaves Cathy to reuse the original Blue One supplier.
    runtime = _original_established_yellow_boundary()
    advance_following(runtime, (4,))
    clue = runtime.inspect().snapshot["actions"][12]
    advance_following(runtime, (12,))
    return runtime, clue


@pytest.mark.jax
def test_established_yellow_two_precedes_the_new_yellow_three_prompt():
    """Keep the real Y2 Play, Y3 Prompt and waiting Y4 roles distinct."""
    # Source established_connections232 reaches the actual selected Y4 clue.
    # The original six moves establish its supplier permissions through play.
    runtime = _original_established_yellow_boundary()
    report = runtime.inspect()
    snapshot = report.snapshot
    assert snapshot["boundary"] == 6
    assert snapshot["observer_seat"] == 1
    bob = snapshot["hands"][1]["cards"][0]
    donald = snapshot["hands"][3]["cards"][1]
    emily = snapshot["hands"][4]["cards"][0]
    assert bob["meanings"]["play"] == ["Y2"]
    assert bob["meanings"]["prompt"] == []
    assert donald["meanings"]["prompt"] == ["Y3"]
    assert donald["meanings"]["good_touch"] == ["Y3"]
    assert emily["meanings"]["play"] == ["Y4"]

    # Y4 is excluded from Donald's supported identity by this original Prompt;
    # that exclusion is not a claim that Emily's live Y4 is public Trash.
    assert int(runtime.state.ready.support_masks[0, 1, 3, 1]) == 1 << 7
    assert snapshot["actions"][19]["direct_route"] is False
    actions = {action["action_id"]: action for action in report.actions}
    response = actions[4]
    reasons = {fact["label"]: fact["established"]
               for fact in response["explanations"][0]["facts"]}
    assert response["follows"] is True
    assert response["violations"] is False
    assert reasons["Direct"] is True
    assert reasons["Prompt"] is False
    assert runtime.state.capacity_overflow.tolist() == [False]
    assert runtime.state.unresolved.tolist() == [False]
    assert report.hsm_call_count == 1


@pytest.mark.jax
@pytest.mark.parametrize("observer", (1, 3), ids=("supplier", "recipient"))
def test_actual_blue_connection_reuses_the_established_one_without_a_prompt(observer):
    """Narrow the original B1 supplier while leaving its B2 focus waiting.

    Args:
        observer: Original Bob or Donald reader of the established connection.
    """
    # Source established_connections126 keeps both original observer controls.
    # Actual selected Blue admission, not a merely possible lane, creates B1.
    runtime, clue = _original_established_blue_boundary()
    assert clue["follows"] is True
    assert clue["violations"] is False
    assert clue["direct_route"] is True
    assert clue["prompt_route"] is False
    facts = runtime.state.ready
    assert int(facts.grounded_masks[0, observer, 1, 1]) == 1082369
    assert int(facts.good_touch_masks[0, observer, 1, 1]) == 1 << 20
    assert int(facts.role_masks[0, observer, 1, 1, 0]) == 1 << 20
    assert int(facts.role_masks[0, observer, 1, 1, 1]) == 0
    assert runtime.state.capacity_overflow.tolist() == [False]
    assert runtime.state.unresolved.tolist() == [False]

    # Donald now actually acts. His canonical view retains the supplier's
    # public G1 Trash beside live B1 and keeps his own original B2 unready.
    snapshot = runtime.inspect().snapshot
    assert snapshot["boundary"] == 8
    assert snapshot["observer_seat"] == 3
    bob = snapshot["hands"][1]["cards"][1]
    assert bob["meanings"]["trash"] == ["G1"]
    donald = snapshot["hands"][3]["cards"][0]
    assert donald["meanings"]["play"] == ["B2"]
    assert donald["ready"]["play"] == []
