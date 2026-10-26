# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Retain original ordered Prompts through genuine public response histories."""

import numpy as np
import pytest

from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    advance_following,
    assert_runtime_complete,
    original_stage,
    runtime_for,
)


GREEN_PROMPT_PREFIX = (
    9, 4, 13, 14, 7, 26, 7, 37, 26, 5, 4, 26, 6, 9, 1, 5,
    6, 41, 0, 6, 44, 5, 8, 1, 6, 20, 0, 27, 4, 1, 45, 7, 0,
)


@pytest.mark.jax
def test_original_green_prompts_keep_their_order_and_readiness() -> None:
    """Permit original G1 while the older original G2 still waits."""

    # The original seed-two history establishes every clue and intervening play.
    runtime = runtime_for(5)
    runtime.reset(2)
    advance_following(runtime, GREEN_PROMPT_PREFIX)
    snapshot = runtime.inspect().snapshot
    assert snapshot["boundary"] == 33
    assert snapshot["observer_seat"] == 3
    first = snapshot["hands"][3]["cards"][2]
    later = snapshot["hands"][3]["cards"][0]
    assert (first["card_id"], later["card_id"]) == (32, 15)
    assert first["meanings"]["good_touch"] == ["G1"]
    assert later["meanings"]["good_touch"] == ["G2"]
    assert first["meanings"]["prompt"] == ["G1"]
    assert later["meanings"]["prompt"] == ["G2"]
    assert first["ready"]["prompt"] == ["G1"]
    assert later["ready"]["prompt"] == []
    assert later["ready"]["play"] == []
    action = snapshot["actions"][6]
    assert action["legal"] is True
    assert action["follows"] is True
    assert action["violations"] is False

    # Its frozen permission must agree with the actual successful original play.
    advance_following(runtime, (6,))
    assert not np.any(np.asarray(runtime.state.hand_card_ids) == 32)
    assert np.any(np.asarray(runtime.state.hand_card_ids) == 15)
    assert int(runtime.state.revealed_identities[0, 32]) == 10
    assert int(runtime.authority.fireworks[2].sum()) == 1


@pytest.mark.jax
def test_original_prompt_response_preserves_possible_ordinary_explanations() -> None:
    """Keep Emily's Three alternatives when Donald could have an ordinary play."""

    # Reset the genuine runtime independently; another test's selected answer
    # cannot become an accidental prerequisite for this response history.
    runtime = runtime_for(5)
    runtime.reset(2)
    advance_following(runtime, GREEN_PROMPT_PREFIX)
    before = runtime.inspect().snapshot
    focus = before["hands"][4]["cards"][1]
    side = before["hands"][4]["cards"][2]
    assert (focus["card_id"], side["card_id"]) == (30, 33)
    assert focus["meanings"]["play"] == ["G3", "B3"]

    # Emily cannot see her own cards. Donald can, so those cards could remove
    # his unsafe alternatives and permit an ordinary Green1 play. Its successful
    # response therefore does not prove which Three explanation he followed.
    advance_following(runtime, (6,))
    after = runtime.inspect().snapshot
    assert after["boundary"] == 34
    assert after["observer_seat"] == 4
    learned_focus = after["hands"][4]["cards"][1]
    learned_side = after["hands"][4]["cards"][2]
    assert (learned_focus["card_id"], learned_side["card_id"]) == (30, 33)
    assert learned_focus["meanings"]["good_touch"] == ["G3", "B3"]
    assert learned_focus["meanings"]["play"] == ["G3", "B3"]
    assert learned_side["meanings"]["good_touch"] == ["G3", "B3"]

    # Knowing either three does not complete its missing two on the fireworks.
    assert all(values == [] for card in (learned_focus, learned_side)
               for values in card["ready"].values())
    for action in (5, 6):
        assert after["actions"][action]["follows"] is False
        assert after["actions"][action]["violations"] is True


@pytest.mark.jax
def test_overlapping_promises_agree_in_each_original_observer_scope() -> None:
    """Keep the same Blue and Green consequences in each original safe view."""
    # This fixture compares original observer knowledge at one unchanged boundary.
    # The real seed-two prefix prepares every cached scope once; reading a
    # foreign scope must not impersonate that observer's future acting turn.
    runtime = runtime_for(5)
    runtime.reset(2)
    advance_following(runtime, GREEN_PROMPT_PREFIX[:31])
    assert int(np.argmax(runtime.authority.cur_player_idx)) == 1
    assert int(runtime.state.hand_card_ids[0, 1, 1]) == 28
    assert int(runtime.state.hand_card_ids[0, 1, 3]) == 34
    assert int(runtime.state.hand_card_ids[0, 3, 0]) == 15
    assert int(runtime.state.hand_card_ids[0, 3, 2]) == 32
    original_state = runtime.state

    # Each independently specified identity belongs to its original owner and
    # slot. A later G2 promise still waits behind the first ready Green Prompt.
    for observer in (0, 1, 2, 3):
        notes = runtime.state.ready.good_touch_masks[0, observer]
        ready = runtime.state.ready.ready_masks[0, observer]
        assert int(notes[1, 1]) == 1 << 21
        assert int(notes[1, 3]) == 1 << 20
        assert int(notes[3, 0]) == 1 << 11
        assert int(notes[3, 2]) == 1 << 10
        assert int(ready[3, 2, 1]) == 1 << 10
        assert int(ready[3, 0, 1]) == 0
    assert runtime.state is original_state


@pytest.mark.jax
def test_refocusing_the_intermediate_green_keeps_the_completed_original_prefix() -> None:
    """Make original G2 a ready Play while its original G3 still waits."""
    # The old White chain becomes the same genuinely completed Green
    # progression. Original32 answered G1; original15 and focus30 remain held.
    runtime = runtime_for(5)
    runtime.reset(2)
    advance_following(runtime, (*GREEN_PROMPT_PREFIX, 6))
    before = runtime.inspect().snapshot
    assert before["boundary"] == 34
    assert before["observer_seat"] == 4
    assert before["board"]["fireworks"]["G"] == 1
    assert int(runtime.state.revealed_identities[0, 32]) == 10
    assert before["hands"][3]["cards"][0]["card_id"] == 15
    assert before["hands"][4]["cards"][1]["card_id"] == 30
    assert before["actions"][44]["follows"] is True
    assert before["actions"][44]["violations"] is False
    advance_following(runtime, (44,))

    # Donald knows his own response needed the Green chain. Other observers
    # retain the possible ordinary explanation and both Three identities.
    # Refocusing original15 never advances the unplayed final Green3 itself.
    expected_focus = {0: (1 << 12) | (1 << 22), 3: 1 << 12,
                      4: (1 << 12) | (1 << 22)}
    for observer in (0, 3, 4):
        roles = runtime.state.ready.role_masks[0, observer]
        ready = runtime.state.ready.ready_masks[0, observer]
        assert int(roles[3, 0, 0]) == 1 << 11
        assert int(ready[3, 0, 0]) == 1 << 11
        assert int(roles[4, 1, 0]) == expected_focus[observer]
        assert int(ready[4, 1, 0]) == 0
        first = original_stage(runtime.state, observer, 30, 12, 10)
        assert 32 in first["candidates"]
        assert first["done"] is True
        assert first["fulfilled_by"] == 32
        later = original_stage(runtime.state, observer, 30, 12, 11)
        assert 15 in later["candidates"]
        assert later["done"] is False
    assert int(runtime.state.hand_card_ids[0, 3, 0]) == 15
    assert int(runtime.state.hand_card_ids[0, 4, 1]) == 30


@pytest.mark.jax
def test_prospective_green_three_reuses_the_same_waiting_green_two_prompt() -> None:
    """Retain future original G2 through prospective and selected G3 admission."""
    # The same-rank R1/R2/R3 chain is tested with its genuine Green
    # counterpart. Neither earlier original supplier has played at this boundary.
    runtime = runtime_for(5)
    runtime.reset(2)
    advance_following(runtime, GREEN_PROMPT_PREFIX)
    state = runtime.state
    assert int(state.hand_card_ids[0, 3, 0]) == 15
    assert int(state.ready.role_masks[0, 3, 3, 0, 1]) == 1 << 11
    assert int(state.ready.ready_masks[0, 3, 3, 0, 1]) == 0
    before = runtime.inspect().snapshot
    clue = before["actions"][10]
    assert clue["legal"] is True
    assert clue["follows"] is True
    assert clue["violations"] is False
    assert clue["meaning_identities"] == {"delayed_play": ["G3"]}
    assert clue["prompt_route"] is True
    assert clue["finesse_route"] is False
    assert runtime.state is state
    advance_following(runtime, (10,))

    # The accepted clue still borrows original15 rather than charging another
    # useful Green2 or promoting it ahead of the unplayed original Green1.
    assert int(runtime.state.hand_card_ids[0, 3, 0]) == 15
    assert int(runtime.state.ready.role_masks[0, 3, 3, 0, 1]) == 1 << 11
    assert int(runtime.state.ready.ready_masks[0, 3, 3, 0, 1]) == 0
    after = runtime.inspect().snapshot
    supplier = after["hands"][3]["cards"][0]
    assert supplier["card_id"] == 15
    assert supplier["meanings"]["prompt"] == ["G2"]
    assert supplier["ready"]["prompt"] == []
    assert after["hands"][4]["cards"][1]["card_id"] == 30
    assert after["hands"][4]["cards"][1]["meanings"]["play"] == ["G3"]
    assert_runtime_complete(runtime)


@pytest.mark.jax
@pytest.mark.parametrize(
    "boundary, allowed, refused, observer", ((31, 7, 5, 1), (33, 6, 4, 3)),
    ids=("independent-blue-play", "current-green-prompt"),
)
def test_waiting_green_two_allows_only_each_actors_supported_first_play(
    boundary: int, allowed: int, refused: int, observer: int,
) -> None:
    """Keep ordinary and current-Prompt permissions separate from future G2.

    Args:
        boundary: Real public turn before the original Green1 response.
        allowed: Original actor's supported immediate card action.
        refused: That actor's unsupported premature two action.
        observer: Real acting physical observer at that original boundary.
    """
    # The independent B1 and current R1 cases become Bob's real B1 and
    # Donald's original G1 Prompt. No nonacting authority is impersonated.
    runtime = runtime_for(5)
    runtime.reset(2)
    advance_following(runtime, GREEN_PROMPT_PREFIX[:boundary])
    if boundary == 31:
        # This fresh side promise still rules out Bob's old B3 possibility.
        # No settled owned B2 protects that possibility as a waiting next step.
        assert int(runtime.state.hand_card_ids[0, 1, 1]) == 28
        assert int(runtime.state.ready.support_masks[0, 1, 1, 1]) == 1 << 21
    snapshot = runtime.inspect().snapshot
    assert snapshot["boundary"] == boundary
    assert snapshot["observer_seat"] == observer
    later = snapshot["hands"][3]["cards"][0]
    assert later["card_id"] == 15
    assert later["meanings"]["prompt"] == ["G2"]
    assert later["ready"]["prompt"] == []
    assert later["ready"]["play"] == []

    # Every comparison consumes the actual catalogue's legal current actions.
    # A visible future role grants no premature response to this or another owner.
    for action, follows, violations in ((allowed, True, False), (refused, False, True)):
        assert snapshot["actions"][action]["legal"] is True
        assert snapshot["actions"][action]["follows"] is follows
        assert snapshot["actions"][action]["violations"] is violations
    assert_runtime_complete(runtime)
