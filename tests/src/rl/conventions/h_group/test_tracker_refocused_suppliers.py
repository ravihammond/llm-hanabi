# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Establish original supplier chains before testing actual focus replacement."""

import numpy as np
import pytest

from tests.src.rl.conventions.h_group.refocus_test_support import (
    declared_white_finesse_boundary,
    white_prompt_boundary,
)
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    original_stage,
)


@pytest.mark.jax
def test_genuine_white_clue_establishes_the_original_two_prompt_stages() -> None:
    """Earn original W2 and waiting W3 Prompts before either can be refocused."""
    # The supplied route is replaced by independently arranged cards and
    # actual public clues. The producer must establish both original stages.
    game = white_prompt_boundary()
    assert int(np.argmax(game.authority.cur_player_idx[0])) == 0
    assert game.state.hand_card_ids[0, 2, :2].tolist() == [10, 11]
    assert int(game.state.hand_card_ids[0, 1, 2]) == 8
    roles = game.state.ready.role_masks[0, 0]
    ready = game.state.ready.ready_masks[0, 0]
    assert roles[2, :2, 1].tolist() == [1 << 16, 1 << 17]
    assert ready[2, :2, 1].tolist() == [1 << 16, 0]
    assert int(ready[2, 1, 0]) == 0
    assert int(roles[1, 2, 0]) == 1 << 18
    assert int(ready[1, 2, 0]) == 0

    # These are the same original cards in the retained White4 connection,
    # rather than a second invented route explaining the reported role words.
    assert original_stage(game.state, 0, 8, 18, 16) == {
        "role": 2, "candidates": (10,), "done": False, "fulfilled_by": -1,
    }
    assert original_stage(game.state, 0, 8, 18, 17) == {
        "role": 2, "candidates": (11,), "done": False, "fulfilled_by": -1,
    }
    assert game.state.capacity_overflow.tolist() == [False]
    assert game.state.unresolved.tolist() == [False]


@pytest.mark.jax
def test_focused_white_three_retires_only_its_original_waiting_prompt() -> None:
    """Replace the same W3 duty while its earlier W2 and later W4 still wait."""
    # The prerequisites were earned by the independent genuine producer.
    # The actual rank-three retouch now needs to retire only the touched duty.
    game = white_prompt_boundary()
    original_ids = game.state.hand_card_ids[0].tolist()
    preview = game.evaluate((27,))
    assert preview.follows.tolist() == [[True]]
    assert preview.violations.tolist() == [[False]]
    assert preview.capacity_overflow.tolist() == [[False]]
    assert preview.unresolved.tolist() == [[False]]
    update = game.advance(27)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(update, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert game.state.hand_card_ids[0].tolist() == original_ids
    assert game.authority.cur_player_idx[0].tolist() == [0, 1, 0]

    # Both the giver and the actual next observer keep the original W2 ready,
    # but the newly focused W3 and the old W4 focus remain later obligations.
    for observer in (0, 1):
        roles = game.state.ready.role_masks[0, observer]
        ready = game.state.ready.ready_masks[0, observer]
        assert int(roles[2, 0, 1]) == 1 << 16
        assert int(ready[2, 0, 1]) == 1 << 16
        assert int(roles[2, 1, 0]) == 1 << 17
        assert int(roles[2, 1, 1]) == 0
        assert int(ready[2, 1, 0]) == 0
        assert int(roles[1, 2, 0]) == 1 << 18
        assert int(ready[1, 2, 0]) == 0
    assert original_stage(game.state, 1, 8, 18, 16) == {
        "role": 2, "candidates": (10,), "done": False, "fulfilled_by": -1,
    }


@pytest.mark.jax
def test_declared_white_connection_keeps_its_original_waiting_finesse():
    """Reduce the supplied existing role before testing its real retouch."""
    # Genuine prerequisites leave original14 unclued. The explicitly declared
    # existing group tests role replacement, separately from clue admission.
    game = declared_white_finesse_boundary()
    assert int(np.argmax(game.authority.cur_player_idx[0])) == 0
    assert game.state.hand_card_ids[0, 2].tolist() == [10, 11, 12, 13, 14]
    assert game.state.literal_positive[0, 10:15].tolist() == [True, True, True, True, False]
    roles, ready = game.state.ready.role_masks[0, 0], game.state.ready.ready_masks[0, 0]
    assert int(roles[2, 0, 1]) == 1 << 16
    assert int(ready[2, 0, 1]) == 1 << 16
    assert int(roles[2, 4, 2]) == 1 << 17
    assert int(ready[2, 4, 2]) == 0
    assert int(roles[1, 2, 0]) == 1 << 18
    assert int(ready[1, 2, 0]) == 0
    assert original_stage(game.state, 0, 7, 18, 16) == {
        "role": 2, "candidates": (10,), "done": False, "fulfilled_by": -1,
    }
    assert original_stage(game.state, 0, 7, 18, 17) == {
        "role": 3, "candidates": (14,), "done": False, "fulfilled_by": -1,
    }


@pytest.mark.jax
def test_focused_white_three_retires_only_its_original_waiting_finesse():
    """Replace the waiting blind W3 without skipping its earlier W2."""
    # Current records explicitly supply the old unclued Fin component premise.
    # The real rank-three focus must retain that same original card ID.
    game = declared_white_finesse_boundary()
    ids = game.state.hand_card_ids[0].tolist()
    preview = game.evaluate((27,))
    assert preview.follows.tolist() == [[True]]
    assert preview.violations.tolist() == [[False]]
    assert preview.capacity_overflow.tolist() == [[False]]
    assert preview.unresolved.tolist() == [[False]]
    selected = game.advance(27)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert game.state.hand_card_ids[0].tolist() == ids
    assert bool(game.state.literal_positive[0, 14])

    # Current semantic roles change while the original White4 candidate geometry
    # remains available to its frozen identity relationship and future completion.
    for observer in (0, 1):
        roles, ready = game.state.ready.role_masks[0, observer], game.state.ready.ready_masks[0, observer]
        assert int(roles[2, 4, 2]) == 0
        assert int(roles[2, 4, 0]) == 1 << 17
        assert int(roles[2, 0, 1]) == 1 << 16
        assert int(ready[2, 0, 1]) == 1 << 16
        assert int(ready[2, 4, 0]) == 0
        assert int(roles[1, 2, 0]) == 1 << 18
        assert int(ready[1, 2, 0]) == 0
    assert original_stage(game.state, 1, 7, 18, 17)["candidates"] == (14,)
