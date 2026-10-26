"""Infer original Prompt suppliers through genuine public histories."""

import numpy as np
import pytest

from tests.src.rl.conventions.h_group.scenario_support import Scenario
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    assert_runtime_complete,
    catalogue_for,
    inspect_boundary,
    original_stage,
    runtime_for,
)


WHITE_CHAIN_PREFIX = (
    28, 7, 10, 11, 7, 13, 5, 4, 13, 22, 2, 34, 5, 8, 1, 2, 32,
)


def _white_chain_boundary():
    """Reach Cathy's genuine clue boundary without assuming setup compliance.

    Returns:
        Seed-seven runtime carrying every actual public transition.
    """
    # Incidental setup actions establish the deal and knowledge, not expected
    # convention answers. Each returned boundary must nevertheless be complete.
    runtime = runtime_for(5)
    runtime.reset(7)
    for action in WHITE_CHAIN_PREFIX:
        runtime.advance(action)
        assert_runtime_complete(runtime)

    return runtime


def _assert_white_prompt(state, focus, emily, completed):
    """Preserve Emily's original W3 in every observer's retained W4 connection.

    Args:
        state: Actual tracker returned after a genuine public transition.
        focus: Bob's original W4 stable ID.
        emily: Emily's original W3 stable ID.
        completed: Whether Emily has publicly supplied the required W3.
    """
    # Completion changes progress, never the original Prompt's role or member.
    for observer in range(5):
        stage = original_stage(state, observer, focus, 18, 17)
        assert stage["role"] == 2
        assert stage["candidates"] == (emily,)
        assert stage["done"] is completed
        assert stage["fulfilled_by"] == (emily if completed else -1)


@pytest.mark.jax
@pytest.mark.parametrize("clue", (26, 46), ids=("white", "rank-four"))
def test_hidden_white_prompt_survives_a_visible_blind_copy(clue):
    """Let Emily identify and play her W3 after Donald supplies his known W2.

    Args:
        clue: Cathy's actual White or Rank4 clue to Bob's original W4.
    """
    # Cathy sees both copies of W3. Emily must reason from her own old White
    # clue instead of assigning Donald a fresh finesse on his unmarked copy.
    runtime = _white_chain_boundary()
    before = runtime.inspect().snapshot
    assert before["boundary"] == 17
    assert before["actions"][clue]["follows"] is True
    emily = int(runtime.state.hand_card_ids[0, 4, 1])
    donald = int(runtime.state.hand_card_ids[0, 3, 2])
    focus = int(runtime.state.hand_card_ids[0, 1, 2])
    assert runtime.advance(clue) == {"follows": True, "violations": False}
    assert_runtime_complete(runtime)

    # Check Emily before anyone responds: Donald's notebook alone cannot prove
    # she inferred the same supplier. Every actual W4 route names her original.
    _assert_white_prompt(runtime.state, focus, emily, False)
    assert not bool(
        (runtime.state.ready.role_masks[0, :, 3, 2, 2] & (1 << 17)).any())
    assert int(runtime.state.ready.good_touch_masks[0, 4, 4, 1]) == 1 << 17
    assert int(runtime.state.ready.ready_masks[0, 4, 4, 1, 1]) == 0

    # The first response advances the original chain. Hand compaction moves
    # Donald's other W3 but cannot transfer Emily's obligation to that card.
    assert runtime.advance(4) == {"follows": True, "violations": False}
    assert_runtime_complete(runtime)
    assert int(runtime.state.hand_card_ids[0, 3, 1]) == donald
    assert int(runtime.state.hand_card_ids[0, 4, 1]) == emily
    _assert_white_prompt(runtime.state, focus, emily, False)
    after = runtime.inspect().snapshot
    assert after["boundary"] == 19
    assert after["observer_seat"] == 4
    assert after["hands"][4]["cards"][1]["meanings"]["good_touch"] == ["W3"]
    assert after["hands"][4]["cards"][1]["ready"]["prompt"] == ["W3"]
    assert after["hands"][3]["cards"][1]["meanings"]["finesse"] == []
    assert after["actions"][5]["follows"] is True
    assert after["actions"][5]["violations"] is False
    assert runtime.advance(5) == {"follows": True, "violations": False}
    assert_runtime_complete(runtime)
    _assert_white_prompt(runtime.state, focus, emily, True)


def _distributed_prompt_boundary(*, exchange_hidden=False):
    """Earn three literal rank clues before Emily publicly plays the first Red.

    Args:
        exchange_hidden: Swap Bob's unrelated G4 with an undealt G5 copy.

    Returns:
        Alice's genuine boundary with three ambiguous, separate suppliers.
    """
    # All rank clues precede R1, so these cards have no earlier playable chain.
    # The swapped card and undealt counterpart stay concealed from Bob through
    # the clue boundary, while every public setup action and touch stays equal.
    # Cathy's first draw is W4, so the later Rank3 touches only her original R3.
    game = Scenario(5, {
        0: (5, 6, 10, 20), 1: (7, 1, 14 if exchange_hidden else 13, 24),
        2: (8, 2, 11, 23), 3: (9, 3, 12, 21), 4: (15, 16, 4, 0),
    }, draws=(18, 17, 13 if exchange_hidden else 14, 19, 0, 0))
    for action in (29, 36, 0, 45, 7):
        game.advance(action)
        assert_runtime_complete(game)

    return game


def _assert_red_prompt_originals(state, completed):
    """Check every observer retains the same original response chain.

    Args:
        state: Actual returned tracker after the clue or a subsequent response.
        completed: Number of original Red prerequisites already played.
    """
    # Expected IDs come from the independently arranged deal, not from a
    # previously computed tracker answer. Replacement draws cannot join them.
    for observer in range(5):
        for stage, original in enumerate((5, 9, 13)):
            connection = original_stage(state, observer, 18, 4, stage + 1)
            assert connection["role"] == 2
            assert connection["candidates"] == (original,)
            assert connection["done"] is (stage < completed)
            assert connection["fulfilled_by"] == (
                original if stage < completed else -1)


@pytest.mark.jax
def test_distributed_prompts_infer_each_hidden_card_and_advance_in_order():
    """Let Bob, Cathy and Donald successively supply R2, R3 and R4 for Emily."""
    game = _distributed_prompt_boundary()
    assert game.authority.fireworks.sum(axis=-1).tolist() == [[1, 0, 0, 0, 0]]
    for owner, slot in ((1, 1), (2, 0), (3, 1)):
        assert not bool(
            game.state.ready.role_masks[0, owner, owner, slot, :3].any())
    selected = game.advance(47)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert_runtime_complete(game)
    _assert_red_prompt_originals(game.state, 0)

    # Every supplier infers its own hidden identity immediately; only the
    # first unmet rank is ready. The receiver's R5 must wait for all three.
    for owner, slot, identity in ((1, 1, 1), (2, 0, 2), (3, 1, 3)):
        assert int(game.state.ready.support_masks[0, owner, owner, slot]) == (
            1 << identity)
        assert int(game.state.ready.role_masks[0, owner, owner, slot, 1]) == (
            1 << identity)
        assert int(game.state.ready.ready_masks[0, owner, owner, slot, 1]) == (
            1 << identity if owner == 1 else 0)
    assert int(game.state.ready.ready_masks[0, 4, 4, 2, 0]) == 0

    for completed, (owner, slot, action) in enumerate(
            ((1, 1, 5), (2, 0, 4), (3, 1, 5))):
        snapshot = inspect_boundary(
            game.state, game.authority, catalogue_for(5), 6 + completed)
        assert snapshot["observer_seat"] == owner
        assert snapshot["hands"][4]["cards"][2]["ready"]["play"] == []
        assert snapshot["hands"][owner]["cards"][slot]["ready"]["prompt"] == [
            f"R{completed + 2}"]
        assert snapshot["actions"][action]["follows"] is True
        assert snapshot["actions"][action]["violations"] is False
        selected = game.advance(action)
        assert selected.follows.tolist() == [True]
        assert_runtime_complete(game)
        _assert_red_prompt_originals(game.state, completed + 1)

    # Public completion exposes the original focus as a ready Play. The new
    # cards drawn into supplier hands inherit none of those original duties.
    snapshot = inspect_boundary(game.state, game.authority, catalogue_for(5), 9)
    assert snapshot["hands"][4]["cards"][2]["ready"]["play"] == ["R5"]
    assert snapshot["actions"][6]["follows"] is True
    for owner in (1, 2, 3):
        assert not bool(
            game.state.ready.role_masks[0, owner, owner, 3, 1:3].any())
    assert game.advance(6).follows.tolist() == [True]
    assert_runtime_complete(game)


@pytest.mark.jax
def test_prompt_inference_ignores_an_unseen_unrelated_card_exchange():
    """Keep Bob's interpretation equal across an unseen card and deck change."""
    first = _distributed_prompt_boundary()
    changed = _distributed_prompt_boundary(exchange_hidden=True)
    # The exact hidden exchange preserves copies and every observed setup event.
    # Both games obtain their meanings from the real selected clue operation.
    for game in (first, changed):
        assert game.advance(47).follows.tolist() == [True]
        assert_runtime_complete(game)
        _assert_red_prompt_originals(game.state, 0)
    for name in (
            "support_masks", "good_touch_masks", "role_masks", "ready_masks"):
        np.testing.assert_array_equal(
            getattr(first.state.ready, name)[0, 1, 1],
            getattr(changed.state.ready, name)[0, 1, 1])
    for name in (
            "identities", "alive", "stage_roles", "candidate_ids",
            "evidence_allowed"):
        np.testing.assert_array_equal(
            getattr(first.state.clues.play_routes, name)[0, 1],
            getattr(changed.state.clues.play_routes, name)[0, 1])
