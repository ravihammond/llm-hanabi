# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Establish optional Prompt deferral premises through genuine public events."""

import jax
import numpy as np
import pytest

from tests.src.rl.conventions.h_group.scenario_support import Scenario
from tests.src.rl.hsm_profiler.profiler_generation_test_support import original_stage


def assert_complete(result):
    """Keep actual calculation failure separate from an absent convention fact.

    Args:
        result: Public classification or selected-operation result under inspection.
    """
    # Both public result shapes must report complete work without capacity loss.
    assert not np.any(np.asarray(result.capacity_overflow))
    assert not np.any(np.asarray(result.unresolved))


def blue_prompt_boundary():
    """Reach a held literal-blue B1 beside an independently safe older R1.

    Returns:
        Actual three-player scenario and original R1, B5, B1 and focus IDs.
    """
    # Rank one is learned before the new B1 draw. Its negative information on
    # the old B5 therefore cannot accidentally apply to the replacement card.
    game = Scenario(3, {
        0: (24, 0, 6, 12, 18),
        1: (4, 0, 6, 11, 21),
        2: (2, 3, 7, 17, 23),
    }, draws=(1, 20))
    red_one = int(game.state.hand_card_ids[0, 0, 1])
    blue_five = int(game.state.hand_card_ids[0, 0, 0])
    focus = int(game.state.hand_card_ids[0, 1, 4])
    rejected = game.advance(14)
    assert_complete(rejected)
    assert rejected.follows.tolist() == [False]
    assert rejected.violations.tolist() == [True]
    rank_one = game.advance(25)
    assert_complete(rank_one)
    assert rank_one.follows.tolist() == [True]
    assert rank_one.violations.tolist() == [False]
    assert_complete(game.advance(0))
    assert game.state.early_game.tolist() == [[False, False, False]]
    known = game.evaluate((6,))
    assert_complete(known)
    assert known.follows.tolist() == [[True]]
    assert known.violations.tolist() == [[False]]
    ones = sum(1 << identity for identity in (0, 5, 10, 15, 20))
    grounded = int(game.state.ready.grounded_masks[0, 0, 0, 1])
    assert grounded != 0 and grounded & ~ones == 0
    assert not int(game.state.literal_masks[0, blue_five]) & (1 << 20)

    # A real unrelated removal draws B1; the later rejected blue clue supplies
    # literal information only, so it must not already establish a Play note.
    assert_complete(game.advance(4))
    blue_one = int(game.state.hand_card_ids[0, 0, 4])
    assert (red_one, blue_five, blue_one, focus) == (1, 0, 16, 9)
    assert int(np.argmax(game.authority.player_hands[0, 0, 4])) == 20
    blue = game.advance(19)
    assert_complete(blue)
    assert blue.follows.tolist() == [False]
    assert blue.violations.tolist() == [True]
    assert int(game.state.ready.role_masks[0, 0, 0, 4, 0]) == 0
    return game, (red_one, blue_five, blue_one, focus)


def ready_blue_prompt_boundary():
    """Retain a genuine accepted Blue2 clue with its original ready B1.

    Returns:
        Actual three-player scenario and its independently established original IDs.
    """
    # The producer tracer proved this retouch has value. Every independent
    # deferral still rebuilds that premise through the real selected operation.
    game, originals = blue_prompt_boundary()
    accepted = game.advance(19)
    assert_complete(accepted)
    assert accepted.follows.tolist() == [True]
    assert accepted.violations.tolist() == [False]
    return game, originals


def advance_following_with_preview(game, action):
    """Require a genuine optional action to agree before and after learning.

    Args:
        game: Real authority and returned tracker state before the selected move.
        action: Independently specified legal convention-following action.
    """
    # The original catalogue judges first; the selected operation must freeze
    # that same answer before any reveal or newly learned clue can change it.
    preview = game.evaluate((action,))
    assert_complete(preview)
    assert preview.follows.tolist() == [[True]]
    assert preview.violations.tolist() == [[False]]
    selected = game.advance(action)
    assert_complete(selected)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]


def assert_original_blue_stage(game, blue_one, focus, done):
    """Preserve the same original supplier through waiting and real completion.

    Args:
        game: Actual tracker returned by the intervening public history.
        blue_one: Independently known original B1 supplier ID16.
        focus: Independently known original Bob B2 focus ID9.
        done: Whether the original B1 has actually responded successfully.
    """
    # Current slots may move; original candidate membership and the actual
    # answering ID must continue to describe the same accepted Blue2 meaning.
    stage = original_stage(game.state, 0, focus, 21, 20)
    assert stage["role"] == 2
    assert stage["candidates"] == (blue_one,)
    assert stage["done"] is done
    assert stage["fulfilled_by"] == (blue_one if done else -1)


def advance_incidental_five_clue(game, blue_five, blue_one):
    """Let a legal rejected retouch add literal facts without trusted evidence.

    Args:
        game: Actual Cathy's turn in the three-player deferral history.
        blue_five: Independently known original Alice B5, already touched blue.
        blue_one: Independently known original B1 whose Prompt must survive.
    """
    # This extra seat has no counterpart in the old two-player source. Her
    # off-Chop retouch is not a Save; a rejected clue still tells literal truth.
    preview = game.evaluate((24,))
    assert_complete(preview)
    assert preview.follows.tolist() == [[False]]
    assert preview.violations.tolist() == [[True]]
    accepted = np.asarray(game.state.clues.accepted).copy()
    selected = game.advance(24)
    assert_complete(selected)
    assert selected.follows.tolist() == [False]
    assert selected.violations.tolist() == [True]

    # No observer admits a new trusted group. The old B5 receives its positive
    # rank-five literal while the original B1 receives the actual negative.
    np.testing.assert_array_equal(game.state.clues.accepted, accepted)
    assert int(game.state.literal_masks[0, blue_five]) == 1 << 24
    fives = sum(1 << identity for identity in (4, 9, 14, 19, 24))
    assert not int(game.state.literal_masks[0, blue_one]) & fives
    assert int(game.state.literal_masks[0, blue_one]) & (1 << 20)


def _original_clue_group(bank, group):
    """Copy every original field of one clue while excluding its global count.

    Args:
        bank: Current immutable clue records before or after an unrelated event.
        group: Original clue ordinal whose prescription must remain unchanged.

    Returns:
        Shared and observer-specific fields of that same original clue.
    """
    # Global ordinals and literal knowledge can advance. This old clue's own
    # identities, candidates, progress, evidence and accepting observers cannot.
    shared = ("giver", "target", "kind", "value", "touched_card_ids")
    observed = ("focus_card_ids", "accepted", "touch_masks", "touch_strength",
                "touch_dependencies", "side_reserved_masks", "side_reserved_dependencies")
    result = {name: np.asarray(getattr(bank, name)[0, group]).copy() for name in shared}
    result.update({name: np.asarray(getattr(bank, name)[0, :, group]).copy()
                   for name in observed})
    for name in ("play_routes", "save_routes"):
        result[name] = jax.tree.map(lambda values: np.asarray(values[0, :, group]).copy(),
                                    getattr(bank, name))
    return result


@pytest.mark.jax
def test_genuine_retouch_creates_only_the_new_original_blue_prompt() -> None:
    """Validate the actual held-card premises before adding deferral choices."""
    # The fabricated ready Prompt is replaced by actual public learning.
    game, (_, blue_five, blue_one, focus) = ready_blue_prompt_boundary()
    assert int(game.state.hand_card_ids[0, 1, 4]) == focus
    assert int(game.state.hand_card_ids[0, 0, 4]) == blue_one
    assert int(game.state.hand_card_ids[0, 0, 0]) == blue_five
    assert not int(game.state.literal_masks[0, blue_five]) & (1 << 20)

    # The old negatively clued B5 cannot become a B1 candidate. The actual
    # original focus's Blue2 chain must prescribe only the new original B1.
    stage = original_stage(game.state, 0, focus, 21, 20)
    compatible = tuple(card for card in stage["candidates"]
                       if int(game.state.literal_masks[0, card]) & (1 << 20))
    assert stage["role"] == 2
    assert compatible == (blue_one,)
    assert stage["done"] is False
    assert stage["fulfilled_by"] == -1
    assert game.state.ready.role_masks[0, 0, 0, :, 1].tolist() == [0, 0, 0, 0, 1 << 20]
    assert game.state.ready.ready_masks[0, 0, 0, :, 1].tolist() == [0, 0, 0, 0, 1 << 20]


@pytest.mark.jax
@pytest.mark.parametrize(
    ("alternative", "bob_discard", "prompt_action", "prompt_slot"),
    [(2, 0, 8, 3), (6, 0, 8, 3), (24, 1, 9, 4)],
    ids=["discard", "known-play", "five-save"],
)
def test_other_following_actions_defer_the_same_original_blue_prompt(
    alternative: int, bob_discard: int, prompt_action: int, prompt_slot: int,
) -> None:
    """Keep original B1 through each optional choice and then ready original B2.

    Args:
        alternative: Alice's unrelated Chop, independently safe R1, or Five Save.
        bob_discard: Bob's genuine unprotected Chop after Alice's selected choice.
        prompt_action: Original B1's actual later play action after hand compaction.
        prompt_slot: Independently expected original B1 slot on Alice's next turn.
    """
    # This fixture keeps each action category while replacing its fabricated two-seat
    # route with the tracer's genuine three-seat public clue and original cards.
    game, (_, blue_five, blue_one, focus) = ready_blue_prompt_boundary()
    preview = game.evaluate((alternative, 9))
    assert_complete(preview)
    assert preview.follows.tolist() == [[True, True]]
    assert preview.violations.tolist() == [[False, False]]
    assert_original_blue_stage(game, blue_one, focus, False)

    # Alice postpones her optional response; Bob and Cathy take genuine legal
    # turns before she returns to exactly the same stable-card supplier.
    advance_following_with_preview(game, alternative)
    assert int(game.state.hand_card_ids[0, 0, prompt_slot]) == blue_one
    assert int(game.state.hand_card_ids[0, 1, 4]) == focus
    assert_original_blue_stage(game, blue_one, focus, False)
    advance_following_with_preview(game, bob_discard)
    assert int(game.state.hand_card_ids[0, 1, 3]) == focus
    assert_original_blue_stage(game, blue_one, focus, False)
    advance_incidental_five_clue(game, blue_five, blue_one)
    assert int(np.argmax(game.authority.cur_player_idx[0])) == 0
    assert int(game.state.hand_card_ids[0, 0, prompt_slot]) == blue_one
    assert int(game.state.ready.ready_masks[0, 0, 0, prompt_slot, 1]) == 1 << 20

    # Her original successful B1 response completes its preserved connection;
    # provenance stays retained and the same Bob B2 is now ready to play.
    advance_following_with_preview(game, prompt_action)
    assert not np.any(np.asarray(game.state.hand_card_ids) == blue_one)
    assert int(game.state.revealed_identities[0, blue_one]) == 20
    assert int(game.authority.fireworks[0, 4].sum()) == 1
    assert_original_blue_stage(game, blue_one, focus, True)
    assert int(game.state.hand_card_ids[0, 1, 3]) == focus
    assert int(game.state.ready.role_masks[0, 1, 1, 3, 0]) == 1 << 21
    assert int(game.state.ready.ready_masks[0, 1, 1, 3, 0]) == 1 << 21
    allowed = game.evaluate((8,))
    assert_complete(allowed)
    assert allowed.follows.tolist() == [[True]]
    assert allowed.violations.tolist() == [[False]]


@pytest.mark.jax
def test_unrelated_color_clue_keeps_alices_same_original_blue_prompt() -> None:
    """Preserve the old Prompt when Alice instead gives a truthful bad clue."""
    # This fixture requires an unrelated color action, without requiring that clue
    # to Follow. Yellow16 touches Cathy rather than retouching Bob's B2 focus.
    game, (_, _, blue_one, focus) = ready_blue_prompt_boundary()
    assert (blue_one, focus) == (16, 9)
    assert game.state.hand_card_ids[0, 0, 4].item() == blue_one
    assert game.state.hand_card_ids[0, 1, 4].item() == focus
    assert_original_blue_stage(game, blue_one, focus, False)
    ordinal = int(game.state.clues.count[0])
    original = _original_clue_group(game.state.clues, ordinal - 1)
    literal_before = np.asarray(game.state.literal_masks).copy()
    accepted_before = np.asarray(game.state.clues.accepted).copy()
    preview = game.evaluate((16, 9))
    assert_complete(preview)
    assert preview.follows.tolist() == [[False, True]]
    assert preview.violations.tolist() == [[True, False]]

    # The legal selected clue retains its frozen rejection, learns its public
    # literal information and admits no new trusted meanings or supplier roles.
    selected = game.advance(16)
    assert_complete(selected)
    for field in ("follows", "violations", "capacity_overflow", "unresolved"):
        np.testing.assert_array_equal(getattr(selected, field), getattr(preview, field)[:, 0])
    assert not np.array_equal(game.state.literal_masks, literal_before)
    assert int(game.state.literal_masks[0, 12]) == 31 << 5
    assert bool(game.state.literal_positive[0, 12])
    assert game.state.clues.count.tolist() == [ordinal + 1]
    np.testing.assert_array_equal(game.state.clues.accepted, accepted_before)
    assert not bool(game.state.clues.play_routes.alive[0, :, ordinal].any())
    assert not bool(game.state.clues.save_routes.alive[0, :, ordinal].any())
    assert not bool(game.state.clues.touch_masks[0, :, ordinal].any())

    # Her original B1 and Bob's same B2 remain in place. Every old group field
    # is identical, including the original Prompt kind, order and unfilled duty.
    assert game.state.hand_card_ids[0, 0, 4].item() == blue_one
    assert game.state.hand_card_ids[0, 1, 4].item() == focus
    assert_original_blue_stage(game, blue_one, focus, False)
    after = _original_clue_group(game.state.clues, ordinal - 1)
    for found, wanted in zip(jax.tree.leaves(after), jax.tree.leaves(original), strict=True):
        np.testing.assert_array_equal(found, wanted)
