"""Reuse one original waiting Play chain without issuing a new response kind."""

import copy

import pytest

from rl.conventions.h_group import action_diagnostics
from rl.conventions.h_group.hsm_types import CardNoteKind
from tests.src.rl.conventions.h_group import (
    assertion_support, clue_rule_test_support, waiting_connection_test_support)


@pytest.fixture(scope="module")
def waiting_red_three():
    """Share the established current-record producer without editing its result.

    Returns:
        Actual Bob turn after Alice's genuinely accepted Rank3 clue.
    """
    # One shared constructor owns the original input pair and actual first clue.
    return waiting_connection_test_support.two_stage_red_three()


@pytest.mark.jax
@pytest.mark.parametrize("observer", (0, 1, 2), ids=("giver", "supplier", "recipient"))
def test_two_stage_connection_reuses_each_observers_waiting_established_play(
        waiting_red_three, observer):
    """Keep the three observer controls without reissuing Bob's roles.

    Args:
        waiting_red_three: Genuine returned state after the accepted Rank3 clue.
        observer: Original giver, supplier or recipient whose facts are inspected.
    """
    # The clue joins only alternatives within its original relationship. It
    # cannot turn either established supplier into a new Prompt or Finesse.
    state = waiting_red_three.state
    assert assertion_support.card_location(state, 5) == (1, 0)
    assert assertion_support.card_location(state, 6) == (1, 1)
    assert assertion_support.card_location(state, 10) == (2, 0)
    assert int(state.ready.role_masks[0, observer, 2, 0, 0]) == 4
    assert int(state.ready.ready_masks[0, observer, 2, 0, 0]) == 0
    assert state.ready.role_masks[0, observer, 1, :2, 1:3].tolist() == [[0, 0], [0, 0]]
    assert state.capacity_overflow.tolist() == state.unresolved.tolist() == [False]
    if observer == 1:
        assert state.ready.role_masks[0, observer, 1, :2, 0].tolist() == [1, 2]


@pytest.mark.jax
def test_waiting_red_three_supplies_the_next_play_without_becoming_a_prompt(waiting_red_three):
    """Keep the waiting R3 while its actual giver connects Alice's R4.

    Args:
        waiting_red_three: Shared genuine post-Rank3 boundary, kept immutable.
    """
    # Copy the scenario holder only. Immutable authority and tracker arrays are
    # replaced by real moves, so parameterized this fixture keeps its own boundary.
    game = copy.copy(waiting_red_three)
    filler = game.advance(16)
    assert filler.capacity_overflow.tolist() == filler.unresolved.tolist() == [False]
    assert int(game.authority.cur_player_idx[0].argmax()) == 2
    assert int(game.state.ready.role_masks[0, 2, 2, 0, 0]) == 4
    assert int(game.state.ready.ready_masks[0, 2, 2, 0, 0]) == 0
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, 10)
    assert preview.follows.tolist() == [True]
    for name in ("prompt_route", "finesse_route"):
        column = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., column].tolist() == [False]
    assert int(diagnostic.meaning_identities[0, 1]) & 8 == 8
    selected = game.advance(10)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name).tolist()
    assert assertion_support.card_location(game.state, 10) == (2, 0)
    assert int(game.state.ready.role_masks[0, 2, 2, 0, 0]) == 4
    assert int(game.state.ready.role_masks[0, 2, 2, 0, 1]) == 0
    assert int(game.state.ready.ready_masks[0, 2, 2, 0, 0]) == 0
    assert int(game.state.ready.role_masks[0, 0, 0, 0, 0]) & 8 == 8


@pytest.mark.jax
@pytest.mark.parametrize("action", (5, 1, 6), ids=("advance", "discard", "fail"))
def test_two_stage_original_red_supplier_survives_only_the_real_lower_response(action):
    """Keep the original shift, failed response and matching-draw matrix.

    Args:
        action: Actual R1 play, waiting R2 discard, or premature failed R2 play.
    """
    # The already verified shared producer declares the source's old paired
    # Plays, then actually earns Cathy10R3. Reserve the other R2 before reset.
    game = waiting_connection_test_support.two_stage_red_three(draws=(1,))
    assert assertion_support.card_location(game.state, 6) == (1, 1)
    lives = int(game.authority.life_tokens.sum())
    preview = game.evaluate((action,))
    assert preview.follows.tolist() == [[action == 5]]
    selected = game.advance(action)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.state.hand_card_ids[0, 1, -1]) == 15
    assert int(game.authority.player_hands[0, 1, -1].argmax()) == 1
    assert not bool(game.state.literal_positive[0, 15])
    assert not bool((game.state.clues.play_routes.candidate_ids == 15).any())
    inspected = game.inspect_cards()
    assert bool(inspected.complete.card_notes.all())
    assert int(inspected.card_note_masks[0, 2, 0, CardNoteKind.PLAY]) == (
        4 if action == 5 else 0)
    assert int(inspected.ready_masks[0, 2, 0, 0]) == 0
    assert not bool((inspected.card_note_masks[..., CardNoteKind.PROMPT:
                                              CardNoteKind.FINESSE + 1] != 0).any())

    # Only the actual lower R1 response keeps original6, now at Bob's slot0.
    # Removing that same R2 ends the chain despite a physically identical draw.
    if action == 5:
        assert assertion_support.card_location(game.state, 6) == (1, 0)
        assert int(inspected.card_note_masks[0, 1, 0, CardNoteKind.PLAY]) == 2
        assert int(inspected.ready_masks[0, 1, 0, 0]) == 2
        assert int(game.authority.fireworks[0, 0].sum()) == 1
    else:
        assert not bool((game.state.hand_card_ids == 6).any())
        assert int(game.authority.fireworks[0, 0].sum()) == 0
    assert int(game.authority.life_tokens.sum()) == lives - (action == 6)
