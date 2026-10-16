"""Condition original supplier colors without losing independent focus Saves."""

import copy

import pytest

from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import recipient_meaning_test_support


def _reclued_original_one(color):
    """Apply Rank2 and the supplier's real color in the actual three-seat cycle.

    Args:
        color: Physical red, white or blue of the original ambiguous One.

    Returns:
        Natural Alice boundary after the complete public refinement history.
    """
    # The shared history earns Bob's One through public clues. Cathy W2 is the
    # original source's explicitly supplied nonpositive unary, not a new role.
    game = recipient_meaning_test_support.unknown_one_with_declared_white_two(color)
    first = game.advance(21)
    assert first.follows.tolist() == [True]
    assert first.violations.tolist() == [False]
    assert first.capacity_overflow.tolist() == first.unresolved.tolist() == [False]
    categories, _ = recipient_meaning_test_support.recipient_categories(
        game.state, game.authority)
    assert categories[0, :, 0, 0].tolist() == [2099266] * 3
    assert categories[0, :, 0, 4].tolist() == [2097154] * 3

    # Rank2 spends the last token. Bob discards his unrelated original G5 to
    # refund one without moving the focus5 or supplier6; Cathy can then act.
    filler = game.advance(4)
    assert filler.capacity_overflow.tolist() == filler.unresolved.tolist() == [False]
    assert game.state.hand_card_ids[0, 1, :2].tolist() == [5, 6]
    assert int(game.authority.cur_player_idx[0].argmax()) == 2
    preview = game.evaluate((15 + color,))
    selected = game.advance(15 + color)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.state.literal_masks[0, 6]) == 1 << (5 * color)
    if color == 3:
        # This fixture separately requires this White refinement to be following;
        # the other colors assert the public conditioning law alone.
        assert selected.follows.tolist() == [True]
        assert selected.violations.tolist() == [False]
    return game


@pytest.fixture(scope="module", params=(0, 3, 4), ids=("red", "white", "blue"))
def reclued_original_one(request):
    """Share one real color-refinement history across its observer controls.

    Args:
        request: Red, white or blue color of the original ambiguous supplier.

    Returns:
        Natural Alice boundary after Cathy's truthful original-supplier clue.
    """
    # Each color owns a separate actual history. Observer checks only read its
    # returned arrays; they never impersonate a seat by changing the actor.
    return _reclued_original_one(request.param), request.param


@pytest.mark.jax
@pytest.mark.parametrize("observer", (0, 1, 2), ids=("giver", "recipient", "third"))
def test_literal_connector_color_removes_only_its_incompatible_meanings(
        reclued_original_one, observer):
    """Keep immediate Plays and independent Saves after the original One narrows.

    Args:
        reclued_original_one: Real selected clues and their unchanged original IDs.
        observer: Original giver, recipient or third player's knowledge scope.
    """
    # Historical conditional_established787 has all nine color/observer cases.
    # The supplier's positive color also excludes that color from Bob's untouched
    # focus; its matching delayed meaning and matching Save both disappear.
    scenario, color = reclued_original_one
    categories, ready = recipient_meaning_test_support.recipient_categories(
        scenario.state, scenario.authority)
    saves = 2097154 & ~(1 << (5 * color + 1))
    assert int(categories[0, observer, 0, 0]) == 2112
    assert int(ready[0, observer, 0, 0]) == 2112
    assert int(categories[0, observer, 0, 4]) == saves
    assert categories[0, observer, 1, 1:3].tolist() == [0, 0]
    assert scenario.state.hand_card_ids[0, 1, :2].tolist() == [5, 6]
    assert int(scenario.authority.cur_player_idx[0].argmax()) == 0
    assert scenario.state.capacity_overflow.tolist() == [False]
    assert scenario.state.unresolved.tolist() == [False]


@pytest.mark.jax
@pytest.mark.parametrize("reclued_original_one", (3,), indirect=True, ids=("white",))
def test_white_connector_refinement_keeps_saves_that_still_veto_play(
        reclued_original_one):
    """Discard incompatible delayed meanings without promoting independent Saves.

    Args:
        reclued_original_one: Actual accepted Rank2 and White original-card clues.
    """
    # The White branch shares the original producer with787. Its initial
    # dependent Red/Blue Plays were asserted before the accepted color refined
    # supplier6; immediate Y2/G2 and independent R2/B2 Saves remain afterward.
    scenario, color = reclued_original_one
    assert color == 3
    scenario = copy.copy(scenario)
    filler = scenario.advance(4)
    assert filler.capacity_overflow.tolist() == filler.unresolved.tolist() == [False]
    assert int(scenario.authority.cur_player_idx[0].argmax()) == 1
    assert scenario.state.hand_card_ids[0, 1, :2].tolist() == [5, 6]
    boundary = scenario.inspect_cards()
    focus = boundary.card_note_masks[0, 1, 0]
    assert int(focus[hsm_types.CardNoteKind.PLAY]) == 2112
    assert int(focus[hsm_types.CardNoteKind.TWO_SAVE]) == 2097154
    assert int(boundary.ready_masks[0, 1, 0, 0]) == 2112
    supplier = boundary.card_note_masks[0, 1, 1]
    assert int(supplier[hsm_types.CardNoteKind.PROMPT]) == 0
    assert int(supplier[hsm_types.CardNoteKind.FINESSE]) == 0

    # Bob really is next. A ready subset cannot authorize the same original
    # focus while a compatible independent future-R2/B2 protection still holds.
    answer = scenario.evaluate((5,))
    assert answer.follows.tolist() == [[False]]
    assert answer.violations.tolist() == [[True]]
    assert answer.capacity_overflow.tolist() == answer.unresolved.tolist() == [[False]]


@pytest.mark.jax
@pytest.mark.parametrize("color", (0, 3, 4), ids=("red", "white", "blue"))
def test_original_connector_success_preserves_independent_save_vetoes(color):
    """Advance only admitted Plays when the matching original One succeeds.

    Args:
        color: Every original red, white or blue supplier-response control.
    """
    # This fixture shares the established ambiguous One and independent W2 unary.
    # Current duplicate-focus admission excludes W2 from the first new Play;
    # a later successful White1 cannot resurrect that rejected interpretation.
    scenario = recipient_meaning_test_support.unknown_one_with_declared_white_two(color)
    first = scenario.advance(21)
    assert first.follows.tolist() == [True]
    assert first.capacity_overflow.tolist() == first.unresolved.tolist() == [False]
    assert scenario.state.hand_card_ids[0, 1, :2].tolist() == [5, 6]
    preview = scenario.evaluate((6,))
    assert preview.follows.tolist() == [[True]]

    # Bob's actual successful original6 supplies its public color. The revealed
    # stable ID leaves his hand while the old focus5 remains the same card.
    played = scenario.advance(6)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(played, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert played.violations.tolist() == [False]
    assert played.capacity_overflow.tolist() == played.unresolved.tolist() == [False]
    assert int(scenario.state.revealed_identities[0, 6]) == 5 * color
    assert 6 not in scenario.state.hand_card_ids[0, 1].tolist()
    board = [int(color == 0), 1, 1, int(color == 3), int(color == 4)]
    assert scenario.authority.fireworks.sum(-1).tolist() == [board]

    # Two real unrelated side-card discards reach Bob's next turn. They retain
    # both the original focus and each independent unready Red2/Blue2 Save.
    for _ in range(2):
        filler = scenario.advance(4)
        assert filler.capacity_overflow.tolist() == filler.unresolved.tolist() == [False]
    assert int(scenario.authority.cur_player_idx[0].argmax()) == 1
    assert int(scenario.state.hand_card_ids[0, 1, 0]) == 5
    boundary = scenario.inspect_cards()
    focus = boundary.card_note_masks[0, 1, 0]
    ready = 2112 | (0 if color == 3 else 1 << (5 * color + 1))
    independent = 2097154 & ~(1 << (5 * color + 1))
    assert int(focus[hsm_types.CardNoteKind.PLAY]) == ready
    assert int(boundary.ready_masks[0, 1, 0, 0]) == ready
    assert int(focus[hsm_types.CardNoteKind.TWO_SAVE]) & independent == independent
    answer = scenario.evaluate((5,))
    assert answer.follows.tolist() == [[False]]
    assert answer.violations.tolist() == [[True]]
    assert answer.capacity_overflow.tolist() == answer.unresolved.tolist() == [[False]]
