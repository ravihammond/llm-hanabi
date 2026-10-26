"""Keep earlier named protection when a later clue focuses a different original card."""

import pytest

from tests.src.rl.conventions.h_group import (
    clue_rule_test_support, recipient_meaning_test_support, scenario_support)


@pytest.fixture(scope="module")
def color_critical_boundary():
    """Establish the original R4 protection through actual public events.

    Returns:
        Genuine scenario with Red2 played, one R4 discarded and Cathy knowing R3.
    """
    # The extra R4 starts in Cathy's hand so its actual discard establishes the
    # last-copy condition. Real plays leave the exact original source hands.
    scenario = scenario_support.Scenario(
        3, {0: (0, 5, 10, 15, 20), 1: (1, 3, 11, 16, 21),
            2: (3, 2, 12, 17, 22)}, draws=(8, 6, 7))
    for action in (27, 25, 0, 5, 5, 26, 21, 10, 20):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[2, 0, 0, 0, 0]]
    assert int(scenario.authority.discard_pile.sum(axis=1)[0, 0, 3]) == 1
    assert scenario.state.hand_card_ids[0, 1, 0].item() == 6
    assert scenario.state.hand_card_ids[0, 2, 0].item() == 11
    assert int(scenario.state.literal_masks[0, 11]) == 4
    assert int(scenario.state.ready.grounded_masks[0, 2, 2, 0]) == 4
    assert int(scenario.state.ready.ready_masks[0, 2, 2, 0, 0]) == 4
    return scenario


@pytest.mark.jax
def test_repeated_color_clue_retires_overlapping_critical_save(
        color_critical_boundary):
    """Keep the delayed R4 Play while its repeated color clue retires R4 Save.

    Args:
        color_critical_boundary: Real matching authority and returned source facts.
    """
    # Source meaning_replacement153 keeps one original focus and its supplier.
    # Unlike the archived setup, each stack, clue and actor follows real moves.
    scenario = color_critical_boundary
    first, diagnostic = clue_rule_test_support.inspect_clue(scenario, 10)
    assert first.follows.tolist() == [True]
    assert diagnostic.focus_card_ids.tolist() == [[6]]
    assert diagnostic.meaning_identities[0, 4].item() == 8
    assert diagnostic.meaning_identities[0, 1].item() == 8
    assert scenario.advance(10).follows.tolist() == [True]
    notes = scenario.inspect_cards()
    assert notes.card_note_masks[0, 1, 0, 7].item() == 8
    assert notes.card_note_masks[0, 1, 0, 2].item() == 8

    # Bob spends a token on Cathy's unrelated Y4 before the actual next giver
    # justifies the same R4 Play through her independently known original R3.
    filler = scenario.advance(23)
    assert filler.capacity_overflow.tolist() == [False]
    assert filler.unresolved.tolist() == [False]
    repeated, diagnostic = clue_rule_test_support.inspect_clue(scenario, 15)
    assert repeated.follows.tolist() == [True]
    assert diagnostic.focus_card_ids.tolist() == [[6]]
    assert diagnostic.meaning_identities[0, 4].item() == 0
    assert diagnostic.meaning_identities[0, 1].item() == 8
    assert scenario.advance(15).follows.tolist() == [True]

    # A legal unrelated discard reaches Bob's real turn without moving R3 or
    # R4. His delayed identity is preserved, but it cannot authorize playing now.
    filler = scenario.advance(4)
    assert filler.capacity_overflow.tolist() == [False]
    assert filler.unresolved.tolist() == [False]
    notes = scenario.inspect_cards()
    assert notes.card_note_masks[0, 1, 0, 7].item() == 0
    assert notes.card_note_masks[0, 1, 0, 2].item() == 8
    assert notes.ready_masks[0, 1, 0, 0].item() == 0
    assert scenario.evaluate((5,)).follows.tolist() == [[False]]
    saves = scenario.state.clues.save_routes
    original = scenario.state.clues.focus_card_ids == 6
    assert not bool((saves.alive & ~saves.retired & original[..., None]).any())


@pytest.fixture(scope="module")
def five_retouch_boundary():
    """Apply the original Five Save before the actual incidental white retouch.

    Returns:
        Genuine returned scenario after Cathy focuses Bob's new white-one touch.
    """
    # The shared producer preserves every original history and admission check.
    return recipient_meaning_test_support.five_retouch_boundary()


@pytest.mark.jax
@pytest.mark.parametrize(
    ("observer", "expected_play"), ((0, 98304), (1, 32768), (2, 32768)),
    ids=("giver", "recipient", "third"))
def test_incidental_color_retouch_preserves_five_save(
        five_retouch_boundary, observer, expected_play):
    """Keep original W5 protection separate from each observer's new W1 Play.

    Args:
        five_retouch_boundary: Actual returned boundary after the two focus clues.
        observer: Original actor, recipient or third player's knowledge scope.
        expected_play: Exact original immediate/delayed white Play identity word.
    """

    # Current observer rows expose the same source distinctions without changing
    # the physical actor or borrowing another observer's hidden-card evidence.
    state = five_retouch_boundary.state
    assert state.hand_card_ids[0, 1, :2].tolist() == [5, 6]
    assert int(state.literal_masks[0, 5]) == 1 << 19
    assert int(state.ready.role_masks[0, observer, 1, 0, 3]) == 1 << 19
    assert int(state.ready.role_masks[0, observer, 1, 1, 0]) == expected_play

    # The first clue still owns this named Save. The new white clue focuses
    # another original card and cannot replace the side card's old prescription.
    old = state.clues.save_routes
    alive = old.alive[0, observer, 0] & ~old.retired[0, observer, 0]
    assert state.clues.focus_card_ids[0, observer, 0].item() == 5
    assert bool(((old.identities[0, observer, 0] == 19)
                 & (old.kinds[0, observer, 0] == 3) & alive).any())
    assert state.clues.focus_card_ids[0, observer, 2].item() == 6


@pytest.mark.jax
def test_waiting_play_meaning_is_not_a_current_response():
    """Deny the original R2 play while its external established R1 still waits."""
    # Source semantic_examples940 supplied a waiting R2 on a physical R1. A
    # genuine R2 keeps the intended rule without that incompatible old deal.
    # Rank1 gives original Bob5 its existing Play; Red then connects Cathy10
    # through that same external original rather than creating a new Prompt.
    scenario = scenario_support.Scenario(
        3, {0: (3, 8, 13, 18, 23), 1: (0, 7, 12, 17, 22),
            2: (1, 8, 13, 18, 23)})
    for turn, action in enumerate((20, 28, 23, 15, 28)):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
        assert int(scenario.authority.info_tokens.sum()) == 7 - turn
        if turn in (0, 3):
            assert update.follows.tolist() == [True]
            assert update.violations.tolist() == [False]
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[0] * 5]
    assert scenario.state.hand_card_ids[0, 1, 0].item() == 5
    assert scenario.state.hand_card_ids[0, 2, 0].item() == 10
    routes = scenario.state.clues.play_routes
    lanes = routes.alive[0, 2, 3] & (routes.identities[0, 2, 3] == 1)
    assert int(lanes.sum()) == 1
    lane = int(lanes.argmax())
    assert routes.stage_roles[0, 2, 3, lane].tolist() == [1, 0, 0, 0]
    assert routes.stage_identity_masks[0, 2, 3, lane].tolist() == [1, 0, 0, 0]
    assert routes.candidate_ids[0, 2, 3, lane, 0].tolist() == [5, -1, -1, -1, -1]
    assert not bool(routes.done[0, 2, 3, lane, 0])

    # A retained Play identity describes the eventual response. It cannot make
    # Red2 currently playable, and the actual failed reveal cannot rewrite the
    # verdict made before that reveal.
    notes = scenario.inspect_cards()
    assert notes.card_note_masks[0, 2, 0, 2].item() == 2
    assert notes.ready_masks[0, 2, 0, 0].item() == 0
    preview = scenario.evaluate((5,))
    assert preview.follows.tolist() == [[False]]
    assert preview.violations.tolist() == [[True]]
    assert preview.capacity_overflow.tolist() == [[False]]
    assert preview.unresolved.tolist() == [[False]]
    selected = scenario.advance(5)
    assert selected.follows.tolist() == [False]
    assert selected.violations.tolist() == [True]
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
