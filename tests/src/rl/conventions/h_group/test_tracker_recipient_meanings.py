"""Retain separately generated Play and Save meanings for an uncertain focus."""

import copy

import pytest

from rl.conventions.h_group import action_diagnostics, hsm_types
from tests.src.rl.conventions.h_group import (
    clue_rule_test_support, recipient_meaning_test_support)


@pytest.fixture(scope="module")
def immediate_twos():
    """Share one unchanged boundary across independently requested controls.

    Returns:
        Genuine original boundary before the accepted Play-or-Save Rank2.
    """
    # Requests do not mutate this original boundary. The selected fixture below
    # carries an independent immutable state through its real next move.
    return recipient_meaning_test_support.immediate_two_boundary()


@pytest.fixture(scope="module")
def admitted_twos(immediate_twos):
    """Apply the actual Rank2 once without changing its original fixture.

    Args:
        immediate_twos: Genuine Alice boundary shared by admission controls.

    Returns:
        Natural next Bob boundary and its actual frozen selected verdict.
    """
    # Scenario holds immutable arrays, so copying its holder gives advancement
    # its own next state while preserving every original fixture array.
    scenario = copy.copy(immediate_twos)
    selected = scenario.advance(21)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    return scenario, selected


@pytest.mark.jax
def test_visible_playable_two_retains_recipient_two_save(immediate_twos):
    """Keep immediate Yellow/Green Plays and three unplayable Two Saves.

    Args:
        immediate_twos: Genuine boundary before the shared original Rank2.
    """

    # Alice sees Y2, but Bob's own new Rank2 clue still permits five colors.
    # Public admission must keep both sets instead of choosing Alice's sight.
    verdict, diagnostic = clue_rule_test_support.inspect_clue(immediate_twos, 21)
    for name in ("play_meaning", "two_save_meaning"):
        index = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., index].tolist() == [True]
    assert diagnostic.meaning_identities[0, 0].tolist() == (1 << 6) | (1 << 11)
    assert diagnostic.meaning_identities[0, 3].tolist() == (
        (1 << 1) | (1 << 16) | (1 << 21))
    assert diagnostic.focus_card_ids.tolist() == [[5]]
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]


@pytest.mark.jax
@pytest.mark.parametrize("observer", (0, 1, 2), ids=("giver", "recipient", "third"))
def test_stored_play_and_save_alternatives_preserve_recipient_uncertainty(
        admitted_twos, observer):
    """Keep the original recipient meanings in each real observer's facts.

    Args:
        admitted_twos: Actual selected Rank2 result and its natural next boundary.
        observer: Original giver, recipient or third observer being checked.
    """
    # Sources65 and149 share this independently checked three-observer matrix.
    # The selected update, rather than an inspection actor override, produced
    # each modeled owner's original facts and kept both identity categories.
    scenario, selected = admitted_twos
    words = scenario.state.ready.role_masks[0, observer, 1, 0]
    assert int(words[0]) == (1 << 6) | (1 << 11)
    assert int(words[4]) == (1 << 1) | (1 << 16) | (1 << 21)
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.follows.tolist() == [True]
    if observer == 1:
        notes = scenario.inspect_cards().card_note_masks[0, 1, 0]
        assert int(notes[hsm_types.CardNoteKind.PLAY]) == 2112
        assert int(notes[hsm_types.CardNoteKind.TWO_SAVE]) == 2162690
        verdict = scenario.evaluate((5,))
        assert verdict.follows.tolist() == [[False]]
        assert verdict.violations.tolist() == [[True]]
        assert verdict.capacity_overflow.tolist() == [[False]]
        assert verdict.unresolved.tolist() == [[False]]


@pytest.mark.jax
def test_ready_play_subset_does_not_override_an_unplayable_save(admitted_twos):
    """Require a shared permission across the complete original clue group.

    Args:
        admitted_twos: Actual accepted simultaneous Play and Two Save meanings.
    """
    # This fixture formerly installed old route rows. Real admission now proves
    # the same unsplit group has safe Y2/G2 Play and future R2/W2/B2 Save.
    scenario, _ = admitted_twos
    bank = scenario.state.clues
    group = int(bank.count[0]) - 1
    assert bank.accepted[0, :, group].tolist() == [True] * 3
    assert bank.focus_card_ids[0, :, group].tolist() == [5] * 3
    assert bank.play_routes.masks[0, :, group].tolist() == [2112] * 3
    assert bank.save_routes.masks[0, :, group].tolist() == [2162690] * 3
    assert scenario.state.ready.ready_masks[0, 1, 1, 0].tolist() == [0, 0, 0]
    verdict = scenario.evaluate((5,))
    assert verdict.follows.tolist() == [[False]]
    assert verdict.violations.tolist() == [[True]]
    assert verdict.capacity_overflow.tolist() == [[False]]
    assert verdict.unresolved.tolist() == [[False]]
