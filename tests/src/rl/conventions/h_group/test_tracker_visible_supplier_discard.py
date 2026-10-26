"""Keep a hidden mixed source when a surviving visible original explains discard."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import discard_rules
from rl.conventions.h_group.hsm_types import CardNoteKind
from tests.src.rl.conventions.h_group import (
    discard_history_test_support, retained_clue_test_support, scenario_support,
)


_FULL = (1 << 25) - 1


def _visible_originals_boundary():
    """Supply the original two positive R1s beside Bob's independent mixed source.

    Returns:
        Copy-valid real authority and actual facts from native original records.
    """
    # This fixture supplies these earlier ordinary and weak meanings as component
    # premises. Its third R1 remains in the deck, so Bob may still imagine R1.
    game = scenario_support.Scenario(2, {
        0: (6, 0, 0, 18, 24), 1: (7, 10, 8, 16, 22)}, draws=(1,))
    discard_history_test_support.set_literal_hand(
        game, 0, (_FULL, 1, 1, _FULL, _FULL), (1, 2))
    discard_history_test_support.set_literal_hand(
        game, 1, (_FULL, 1025, _FULL, _FULL, _FULL), (1,))
    game.authority = game.authority.replace(
        colors_revealed=game.authority.colors_revealed.at[0, 0, 1:3, 0].set(1),
        info_tokens=jnp.zeros_like(game.authority.info_tokens).at[0, :5].set(1))
    game.state = game.state.replace(early_game=jnp.zeros((1, 2), jnp.bool_))
    for card, word in ((1, 1), (2, 1), (6, 1025)):
        discard_history_test_support.add_original_touch(game, card, word)
    retained_clue_test_support.refresh(game)
    return game


def _assert_bob_keeps_the_independent_source(game):
    """Read Bob's mixed support separately from the independently redundant R1.

    Args:
        game: Actual prepared boundary with the visible original2 still held.
    """
    # The visible survivor explains R1 duplication. Bob's hidden identity word
    # stays mixed even though Good Touch prefers its useful G1 alternative.
    facts = game.state.ready
    assert int(game.state.literal_masks[0, 6]) == 1025
    assert int(facts.grounded_masks[0, 1, 1, 1]) == 1025
    assert int(facts.support_masks[0, 1, 1, 1]) == 1025
    assert int(facts.duplicated_masks[0, 1, 1, 1]) == 1
    assert int(facts.good_touch_masks[0, 1, 1, 1]) == 1024
    assert facts.role_masks[0, 1, 1, 1].tolist() == [0] * 6
    assert facts.ready_masks[0, 1, 1, 1].tolist() == [0] * 3


@pytest.mark.jax
def test_visible_surviving_original_explains_discard_without_identifying_bob():
    """Retain the original mixed hidden source after a real duplicate discard."""
    # Both independently positive original R1s make the non-Chop discard valid.
    # Their native producer, rather than a supplied cache, establishes this fact.
    game = _visible_originals_boundary()
    original, before = game.state, game.authority
    _assert_bob_keeps_the_independent_source(game)
    facts = discard_rules.actor_facts(original, before)
    assert facts.chop.tolist() == [[True, False, False, False, False]]
    assert facts.known[0, 0, 1:3].tolist() == [True, True]
    preview = game.evaluate((1,))
    assert preview.follows.tolist() == [[True]]
    assert preview.violations.tolist() == [[False]]
    selected = game.advance(1)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]

    # Original2 shifts into the departed original's slot and remains a separate
    # positive R1. Bob's unchanged original6 keeps both grounded identities.
    assert int(game.state.revealed_identities[0, 1]) == 0
    assert int(game.authority.discard_pile[0, :, 0, 0].sum()) == 1
    assert jnp.array_equal(game.authority.fireworks, before.fireworks)
    assert game.state.hand_card_ids[0, 0].tolist() == [0, 2, 3, 4, 10]
    assert int(game.state.literal_masks[0, 2]) == 1
    assert bool(game.state.literal_positive[0, 2])
    assert game.state.hand_card_ids[0, 1].tolist() == [5, 6, 7, 8, 9]
    assert int(game.state.clues.count[0]) == int(original.clues.count[0])
    _assert_bob_keeps_the_independent_source(game)
    notes = game.inspect_cards()
    assert bool(notes.complete.note_identities[0, 1, 1])
    assert int(notes.note_identities[0, 1, 1]) == 1024
    assert int(notes.card_note_masks[0, 1, 1, CardNoteKind.GROUNDED]) == 1025
    assert int(notes.card_note_masks[0, 1, 1, CardNoteKind.DUPLICATED]) == 1
    assert int(notes.card_note_masks[0, 1, 1, CardNoteKind.GOOD_TOUCH]) == 1024

    # A real controlled R2 draw has fresh membership and no inherited meaning.
    assert int(game.authority.player_hands[0, 0, 4].argmax()) == 1
    assert int(game.state.literal_masks[0, 10]) == _FULL
    assert not bool(game.state.literal_positive[0, 10])
    assert not bool(game.state.ready.good_touch_masks[0, :, 0, 4].any())
    assert not bool(game.state.ready.role_masks[0, :, 0, 4].any())
    assert not bool(game.state.ready.ready_masks[0, :, 0, 4].any())
