"""Keep hidden alternatives when a trusted discard has independent reasons."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import discard_rules, records
from rl.conventions.h_group.hsm_types import CardNoteKind
from tests.src.rl.conventions.h_group import (
    discard_history_test_support, retained_clue_test_support, scenario_support,
)


_FULL = (1 << 25) - 1


def _held_two_chop_boundary(bob_identity):
    """Supply the original mixed Save beside an unmarked, ordinarily known R2.

    Args:
        bob_identity: Actual R2 or G2 beneath Bob's unchanged mixed Save.

    Returns:
        Copy-valid authority and actual facts prepared from native input records.
    """
    # The archived component supplies these ordinary words and prior Save.
    # Alpha's singleton has no positive promise, and remains positional Chop.
    game = scenario_support.Scenario(2, {
        0: (1, 5, 12, 18, 24), 1: (0, bob_identity, 7, 16, 22)}, draws=(0,))
    discard_history_test_support.set_literal_hand(
        game, 0, (2, _FULL, _FULL, _FULL, _FULL))
    discard_history_test_support.set_literal_hand(
        game, 1, (_FULL, 2050, _FULL, _FULL, _FULL), (1,))
    discard_history_test_support.add_original_touch(game, 6, 2050)
    empty = records.empty_save_routes((1, 2))
    saves = records.make_save_routes(
        empty.identities.at[..., :2].set(jnp.asarray((1, 11), jnp.int8)),
        empty.kinds.at[..., :2].set(4), empty.alive.at[..., :2].set(True))
    state, group = retained_clue_test_support.append_original_group(
        game.state, records.empty_play_routes((1, 2)), saves, 6, 0, 1)
    game.state = state.replace(early_game=jnp.zeros((1, 2), jnp.bool_),
        clues=state.clues.replace(kind=state.clues.kind.at[0, group].set(1),
                                  value=state.clues.value.at[0, group].set(1)))
    game.authority = game.authority.replace(info_tokens=
        jnp.zeros_like(game.authority.info_tokens).at[0, :5].set(1))
    retained_clue_test_support.refresh(game)
    return game


def _assert_original_save_and_fresh_draw(game):
    """Separate Bob's surviving mixed Save from Alpha's newly drawn R1.

    Args:
        game: Actual returned boundary after Alpha publicly discards original0.
    """
    # Public R2 removal restores both useful Save alternatives. The actual Bob
    # observer is now acting, so compact notes must retain that same ambiguity.
    facts = game.state.ready
    assert game.state.hand_card_ids[0, 1].tolist() == [5, 6, 7, 8, 9]
    assert int(facts.grounded_masks[0, 1, 1, 1]) == 2050
    assert int(facts.support_masks[0, 1, 1, 1]) == 2050
    assert int(facts.role_masks[0, 1, 1, 1, 4]) == 2050
    assert int(facts.good_touch_masks[0, 1, 1, 1]) == 2050
    assert int(facts.duplicated_masks[0, 1, 1, 1]) == 0
    assert facts.role_masks[0, 1, 1, 1, 1:3].tolist() == [0, 0]
    assert facts.ready_masks[0, 1, 1, 1].tolist() == [0] * 3
    cards = game.inspect_cards()
    assert bool(cards.complete.note_identities[0, 1, 1])
    assert bool(cards.complete.card_notes[0, 1, 1, CardNoteKind.TWO_SAVE])
    assert int(cards.note_identities[0, 1, 1]) == 2050
    assert int(cards.card_note_masks[0, 1, 1, CardNoteKind.TWO_SAVE]) == 2050

    # The replacement has its own untouched stable identity and no inherited
    # positive meaning, Save, Prompt, Finesse or permission from the discarded R2.
    assert game.state.hand_card_ids[0, 0].tolist() == [1, 2, 3, 4, 10]
    assert int(game.authority.player_hands[0, 0, 4].argmax()) == 0
    assert int(game.state.literal_masks[0, 10]) == _FULL
    assert not bool(game.state.literal_positive[0, 10])
    assert not bool(facts.good_touch_masks[0, :, 0, 4].any())
    assert not bool(facts.role_masks[0, :, 0, 4].any())
    assert not bool(facts.ready_masks[0, :, 0, 4].any())


@pytest.mark.jax
@pytest.mark.parametrize("bob_identity", (1, 11), ids=("known-trash", "ordinary-chop"))
def test_chop_discard_keeps_the_saved_identity_when_either_reason_suffices(bob_identity):
    """Keep both original identities across the source's two distinct reasons.

    Args:
        bob_identity: The concealed R2 or G2 physical control.
    """
    # Only Bob's physical card changes. The prior native records give his own
    # observer the same mixed Save before either actual Alpha discard.
    game = _held_two_chop_boundary(bob_identity)
    original, before = game.state, game.authority
    assert int(original.ready.support_masks[0, 1, 1, 1]) == 2050
    assert int(original.ready.role_masks[0, 1, 1, 1, 4]) == 2050
    assert int(original.literal_masks[0, 0]) == 2
    assert not bool(original.literal_positive[0, 0])
    facts = discard_rules.actor_facts(original, before)
    assert facts.chop.tolist() == [[True, False, False, False, False]]
    assert bool(facts.known[0, 0, 0]) is (bob_identity == 1)
    preview = game.evaluate((0,))
    assert preview.follows.tolist() == [[True]]
    assert preview.violations.tolist() == [[False]]
    selected = game.advance(0)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]

    # Revealing Alpha's R2 is real public evidence. Its trusted discard cannot
    # distinguish a redundant R2 from an independently permitted ordinary Chop.
    assert int(game.state.revealed_identities[0, 0]) == 1
    assert int(game.authority.discard_pile[0, :, 0, 1].sum()) == 1
    assert jnp.array_equal(game.authority.fireworks, before.fireworks)
    assert int(game.state.clues.count[0]) == int(original.clues.count[0])
    _assert_original_save_and_fresh_draw(game)
