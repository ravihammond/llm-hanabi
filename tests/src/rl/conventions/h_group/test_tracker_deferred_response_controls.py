"""Distinguish original deferred responses from unrelated plays and new draws."""

import pytest

from rl.conventions.h_group.hsm_types import CardNoteKind
from tests.src.rl.conventions.h_group import (
    assertion_support, deferred_blue_test_support)


@pytest.mark.jax
@pytest.mark.parametrize("unrelated_identity", (5, 6), ids=("success", "failure"))
def test_unrelated_yellow_play_does_not_establish_the_original_blue_finesse(
        unrelated_identity):
    """Keep the successful and failed unrelated plays uninformative.

    Args:
        unrelated_identity: Physical Y1 succeeds; physical Y2 really fails.
    """
    # The shared genuine producer earns the same B4 connection in both deals.
    # Bob then removes original5, not the known B2 required by that connection.
    game = deferred_blue_test_support.before_blue_two_response(
        unrelated_identity=unrelated_identity)
    assert assertion_support.card_location(game.state, 5) == (1, 1)
    assert assertion_support.card_location(game.state, 21) == (1, 3)
    preview = game.evaluate((5,))
    update = game.advance(5)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(update, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert update.capacity_overflow.tolist() == update.unresolved.tolist() == [False]
    assert int(game.state.revealed_identities[0, 5]) == unrelated_identity
    assert int(game.authority.fireworks[0, 1].sum()) == (unrelated_identity == 5)
    assert int(game.authority.fireworks[0, 4].sum()) == 1
    assert assertion_support.card_location(game.state, 21) == (1, 2)
    assert game.state.unresolved.tolist() == [False]

    # Neither outcome supplies B2, so Cathy cannot choose Bob21 as her uniquely
    # established B3. The original B3 condition must still identify that blocker.
    inspected = game.inspect_cards()
    assert bool(inspected.complete.card_notes.all())
    assert bool(inspected.complete.ready.all())
    if unrelated_identity == 5:
        # The external Y1 retires Alice's Y1 duty without disproving her held
        # original1 identity. Its literal/count evidence now names public Trash.
        assert assertion_support.card_location(game.state, 1) == (0, 1)
        assert int(inspected.card_note_masks[0, 0, 1, CardNoteKind.TRASH]) == 1 << 5
    assert int(inspected.card_note_masks[0, 1, 2, CardNoteKind.FINESSE]) == 0
    assert int(inspected.ready_masks[0, 1, 2, 2]) == 0
    conditional = inspected.conditional_finesses
    assert bool(((conditional.blocker_card_ids == 21)
                 & (conditional.identity_masks == 1 << 22)).any())


@pytest.mark.jax
def test_competing_original_blue_supplier_prevents_unique_deferred_attribution():
    """Keep the two original B3 suppliers after Bob's genuine B2 play."""
    # Both physical B3 copies are reserved from the initial complete deck.
    # Donald's old15 stays untouched while Bob draws the independently new21.
    game = deferred_blue_test_support.established_blue_three(competing_supplier=True)
    assert assertion_support.card_location(game.state, 21) == (1, 2)
    assert assertion_support.card_location(game.state, 15) == (3, 3)
    assert int(game.authority.player_hands[0, 3, 3].argmax()) == 22
    assert int(game.authority.fireworks[0, 4].sum()) == 2
    inspected = game.inspect_cards()
    assert bool(inspected.complete.card_notes.all())
    assert bool(inspected.complete.ready.all())
    for owner, slot in ((1, 2), (3, 3)):
        assert int(inspected.card_note_masks[0, owner, slot, CardNoteKind.FINESSE]) == 0
        assert int(inspected.ready_masks[0, owner, slot, 2]) == 0

    # Emily's same original19 still has its waiting B4 Play. Keeping both
    # possible suppliers cannot erase the focus or pretend its rank is ready.
    assert assertion_support.card_location(game.state, 19) == (4, 1)
    assert int(inspected.card_note_masks[0, 4, 1, CardNoteKind.PLAY]) & (1 << 23)
    assert not int(inspected.ready_masks[0, 4, 1, 0]) & (1 << 23)
    assert game.state.capacity_overflow.tolist() == game.state.unresolved.tolist() == [False]


@pytest.mark.jax
@pytest.mark.parametrize("removal", (6, 2), ids=("play", "discard"))
def test_removed_original_blue_finesse_cannot_transfer_to_the_matching_draw(removal):
    """Keep the successful play and violating discard physically distinct.

    Args:
        removal: Actual play6 or discard2 of the same required original Bob21.
    """
    # Reserve the matching draw before the game starts. These real intervening
    # events consume draws24/25; Bob's actual removal then draws original26B3.
    game = deferred_blue_test_support.established_blue_three(extra_draws=(6, 10, 22))
    for action in (37, 0, 28, 0):
        update = game.advance(action)
        assert update.capacity_overflow.tolist() == update.unresolved.tolist() == [False]
    assert int(game.authority.cur_player_idx[0].argmax()) == 1
    assert assertion_support.card_location(game.state, 21) == (1, 2)
    before = game.inspect_cards()
    assert int(before.card_note_masks[0, 1, 2, CardNoteKind.FINESSE]) == 1 << 22
    assert int(before.ready_masks[0, 1, 2, 2]) == 1 << 22
    assert 21 in before.required_finesse_card_ids[0].tolist()
    preview = game.evaluate((removal,))
    assert preview.follows.tolist() == [[removal == 6]]
    assert preview.violations.tolist() == [[removal != 6]]
    update = game.advance(removal)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(update, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert update.capacity_overflow.tolist() == update.unresolved.tolist() == [False]
    assert not bool((game.state.hand_card_ids == 21).any())
    assert int(game.state.revealed_identities[0, 21]) == 22
    assert int(game.state.hand_card_ids[0, 1, 3]) == 26
    assert int(game.authority.player_hands[0, 1, 3].argmax()) == 22
    assert int(game.state.literal_masks[0, 26]) == (1 << 25) - 1
    assert not bool(game.state.literal_positive[0, 26])
    after = game.inspect_cards()
    assert bool(after.complete.card_notes.all())
    assert int(after.card_note_masks[0, 1, 3, CardNoteKind.FINESSE]) == 0
    assert int(after.ready_masks[0, 1, 3, 2]) == 0
    assert not bool((after.conditional_finesses.card_ids == 26).any())


@pytest.mark.jax
def test_cathys_blue_two_cannot_establish_bobs_different_original_blue_three():
    """Keep the prerequisite and supplier owners deliberately different."""
    # The same real clues now identify Cathy8B2. Bob21B3 is still genuinely
    # drawn later, and his unrelated original5Y1 play occurs before Cathy's B2.
    game = deferred_blue_test_support.before_blue_two_response(
        unrelated_identity=5, prerequisite_owner=2)
    update = game.advance(5)
    assert update.capacity_overflow.tolist() == update.unresolved.tolist() == [False]
    assert int(game.state.revealed_identities[0, 5]) == 5
    assert int(game.authority.fireworks[0, 4].sum()) == 1
    deferred_blue_test_support._play_known_original(game, 4, 8, 21)
    assert int(game.authority.cur_player_idx[0].argmax()) == 3
    assert int(game.authority.fireworks[0, 4].sum()) == 2
    assert assertion_support.card_location(game.state, 21) == (1, 2)
    inspected = game.inspect_cards()
    assert bool(inspected.complete.card_notes.all())
    assert bool(inspected.complete.ready.all())
    assert int(inspected.card_note_masks[0, 1, 2, CardNoteKind.FINESSE]) == 0
    assert int(inspected.ready_masks[0, 1, 2, 2]) == 0
    assert assertion_support.card_location(game.state, 19) == (4, 1)
    assert int(inspected.card_note_masks[0, 4, 1, CardNoteKind.PLAY]) & (1 << 23)
    assert not int(inspected.ready_masks[0, 4, 1, 0]) & (1 << 23)


@pytest.mark.jax
def test_earlier_hidden_bob_original_keeps_cathys_later_blue_three_conditional():
    """Keep the earlier original possibility in Bob's safe observer scope."""
    # Cathy draws B3 only after her Blue/Rank2 clues. Bob later draws W3; he
    # cannot see that own card, so it remains an earlier possible B3 responder.
    game = deferred_blue_test_support.before_blue_two_response(
        unrelated_identity=5, prerequisite_owner=2, supplier_owner=2)
    assert assertion_support.card_location(game.state, 22) == (1, 3)
    assert int(game.authority.player_hands[0, 1, 3].argmax()) == 17
    assert int(game.state.literal_masks[0, 22]) == (1 << 25) - 1
    assert not bool(game.state.literal_positive[0, 22])
    update = game.advance(5)
    assert update.capacity_overflow.tolist() == update.unresolved.tolist() == [False]
    assert int(game.state.revealed_identities[0, 5]) == 5
    deferred_blue_test_support._play_known_original(game, 4, 8, 21)
    assert int(game.authority.fireworks[0, 4].sum()) == 2
    assert assertion_support.card_location(game.state, 22) == (1, 2)
    assert assertion_support.card_location(game.state, 20) == (2, 2)
    assert assertion_support.card_location(game.state, 19) == (4, 1)

    # Use the actual requested Bob observer, not an invented actor rotation.
    # His earlier unknown original22 prevents a definite Fin on later Cathy20.
    assert int(game.state.ready.role_masks[0, 1, 2, 2, 2]) == 0
    assert int(game.state.ready.ready_masks[0, 1, 2, 2, 2]) == 0
    assert int(game.state.ready.role_masks[0, 1, 4, 1, 0]) & (1 << 23)
    assert bool(game.state.ready.condition_flags[0, 1, 2, 2])
    conditions = deferred_blue_test_support.observer_condition_words(game, 1)
    assert int(conditions[0, 0, 2, 10, 6]) == 1 << 22
    assert game.state.capacity_overflow.tolist() == game.state.unresolved.tolist() == [False]
