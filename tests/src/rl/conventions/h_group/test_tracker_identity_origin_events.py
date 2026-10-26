"""Keep original learned identities when another physical copy ends usefulness."""

import pytest

from rl.conventions.h_group.hsm_types import CardNoteKind
from tests.src.rl.conventions.h_group import identity_origin_event_test_support


@pytest.mark.jax
@pytest.mark.parametrize(
    "origin", ("play", "two-save", "prompt", "finesse", "unresolved-deferred"),
    ids=("play", "named-two-save", "prompt", "ordinary-finesse", "unresolved-negative"))
def test_public_completion_retains_only_the_previously_certified_original_identity(origin):
    """Compose every current original origin with an actual other-copy R2 play.

    Args:
        origin: Four independently certified origins or the tentative negative.
    """
    # The old fixture supplied its prior identity meanings. Native producers
    # earn every support/role result here; only the public completion is an event.
    game, group = identity_origin_event_test_support.original_identity_before_public_completion(origin)
    tentative = origin == "unresolved-deferred"
    expected = 31 if tentative else 2
    assert int(game.state.literal_masks[0, 5]) == 31
    assert int(game.state.ready.grounded_masks[0, 1, 1, 0]) & 4
    assert int(game.state.ready.support_masks[0, 1, 1, 0]) == expected
    original_hands = game.state.hand_card_ids[0, 1].tolist()
    original_candidates = game.state.clues.play_routes.candidate_ids[0, :, group].tolist()
    identity_origin_event_test_support.complete_red_two_from_the_other_original(game)

    # Broader literal Red still allows live R3. Expired response duties cannot
    # broaden an identity they had already certified or identify a tentative one.
    assert game.state.hand_card_ids[0, 1].tolist() == original_hands
    assert int(game.state.literal_masks[0, 5]) == 31
    assert int(game.state.ready.grounded_masks[0, 1, 1, 0]) & 4
    assert int(game.state.ready.support_masks[0, 1, 1, 0]) == expected
    assert int(game.state.ready.good_touch_masks[0, 1, 1, 0]) == 0
    assert game.state.ready.role_masks[0, 1, 1, 0].tolist() == [0] * 6
    assert game.state.ready.ready_masks[0, 1, 1, 0].tolist() == [0] * 3
    assert game.state.clues.play_routes.candidate_ids[0, :, group].tolist() == original_candidates
    report = game.inspect_cards()
    assert bool(report.complete.known_trash[0, 1, 0])
    assert bool(report.known_trash_by_card[0, 1, 0]) is (not tentative)
    assert int(report.card_note_masks[0, 1, 0, CardNoteKind.TRASH]) & 2
    assert int(game.authority.cur_player_idx[0].argmax()) == 1
    result = game.evaluate((0,))
    assert result.follows.tolist() == [[not tentative]]
    assert result.violations.tolist() == [[tentative]]
    assert result.capacity_overflow.tolist() == result.unresolved.tolist() == [[False]]
