"""Keep named Save provenance through unrelated responses and original departure."""

import pytest

from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import recipient_meaning_test_support


def _saved_white_five_after_original_white_one():
    """Advance the genuine original W1 while its separate W5 remains protected.

    Returns:
        Actual next Cathy boundary and the original named Five Save ordinal.
    """
    # Reuse the verified original Save/retouch producer with every assertion.
    # Alice discards an unrelated side card, reaching Bob's real W1 response.
    scenario = recipient_meaning_test_support.five_retouch_boundary()
    assert int(scenario.authority.cur_player_idx[0].argmax()) == 0
    filler = scenario.advance(4)
    assert filler.capacity_overflow.tolist() == filler.unresolved.tolist() == [False]
    assert int(scenario.authority.cur_player_idx[0].argmax()) == 1
    assert scenario.state.hand_card_ids[0, 1, :2].tolist() == [5, 6]
    preview = scenario.evaluate((6,))
    assert preview.follows.tolist() == [[True]]
    assert preview.violations.tolist() == [[False]]

    # This distinct original supplies W1 through its accepted Play. Neither its
    # public reveal nor fresh draw replaces the named Save on original5.
    selected = scenario.advance(6)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    return scenario, 0


@pytest.mark.jax
def test_original_five_save_survives_other_response_until_its_own_departure():
    """Keep original W5 protection through W1, then remove only its active role."""
    # Source route_storage705 used impossible combined Five/Two reason bytes.
    # Preserve its named-Save lifecycle through a genuinely eligible Five Save;
    # existing named-provenance controls separately cover the other Save kind.
    scenario, group = _saved_white_five_after_original_white_one()
    white_five = 1 << 19
    assert scenario.authority.fireworks.sum(-1).tolist() == [[0, 0, 0, 1, 0]]
    assert int(scenario.state.revealed_identities[0, 6]) == 15
    assert 6 not in scenario.state.hand_card_ids[0, 1].tolist()
    assert int(scenario.state.hand_card_ids[0, 1, 0]) == 5
    assert scenario.state.ready.role_masks[0, :, 1, 0, 3].tolist() == [white_five] * 3
    assert scenario.state.ready.role_masks[0, :, 1, 0, :3].tolist() == [[0] * 3] * 3
    assert scenario.state.ready.ready_masks[0, :, 1, 0].tolist() == [[0] * 3] * 3
    bank = scenario.state.clues
    assert bank.focus_card_ids[0, :, group].tolist() == [5] * 3
    for observer in range(3):
        saves = bank.save_routes
        original = saves.alive[0, observer, group] & ~saves.retired[0, observer, group]
        original &= (saves.identities[0, observer, group] == 19)
        assert bool(original.any())
        assert bool((~original | (saves.kinds[0, observer, group] == 3)).all())

    # Two genuine unrelated moves reach Bob without editing the actor. The
    # protection must still exist immediately before its own original departs.
    for action in (5, 4):
        filler = scenario.advance(action)
        assert filler.capacity_overflow.tolist() == filler.unresolved.tolist() == [False]
    assert int(scenario.authority.cur_player_idx[0].argmax()) == 1
    assert int(scenario.state.hand_card_ids[0, 1, 0]) == 5
    assert scenario.state.ready.role_masks[0, :, 1, 0, 3].tolist() == [white_five] * 3
    drawn = int(scenario.authority.num_cards_dealt[0])
    preview = scenario.evaluate((0,))
    selected = scenario.advance(0)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]

    # The public record still identifies departed original5 as W5. No current
    # card receives its old named Save, Play permission or replacement duty.
    assert int(scenario.state.revealed_identities[0, 5]) == 19
    assert 5 not in scenario.state.hand_card_ids[0, 1].tolist()
    assert int(scenario.state.hand_card_ids[0, 1, 4]) == drawn
    assert not bool((scenario.state.ready.role_masks[..., 3] & white_five).any())
    assert not bool(scenario.state.literal_positive[0, drawn])
    assert int(scenario.state.literal_masks[0, drawn]) == hsm_types.FULL_IDENTITY_MASK
    assert scenario.state.ready.role_masks[0, :, 1, 4].tolist() == [[0] * 6] * 3
    assert scenario.state.ready.ready_masks[0, :, 1, 4].tolist() == [[0] * 3] * 3
