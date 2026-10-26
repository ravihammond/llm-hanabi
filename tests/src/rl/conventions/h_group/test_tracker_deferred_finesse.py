"""Keep a genuinely earned original deferred Finesse between other players' turns."""

import pytest

from rl.conventions.h_group.hsm_types import CardNoteKind
from tests.src.rl.conventions.h_group import (
    assertion_support, deferred_blue_test_support)


@pytest.mark.jax
def test_two_intervening_players_keep_the_original_owners_deferred_blue_finesse():
    """Preserve the original B3 through real Cathy and Donald boundaries."""
    # The shared producer writes no card notes or route premises: real clues,
    # draws and successful B1/B2 plays discover Bob21 for Emily19's waiting B4.
    game = deferred_blue_test_support.established_blue_three()
    for observer in (2, 3):
        assert int(game.authority.cur_player_idx[0].argmax()) == observer
        assert assertion_support.card_location(game.state, 21) == (1, 2)
        assert assertion_support.card_location(game.state, 19) == (4, 1)
        inspected = game.inspect_cards()
        assert bool(inspected.complete.card_notes.all())
        assert bool(inspected.complete.ready.all())
        assert bool(inspected.complete.responses.all())
        assert int(inspected.card_note_masks[0, 1, 2, CardNoteKind.FINESSE]) == 1 << 22
        assert int(inspected.ready_masks[0, 1, 2, 2]) == 1 << 22
        assert not bool((inspected.required_finesse_card_ids >= 0).any())
        assert game.state.capacity_overflow.tolist() == game.state.unresolved.tolist() == [False]

        # Cathy genuinely saves Emily's other original G5. It may pass her turn
        # without consuming Bob's B3, moving its focus or imposing Bob's duty on her.
        if observer == 2:
            preview = game.evaluate((37,))
            assert preview.follows.tolist() == [[True]]
            assert preview.violations.tolist() == [[False]]
            selected = game.advance(37)
            assert selected.follows.tolist() == [True]
            assert selected.violations.tolist() == [False]
            assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
