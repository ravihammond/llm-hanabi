"""Keep a genuinely earned original deferred Finesse between other players' turns."""

import pytest

from rl.conventions.h_group.hsm_types import CardNoteKind
from tests.src.rl.conventions.h_group import (
    assertion_support, deferred_blue_test_support)


@pytest.mark.jax
def test_two_intervening_players_keep_the_original_owners_deferred_blue_finesse():
    """Preserve the original B3 through real Cathy and Donald boundaries."""
    # Bob's actual B2 opens Emily's response before Alice returns. The two
    # intervening hands are already marked, so neither can supply another B3.
    game, originals = deferred_blue_test_support.blue_three_before_intervening_observers()
    for observer in (2, 3):
        assert int(game.authority.cur_player_idx[0].argmax()) == observer
        assert assertion_support.card_location(game.state, originals.blind) == (4, 3)
        assert assertion_support.card_location(game.state, originals.focus) == (0, 0)
        inspected = game.inspect_cards()
        assert bool(inspected.complete.card_notes.all())
        assert bool(inspected.complete.ready.all())
        assert bool(inspected.complete.responses.all())
        assert int(inspected.card_note_masks[0, 4, 3, CardNoteKind.FINESSE]) == 1 << 22
        assert int(inspected.ready_masks[0, 4, 3, 2]) == 1 << 22
        assert not bool((inspected.required_finesse_card_ids >= 0).any())
        assert game.state.capacity_overflow.tolist() == game.state.unresolved.tolist() == [False]

        # Cathy's actual clue concerns Emily's other playable Ones. It cannot consume
        # Emily's original response or impose that other player's duty on Cathy.
        if observer == 2:
            preview = game.evaluate((33,))
            assert preview.follows.tolist() == [[True]]
            assert preview.violations.tolist() == [[False]]
            selected = game.advance(33)
            assert selected.follows.tolist() == [True]
            assert selected.violations.tolist() == [False]
            assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
