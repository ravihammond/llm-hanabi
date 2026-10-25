"""Reconsider retained useful promises after a public event removes a conflict."""

import numpy as np
import pytest

from rl.conventions.h_group import knowledge
from rl.conventions.h_group.game_topology import Topology
from rl.conventions.h_group.hsm_types import CardNoteKind
from tests.src.rl.conventions.h_group.test_tracker_conditional_charges import (
    _yellow_charge_boundary,
)


@pytest.mark.jax
def test_public_departure_restores_the_surviving_original_useful_promise():
    """Recover an original Y2 promise without a new clue or trusted response."""
    # Both actual Y2 cards fit the physical deck. Their separately supplied
    # strong promises conflict because only one useful Y2 can be played.
    game, context = _yellow_charge_boundary(True)
    prepared = knowledge.project_ready(context, game.state.clues, Topology.standard(2))
    game.state = game.state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    assert game.state.unresolved.tolist() == [False]
    assert bool(game.state.ready.simplified.any())
    assert not bool(game.state.ready.good_touch_masks[0, :, 0, 1:3].any())
    assert game.state.hand_card_ids[0, 0, 1:3].tolist() == [1, 2]

    # Retain the surviving original's own promise, rather than freezing the
    # whole bank: a real reveal is allowed to update lifecycle records.
    group = int(game.state.clues.count[0]) - 1
    fields = ("touch_masks", "touch_strength", "touch_dependencies")
    promise = {name: getattr(game.state.clues, name)[0, :, group, 2].copy()
               for name in fields}
    assert int(game.state.clues.touched_card_ids[0, group, 2]) == 2
    assert promise["touch_masks"].tolist() == [64, 64]
    assert promise["touch_strength"].tolist() == [2, 2]
    lives = int(game.authority.life_tokens.sum())

    # The real, unplayable Y2 is removed by a misplay. This supplies public
    # evidence despite being a violation, and cannot create a new useful clue.
    result = game.advance(6)
    assert result.follows.tolist() == [False]
    assert result.violations.tolist() == [True]
    assert result.unresolved.tolist() == result.capacity_overflow.tolist() == [False]
    assert int(game.authority.life_tokens.sum()) == lives - 1
    assert int(game.state.revealed_identities[0, 1]) == 6
    assert int(game.state.hand_card_ids[0, 0, 1]) == 2
    assert int(game.state.clues.count[0]) == group + 1
    for name, expected in promise.items():
        np.testing.assert_array_equal(getattr(game.state.clues, name)[0, :, group, 2],
                                      expected)

    assert not bool(game.state.ready.simplified.any())
    assert game.state.ready.good_touch_masks[0, :, 0, 1].tolist() == [64, 64]
    report = game.inspect_cards()
    assert int(report.card_note_masks[0, 0, 1, CardNoteKind.GOOD_TOUCH]) == 64
    assert bool(report.complete.card_notes.all())
