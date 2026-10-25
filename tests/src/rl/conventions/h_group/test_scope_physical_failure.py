"""Keep corrupt physical premises distinct from recoverable convention conflict."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import knowledge
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group.test_retained_source_qualification import (
    _original_failed_owner_inspection,
)


@pytest.mark.jax
def test_corrupt_visible_literals_cannot_publish_a_dependent_owner_role():
    """Withhold an accepted role when its observer sees impossible literals."""
    # This existing fixture deliberately gives Alice's actual Y1 a false R1/R2
    # literal word. Activate Bob's previously inactive original R2/FinesseR1
    # record too, so a nonempty hidden-hand matching cannot conceal that error.
    game = _original_failed_owner_inspection()
    bank = game.state.clues.replace(
        accepted=game.state.clues.accepted.at[0, 1, 0].set(True))
    original = game.state.replace(clues=bank)
    prepared = knowledge.prepare_ready(original, game.authority, Topology.standard(2))
    game.state = original.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    game.authority = game.authority.replace(
        cur_player_idx=jnp.asarray(((0, 1),), game.authority.cur_player_idx.dtype))

    assert game.state.literal_masks[0, :5].tolist() == [3, 3, 3, 8, 16]
    assert game.state.clues.accepted[0, :, 0].tolist() == [True, True]
    assert game.state.clues.play_routes.alive[0, :, 0, 0].tolist() == [True, True]
    assert game.state.unresolved.tolist() == [True]
    assert not bool(game.state.ready.simplified.any())

    # Bob's model of Alice still has ordinary physical possibilities. Their
    # existence cannot authorize the record whose visible premises are corrupt.
    assert bool(game.state.ready.grounded_masks[0, 1, 0].any())
    assert not bool(game.state.ready.support_masks[0, 1].any())
    assert not bool(game.state.ready.good_touch_masks[0, 1].any())
    assert not bool(game.state.ready.role_masks[0, 1].any())
    assert not bool(game.state.ready.ready_masks[0, 1].any())
    assert not bool(game.state.ready.required_masks[0, 1].any())
    report = game.inspect_cards()
    assert not bool(report.card_note_masks[..., 1:8].any())
    assert not bool(report.ready_masks.any())
    assert not bool(report.complete.ready.any())
    verdict = game.evaluate((5,))
    assert verdict.follows.tolist() == verdict.violations.tolist() == [[False]]
    assert verdict.unresolved.tolist() == [[True]]
