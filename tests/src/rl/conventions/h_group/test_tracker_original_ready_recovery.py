"""Keep pre-clue readiness separate from a candidate's recovered identity facts."""

import jax.numpy as jnp
import pytest

from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.conventions.h_group.test_tracker_recipient_hall_failure import (
    _retain_private_recipient_pairs,
)


def _negative_two_predecessor_boundary():
    """Declare a protected Y1/Y2 before Rank2 exposes its Y1 identity.

    Returns:
        Alice's genuine turn with Bob's original ambiguous Yellow predecessor.
    """
    # Real Red1 progress and Alice's real Rank1 evidence leave the new Rank2
    # following for Alice. Bob's private recipient pairs remain possible until
    # that clue, when their three Red2 restrictions require simplification.
    game = scenario_support.Scenario(2, {
        0: (0, 10, 15, 20, 12), 1: (1, 6, 11, 5, 23),
    }, draws=(3,))
    for action in (5, 15):
        update = game.advance(action)
        assert update.unresolved.tolist() == [False]

    # This declared old literal pair includes the actual Y1. It is protected,
    # but Y2 is unplayable, so it supplies no original ready Y1 predecessor.
    yellow_pair = (1 << 5) | (1 << 6)
    game.state = game.state.replace(
        literal_masks=game.state.literal_masks.at[0, 8].set(yellow_pair),
        literal_positive=game.state.literal_positive.at[0, 8].set(True))
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    game.authority = game.authority.replace(
        card_knowledge=game.authority.card_knowledge.at[0, 1, 3].set(
            ((bits & yellow_pair) != 0).astype(game.authority.card_knowledge.dtype)),
        colors_revealed=game.authority.colors_revealed.at[0, 1, 3, 1].set(1))
    _retain_private_recipient_pairs(game)
    return game


@pytest.mark.jax
def test_negative_clue_cannot_make_a_recovered_predecessor_originally_ready():
    """Retain Y2 Save when only the new negative clue identifies its predecessor."""
    game = _negative_two_predecessor_boundary()
    assert int(game.state.ready.grounded_masks[0, 1, 1, 3]) == 96
    assert int(game.state.ready.support_masks[0, 1, 1, 3]) == 96
    group = int(game.state.clues.count[0])

    # Rank2 does not touch Bob's Y1. Its new literal certainty must not be
    # mistaken for pre-clue readiness after Bob's old meanings are withdrawn.
    update = game.advance(16)
    assert update.follows.tolist() == [True]
    assert update.unresolved.tolist() == [False]
    assert int(game.state.literal_masks[0, 8]) == 1 << 5
    assert int(game.state.clues.save_routes.masks[0, 1, group]) & (1 << 6)
