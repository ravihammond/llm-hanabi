"""Prevent a hypothetical simplification from reviving old useful suppliers."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import records
from tests.src.rl.conventions.h_group.test_tracker_recipient_hall_failure import (
    _PREPARE_TWO,
    _independent_outside_boundary,
    _retain_private_recipient_pairs,
)


def _conditioned_supplier_boundary():
    """Declare a valid old G1 supplier beside recipient-only latent conflicts.

    Returns:
        A genuine public boundary with explicitly supplied convention records.
    """
    # Bob's three private pairs are possible until Rank2 narrows all three to
    # R2. His separate original G1 meaning is physically valid before that clue.
    game = _independent_outside_boundary()
    _retain_private_recipient_pairs(game)
    bank = game.state.clues
    group = int(bank.count[0])
    old = bank.play_routes
    routes = records.make_play_routes(
        old.identities.at[0, 1, group, 0].set(jnp.int8(10)),
        old.alive.at[0, 1, group, 0].set(True), old.stage_identity_masks,
        old.stage_roles, old.candidate_ids, old.conditional)
    bank = bank.replace(
        count=bank.count.at[0].add(1), giver=bank.giver.at[0, group].set(1),
        target=bank.target.at[0, group].set(0),
        focus_card_ids=bank.focus_card_ids.at[0, 1, group].set(1),
        accepted=bank.accepted.at[0, 1, group].set(True), play_routes=routes)
    state = game.state.replace(clues=bank)
    prepared = _PREPARE_TWO(state, game.authority)
    game.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return game


@pytest.mark.jax
def test_newly_simplified_recipient_cannot_borrow_its_old_giver_supplier():
    """Keep a discarded hypothetical G1 premise out of the new G2 connection."""
    # The old G1 is independently present before conditioning. The genuine
    # Rank2 clue then simplifies Bob's SELF frame and its dependent owner frames.
    game = _conditioned_supplier_boundary()
    assert int(game.state.ready.role_masks[0, 1, 0, 0, 0]) == 1 << 10
    group = int(game.state.clues.count[0])
    update = game.advance(16)
    assert update.follows.tolist() == [True]
    assert update.unresolved.tolist() == [False]

    # Original records remain for later reconsideration, but this new clue may
    # not retain a connection built from a supplier withdrawn during its query.
    assert int(game.state.clues.play_masks[0, 1, group]) & (1 << 11) == 0
    assert bool(game.inspect_cards().complete.card_notes.all())
