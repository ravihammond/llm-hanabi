"""Reuse an unplayed original after another candidate answers its old Prompt."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import hsm_types, knowledge, records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import assertion_support, scenario_support


def _original_red_prompt_with_unplayed_green():
    """Supply the source's original Prompt beside copy-consistent real cards.

    Returns:
        Natural Alice turn with the declared older R1/G1 supplier relationship.
    """
    # The archive supplies this initial relationship and these literal words.
    # Reserve a non-Green draw so later Green really refocuses surviving G1.
    game = scenario_support.Scenario(
        2, {0: (0, 10, 3, 8, 18), 1: (1, 6, 11, 16, 21)}, draws=(22,))
    words = jnp.uint32(1025)
    allowed = ((words & (jnp.uint32(1) << jnp.arange(25))) != 0).astype(
        game.authority.card_knowledge.dtype)
    game.authority = game.authority.replace(
        card_knowledge=game.authority.card_knowledge.at[0, 0, :2].set(allowed),
        ranks_revealed=game.authority.ranks_revealed.at[0, 0, :2, 0].set(1))
    state = game.state.replace(
        literal_masks=game.state.literal_masks.at[0, :2].set(words),
        literal_positive=game.state.literal_positive.at[0, :2].set(True))
    empty = records.empty_play_routes((2,))
    routes = records.make_play_routes(
        empty.identities.at[:, 0].set(1), empty.alive.at[:, 0].set(True),
        empty.stage_identity_masks.at[:, 0, 0].set(1),
        empty.stage_roles.at[:, 0, 0].set(2),
        empty.candidate_ids.at[:, 0, 0, :2].set(jnp.asarray((0, 1))),
        empty.conditional)
    bank = state.clues
    stored = jax.tree.map(lambda old, value: old.at[0, :, 0].set(value),
                          bank.play_routes, routes)
    bank = bank.replace(count=bank.count.at[0].set(1),
        target=bank.target.at[0, 0].set(1),
        touched_card_ids=bank.touched_card_ids.at[0, 0, 0].set(5),
        focus_card_ids=bank.focus_card_ids.at[0, :, 0].set(5),
        accepted=bank.accepted.at[0, :, 0].set(True), play_routes=stored)
    state = state.replace(clues=bank)

    # Production prepares every current fact from those declared premises.
    # All subsequent plays, clues, reveals, compactions and draws are genuine.
    prepared = jax.jit(knowledge.prepare_ready, static_argnames=("topology",))(
        state, game.authority, topology=Topology.standard(2))
    assert prepared.unresolved.tolist() == [False]
    game.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return game


@pytest.mark.jax
def test_unplayed_original_can_supply_a_later_connection_after_prompt_completion():
    """Free the old G1 candidate for an independently established later G2 chain."""
    # Source completed_connection_reuse43 declares its initial two-candidate
    # Prompt. Every following response and independent Green clue must be real.
    scenario = _original_red_prompt_with_unplayed_green()
    assert scenario.state.hand_card_ids[0, 0, :2].tolist() == [0, 1]
    answered = scenario.advance(5)
    assert answered.follows.tolist() == [True]
    assert answered.violations.tolist() == [False]
    assert answered.unresolved.tolist() == answered.capacity_overflow.tolist() == [False]
    assert int(scenario.state.revealed_identities[0, 0]) == 0
    assert assertion_support.card_location(scenario.state, 1) == (0, 0)
    assert scenario.state.clues.play_routes.done[0, :, 0, 0, 0].tolist() == [True, True]
    assert scenario.state.ready.role_masks[0, :, 0, 0, 1:3].tolist() == [[0, 0]] * 2

    # Bob's genuine Green clue identifies that surviving G1. Alice then uses
    # the same original as an existing Play connector for Bob's original7G2.
    for action in (12, 12):
        preview = scenario.evaluate((action,))
        selected = scenario.advance(action)
        assert selected.follows.tolist() == [True]
        assert selected.violations.tolist() == [False]
        assert selected.unresolved.tolist() == selected.capacity_overflow.tolist() == [False]
        for field in ("follows", "violations", "unresolved", "capacity_overflow"):
            assert getattr(selected, field).tolist() == getattr(preview, field)[:, 0].tolist()
    assert int(scenario.state.literal_masks[0, 1]) == 1024
    assert assertion_support.card_location(scenario.state, 1) == (0, 0)
    bank, group = scenario.state.clues, int(scenario.state.clues.count[0]) - 1
    assert bank.focus_card_ids[0, :, group].tolist() == [7, 7]
    routes = bank.play_routes
    for observer in range(2):
        lane = int((routes.alive[0, observer, group]
                    & (routes.identities[0, observer, group] == 11)).argmax())
        assert bool(routes.alive[0, observer, group, lane])
        assert int(routes.stage_roles[0, observer, group, lane, 0]) == 1
        assert routes.candidate_ids[0, observer, group, lane, 0].tolist() == [1, -1, -1, -1, -1]
    notes = scenario.inspect_cards().card_note_masks[0, 0]
    assert int(notes[0, hsm_types.CardNoteKind.PROMPT]) == 0
    assert int(notes[0, hsm_types.CardNoteKind.FINESSE]) == 0
