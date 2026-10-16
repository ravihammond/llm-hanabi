# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Share genuine response geometry and explicitly supplied original local records."""

from functools import partial

import jax
import jax.numpy as jnp

from rl.conventions.h_group import knowledge, provenance, records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group.scenario_support import Scenario


prepare_response_notes = jax.jit(partial(
    knowledge.prepare_ready, topology=Topology.standard(5)))


def original_response_authority(explanation="good-touch", *, other_red=False,
                                older_green=False, prioritized_slot=None,
                                yellow_one_played=False, response_draw=None,
                                newer_focus_identity=None, initial_emily_clue=32):
    """Build the original public stacks and literals through actual game moves.

    Args:
        explanation: Independent literal, Good Touch or older-Play premise.
        other_red: Put the second real R2 on original0 for the unrelated control.
        older_green: Retain the unrelated case's original G4/G3/R3 focus faces.
        prioritized_slot: Original0 or3 for the independent G3 priority control.
        yellow_one_played: Actually play fresh Y1 so the original Y2 is safe.
        response_draw: Reserve the response's draw after four unchanged fillers.
        newer_focus_identity: Optional physical face on Cathy original10.
        initial_emily_clue: Actual Donald clue on Emily before building stacks.

    Returns:
        A genuine authority retaining the original supplier3 and focus10.
    """
    # Five harmless original departures make room for drawn public prerequisites.
    # The important R2, two focus cards and original connector never depart.
    draws = (0, 10, 15, 11, 16, 5, 20, 0, 10, 15)
    # Keep the three later draws fixed while changing only Alice's unrelated
    # replacement. A fresh R1 would add an unintended dead Red side touch.
    if explanation == "literal" and not other_red:
        draws += (6, 1, 2, 3)
    elif response_draw is not None:
        draws += (0, 1, 2, 3)
    if response_draw is not None:
        draws += (response_draw,)
    hands = {
        0: (1 if other_red else 4, 6, 21, 1),
        1: (7, 13, 23, 18), 2: (13, 12, 2, 16) if older_green else (3, 2, 17, 16),
        3: (8, 14, 24, 19), 4: (9, 12, 22, 5),
    }
    if prioritized_slot is not None:
        # Both real G3 copies remain within the physical deck. The public setup
        # compacts original3 to slot2 but preserves its order relative to0.
        hands[0] = (12, 6, 21, 1) if prioritized_slot == 0 else (1, 6, 21, 12)
        hands[2] = (13, 2, 17, 16)
    if newer_focus_identity is not None:
        # Arrange the true sibling before dealing; the existing deck owner still
        # checks physical copies and every later clue uses this actual hand.
        hands[2] = (*hands[2][:2], newer_focus_identity, hands[2][3])
    game = Scenario(5, hands, draws=draws)
    history = (31, 30, 39, initial_emily_clue, 15, 2, 2, 3, 0, 3, 7, 7, 7, 7, 7,
               31, 31, 39, 45, 28, 3,
               23 if explanation == "literal" or other_red else 24, 3, 3, 3)
    if yellow_one_played:
        # The native-safe control supplies public Y1 with a real play,
        # replacing only the unrelated Alice-to-Bob Rank4 setup clue.
        history = history[:15] + (7,) + history[16:]
    for index, action in enumerate(history):
        update = game.advance(action)
        verdict = (index, action, update.follows.tolist(), update.violations.tolist())
        assert update.capacity_overflow.tolist() == [False], verdict
        assert update.unresolved.tolist() == [False], verdict
    assert game.authority.fireworks.sum(axis=-1).tolist() == [[1, int(yellow_one_played), 2, 2, 0]]
    assert int(game.authority.cur_player_idx[0].argmax()) == 0
    assert int(game.state.hand_card_ids[0, 0, 2]) == 3
    assert game.state.hand_card_ids[0, 2, :3].tolist() == [8, 9, 10]
    source = 0 if prioritized_slot == 3 else 3
    assert bool(game.state.literal_positive[0, source])
    assert bool(game.state.literal_positive[0, 9])
    assert bool(game.state.literal_positive[0, 10])
    if explanation == "literal" and not other_red:
        assert not bool(game.state.literal_positive[0, 30])
        assert int(game.state.literal_masks[0, 30]) & 31 == 0
    return game


def original_response_records(game, explanation, *, unrelated=False,
                              newer_role=2, older_role=1):
    """Supply the source's current local clue records beside its real geometry.

    Args:
        game: Genuine arranged authority with the original physical card map.
        explanation: Independent permission family on original3, or none.
        unrelated: Retain the other original Prompt group for the wrong-card case.
        newer_role: Original newer response kind, Prompt2 or Finesse3.
        older_role: Independent older Play1, Prompt2 or Finesse3 prescription.

    Returns:
        Current bank retaining both original focus groups and their suppliers.
    """
    # As in the historical fixture, these named promises are component premises.
    # Current knowledge and every subsequent public response are still produced.
    actual = game.state.clues
    bank = records.empty(1, Topology.standard(5))
    names = ("count", "giver", "target", "kind", "value", "touched_card_ids")
    bank = bank.replace(**{name: getattr(actual, name) for name in names})
    play = bank.play_routes
    for group, focus, identities in ((6, 8, (3, 13)), (8, 10, (2, 17))):
        admitted = group == 8 or explanation == "older-play" or unrelated
        bank = bank.replace(
            accepted=bank.accepted.at[0, :, group].set(admitted),
            focus_card_ids=bank.focus_card_ids.at[0, :, group].set(focus))
        play = play.replace(
            identities=play.identities.at[0, :, group, :2].set(jnp.asarray(identities, jnp.int8)),
            alive=play.alive.at[0, :, group, :2].set(admitted))
    for group, lane, stage, mask, role, candidate in (
        (8, 0, 0, 2, newer_role, 3),
        (6, 0, 0, 2, 2 if unrelated else older_role, 3),
        (6, 0, 1, 4, 2, 9), (6, 1, 0, 1 << 12, 2, 9),
    ):
        play = play.replace(
            stage_identity_masks=play.stage_identity_masks.at[0, :, group, lane, stage].set(jnp.uint32(mask)),
            stage_roles=play.stage_roles.at[0, :, group, lane, stage].set(jnp.uint8(role)),
            candidate_ids=play.candidate_ids.at[0, :, group, lane, stage, 0].set(candidate),
            candidate_enabled=play.candidate_enabled.at[0, :, group, lane, stage].set(jnp.uint8(1)))
    bank = bank.replace(
        play_routes=play, touch_masks=bank.touch_masks.at[0, :, 8, 1].set(jnp.uint32(4 | (1 << 12))),
        touch_strength=bank.touch_strength.at[0, :, 8, 1].set(jnp.uint8(2)),
        touch_dependencies=bank.touch_dependencies.at[0, :, 8, 1].set(provenance.card_bits(jnp.int32(9))))
    return independent_response_record(bank, explanation)


def independent_response_record(bank, explanation):
    """Attach only the original independent permission being tested.

    Args:
        bank: Actual public clue geometry with both declared original focus groups.
        explanation: Literal, Good Touch, older Play or no independent source.

    Returns:
        Current bank with the selected independent original source family.
    """
    # Literal permission already belongs to the real public authority. The weak
    # note uses its own Rank2 clue; older Play stays in the original R4/G4 group.
    if explanation == "good-touch":
        return bank.replace(
            accepted=bank.accepted.at[0, :, 7].set(True),
            touch_masks=bank.touch_masks.at[0, :, 7, 2].set(jnp.uint32(2)),
            touch_strength=bank.touch_strength.at[0, :, 7, 2].set(jnp.uint8(1)),
            touch_dependencies=bank.touch_dependencies.at[0, :, 7, 2].set(
                provenance.card_bits(jnp.int32(3))))
    # The older-Play case keeps its original R4/G4 channel instead of adding an
    # invented standalone R2 focus. Its original first stage is already Play.
    return bank


def original_response_boundary(explanation="good-touch", *, other_red=False,
                               unrelated=False, response_draw=None):
    """Derive the original local response facts without an exhaustive solver.

    Args:
        explanation: Independent source family supplied to current local records.
        other_red: Reserve an unrelated original R2 instead of failed original R5.
        unrelated: Keep the original older Green focus and its optional Prompt.
        response_draw: Reserve a genuine response draw instead of sorted filler.

    Returns:
        Genuine scenario with current production-derived cached observer facts.
    """
    # The declared original relationships never set the expected resulting roles
    # or readiness. The actual four-stage knowledge producer derives those facts.
    game = original_response_authority(
        explanation, other_red=other_red, older_green=unrelated,
        response_draw=response_draw)
    bank = original_response_records(game, explanation, unrelated=unrelated)
    assert bank.target[0, 6:9].tolist() == [2, 0, 2]
    game.state = game.state.replace(clues=bank)
    prepared = prepare_response_notes(game.state, game.authority)
    assert prepared.unresolved.tolist() == [False]
    game.state = game.state.replace(ready=prepared.ready)
    return game


def _prepare_current_response_records(game, bank):
    """Derive shared facts from supplied current records and the real authority.

    Args:
        game: Actual scenario whose stable IDs and public card counts stay fixed.
        bank: Explicit original component premises, never expected card outputs.

    Returns:
        The scenario carrying only production-derived readiness and roles.
    """
    # Every supplied relationship passes through the same four knowledge rounds
    # as real retained clues. Neither the expected role nor its permission is set.
    state = game.state.replace(clues=bank)
    prepared = prepare_response_notes(state, game.authority)
    assert prepared.unresolved.tolist() == [False]
    game.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return game
