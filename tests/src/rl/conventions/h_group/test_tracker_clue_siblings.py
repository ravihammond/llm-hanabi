"""Retain compatible meanings within one genuinely admitted original clue."""

import numpy as np
import pytest

from rl.conventions.h_group import action_diagnostics, scope_records
from tests.src.rl.conventions.h_group import clue_rule_test_support, scenario_support


def _original_compatible_two_sibling_boundary():
    """Create compatible R2 and Y2 possibilities through three actual moves.

    Returns:
        Genuine Alice boundary before the Rank2 clue to original Cathy10.
    """
    # The actual Y1 play opens Yellow2 while leaving Red1 unplayed. Bob's
    # newest original9 is physically R1 but has no prior clue or useful promise;
    # it can supply the new R2 Finesse without constraining direct Yellow2.
    scenario = scenario_support.Scenario(3, {
        0: (5, 0, 12, 18, 24), 1: (7, 11, 16, 21, 0),
        2: (1, 8, 13, 17, 22)}, draws=(6,))
    for action in (5, 12, 14):
        selected = scenario.advance(action)
        assert selected.capacity_overflow.tolist() == [False]
        assert selected.unresolved.tolist() == [False]

    # Incidental legal clues need not Follow. Their actual public literals
    # still affect current support, and no trusted R1 source is manufactured.
    assert int(scenario.authority.turn[0]) == 3
    assert scenario.state.hand_card_ids[0, 1].tolist() == [5, 6, 7, 8, 9]
    assert not bool(scenario.state.clues.accepted.any())
    assert int(scenario.state.ready.good_touch_masks[0, 0, 1, 4]) == 0
    return scenario


def _assert_red_two_alone_keeps_the_original_supplier(routes):
    """Keep the R1 Finesse on R2 without transferring it to direct Y2.

    Args:
        routes: Actual selected recipient observer's native Play alternatives.
    """
    # Select the meanings by identity, never by their allocation or a chosen
    # hidden-card matching. Both alternatives belong to the same original clue.
    alive = np.asarray(routes.alive)
    identities = np.asarray(routes.identities)
    red = np.flatnonzero(alive & (identities == 1))
    yellow = np.flatnonzero(alive & (identities == 6))
    assert red.size == yellow.size == 1
    red, yellow = int(red[0]), int(yellow[0])
    assert routes.stage_identity_masks[red].tolist() == [1, 0, 0, 0]
    assert routes.stage_roles[red].tolist() == [3, 0, 0, 0]
    assert routes.candidate_ids[red, 0].tolist() == [9, -1, -1, -1, -1]

    # The Y1 public play already makes Y2 immediate. That sibling must not
    # inherit R2's supplier, even though the actor sees an actual Red focus.
    assert routes.stage_identity_masks[yellow].tolist() == [0] * 4
    assert routes.stage_roles[yellow].tolist() == [0] * 4
    assert routes.candidate_ids[yellow].tolist() == [[-1] * 5] * 4


@pytest.mark.jax
def test_selected_clue_keeps_red_and_yellow_twos_with_their_own_suppliers():
    """Retain the compatible siblings through actual selected admission."""
    # The archive's overcharged R2 upper bound is not a feasibility premise.
    # Here real Y1 progress permits direct Y2, while original Bob9 can supply
    # R1 for a genuinely compatible R2 alternative on Cathy's same focus10.
    scenario = _original_compatible_two_sibling_boundary()
    assert int(np.argmax(np.asarray(scenario.authority.cur_player_idx[0]))) == 0
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[0, 1, 0, 0, 0]]
    assert scenario.state.hand_card_ids[0, 1, 4].item() == 9
    assert int(scenario.state.literal_masks[0, 9]) == 33554431
    assert not bool(scenario.state.literal_positive[0, 9])
    assert scenario.state.hand_card_ids[0, 2, 0].item() == 10
    assert int(np.argmax(np.asarray(scenario.authority.player_hands[0, 2, 0]))) == 1
    assert not bool(scenario.state.literal_positive[0, 10])

    # Public preview certifies the actual Red focus without selecting away the
    # recipient's compatible direct Yellow interpretation or changing its role.
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 26)
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert verdict.capacity_overflow.tolist() == verdict.unresolved.tolist() == [False]
    assert diagnostic.focus_card_ids.tolist() == [[10]]
    assert int(diagnostic.meaning_identities[0, 1]) & 2
    assert int(diagnostic.meaning_identities[0, 0]) & 64
    for name in ("finesse_route", "direct_route"):
        column = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., column].tolist() == [True]

    # Only the actual returned selected group is inspected. Other naturally
    # admitted identities remain allowed; this law concerns the required pair.
    group = int(scenario.state.clues.count[0])
    selected = scenario.advance(26)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    routes, _, focus, accepted = scope_records.group_at(scenario.state.clues, 0, 2, group)
    assert bool(accepted) and int(focus) == 10
    assert int(routes.masks) & 66 == 66
    assert int(scenario.state.ready.support_masks[0, 2, 2, 0]) & 66 == 66
    _assert_red_two_alone_keeps_the_original_supplier(routes)
