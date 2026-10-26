"""Keep Chop protection separate from each genuinely produced connection kind."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import action_diagnostics
from tests.src.rl.conventions.h_group import clue_rule_test_support, scenario_support


def _connected_boundary(kind, duplicate):
    """Produce original blind, clued or established R2 supplier permissions.

    Args:
        kind: Finesse, Prompt or established connection control.
        duplicate: Put the source's unclued second R3 on Bob's original Chop.

    Returns:
        Actual Alice boundary with source hands, R1 stack and original R2.
    """
    # A real R1 play and Y2 replacement produce the source's final hands. The
    # two clued controls first get literal Rank2 from a genuinely rejected clue.
    # Cathy refunds one clue by discarding B3 and drawing its other copy; this
    # never changes original Bob R2 or original Cathy R3 focus membership.
    draws = (6,) if kind == "finesse" else (6, 22)
    scenario = scenario_support.Scenario(
        3, {0: (0, 5, 10, 15, 20), 1: (2 if duplicate else 7, 11, 16, 21, 1),
            2: (2, 8, 12, 17, 22)}, draws=draws)
    prefix = (5, 11, 14) if kind == "finesse" else (14, 14, 26, 5, 11, 4)
    for turn, action in enumerate(prefix):
        setup = scenario.advance(action)
        assert setup.capacity_overflow.tolist() == [False]
        assert setup.unresolved.tolist() == [False]
        if kind != "finesse" and turn == 2:
            assert setup.follows.tolist() == [False]
            assert setup.violations.tolist() == [True]
    if kind == "established":
        established = scenario.advance(21)
        assert established.follows.tolist() == [True]
        assert established.violations.tolist() == [False]
        assert established.capacity_overflow.tolist() == [False]
        assert established.unresolved.tolist() == [False]
        for action in (11, 14):
            filler = scenario.advance(action)
            assert filler.capacity_overflow.tolist() == [False]
            assert filler.unresolved.tolist() == [False]
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[1, 0, 0, 0, 0]]
    physical = scenario.authority.player_hands[0].reshape((3, 5, 25))
    assert jnp.argmax(physical, axis=-1).tolist() == [
        [5, 10, 15, 20, 6], [2 if duplicate else 7, 11, 16, 21, 1],
        [2, 8, 12, 17, 22]]
    assert int(scenario.state.hand_card_ids[0, 1, 4]) == 9
    assert bool(scenario.state.literal_positive[0, 9]) is (kind != "finesse")
    assert not bool(scenario.state.literal_positive[0, 5])
    assert not bool(scenario.state.literal_positive[0, 10])
    ready = scenario.state.ready.ready_masks[0, 1, 1, 4]
    assert ready.tolist() == ([2, 0, 0] if kind == "established" else [0] * 3)
    if kind == "finesse":
        assert not bool(jnp.any(scenario.state.ready.role_masks[0, :, 1, 4, :3]))
    if kind == "prompt":
        # Alice's first Blue clue to Bob also excludes B2 from original ID9.
        # The later Rank2 still leaves four future/current colors uncertain.
        twos = sum(1 << identity for identity in (1, 6, 11, 16))
        assert int(scenario.state.literal_masks[0, 9]) == twos
        assert int(scenario.state.ready.support_masks[0, 1, 1, 4]) == twos
        assert scenario.state.ready.role_masks[0, 1, 1, 4, :3].tolist() == [0] * 3
    if kind == "established":
        assert int(scenario.state.ready.support_masks[0, 1, 1, 4]) == 2
        assert int(scenario.state.ready.role_masks[0, 1, 1, 4, 0]) == 2
    return scenario


@pytest.mark.jax
@pytest.mark.parametrize("kind", ("finesse", "prompt", "established"))
@pytest.mark.parametrize("duplicate", (False, True), ids=("unique", "duplicate"))
def test_connected_chop_play_keeps_independent_save_principle(kind, duplicate):
    """Keep each R2 connection, protecting only a unique original R3 Chop.

    Args:
        kind: Independently produced blind, clued or already playable supplier.
        duplicate: Original visible but unprotected second R3 on Bob's Chop.
    """

    # The source's whole six-control matrix keeps the connection permission
    # independent from unique Chop protection and from named Save identities.
    scenario = _connected_boundary(kind, duplicate)

    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 15)
    expected = {"finesse_route": kind == "finesse", "prompt_route": kind == "prompt",
                "direct_route": kind == "established", "save_principle": not duplicate}
    for name, value in expected.items():
        index = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., index].tolist() == [value]
    assert int(diagnostic.meaning_identities[0, 1]) & 4
    assert not int(diagnostic.meaning_identities[0, 3]) & 4
    assert not int(diagnostic.meaning_identities[0, 4]) & 4
    assert diagnostic.focus_card_ids.tolist() == [[10]]
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]
