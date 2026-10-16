"""Create unmarked count knowledge without assigning convention facts in tests."""

from tests.src.rl.conventions.h_group import scenario_support


def _advance_count_history(scenario):
    """Reveal exhausted copies while retaining the original focus and fresh side.

    Args:
        scenario: Genuine five-seat authority and its returned convention state.
    """
    # A Rank1 marks Bob's Y1 before it plays. Its fresh R1 replacement receives
    # negative colors only; the old R2 stays unmarked and cannot be a One.
    actions = (28, 7, 18, 33, 17, 9, 1, 41, 21, 9,
               0, 43, 0, 34, 1, 4, 3, 27, 3, 9)
    tokens = (7, 7, 6, 5, 4, 3, 4, 3, 2, 1,
              2, 1, 2, 1, 2, 2, 3, 2, 3, 2)
    for turn, (action, expected_tokens) in enumerate(zip(actions, tokens, strict=True)):
        selected = scenario.advance(action)
        assert selected.capacity_overflow.tolist() == [False], turn
        assert selected.unresolved.tolist() == [False], turn
        assert int(scenario.authority.info_tokens.sum()) == expected_tokens, turn
        if turn in (1, 15):
            assert selected.follows.tolist() == [True], turn
            assert selected.violations.tolist() == [False], turn


def prior_trash_boundary(known_before):
    """Derive an unmarked R1/G1 side or known R1 from genuine visible copies.

    Args:
        known_before: Whether all three G1 copies are visible outside Alice/Bob.

    Returns:
        Alice boundary with unique R2 Chop4 and an unmarked R1 side20.
    """
    # Fourteen Red/Green cards have ranks2..5. Twelve begin in visible hands,
    # Alice discards R3 and Cathy discards the second R2. Original4 is therefore
    # the only remaining hidden high card, forced to R2 by its negative Rank1.
    hands = {0: (2, 0, 6, 8), 1: (1, 7, 23, 5),
             2: (1, 2, 3, 3), 3: (4, 11, 11, 12),
             4: (12, 13, 13, 14)}
    visible_draws = (10, 10, 10) if known_before else (7, 16, 17)
    draws = (0, 18, 9, visible_draws[0], visible_draws[1], 19, 22, visible_draws[2])
    scenario = scenario_support.Scenario(5, hands, draws=draws)
    _advance_count_history(scenario)

    # Discarding visible high copies preserves the same physical exhaustion.
    # Their replacement G1s distinguish prior certainty without touching side20.
    physical = scenario.authority.player_hands[0].reshape((5, 4, 25)).argmax(-1)
    visible = physical[2:]
    high = ((visible // 5 == 0) | (visible // 5 == 2)) & (visible % 5 > 0)
    discarded = scenario.authority.discard_pile[0].sum(axis=0)
    assert int(high.sum()) == 9
    assert int(discarded[0, 1:].sum() + discarded[2, 1:].sum()) == 4
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[1, 1, 0, 0, 0]]
    assert scenario.state.hand_card_ids[0, 1].tolist() == [4, 6, 20, 26]
    assert int(scenario.state.revealed_identities[0, 7]) == 5
    assert int(scenario.state.revealed_identities[0, 1]) == 0
    assert not bool(scenario.state.literal_positive[0, 4])
    assert not bool(scenario.state.literal_positive[0, 20])
    assert int(scenario.state.literal_masks[0, 4]) == 30750
    assert int(scenario.state.literal_masks[0, 20]) == 31775
    assert int(scenario.authority.cur_player_idx[0].argmax()) == 0
    return scenario
