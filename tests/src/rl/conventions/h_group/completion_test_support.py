"""Share genuine colored-play histories for useful and duplicate Two controls."""

import jax.numpy as jnp

from tests.src.rl.conventions.h_group import scenario_support


def duplicate_twos_boundary(pair_at_chop=False, extra_draws=()):
    """Build the original Green2 board with two unmarked original recipient copies.

    Args:
        pair_at_chop: Keep the older Green2 on Chop rather than behind original R3.
        extra_draws: Optional subsequent genuine replacements after this boundary.

    Returns:
        Genuine Alice boundary with Red2/Yellow2/Green1/White2/Blue2 established.
    """
    # Alternating actual colored plays establish every public predecessor.
    # Different reserved originals change the pair's position without editing
    # fireworks, card knowledge or the returned convention state.
    tail = 11 if pair_at_chop else 2
    fourth_draw = 2 if pair_at_chop else 11
    scenario = scenario_support.Scenario(
        2, {0: (0, 5, 15, 20, 10), 1: (1, 6, 16, 21, tail)},
        draws=(0, 11, 5, fourth_draw, 10, 7, 15, 17, 20) + tuple(extra_draws))
    for action in (5,) * 9 + (15,):
        setup = scenario.advance(action)
        assert setup.capacity_overflow.tolist() == [False]
        assert setup.unresolved.tolist() == [False]
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[2, 2, 1, 2, 2]]
    physical = scenario.authority.player_hands[0].reshape((2, 5, 25))
    expected = [11, 11, 2, 7, 17] if pair_at_chop else [2, 11, 11, 7, 17]
    assert jnp.argmax(physical, axis=-1).tolist() == [[0, 5, 10, 15, 20], expected]
    slots = (0, 1) if pair_at_chop else (1, 2)
    originals = (9, 11) if pair_at_chop else (11, 13)
    assert scenario.state.hand_card_ids[0, 1, jnp.asarray(slots)].tolist() == list(originals)
    assert scenario.state.literal_positive[0, jnp.asarray(originals)].tolist() == [False, False]
    return scenario


def unique_twos_boundary(future_blue=False):
    """Leave original G2 beside played R2 with one deliberate blocking condition.

    Args:
        future_blue: Leave Blue entirely unplayed instead of promising Alice's G2.

    Returns:
        Genuine Alice boundary before the original Rank2 clue to Bob.
    """
    # Both paths preserve Bob's actual R3/R2/G2/Y3/W3 geometry. The future
    # control spends tokens on unrelated colors before discarding Blue1/Blue2;
    # its R2 side retains the live Blue2 alternative after the incoming Rank2.
    first = 0 if future_blue else 11
    draws = (first, 1, 5, 11, 10, 7, 15, 17, 20)
    scenario = scenario_support.Scenario(
        2, {0: (0, 5, 15, 20, 10), 1: (1, 6, 16, 21, 2)}, draws=draws)
    history = ((5,) * 6 + (11, 10, 0, 0, 5, 12) if future_blue
               else (5,) * 9 + (16,))
    for action in history:
        setup = scenario.advance(action)
        assert setup.capacity_overflow.tolist() == [False]
        assert setup.unresolved.tolist() == [False]
    expected = [2, 2, 1, 2, 0 if future_blue else 2]
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [expected]
    physical = scenario.authority.player_hands[0].reshape((2, 5, 25))
    assert jnp.argmax(physical[1], axis=-1).tolist() == [2, 1, 11, 7, 17]
    assert scenario.state.hand_card_ids[0, 1, :3].tolist() == [9, 11, 13]
    assert not bool(scenario.state.literal_positive[0, 9])
    assert scenario.state.literal_positive[0, 11:14:2].tolist() == [False, False]
    if future_blue:
        assert int(scenario.state.literal_masks[0, 11]) & (1 << 21)
    else:
        assert int(scenario.state.ready.good_touch_masks[0, 0, 0, 0]) == 2048
        assert scenario.state.hand_card_ids[0, 0, 0].item() == 10
    return scenario


def _blue_connection_setup(connection_kind, blocked):
    """Keep each original full-stack and last-useful-rank deal copy-consistent.

    Args:
        connection_kind: Original Prompt, established Play or new Finesse.
        blocked: Whether both B4 copies are publicly discarded.

    Returns:
        Initial hands, real replacement order, actions and exact token sequence.
    """
    # Full completion reaches Blue3; the blocked family instead plays Blue1
    # and discards its two actual B4 copies, making B3 the last useful rank.
    own = (20, 23, 23, 0, 5) if blocked else (20, 21, 22, 0, 5)
    other = (1, 7, 11, 16, 21 if blocked else 23)
    target = (2, 17, 20, 22 if blocked else 24, 11 if blocked else 23)
    if connection_kind == "finesse":
        history = (5, 25, 20, 0, 25, 20, 0, 25, 20, 26, 25, 4)
        tokens = (8, 7, 6, 7, 6, 5, 6, 5, 4, 3, 2, 3)
        return (own, other, target), (10, 15, 6, 12), history, tokens

    # The initial color clue supplies original protection only. An additional
    # true rank clue identifies the established control before Blue is built.
    last = (26 if blocked else 28) if connection_kind == "established" else 20
    prefix = (14, 25, last)
    if blocked:
        history = prefix + (5, 1, 20, 0, 25, 20, 0, 4, 20, 26, 25, 4)
        tokens = (7, 6, 5, 5, 6, 5, 6, 5, 4, 5, 6, 5, 4, 3, 4)
    else:
        history = prefix + (5, 1, 20, 5, 25, 20, 5, 4, 20, 28, 25, 4)
        tokens = (7, 6, 5, 5, 6, 5, 5, 4, 3, 3, 4, 3, 2, 1, 2)
    return (own, other, target), (10, 3, 15, 6, 13, 12), history, tokens


def supported_blue_boundary(connection_kind, blocked):
    """Reach a complete Blue stack with an originally clued supplier.

    Args:
        connection_kind: Original supplier rule requested by this fixture.
        blocked: Whether the last useful rank is below Five.

    Returns:
        Genuine Alice boundary with its original supplier and off-Chop focus.
    """
    # The original Blue clue arrives before any Blue rank is playable. It
    # cannot itself establish B4 Play, but it protects Bob's original supplier.
    hands, draws, history, tokens = _blue_connection_setup(connection_kind, blocked)
    scenario = scenario_support.Scenario(3, dict(enumerate(hands)), draws=draws)
    for turn, action in enumerate(history):
        assert int(scenario.authority.cur_player_idx[0].argmax()) == turn % 3
        setup = scenario.advance(action)
        assert setup.capacity_overflow.tolist() == [False]
        assert setup.unresolved.tolist() == [False]
        assert int(scenario.authority.info_tokens.sum()) == tokens[turn]
        if turn == 0 and connection_kind != "finesse":
            assert setup.follows.tolist() == [False]
            assert setup.violations.tolist() == [True]

    # Bob discards Y3 and its temporary R4 replacement to fund the extra clues.
    # Only unrelated cards change; Bob9 survives in slot3,
    # and Cathy's original13 keeps the real negative-Four clue without moving.
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[0, 0, 0, 0, 1 if blocked else 3]]
    assert int(scenario.authority.info_tokens.sum()) > 0
    slot = 4 if connection_kind == "finesse" else 3
    assert scenario.state.hand_card_ids[0, 1, slot].item() == 9
    assert scenario.state.hand_card_ids[0, 2, 3].item() == 13
    supplier, focus = (21, 22) if blocked else (23, 24)
    if connection_kind != "finesse":
        expected = 1 << supplier if connection_kind == "established" else 31 << 20
        assert int(scenario.state.literal_masks[0, 9]) == expected
    assert bool(scenario.state.literal_positive[0, 9]) is (connection_kind != "finesse")
    assert not bool(scenario.state.ready.role_masks[0, 0, 1, slot].any())
    assert not bool(scenario.state.literal_positive[0, 10])
    assert int(scenario.state.literal_masks[0, 13]) & (1 << focus)
    assert not int(scenario.state.literal_masks[0, 13]) & (1 << supplier)
    if blocked:
        assert int(scenario.authority.discard_pile[0, :, 4, 3].sum()) == 2
    return scenario


def incomplete_blue_boundary():
    """Give only the old side a negative-Five clue before the new B4 arrives.

    Returns:
        Genuine Alice boundary with live B5 unaccounted for by its B3-to-B4 chain.
    """
    # A real Rank5 clue marks unrelated Y5, excluding Five on original B1.
    # The focus is drawn afterward and cannot inherit that negative information.
    scenario = scenario_support.Scenario(
        3, {0: (20, 21, 0, 5, 10), 1: (2, 7, 11, 16, 22),
            2: (1, 17, 20, 8, 9)}, draws=(23, 15, 22, 6))
    history = (29, 25, 3, 5, 1, 20, 5, 25, 20, 27, 25, 20)
    tokens = (7, 6, 7, 7, 8, 7, 7, 6, 5, 4, 3, 2)
    for turn, action in enumerate(history):
        assert int(scenario.authority.cur_player_idx[0].argmax()) == turn % 3
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
        assert int(scenario.authority.info_tokens.sum()) == tokens[turn]

    # Both the original side and its new focus retain their actual IDs. B5 is
    # still live: no B4/B5 was discarded, and Blue has reached only rank2.
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[0, 0, 0, 0, 2]]
    assert scenario.state.hand_card_ids[0, 2].tolist() == [10, 11, 12, 14, 15]
    assert scenario.state.hand_card_ids[0, 1, 4].item() == 17
    assert not bool(scenario.state.literal_positive[0, 10])
    assert not bool(scenario.state.literal_positive[0, 15])
    assert not int(scenario.state.literal_masks[0, 12]) & (1 << 24)
    assert int(scenario.state.literal_masks[0, 15]) & (1 << 24)
    assert not int(scenario.state.literal_masks[0, 15]) & (1 << 22)
    assert int(scenario.authority.discard_pile[0, :, 4, 3:].sum()) == 0
    return scenario
