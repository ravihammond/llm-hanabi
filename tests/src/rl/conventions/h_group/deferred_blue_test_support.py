"""Earn forward Blue connections through real clues, plays and fresh draws."""

from typing import NamedTuple

from rl.conventions.h_group import action_diagnostics
from tests.src.rl.conventions.h_group import (
    assertion_support, clue_rule_test_support, scenario_support)
from tests.src.rl.conventions.h_group.retained_blue_test_support import (
    _play_known_original)


class BlueOriginals(NamedTuple):
    """Name the original cards rather than their changing hand slots."""

    prerequisite: int
    blind: int
    focus: int


def _advance_setup(game, actions):
    """Advance real setup events without assuming their convention verdicts.

    Args:
        game: Genuine scenario with its current returned tracker state.
        actions: Explicit physically legal setup actions in real turn order.
    """
    # These turns establish public literals and draws; they supply no fake roles.
    for action in actions:
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]


def _accept_blue_connection(game, action, focus, *, minimum_value=None):
    """Require the actual clue to earn the forward connection at the shared seam.

    Args:
        game: Genuine scenario immediately before the new clue.
        action: Colour or rank clue giving the same original focus its meaning.
        focus: Independently specified original focused B4.
        minimum_value: Optional independently expected value of the fresh response.
    """
    # Canonical inspection and the selected update must agree on admission.
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, action)
    assert diagnostic.focus_card_ids.tolist() == [[focus]]
    assert preview.follows.tolist() == [True]
    assert preview.violations.tolist() == [False]
    column = action_diagnostics.ACTION_FACT_NAMES.index("finesse_route")
    assert diagnostic.facts[..., column].tolist() == [True]
    if minimum_value is not None:
        column = action_diagnostics.ACTION_FACT_NAMES.index("minimum_value")
        assert diagnostic.facts[..., column].tolist() == [minimum_value]
    selected = game.advance(action)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name).tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]


def before_blue_two_response(*, unrelated_identity=6, competing_supplier=False,
                             extra_draws=(), cathy_identity=17, focus_action=27,
                             emily_replacement=2):
    """Earn Alice B2 then Bob blind B3 before Emily's known B4.

    Args:
        unrelated_identity: Bob's physical unrelated Y1 or Y2 control.
        competing_supplier: Donald draws a second fresh B3 before the new clue.
        extra_draws: Reserved replacements after the five explicit setup draws.
        cathy_identity: Cathy's untouched W3 or hidden B3 counterfactual.
        focus_action: Alice's actual Blue27 or Rank4 clue46 to Emily.
        emily_replacement: Emily's first unrelated replacement, normally R3.

    Returns:
        Real Bob turn after admission, with original Alice0, Bob21 and Emily19.
    """
    # Alice's B2 receives Blue and Rank2 before Bob draws his unmarked B3.
    # Emily's B1 and B4 become independently known through their own real clues.
    hands = {0: (21, 5, 10, 15), 1: (0, unrelated_identity, 11, 4),
             2: (2, 7, 12, cathy_identity),
             3: (3, 8, 13, 18),
             4: (20, 9, 14, 23)}
    draws = (emily_replacement, 22, *((22,) if competing_supplier else ()),
             0, 1, 6, *extra_draws)
    game = scenario_support.Scenario(5, hands, draws=draws)
    _advance_setup(game, (27, 27, 39, 28, 1, 46, 3, 38,
                          3 if competing_supplier else 33))
    assert int(game.state.literal_masks[0, 0]) == 1 << 21
    assert int(game.state.literal_masks[0, 19]) == 1 << 23
    assert assertion_support.card_location(game.state, 21) == (1, 3)
    assert not bool(game.state.literal_positive[0, 21])
    _play_known_original(game, 4, 16, 20)
    value = True if not competing_supplier and cathy_identity != 22 else None
    _accept_blue_connection(game, focus_action, 19, minimum_value=value)
    assert int(game.authority.cur_player_idx[0].argmax()) == 1
    return game


def established_blue_three(*, competing_supplier=False, extra_draws=(),
                           cathy_identity=17, focus_action=27, emily_replacement=2):
    """Play Alice's prerequisite before Bob's first playable B3 response.

    Args:
        competing_supplier: Preserve Donald's separate original B3 possibility.
        extra_draws: Reserved replacements after this genuine setup.
        cathy_identity: Cathy's untouched W3 or B3 control.
        focus_action: Real Blue or Rank4 clue to Emily's B4.
        emily_replacement: Emily's first unrelated replacement.

    Returns:
        Real Bob boundary and named original cards for the retained connection.
    """
    # Bob passes before B2 is played. That early turn cannot decline the still
    # unavailable B3; Alice's later B2 opens Bob's response before Emily returns.
    game = before_blue_two_response(unrelated_identity=6,
        competing_supplier=competing_supplier, extra_draws=extra_draws,
        cathy_identity=cathy_identity, focus_action=focus_action,
        emily_replacement=emily_replacement)
    _advance_setup(game, (42, 38, 0, 28))
    _play_known_original(game, 4, 0, 21)
    assert int(game.authority.cur_player_idx[0].argmax()) == 1
    assert assertion_support.card_location(game.state, 21) == (1, 3)
    return game, BlueOriginals(0, 21, 19)


def blue_three_before_intervening_observers(*, cathy_identity=17, mark_observers=True):
    """Earn Bob B2 then Emily blind B3 before Alice's known B4.

    Args:
        cathy_identity: Cathy's original hidden W3 or B3 counterfactual.
        mark_observers: Mark both intervening hands, or retain their ambiguity.

    Returns:
        Actual Cathy boundary and original Bob4, Emily20 and Alice3.
    """
    # Donald gives the new clue. Cathy and Donald have genuine intervening turns
    # after Bob's prerequisite, before Emily's playable response and Alice's turn.
    hands = {0: (20, 9, 14, 23), 1: (21, 6, 11, 19),
             2: (2, 7, 12, cathy_identity), 3: (3, 8, 13, 18),
             4: (0, 5, 10, 4)}
    if mark_observers:
        # Known Twos cannot be an ordinary B3 Prompt in Cathy's hidden hand.
        hands[2] = (1, 6, 11, 16)
    game = scenario_support.Scenario(5, hands, draws=(22, 3, 1, 0, 2, 10))
    _advance_setup(game, (12, 27, 44, 33, 3))
    _play_known_original(game, 4, 0, 20)
    _advance_setup(game, (46, 31, 44 if mark_observers else 39, 32, 0, 3, 44))
    _accept_blue_connection(game, 17, 3)
    _advance_setup(game, (46, 0))
    _play_known_original(game, 4, 4, 21)
    assert int(game.authority.cur_player_idx[0].argmax()) == 2
    assert assertion_support.card_location(game.state, 20) == (4, 3)
    return game, BlueOriginals(4, 20, 3)
