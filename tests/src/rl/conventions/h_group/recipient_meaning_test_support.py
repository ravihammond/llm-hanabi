"""Arrange recipient ambiguity through actual public moves and original IDs."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from rl.conventions.h_group import action_diagnostics, hsm_types, knowledge
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import clue_rule_test_support, scenario_support


_prepare_three = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(3)))


@jax.jit
def recipient_categories(state, boundary):
    """Read every actual observer's recipient categories through the shared core.

    Args:
        state: Genuine selected boundary with original local clue alternatives.
        boundary: Matching authority with unchanged actual acting seat.

    Returns:
        Bob's diagnostic named roles and ready words in each observer scope.
    """
    # The same producer backs canonical inspection. No observer row is obtained
    # by editing the public actor or pretending a concealed source is visible.
    context = knowledge.prepare_context(state, boundary, Topology.standard(3))
    categories, ready, _ = knowledge.project_diagnostics(context, state.clues)
    return categories[:, :, 1, 5:10], ready[:, :, 1, 5:10]


def immediate_two_boundary(*, giver_owned=False):
    """Create Yellow and Green stacks while leaving Bob's original Chop alone.

    Args:
        giver_owned: Leave Alice a genuinely learned uncertain One and Bob R2.

    Returns:
        Genuine Alice boundary with original Bob Two still unmarked on Chop.
    """
    # Alice's two actual plays build Yellow and Green without installing any
    # firework or card knowledge. Each draw restores the original future hand.
    alice = (5, 10, 0 if giver_owned else 2, 8, 13)
    bob = (1 if giver_owned else 6, 4, 9, 14, 19)
    cathy = (3, 16 if giver_owned else 7, 12, 17, 22)
    scenario = scenario_support.Scenario(
        3, {0: alice, 1: bob, 2: cathy}, draws=(18, 23))
    for action in (5, 28, 23, 5, 28, 20 if giver_owned else 23):
        setup = scenario.advance(action)
        assert setup.capacity_overflow.tolist() == [False]
        assert setup.unresolved.tolist() == [False]

    # Rank4 fillers mark only future fours. The separate giver-owned control
    # finally learns Alice's surviving One through Rank1. A broad White clue
    # would change the independent Save law; Bob's originals stay untouched.
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[0, 1, 1, 0, 0]]
    physical = scenario.authority.player_hands[0].reshape((3, 5, 25))
    assert jnp.argmax(physical, axis=-1).tolist() == [
        [alice[2], 8, 13, 18, 23], list(bob), list(cathy)]
    assert int(scenario.state.hand_card_ids[0, 1, 0]) == 5
    assert not bool(scenario.state.literal_positive[0, 5])
    assert not bool(jnp.any(scenario.state.ready.role_masks[0, :, 1, 0]))
    assert scenario.state.literal_masks[0, (3, 4, 15)].tolist() == [
        sum(1 << identity for identity in (3, 8, 13, 18, 23))] * 3

    # Both fillers target Alice. Marking Cathy's B3 Blue would create a new
    # hidden B1 Prompt that the original unmarked Cathy fixture never had.
    assert scenario.state.literal_positive[0, 10:15].tolist() == [False] * 5
    assert scenario.state.literal_masks[0, 10:15].tolist() == [
        hsm_types.FULL_IDENTITY_MASK] * 5
    if giver_owned:
        # The final real Rank1 clue learns Alice's old One without identifying
        # its color. Cathy's visible off-Chop W2 remains wholly unmarked.
        assert setup.follows.tolist() == [True]
        assert setup.violations.tolist() == [False]
    return scenario


def ready_fives_boundary():
    """Build two four-high stacks through successful original-card plays.

    Returns:
        Genuine Alice boundary with Bob's original Y5 still unmarked Chop.
    """
    # Players supply Y1 through Y4, then G1 through G4 in turn order. Reserved
    # draws restore every final hand from the source's independently set deal.
    scenario = scenario_support.Scenario(
        3, {0: (5, 8, 12, 0, 1), 1: (6, 10, 13, 9, 22),
            2: (7, 11, 16, 17, 18)},
        draws=(2, 23, 20, 3, 7, 21, 15, 12))
    for action in (5,) * 8 + (23,):
        setup = scenario.advance(action)
        assert setup.capacity_overflow.tolist() == [False]
        assert setup.unresolved.tolist() == [False]

    # Only the literal future Four is marked in Alice's hand. No hidden Five
    # supplier or board count is installed to influence the incoming Save.
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[0, 4, 4, 0, 0]]
    physical = scenario.authority.player_hands[0].reshape((3, 5, 25))
    assert jnp.argmax(physical, axis=-1).tolist() == [
        [0, 1, 2, 3, 15], [9, 22, 23, 7, 12], [16, 17, 18, 20, 21]]
    assert int(scenario.state.hand_card_ids[0, 1, 0]) == 8
    assert not bool(scenario.state.literal_positive[0, 8])
    return scenario


def unknown_one_boundary(color=4):
    """Retain one ready R1/W1/B1 supplier beside Bob's unmarked Y2 Chop.

    Args:
        color: Actual red, white or blue color of the still ambiguous original One.

    Returns:
        Genuine Alice boundary with Yellow1/Green1 and untouched Cathy W2.
    """
    # Real plays establish the two ready colors. Unrelated public discards
    # refund tokens while preserving original Bob Y2/One and Cathy W2 IDs.
    scenario = scenario_support.Scenario(
        3, {0: (5, 10, 2, 8, 13), 1: (6, 5 * color, 4, 9, 14),
            2: (3, 16, 12, 17, 22)}, draws=(18, 12, 23, 22, 3))
    # Once the One is established, rank-three fillers could request a new
    # blind Two. Rank-five fillers leave that unrelated response unrequested.
    history = (5, 28, 2, 5, 28, 3, 20, 28, 23, 24, 28, 23, 24, 28, 3)
    for turn, action in enumerate(history):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False], (turn, action)
        if turn == 6:
            assert update.follows.tolist() == [True]
            assert update.violations.tolist() == [False]
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[0, 1, 1, 0, 0]]
    assert scenario.state.hand_card_ids[0, 1, :2].tolist() == [5, 6]
    assert not bool(scenario.state.literal_positive[0, 11])
    assert not bool(scenario.state.literal_positive[0, 10])
    assert not bool(scenario.state.literal_positive[0, 5])
    ones = sum(1 << identity for identity in (0, 15, 20))
    assert scenario.state.ready.support_masks[0, :, 1, 1].tolist() == [ones] * 3
    assert scenario.state.ready.good_touch_masks[0, :, 1, 1].tolist() == [ones] * 3
    assert not bool(scenario.state.ready.role_masks[0, :, 1, 1, 1:3].any())
    return scenario


def unknown_one_with_declared_white_two(color=4):
    """Add only the original source's nonpositive W2 singleton premise.

    Args:
        color: Actual color of Bob's genuinely admitted ambiguous original One.

    Returns:
        Current component boundary with original W2 unary knowledge rebuilt.
    """
    # The archived source supplies exact Cathy W2 without either reveal flag.
    # A positive White/rank-two history instead reserves another useful W2 and
    # changes that law. Keep this supplied premise separate from admission.
    scenario = unknown_one_boundary(color)
    scenario.state = scenario.state.replace(
        literal_masks=scenario.state.literal_masks.at[0, 11].set(jnp.uint32(1 << 16)))
    result = _prepare_three(scenario.state, scenario.authority)
    assert result.unresolved.tolist() == [False]
    scenario.state = scenario.state.replace(ready=result.ready, unresolved=result.unresolved)
    assert scenario.state.literal_positive[0, (10, 11)].tolist() == [False, False]
    assert int(scenario.state.literal_masks[0, 11]) == 1 << 16
    assert not bool(scenario.state.ready.role_masks[0, :, 2, 1].any())
    return scenario


def five_retouch_boundary():
    """Apply the original Five Save before the actual incidental white retouch.

    Returns:
        Genuine returned scenario after Cathy focuses Bob's new white-one touch.
    """
    # The original hands leave Alice's hidden White1 explanation uncertain.
    # Rank five protects Bob's original Chop without prescribing a current play.
    scenario = scenario_support.Scenario(
        3, {0: (0, 1, 2, 3, 0), 1: (19, 15, 6, 11, 21),
            2: (5, 10, 20, 7, 12)})
    saved = action_diagnostics.ACTION_FACT_NAMES.index("five_save_meaning")
    protection = action_diagnostics.ACTION_FACT_NAMES.index("save_principle")
    initial, initial_facts = clue_rule_test_support.inspect_clue(scenario, 24)
    assert initial.follows.tolist() == [True]
    assert initial_facts.focus_card_ids.tolist() == [[5]]
    assert initial_facts.facts[..., saved].tolist() == [True]
    assert initial_facts.facts[..., protection].tolist() == [True]
    first = scenario.advance(24)
    assert first.follows.tolist() == [True]
    assert first.violations.tolist() == [False]
    filler = scenario.advance(11)
    assert filler.capacity_overflow.tolist() == [False]
    assert filler.unresolved.tolist() == [False]

    # White now focuses the previously untouched W1. Its incidental W5 touch
    # adds literal color while leaving the old original Five Save in place.
    incoming, incoming_facts = clue_rule_test_support.inspect_clue(scenario, 18)
    assert incoming.follows.tolist() == [True]
    assert incoming.violations.tolist() == [False]
    assert incoming_facts.focus_card_ids.tolist() == [[6]]
    assert incoming_facts.facts[..., saved].tolist() == [False]
    second = scenario.advance(18)
    assert second.follows.tolist() == [True]
    assert second.violations.tolist() == [False]
    assert second.capacity_overflow.tolist() == [False]
    assert second.unresolved.tolist() == [False]
    return scenario


def _recipient_supplier_inputs(save_class, hands, draws, history):
    """Move only unused final replacements into the recipient's original hand.

    Args:
        save_class: Five or Critical protection class with a lower-rank supplier.
        hands: Genuine initial deal shared with the established giver control.
        draws: Reserved actual draws used by the shared public-event history.
        history: Actual selected actions that produce the required public board.

    Returns:
        Initial hands, reserved draws, real actions and independently known hands.
    """
    # The Five prefix never plays its final replacements. Swapping their owner
    # makes the same final rank-four clue teach Bob's original B4 instead.
    draws = list(draws)
    if save_class == "five":
        draws[4] = 9
        draws[6], draws[7] = draws[7], draws[6]
        history = history[:-1] + (28,)
        final = [[0, 5, 10, 15, 20], [9, 23, 1, 6, 11], [0, 5, 10, 15, 20]]
    else:
        # Initial Y5 still receives the first filler. Bob's later real R2 draw
        # supplies his Y3 alternatives without introducing a Y3 Finesse first.
        hands = dict(hands)
        hands[1] = (5, 11, 2, 7, 9)
        draws[1] = 1
        history = (24, 24, 29) + (5,) * 7 + (0, 0, 24, 23, 26)
        final = [[3, 21, 13, 18, 23], [7, 9, 1, 8, 14], [3, 24, 13, 19, 8]]
    return hands, tuple(draws), history, final


def established_save_boundary(save_class, *, giver_owned=True, future_draws=()):
    """Build complete public prerequisites beside a genuinely learned supplier.

    Args:
        save_class: Original Two, Five or Critical Save control.
        giver_owned: Keep the existing giver producer or teach Bob's lower rank.
        future_draws: Later physically available draws reserved before the deal.

    Returns:
        Actual Alice boundary carrying all returned public-event tracker states.
    """
    # Two shares the established six-move producer. Its original Cathy W2 is
    # visible off Chop and unmarked, blocking only that color's Two Save.
    if save_class == "two":
        return immediate_two_boundary(giver_owned=True)

    # Five needs every earlier rank public before its final owned Four. The
    # first two replacement draws supply plays16/17; later draws form the hands.
    if save_class == "five":
        hands = {0: (0, 5, 8, 12, 16), 1: (1, 6, 10, 13, 17),
                 2: (2, 7, 11, 15, 20)}
        draws = (21, 22, 0, 0, 4, 5, 23, 5, 10, 10, 1, 15, 15, 6, 20, 20, 11)
        history = (5,) * 17 + (23,)
        final = [[0, 23, 10, 15, 20], [4, 5, 1, 6, 11], [0, 5, 10, 15, 20]]
    else:
        # Real discarded R3/B3 leave their last copies useful. Rank5 fillers
        # spend tokens without creating another lower-rank source commitment.
        hands = {0: (0, 10, 20, 3, 21), 1: (5, 11, 2, 2, 9),
                 2: (6, 15, 22, 3, 24)}
        draws = (13, 4, 13, 18, 8, 19, 23, 14, 8)
        history = (24, 24, 29) + (5,) * 7 + (0, 0, 23, 23, 21)
        final = [[3, 21, 13, 18, 23], [2, 9, 4, 8, 14], [3, 24, 13, 19, 8]]
    if not giver_owned:
        hands, draws, history, final = _recipient_supplier_inputs(
            save_class, hands, draws, history)
    game = scenario_support.Scenario(3, hands, draws=draws + tuple(future_draws))
    for action in history:
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == [False]
        assert selected.unresolved.tolist() == [False]

    # Only the final source-learning clue must supply trusted evidence. Setup
    # actions are actual public events, without an assumed convention verdict.
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    physical = np.asarray(game.authority.player_hands[0]).reshape(3, 5, 25)
    assert physical.argmax(-1).tolist() == final
    if save_class == "critical":
        public = np.asarray(game.authority.discard_pile).sum(axis=1)
        assert int(public[0, 0, 2]) == int(public[0, 4, 2]) == 1
    return game
