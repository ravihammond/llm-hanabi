"""Use the useful playable word while retaining duplicated identity alternatives."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import card_rules, knowledge
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support


def _declared_red_three_play_context():
    """Prepare real Red2 before supplying the parent's exact ordinary R3 premise.

    Returns:
        Genuine scenario, native prepared context and its two-player topology.
    """
    # Alpha publicly plays R1 and Bob publicly plays R2. Their actual reveals
    # supply the board, while Alpha's untouched original R3 moves to slot zero.
    scenario = scenario_support.Scenario(
        2, {0: (0, 2, 6, 11, 16), 1: (1, 7, 12, 17, 22)}, draws=(20, 21))
    for turn, action in enumerate((5, 5)):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False], (turn, action)
        assert update.unresolved.tolist() == [False], (turn, action)
        assert scenario.state.unresolved.tolist() == [False], (turn, action)

    # The source supplied literal singleton knowledge directly. Keep that
    # approved component premise separate from any positive or named duty.
    scenario.state = scenario.state.replace(
        literal_masks=scenario.state.literal_masks.at[0, 1].set(jnp.uint32(4)))
    topology = Topology.standard(2)
    context = knowledge.prepare_context(scenario.state, scenario.authority, topology)
    return scenario, context, topology


def _declared_blue_two_play_context():
    """Prepare real Blue1 and the original declared useful-play premises.

    Returns:
        Genuine public scenario, current projection context and standard topology.
    """
    # Real moves spend a clue, play Blue1 and discard an unrelated Blue4.
    # Alpha keeps both original cards and acts again at the tested boundary.
    scenario = scenario_support.Scenario(
        3, {0: (21, 1, 6, 11, 16), 1: (20, 7, 12, 17, 22),
            2: (0, 8, 13, 18, 23)}, draws=(5, 10))
    for turn, action in enumerate((28, 5, 4)):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False], (turn, action)
        assert update.unresolved.tolist() == [False], (turn, action)
        assert scenario.state.unresolved.tolist() == [False], (turn, action)
    assert scenario.state.hand_card_ids[0, 0].tolist() == [0, 1, 2, 3, 4]
    assert scenario.state.hand_card_ids[0, 1].tolist() == [6, 7, 8, 9, 15]
    assert scenario.state.hand_card_ids[0, 2].tolist() == [10, 11, 12, 13, 16]
    assert [int(scenario.state.revealed_identities[0, card])
            for card in (5, 14)] == [20, 23]

    # The parent supplied these semantic/positive premises directly. Native
    # preparation still owns all physical counts, hidden masks and donor facts.
    word = 2 | (1 << 21)
    scenario.state = scenario.state.replace(
        literal_masks=scenario.state.literal_masks.at[0, :2].set(
            jnp.asarray((word, 2), jnp.uint32)))
    topology = Topology.standard(3)
    context = knowledge.prepare_context(scenario.state, scenario.authority, topology)
    membership = context.inputs.bits[..., 0, :]
    inputs = context.inputs._replace(
        positive=context.inputs.positive.at[..., 0].set(word),
        strong=context.inputs.strong.at[..., 0].set(True),
        original_dependencies=context.inputs.original_dependencies.at[..., 0, :].set(
            membership))
    base = context.base._replace(
        positive=context.base.positive.at[..., 0].set(word),
        strong=context.base.strong.at[..., 0].set(True),
        dependencies=context.base.dependencies.at[..., 0, :].set(membership[:, :, 0]))
    context = context._replace(base=base, inputs=inputs,
        dependencies=context.dependencies.at[..., 0, :].set(membership))
    return scenario, context, topology


@pytest.mark.jax
@pytest.mark.parametrize("incomplete", (False, True),
                         ids=("complete-useful", "incomplete-useful"))
def test_original_useful_b2_play_keeps_its_duplicated_future_r2_alternative(incomplete):
    """Permit useful B2 only when the declared current calculation is complete.

    Args:
        incomplete: Original consumer control with failed current calculation.
    """
    # This fixture supplies these independent projection premises directly.
    # A real public Blue1 board makes B2 playable while Red2 remains future.
    scenario, context, topology = _declared_blue_two_play_context()
    word, blue_two = 2 | (1 << 21), 1 << 21
    assert int(scenario.authority.fireworks[0, 4].sum()) == 1
    assert int(scenario.authority.fireworks[0, 0].sum()) == 0
    assert int(jnp.argmax(scenario.authority.cur_player_idx[0])) == 0
    assert context.inputs.capacity[0, 0, 0, [1, 21]].tolist() == [2, 2]
    assert context.inputs.raw[0, :, 0, :2].tolist() == [[word, 2]] * 3
    result = knowledge.project_ready(context, scenario.state.clues, topology)
    ready = result.ready
    assert ready.grounded_masks[0, :, 0, 0].tolist() == [word] * 3
    assert ready.support_masks[0, :, 0, 0].tolist() == [word] * 3
    assert ready.duplicated_masks[0, :, 0, 0].tolist() == [2] * 3
    assert ready.good_touch_masks[0, :, 0, 0].tolist() == [blue_two] * 3
    assert result.unresolved.tolist() == [False]

    # The current permission consumer reads the actual projected useful facts.
    # No ready or known-playability mask is supplied as an expected input.
    # The second this fixture control supplies the same supported useful word
    # with incomplete certification. Declare only its current failure flag;
    # the producer above still returns genuinely completed projected facts.
    state = scenario.state.replace(ready=ready, unresolved=jnp.asarray([incomplete]))
    actions, legal = jnp.asarray([[5]], jnp.int32), jnp.ones((1, 1), jnp.bool_)
    facts = card_rules.prepare_plays(state, scenario.authority, actions, legal, topology)
    verdict = card_rules.classify_prepared_plays(state, facts)
    assert facts.support.tolist() == [[word]]
    assert facts.good_playable.tolist() == [[True]]
    assert facts.known.tolist() == [[True]]
    assert verdict.follows.tolist() == [[not incomplete]]
    assert verdict.violations.tolist() == [[False]]
    assert verdict.capacity_overflow.tolist() == [[False]]
    assert verdict.unresolved.tolist() == [[incomplete]]
    assert state.ready.support_masks[0, :, 0, 0].tolist() == [word] * 3


@pytest.mark.jax
def test_original_known_r3_play_needs_no_good_touch_or_named_response():
    """Permit the original literal R3 after the two genuine Red predecessors."""
    # The third control supplies exact ordinary R3 without useful or
    # response evidence. Actual AlphaR1 and BobR2 plays establish Red2 first.
    scenario, context, topology = _declared_red_three_play_context()
    assert int(scenario.authority.fireworks[0, 0].sum()) == 2
    assert int(jnp.argmax(scenario.authority.cur_player_idx[0])) == 0
    assert int(scenario.state.hand_card_ids[0, 0, 0]) == 1
    assert scenario.state.revealed_identities[0, [0, 5]].tolist() == [0, 1]
    assert context.base.positive[0, :, 0].tolist() == [0] * 2
    assert context.base.strong[0, :, 0].tolist() == [False] * 2
    result = knowledge.project_ready(context, scenario.state.clues, topology)
    ready = result.ready
    assert ready.grounded_masks[0, :, 0, 0].tolist() == [4] * 2
    assert ready.support_masks[0, :, 0, 0].tolist() == [4] * 2
    assert ready.good_touch_masks[0, :, 0, 0].tolist() == [0] * 2
    assert ready.role_masks[0, :, 0, 0].tolist() == [[0] * 6] * 2
    assert ready.ready_masks[0, :, 0, 0].tolist() == [[0] * 3] * 2
    assert result.unresolved.tolist() == [False]

    # The exact ordinary possibility is enough at the public selected-action
    # boundary. The useful and named-role channels contribute no permission.
    state = scenario.state.replace(ready=ready, unresolved=result.unresolved)
    actions, legal = jnp.asarray([[5]], jnp.int32), jnp.ones((1, 1), jnp.bool_)
    facts = card_rules.prepare_plays(state, scenario.authority, actions, legal, topology)
    verdict = scenario.operations.evaluate(state, scenario.authority, actions, legal)
    assert facts.known.tolist() == [[True]]
    assert facts.good_playable.tolist() == [[False]]
    assert verdict.follows.tolist() == [[True]]
    assert verdict.violations.tolist() == [[False]]
    assert verdict.capacity_overflow.tolist() == [[False]]
    assert verdict.unresolved.tolist() == [[False]]
