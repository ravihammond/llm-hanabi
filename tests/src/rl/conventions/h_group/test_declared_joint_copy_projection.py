"""Keep an original ambiguous physical cohort beside a conditional supplier."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import knowledge
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import matching_oracle, scenario_support


def _declared_joint_copy_context():
    """Prepare the original public copy palette and declare its literal source.

    Returns:
        Genuine public scenario, declared current context and standard topology.
    """
    # Two real moves establish Red1 without an extra discard. The surviving
    # outside hands consume exactly the original this fixture visible identities.
    scenario = scenario_support.Scenario(
        3, {0: (2, 5, 2, 4, 6), 1: (0, 7, 12, 17, 22),
            2: (0, 8, 13, 18, 23)}, draws=(5,))
    for turn, action in enumerate((28, 5)):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False], (turn, action)
        assert update.unresolved.tolist() == [False], (turn, action)
        assert scenario.state.unresolved.tolist() == [False], (turn, action)
    assert scenario.state.hand_card_ids[0, 0].tolist() == [0, 1, 2, 3, 4]
    assert scenario.state.hand_card_ids[0, 1].tolist() == [6, 7, 8, 9, 15]
    assert scenario.state.hand_card_ids[0, 2].tolist() == [10, 11, 12, 13, 14]
    assert int(scenario.state.revealed_identities[0, 5]) == 0

    # The parent explicitly supplies these literal inputs. Native preparation
    # computes their ordinary support with concealed hands still masked.
    words = jnp.asarray((5, 36, 20, 20, 64), jnp.uint32)
    scenario.state = scenario.state.replace(
        literal_masks=scenario.state.literal_masks.at[0, :5].set(words))
    topology = Topology.standard(3)
    context = knowledge.prepare_context(scenario.state, scenario.authority, topology)
    expected = (1, 2, 2, 2, 1, 2, 2, 1, 1, 1, 3, 2, 1, 1, 1,
                3, 2, 1, 1, 1, 3, 2, 1, 1, 1)
    assert tuple(context.inputs.capacity[0, 0, 0].tolist()) == expected
    assert context.inputs.hidden[0, :, 0, :5].tolist() == [[True] * 5] * 3
    membership = context.inputs.bits[..., 0, :]
    inputs = context.inputs._replace(
        positive=context.inputs.positive.at[..., 0].set(5),
        strong=context.inputs.strong.at[..., 0].set(True),
        original_dependencies=context.inputs.original_dependencies.at[..., 0, :].set(
            membership))

    # Only the declared original source gets useful evidence. No target,
    # physical grounding, route, reservation or learned readiness is supplied.
    base = context.base._replace(
        positive=context.base.positive.at[..., 0].set(5),
        strong=context.base.strong.at[..., 0].set(True),
        dependencies=context.base.dependencies.at[..., 0, :].set(membership[:, :, 0]))
    context = context._replace(base=base, inputs=inputs,
        dependencies=context.dependencies.at[..., 0, :].set(membership))
    return scenario, context, topology


@pytest.mark.jax
def test_original_joint_copy_projection_keeps_its_conditional_live_source():
    """Publish useful R3 without falsely duplicating the original R3/Y1 target."""
    # The parent injects these literal words and strong positive source premise.
    # This current-record projection checks that declared law, not admission.
    scenario, context, topology = _declared_joint_copy_context()
    words = [5, 36, 20, 20, 64]
    assert int(scenario.authority.fireworks[0, 0].sum()) == 1
    assert int(scenario.authority.discard_pile.sum()) == 0
    assert context.inputs.capacity[0, 0, 0, [0, 2, 4]].tolist() == [1, 2, 1]
    assert context.inputs.raw[0, :, 0, :5].tolist() == [words] * 3
    assert context.support[0, :, 0, :5].tolist() == [words] * 3
    assert context.inputs.positive[0, :, 0, 0].tolist() == [5] * 3
    assert context.inputs.strong[0, :, 0, 0].tolist() == [True] * 3
    capacity = tuple(context.inputs.capacity[0, 0, 0].tolist())
    ordinary = matching_oracle.support(tuple(words), (True,) * 5, capacity)
    assert ordinary.feasible and ordinary.masks == tuple(words)

    # The R3/R5 pair needs one R3. A live source and live target would consume
    # both R3 copies before that pair, while dead source R1 leaves a witness.
    witness = matching_oracle.support((1, 4, 4, 16, 64), (True,) * 5, capacity)
    assert witness.feasible and witness.masks == (1, 4, 4, 16, 64)
    impossible = matching_oracle.support((4, 4, 20, 20, 64), (True,) * 5, capacity)
    assert not impossible.feasible
    result = knowledge.project_ready(context, scenario.state.clues, topology)
    assert result.ready.grounded_masks[0, :, 0].tolist() == [words] * 3
    assert result.ready.support_masks[0, :, 0].tolist() == [words] * 3
    assert result.ready.good_touch_masks[0, :, 0, 0].tolist() == [4] * 3
    assert [int(word) & 4 for word in result.ready.duplicated_masks[0, :, 0, 1]] == [0] * 3
    assert result.ready.required_masks[0, :, 0].tolist() == [0] * 3
    assert result.unresolved.tolist() == [False]
