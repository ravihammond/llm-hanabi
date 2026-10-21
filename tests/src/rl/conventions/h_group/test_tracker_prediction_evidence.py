"""Keep predicted interpretations outside retained knowledge and permissions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import knowledge, records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.conventions.h_group.record_support import touch_only_plan


def _prediction_record_boundary():
    """Declare an independent useful card beside a mistaken foreign prediction.

    Returns:
        Genuine physical scenario, original evidence, and a prediction-only plan.
    """
    # Alice independently knows her Y1. Bob sees her separate physical R1 but
    # predicts R2; these records are component premises, not a public history.
    scenario = scenario_support.Scenario(
        3, {0: (0, 5, 12, 17, 22), 1: (2, 8, 13, 18, 23),
            2: (3, 9, 14, 19, 24)})
    empty = (0, 0, 0, 0, 0)
    known = touch_only_plan(
        scenario.state, ((0, 32, 0, 0, 0), empty, empty),
        ((0, 2, 0, 0, 0), empty, empty))
    state = records.insert(scenario.state, known, known.classification.follows)

    # Reuse the fixture's original-card membership and observer acceptance,
    # then separate the prediction from every actual identity restriction.
    predicted = touch_only_plan(
        state, (empty, (2, 0, 0, 0, 0), empty), (empty,) * 3)
    predicted = predicted.replace(
        predicted_touch_masks=predicted.touch_masks,
        touch_masks=jnp.zeros_like(predicted.touch_masks),
        touch_dependencies=jnp.zeros_like(predicted.touch_dependencies))
    return scenario, state, predicted


@jax.jit
def _prepare_record_state(state, authority):
    """Prepare actual card facts from inserted records and genuine authority.

    Args:
        state: Original tracker with the declared component clue records.
        authority: Corresponding real physical cards and public game state.

    Returns:
        Original premises, support, feasibility, and the prepared tracker state.
    """
    # Both branches use the same public preparation and projection. Only the
    # prediction payload differs; no expected permission cache is supplied.
    topology = Topology.standard(state.hand_card_ids.shape[1])
    context = knowledge.prepare_context(state, authority, topology)
    result = knowledge.project_ready(context, state.clues, topology)
    prepared = state.replace(ready=result.ready, unresolved=result.unresolved)
    return context.base, context.support, context.feasible, prepared


def _assert_equal_arrays(actual, expected):
    """Compare every returned array without reducing facts to a verdict.

    Args:
        actual: Actual arrays returned for the prediction-bearing state.
        expected: Corresponding arrays returned for the control state.
    """
    # Comparing every leaf catches changed identities, proof readers and roles
    # even when the final action classification happens to stay the same.
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for found, wanted in zip(jax.tree.leaves(actual),
                             jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(found, wanted)


@pytest.mark.jax
def test_prediction_only_record_preserves_knowledge_and_action_permissions():
    """Retain a mistaken prediction without changing any physical inference."""
    # Keep the same accepted record and original IDs in both branches, so the
    # comparison isolates prediction content rather than a different history.
    scenario, state, predicted = _prediction_record_boundary()
    control = predicted.replace(
        predicted_touch_masks=jnp.zeros_like(predicted.predicted_touch_masks))
    baseline = records.insert(state, control, control.classification.follows)
    inserted = records.insert(state, predicted, predicted.classification.follows)
    before = _prepare_record_state(baseline, scenario.authority)
    after = _prepare_record_state(inserted, scenario.authority)

    # Bob's R2 forecast survives in its original record, while his scope gains
    # no reasoning work. Alice's earlier Y1 remains the only positive premise.
    group = int(state.clues.count[0])
    assert not bool(baseline.clues.predicted_touch_masks.any())
    assert inserted.clues.predicted_touch_masks[0, :, group, 0].tolist() == [0, 2, 0]
    assert after[0].retained.tolist() == [[True, False, False]]
    for name in ("raw", "positive", "strong", "dependencies", "retained"):
        _assert_equal_arrays(getattr(after[0], name), getattr(before[0], name))
    _assert_equal_arrays(after[1:3], before[1:3])
    _assert_equal_arrays(after[3].ready, before[3].ready)
    assert after[3].unresolved.tolist() == before[3].unresolved.tolist() == [False]
    assert after[3].capacity_overflow.tolist() == [False]

    # The public action evaluator still permits known Y1 and rejects the
    # unproven first card, regardless of Bob's different predicted identity.
    scenario.state = before[3]
    expected = scenario.evaluate((5, 6))
    scenario.state = after[3]
    actual = scenario.evaluate((5, 6))
    assert expected.follows.tolist() == [[False, True]]
    _assert_equal_arrays(actual, expected)
