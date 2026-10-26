"""Keep actual failed clue preparation separate from permission to learn."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import clue_rules
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.conventions.h_group.matching_test_support import (
    _impossible_original_literal_frame,
)


@jax.jit
def _native_failed_touch_plan(state, boundary):
    """Read the actual Red-clue producer after native original-context failure.

    Args:
        state: Original tracker initialized from deliberately invalid literals.
        boundary: Genuine physical two-player authority at the same boundary.

    Returns:
        Production's complete selected-clue plan, including frozen touch trust.
    """
    # The producer discovers and reports its own failure. Only a genuine legal
    # Red request is supplied; the fixture never sets its result or trust flag.
    return clue_rules.analyze(state, boundary, jnp.asarray([10], jnp.int32),
                              jnp.asarray([True]), Topology.standard(2))


@pytest.mark.jax
def test_failed_native_clue_context_cannot_certify_clean_touch():
    """Withhold clean-touch trust when the original native card context fails."""
    # Source prospective_touch_strength124 retains its incomplete control.
    # This real failure replaces the old synthetic grammar-complete flag: the
    # physical deal is valid, but its explicitly supplied literal input is not.
    # No valid clue history is claimed to generate the false original words.
    game = _impossible_original_literal_frame()
    assert game.state.literal_masks[0, :5].tolist() == [3, 3, 3, 8, 16]
    assert game.state.unresolved.tolist() == [True]
    assert game.state.ready.support_masks[0, 0, 0].tolist() == [0] * 5
    _, _, legal = scenario_support._actor_inputs(game.authority, game.environment)
    assert bool(legal[10])
    original = [np.asarray(leaf).copy() for leaf in jax.tree.leaves(game.state)]

    # A legally available Red clue still needs a sound original context before
    # its local plan can certify clean touch or store any accepted side evidence.
    plan = _native_failed_touch_plan(game.state, game.authority)
    assert plan.classification.follows.tolist() == [False]
    assert plan.classification.violations.tolist() == [False]
    assert plan.classification.unresolved.tolist() == [True]
    assert plan.classification.capacity_overflow.tolist() == [False]
    assert plan.trusted_touch.tolist() == [False]
    assert plan.accepted.tolist() == [[False, False]]
    assert not bool(plan.touch_masks.any())
    assert not bool(plan.touch_strength.any())
    for before, after in zip(original, jax.tree.leaves(game.state), strict=True):
        np.testing.assert_array_equal(before, after)
