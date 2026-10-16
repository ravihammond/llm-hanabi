"""Keep tentative response progress when the same move creates a new clue."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import clue_rules
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    assert_runtime_complete,
    runtime_for,
)


def _response_clue_boundary():
    """Reach Alice's actual clue choice without assuming setup compliance.

    Returns:
        Real runtime with Cathy's original Red3/White3 focus still unresolved.
    """
    # Genuine selected moves establish the original ambiguity. Incidental setup
    # verdicts supply no assumed compliance beyond their actual frozen result.
    runtime = runtime_for(5)
    runtime.reset(1)
    for action in (28, 4, 21, 45, 7):
        runtime.advance(action)
        assert_runtime_complete(runtime)
    return runtime


@jax.jit
def _preview_cathy_clue(state, authority, actions, legal):
    """Read Cathy's planned meaning through the production selected-clue producer.

    Args:
        state: Original tracker carrying every observer's accepted clue records.
        authority: Matching physical authority with its singleton game axis.
        actions: Genuine requested clue action with one entry per game.
        legal: Actual authority legality for the requested clue.

    Returns:
        Frozen classification, original Cathy focus and her planned Play word.
    """
    # Actor-only diagnostics could see Cathy's physical White3 directly. Read
    # her own planned meanings instead, after the real prospective pass operation.
    plan = clue_rules.analyze(state, authority, actions, legal, Topology.standard(5))
    return plan.classification, plan.focus_card_ids[:, 2], plan.play_routes.masks[:, 2]


@pytest.mark.jax
def test_new_five_save_cannot_restore_a_passed_red_finesse() -> None:
    """Keep the original White3 after Alice passes Red2 by saving a Five."""
    # The public prefix leaves the same original focus unresolved in Cathy SELF.
    runtime = _response_clue_boundary()
    assert int(runtime.state.hand_card_ids[0, 2, 2]) == 10
    assert int(runtime.state.ready.role_masks[0, 2, 2, 2, 0]) == (1 << 2) | (1 << 17)

    # Inspection judges the available Save without committing Alice's pass or
    # replacing any original authority, retained record or cached card fact.
    original_state, original_authority = runtime.state, runtime.authority
    before = jax.tree.map(lambda value: np.asarray(value).copy(),
                          (original_state, original_authority))
    report = runtime.inspect()
    save = report.snapshot["actions"][42]
    assert save["action_id"] == 42
    assert save["legal"] is True
    assert save["follows"] is True
    assert save["violations"] is False
    assert runtime.state is original_state
    assert runtime.authority is original_authority
    for expected, actual in zip(jax.tree.leaves(before), jax.tree.leaves(
            (runtime.state, runtime.authority))):
        np.testing.assert_array_equal(actual, expected)

    # The selected clue first passes the tentative Red response. Its new Save
    # cannot restore that discarded explanation on Cathy's same original card.
    assert runtime.advance(42) == {
        "follows": save["follows"], "violations": save["violations"],
    }
    assert_runtime_complete(runtime)
    assert int(runtime.state.hand_card_ids[0, 2, 2]) == 10
    assert int(runtime.state.ready.good_touch_masks[0, 2, 2, 2]) == 1 << 17
    assert int(runtime.state.ready.role_masks[0, 2, 2, 2, 0]) == 1 << 17


@pytest.mark.jax
def test_rank_three_preview_passes_the_same_original_finesse_as_its_commit() -> None:
    """Preview only White3 while keeping the original Red3/White3 untouched."""
    # The original owner still considers both threes before Alice chooses her
    # re-clue. Neither inspection nor the prospective plan may commit that choice.
    runtime = _response_clue_boundary()
    original_state, original_authority = runtime.state, runtime.authority
    assert int(original_state.hand_card_ids[0, 2, 2]) == 10
    assert int(original_state.ready.role_masks[0, 2, 2, 2, 0]) == (1 << 2) | (1 << 17)
    before = jax.tree.map(lambda value: np.asarray(value).copy(),
                          (original_state, original_authority))
    report = runtime.inspect()
    clue = report.snapshot["actions"][35]
    assert clue["action_id"] == 35
    assert clue["legal"] is True
    boundary = jax.tree.map(lambda value: value[None], original_authority)
    classification, focus, meanings = _preview_cathy_clue(
        original_state, boundary, jnp.asarray([35], jnp.int32),
        jnp.asarray([clue["legal"]], jnp.bool_))
    assert focus.tolist() == [10]
    assert meanings.tolist() == [1 << 17]
    assert classification.capacity_overflow.tolist() == [False]
    assert classification.unresolved.tolist() == [False]
    assert classification.follows.tolist() == [clue["follows"]]
    assert classification.violations.tolist() == [clue["violations"]]
    assert runtime.state is original_state
    assert runtime.authority is original_authority
    for expected, actual in zip(jax.tree.leaves(before), jax.tree.leaves(
            (runtime.state, runtime.authority))):
        np.testing.assert_array_equal(actual, expected)

    # The actual selected clue performs the same pass before retaining its new
    # meaning. Cathy's current original then keeps only the surviving White3.
    assert runtime.advance(35) == {
        "follows": clue["follows"], "violations": clue["violations"],
    }
    assert_runtime_complete(runtime)
    assert int(runtime.state.hand_card_ids[0, 2, 2]) == 10
    assert int(runtime.state.ready.role_masks[0, 2, 2, 2, 0]) == 1 << 17
