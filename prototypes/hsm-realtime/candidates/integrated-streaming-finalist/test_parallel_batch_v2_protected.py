"""Direct protected-oracle differentials for parallel batch v2."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group.projections.selected import (
    evaluate_selected_action as evaluate_protected,
)

import parallel_batch_v2_test_support as support


_protected_jit = jax.jit(
    lambda lane, action, profile: evaluate_protected(
        lane,
        selected_action_id=action,
        num_players=5,
        mcvp_enabled=profile,
    ),
    static_argnums=(2,),
)


@pytest.mark.parametrize("mcvp_enabled", (False, True), ids=("off", "on"))
def test_width_two_b0_matches_protected_per_lane(mcvp_enabled: bool) -> None:
    """Compare both public proof arrays directly under each static MCVP profile."""

    items = (support.initial(0), support.initial(1))
    actual, _ = support.run_batch(items, mcvp_enabled=mcvp_enabled)
    for lane, item in enumerate(items):
        expected = support.sync(_protected_jit(item[0], item[1], mcvp_enabled))
        assert bool(actual.valid_input[lane])
        assert bool(jnp.array_equal(expected.follows, actual.follows[lane]))
        assert bool(jnp.array_equal(expected.violates, actual.violates[lane]))


def test_width_one_b1_positive_matches_protected() -> None:
    """Compare a positive-history batch result directly with protected semantics."""

    coordinate = support.authority.build_coordinate(
        "preset", 0, 1, mcvp_enabled=False
    )
    item = (
        coordinate.lane,
        coordinate.selected_action,
        coordinate.incoming_state,
    )
    actual, _ = support.run_batch((item,), mcvp_enabled=False)
    expected = support.sync(_protected_jit(item[0], item[1], False))
    assert bool(actual.valid_input[0])
    assert bool(jnp.array_equal(expected.follows, actual.follows[0]))
    assert bool(jnp.array_equal(expected.violates, actual.violates[0]))
