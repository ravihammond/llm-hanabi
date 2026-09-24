# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check indirect Good Touch through real profiler boundaries."""

import dataclasses

import jax
import jax.numpy as jnp
import pytest

from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler.runtime import BoundaryRuntime
from tests.src.rl.hsm_profiler import profiler_test_support


@pytest.mark.jax
def test_finesse_respects_the_givers_existing_good_touch() -> None:
    """Reject an indirect duplicate of the giver's possible promised card."""
    # Alice's opening clue gives Bob three protected, unidentified ones.
    config = dataclasses.replace(
        profiler_test_support.boundary_config(num_players=5), seed=1
    )
    runtime = BoundaryRuntime(config, measure=False)
    runtime.advance(28)

    # The W2 focus is useful, but its new W1 connector is unsafe for Bob.
    report = runtime.inspect()
    action = next(
        item for item in report.snapshot["actions"] if item["action_id"] == 26
    )
    assert action["follows"] is False
    assert action["violations"] is True
    assert action["rules"]["good_touch"]["follows"] is False
    assert action["rules"]["good_touch"]["violations"] is True
    assert action["focus_good_touch"] is True
    assert not report.existing_capacity_overflow

    # Training's narrow query must agree with the complete profiler catalogue.
    result = jax.jit(runtime.machine.evaluate_actions)(
        runtime.state,
        boundary_inspection.batch(runtime.authority),
        jnp.asarray([[26]], dtype=jnp.int32),
        jnp.asarray([[True]]),
    )
    assert result.follows.tolist() == [[False]]
    assert result.violations.tolist() == [[True]]
    assert result.capacity_overflow.tolist() == [[False]]

    # A physically legal bad clue still teaches White, but no trusted connection.
    selected = runtime.advance(26)
    assert selected == {"follows": False, "violations": True}
    after = runtime.inspect()
    assert bool(runtime.authority.colors_revealed[0, 2, 3])
    assert after.snapshot["hands"][0]["cards"][2]["meanings"]["play"] == []
    assert after.snapshot["hands"][4]["cards"][3]["meanings"]["finesse"] == []
