# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check H-group metrics and the training logging wrapper.

Build small two-player games to verify where follow, violation, and overflow
values are logged. Also check that the logging wrapper can accept an adaptive
constraint argument without forwarding it to the raw environment.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from rl.envs import wrappers
from rl.conventions import h_group


@pytest.mark.jax
def test_runtime_projects_metrics_only_to_acting_roster_players() -> None:
    """Check that metrics are assigned only to each game's acting player.

    Initialize two games, supply opposite follow and violation outcomes, and
    choose different acting roster players. Compare every output matrix to
    confirm that nonacting players receive zero metrics and false acting-player
    flags.
    """

    # Run the training boundary and inspect metric placement for each game’s acting
    # roster player.
    environment = jaxmarl.make(
        "hanabi", num_agents=2, shuffle_player_order=False
    )
    keys = jax.random.split(jax.random.PRNGKey(3), 2)
    _, authority = jax.vmap(environment.reset)(keys)
    runtime = h_group.HGroupRuntime.from_environment(environment)
    state = runtime.initialize(authority)
    update = h_group.HSMUpdate(
        state,
        jnp.asarray([True, False]),
        jnp.asarray([False, True]),
        jnp.asarray([False, True]),
        jnp.asarray([False, False]),
    )

    metrics = runtime.project_acting_metrics(
        update, jnp.asarray([1, 0], dtype=jnp.int32)
    )

    assert metrics["is_acting_player"].tolist() == [
        [False, True],
        [True, False],
    ]
    assert metrics["hsm_follow"].tolist() == [[0.0, 1.0], [0.0, 0.0]]
    assert metrics["hsm_violation"].tolist() == [[0.0, 0.0], [1.0, 0.0]]
    assert metrics["hsm_capacity_overflow"].tolist() == [
        [0.0, 0.0],
        [1.0, 0.0],
    ]


@pytest.mark.jax
def test_runtime_reports_unresolved_evidence_separately_from_violations():
    """An unproved verdict is visible in training without becoming a penalty."""
    # Two real reset games share the same training metric path. Only the second
    # selected action is a violation; the first still needs semantic evidence.
    environment = jaxmarl.make("hanabi", num_agents=2, shuffle_player_order=False)
    keys = jax.random.split(jax.random.PRNGKey(3), 2)
    _, authority = jax.vmap(environment.reset)(keys)
    runtime = h_group.HGroupRuntime.from_environment(environment)
    update = h_group.HSMUpdate(
        runtime.initialize(authority), jnp.asarray([False, False]),
        jnp.asarray([False, True]), jnp.asarray([False, False]),
        jnp.asarray([True, False]),
    )
    metrics = runtime.project_acting_metrics(update, jnp.asarray([1, 0], jnp.int32))

    assert metrics["hsm_unresolved"].tolist() == [[0.0, 1.0], [0.0, 0.0]]
    assert metrics["hsm_violation"].tolist() == [[0.0, 0.0], [1.0, 0.0]]
    assert metrics["hsm_follow"].tolist() == [[0.0, 0.0], [0.0, 0.0]]
    assert metrics["hsm_capacity_overflow"].tolist() == [[0.0, 0.0], [0.0, 0.0]]


@pytest.mark.jax
def test_h_group_logging_wrapper_does_not_forward_constraint_lambda() -> None:
    """Check that the logging wrapper accepts an unused constraint value.

    Wrap a two-player environment with constraint forwarding disabled, reset it,
    and pass an adaptive constraint value to a play step. Assert that the
    underlying game advances one turn without receiving the unsupported
    argument.
    """

    # Supply the unused multiplier to logging and check that the HSM runtime receives no
    # constraint argument.
    raw = jaxmarl.make("hanabi", num_agents=2, shuffle_player_order=False)
    environment = wrappers.ConventionRewardLogWrapper(
        raw, forward_adaptive_constraint_lambda=False
    )
    _, state = environment.reset(jax.random.PRNGKey(5))
    actions = {
        "agent_0": jnp.asarray(raw.hand_size, dtype=jnp.int32),
        "agent_1": jnp.asarray(raw.num_moves - 1, dtype=jnp.int32),
    }

    _, next_state, _, _, _ = environment.step(
        jax.random.PRNGKey(6),
        state,
        actions,
        adaptive_constraint_lambda=jnp.asarray(2.0),
    )

    assert int(next_state.env_state.turn) == 1
