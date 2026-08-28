"""Batch-native selected-action training integration tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from obl.obl_train.conventions.h_group import HGroupRuntime, HSMUpdate
from obl.obl_train.wrappers import ConventionRewardLogWrapper


@pytest.mark.jax
def test_runtime_projects_metrics_only_to_acting_roster_players() -> None:
    """Selected HSM outputs attach only to each game's acting player."""

    environment = jaxmarl.make(
        "hanabi", num_agents=2, shuffle_player_order=False
    )
    keys = jax.random.split(jax.random.PRNGKey(3), 2)
    _, authority = jax.vmap(environment.reset)(keys)
    runtime = HGroupRuntime.from_environment(environment)
    state = runtime.initialize(authority)
    update = HSMUpdate(
        state,
        jnp.asarray([True, False]),
        jnp.asarray([False, True]),
        jnp.asarray([False, True]),
    )

    metrics = runtime.project_acting_metrics(
        update, jnp.asarray([1, 0], dtype=jnp.int32)
    )

    assert metrics["is_acting_player"].tolist() == [[False, True], [True, False]]
    assert metrics["hsm_follow"].tolist() == [[0.0, 1.0], [0.0, 0.0]]
    assert metrics["hsm_violation"].tolist() == [[0.0, 0.0], [1.0, 0.0]]
    assert metrics["hsm_capacity_overflow"].tolist() == [
        [0.0, 0.0],
        [1.0, 0.0],
    ]


@pytest.mark.jax
def test_h_group_logging_wrapper_does_not_forward_constraint_lambda() -> None:
    """The raw Hanabi route accepts the production step's lambda argument."""

    raw = jaxmarl.make("hanabi", num_agents=2, shuffle_player_order=False)
    environment = ConventionRewardLogWrapper(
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
