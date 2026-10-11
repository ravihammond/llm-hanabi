"""Complete clue admission from the actor's already established evidence."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import action_projection
from rl.conventions.h_group import authority as authority_lib
from rl.conventions.h_group import clue_promises
from tests.src.rl.conventions.h_group.test_recipient_clue_meanings import (
    _immediate_two_boundary,
)


@pytest.mark.jax
@pytest.mark.parametrize("route_capacity", [1, 2])
def test_completed_actor_proof_retains_all_observer_meanings_and_exact_admission(route_capacity):
    """Keep recipient Play/Save alternatives and reject only a genuinely full bank.

    Args:
        route_capacity: One slot cannot retain the two distinct prescriptions.
    """
    # Admission is a production stage shared by selected and catalogue searches.
    complete = action_projection.complete_action_admission
    original, authority = _immediate_two_boundary()
    machine = h_group.HSM(original.topology, route_capacity=route_capacity)
    state = machine.initialize(authority)
    actions = jnp.asarray([[21]], jnp.int32)
    legal = jnp.ones_like(actions, jnp.bool_)
    views, decoded = authority_lib.project_safe_actions(
        state, authority, actions, machine.topology, all_outer=True, variant_limit=3,
    )
    context = action_projection.boundary_context(views)
    arguments = (views, decoded, legal, machine.topology, context, True)
    options = {"semantic_group_limit": clue_promises.MAX_SEMANTIC_GROUPS}
    actor = action_projection.prepare_action_clues(*arguments, **options, check_capacity=False)
    completed = complete(*arguments, actor, **options)
    reference = action_projection.prepare_action_clues(*arguments, **options)

    # Actor evidence alone omits Bob and Cathy. Completion must add both using
    # the original giver trust, then apply the same exact two-prescription insert.
    np.testing.assert_array_equal(actor[0].active, [True, False, False])
    np.testing.assert_array_equal(completed[0].active, [True, True, True])
    for actual, expected in zip(jax.tree.leaves(completed), jax.tree.leaves(reference)):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(completed[1].capacity_ok, route_capacity == 2)
    assert bool(jnp.any(completed[2].valid[1]))
