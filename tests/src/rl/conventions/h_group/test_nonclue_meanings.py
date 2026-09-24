# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep non-clue public evidence independent of neighboring batch actions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import group_choices
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import semantic_model
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.conventions.h_group.established_play_test_support import (
    _unknown_established_one_boundary,
)
from tests.src.rl.conventions.h_group.test_recipient_clue_meanings import (
    _immediate_two_boundary,
)


_profile_actions = jax.jit(
    semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
)
_step_selected = jax.jit(semantic_model.HSM.step_selected, static_argnums=(0,))


@pytest.mark.jax
@pytest.mark.parametrize("action", (0, 5), ids=("discard", "play"))
@pytest.mark.parametrize("active", (False, True), ids=("disabled", "enabled"))
def test_nonclue_evidence_is_independent_of_neighboring_clue(action, active):
    """Compare an all-non-clue batch with a batch forcing clue interpretation.

    Args:
        action: Non-clue action for the unchanged first game.
        active: Whether the first game's action participates in classification.
    """
    # Duplicate one real boundary so only the second game's chosen action differs.
    machine, authority = _immediate_two_boundary()
    authority = jax.tree.map(lambda value: jnp.repeat(value, 2, axis=0), authority)
    state = machine.initialize(authority)
    legal = jnp.asarray([[active], [True]])
    nonclues = _profile_actions(
        state, authority, jnp.asarray([[action], [5]]), legal, machine.topology
    )

    # The second game's valid rank-two clue forces the shared meaning calculation.
    mixed = _profile_actions(
        state, authority, jnp.asarray([[action], [21]]), legal, machine.topology
    )
    for observed, reference in zip(jax.tree.leaves(nonclues), jax.tree.leaves(mixed)):
        np.testing.assert_array_equal(np.asarray(observed[0]), np.asarray(reference[0]))
    assert bool(mixed.evidence.play_meaning[1, 0])
    assert bool(mixed.evidence.two_save_meaning[1, 0])


@pytest.mark.jax
def test_nonclue_evidence_preserves_retained_conditional_groups():
    """Keep ordinary and enabled clue evidence isolated beside retained groups."""
    # Establish a real paired Play before comparing active and inactive repairs.
    machine, before = _unknown_established_one_boundary()
    after = semantic_test_fixtures.after_clue(before, target=1, rank=1)
    update = _step_selected(
        machine, machine.initialize(before), before, after,
        jnp.asarray([21]), jnp.asarray([True]), jnp.asarray([False]),
    )
    assert bool(update.follows[0])
    state = update.next_state
    memberships = observer_state.variant_membership(
        state.route_variant_bits, state.variant_outer.shape[1]
    )
    assert bool(jnp.any(group_choices.conditional_membership(state, memberships)))
    state, after = jax.tree.map(
        lambda value: jnp.repeat(value, 2, axis=0), (state, after)
    )
    legal = jnp.ones((2, 1), jnp.bool_)

    # An actual rank-three clue beside the first game requires conditional repair.
    nonclues = _profile_actions(
        state, after, jnp.asarray([[5], [5]]), legal, machine.topology
    )
    mixed = _profile_actions(
        state, after, jnp.asarray([[5], [22]]), legal, machine.topology
    )
    clues = _profile_actions(
        state, after, jnp.asarray([[22], [22]]), legal, machine.topology
    )
    for ordinary, combined, enabled in zip(
        jax.tree.leaves(nonclues), jax.tree.leaves(mixed), jax.tree.leaves(clues)
    ):
        np.testing.assert_array_equal(np.asarray(ordinary[0]), np.asarray(combined[0]))
        np.testing.assert_array_equal(np.asarray(combined[1]), np.asarray(enabled[1]))
