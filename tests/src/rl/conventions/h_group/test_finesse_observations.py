# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Certify observer observations only from complete supported connections."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import grouped_grounding
from tests.src.rl.conventions.h_group import observation_test_support as cases


@pytest.mark.jax
def test_an_independent_earlier_duty_prevents_observer_attribution():
    """Keep a visible later supplier conditional when the earlier card owes a play."""
    # The ordinary connection permits observation of the sole visible R1.
    inputs = cases.observation_inputs()
    ordinary = cases.observed_query(inputs)
    assert bool(ordinary.grounding.feasible)
    assert int(ordinary.observation_masks[1, 1]) == 1

    # An independent obligation prevents treating the earlier candidate as passed.
    state = cases.add_earlier_obligation(inputs[0])
    obligated = cases.observed_query((state, *inputs[1:]))
    assert bool(obligated.grounding.feasible)
    assert int(obligated.observation_masks[1, 1]) == 0


@pytest.mark.jax
def test_optional_observation_does_not_change_complete_owner_support():
    """Keep matching domains and owner route support identical with reports off."""
    # Both calls solve exactly the same complete explanation and literal facts.
    inputs = cases.observation_inputs()
    ordinary = grouped_grounding.repair_query_frame(*inputs, jnp.int32(0))
    observed = cases.observed_query(inputs)

    # Selected-action callers retain no additional arrays. Enabling reporting
    # adds evidence without constraining cards or changing a supported route.
    assert ordinary.observation_masks is None
    assert int(observed.observation_masks[1, 1]) == 1
    expected = jax.tree.leaves(ordinary)
    actual = jax.tree.leaves(observed._replace(observation_masks=None))
    assert len(expected) == len(actual)
    for original, reported in zip(expected, actual, strict=True):
        assert bool(jnp.array_equal(original, reported))
