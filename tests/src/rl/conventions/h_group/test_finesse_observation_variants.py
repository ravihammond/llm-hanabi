# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Reduce observer observations only across complete active interpretations."""

import types

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import finesse_observations


def _views(active, overflow=(False, False), *, observations=True):
    """Arrange one agreeing variant beside one empty competing interpretation.

    Args:
        active: Which two variants belong to the selected active observer.
        overflow: Whether either variant has incomplete semantic evidence.
        observations: Whether the profiler requested observation evidence.

    Returns:
        Original boundary fields consumed by the production evidence reducer.
    """
    # The first variant certifies R1; the second contains no such connection.
    masks = jnp.zeros((1, 2, 2, 5), dtype=jnp.uint32).at[0, 0, 1, 1].set(1)
    return types.SimpleNamespace(
        hand_card_ids=jnp.zeros((1, 2, 2, 5), dtype=jnp.int8),
        observation_masks=masks if observations else None,
        variant_active=jnp.asarray([active], dtype=jnp.bool_),
        capacity_overflow=jnp.asarray([overflow], dtype=jnp.bool_),
        outer_observer=jnp.zeros((1, 2), dtype=jnp.int8),
        subject_player=jnp.zeros((1, 2), dtype=jnp.int8),
    )


@pytest.mark.jax
@pytest.mark.parametrize(
    ("active", "overflow", "observations", "expected"),
    [
        ((True, True), (False, False), True, 0),
        ((True, False), (False, False), True, 1),
        ((False, False), (False, False), True, 0),
        ((True, False), (True, False), True, 0),
        ((True, False), (False, True), True, 0),
        ((True, False), (False, False), False, 0),
    ],
)
def test_only_complete_agreement_establishes_an_observer_finesse(
    active, overflow, observations, expected
):
    """Keep active counterexamples while excluding inactive interpretations.

    Args:
        active: Active interpretations of the selected outer observer.
        overflow: Incomplete evidence flags on the same boundary.
        observations: Whether the report requested supplemental evidence.
        expected: Certified identity mask on the visible supplier.
    """
    # An inactive row is neutral; a live empty row is a real counterexample.
    views = _views(active, overflow, observations=observations)
    result = finesse_observations.profile_masks(views)
    assert result.shape == (1, 2, 5)
    assert int(result[0, 1, 1]) == expected
    assert int(jnp.sum(result)) == expected


@pytest.mark.jax
def test_another_outer_observer_cannot_veto_the_selected_observation():
    """Scope agreement to the report's observer even when all observers are active."""
    # The first observer certifies R1. The second observer's empty evidence is
    # private to that observer and cannot settle the first observer's notebook.
    views = _views((True, True))
    views.outer_observer = jnp.asarray([[0, 1]], dtype=jnp.int8)
    result = finesse_observations.profile_masks(views)
    assert int(result[0, 1, 1]) == 1
    assert int(jnp.sum(result)) == 1
