# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve fresh assignments when fresh and repaired grounding share a solver."""

from __future__ import annotations

import functools

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import matching_minimums
from rl.conventions.h_group import matching_paths


def _assign_in_card_order(problem, initial, *, duplicates=False):
    """Keep the original fresh solver's ascending card traversal.

    Args:
        problem: One physical or reversed-demand matching problem.
        initial: Assignments, physical loads, useful loads, and feasibility.
        duplicates: Whether to publish duplicate identity support.

    Returns:
        Complete support and the original deterministic assignment witness.
    """
    # Freeze the old scheduling independently of the production repair loop.
    problem = copy_grounding._positive_domains(problem)

    def assign(card, state):
        """Visit this card once, preserving completed assignments and failure.

        Args:
            card: Current position in ascending original card order.
            state: Current assignments, both load vectors, and feasibility.

        Returns:
            The assignment state after this position's original attempt.
        """
        # A fixed visit remains a no-op when this card is absent or already fit.
        matching, physical, useful, feasible = state
        needed = problem.card_valid[card] & (matching[card] < 0)
        matching, physical, useful, found = matching_paths.augment_matching(
            problem, matching, physical, useful, card, feasible & needed
        )
        return matching, physical, useful, feasible & (~needed | found)

    assigned = lax.fori_loop(0, problem.domains.size, assign, initial)
    return copy_grounding._project_matching(
        problem, assigned, project_duplicate_trash=duplicates
    )


def _original_frame(problem, *, seed_minimums, duplicates):
    """Reserve minima using the original fresh solver before fitting cards.

    Args:
        problem: One normalized card-assignment problem.
        seed_minimums: Whether the caller supplied a minimum-copy array.
        duplicates: Whether to calculate duplicate identity support.

    Returns:
        Every published field from the original fresh-grounding algorithm.
    """
    # Empty frames were accepted before attempting even minimum reservation.
    count = problem.domains.size
    if count == 0:
        return copy_grounding.GroundedDomains(
            problem.domains, jnp.asarray(True), jnp.zeros((0,), jnp.int8),
            problem.domains if duplicates else None,
        )
    initial = copy_grounding._empty_matching(count)
    if seed_minimums:
        # Keep the separate old demand projection and its failure sentinels.
        demands, identities = matching_minimums.demand_problem(problem)
        reserved = _assign_in_card_order(demands, initial)
        initial = matching_minimums.restore_matching(
            problem, identities, reserved.matching, reserved.feasible
        )
    return _assign_in_card_order(problem, initial, duplicates=duplicates)


def _original_grounding(domains, valid, capacities, **options):
    """Apply the frozen fresh traversal to the public API's normalized frames.

    Args:
        domains: Public card masks with arbitrary leading dimensions.
        valid: Present-card flags with the same shape.
        capacities: Physical-copy counts with corresponding leading dimensions.
        **options: Optional promise bounds and duplicate-support selection.

    Returns:
        GroundedDomains restored to the public input coordinates.
    """
    # Reuse input normalization only; assignment order stays in this oracle.
    minimums = options.get("promise_minimums")
    promises = copy_grounding._normalize_promises(
        domains, capacities, options.get("promised"),
        options.get("promise_capacities"), minimums,
    )
    leading, count, *arrays = copy_grounding._flatten_inputs(
        domains, valid, capacities, *promises,
        jnp.full(domains.shape[:-1], hsm_types.FULL_IDENTITY_MASK),
    )
    solve = functools.partial(
        _original_frame, seed_minimums=minimums is not None,
        duplicates=options["project_duplicate_trash"],
    )
    result = jax.vmap(solve)(matching_paths.MatchingProblem(*arrays))
    return copy_grounding._reshape_result(result, leading, count)


def _mixed_frames(with_minimums):
    """Create twelve padded frames with successful and conflicting promises.

    Args:
        with_minimums: Whether to exercise explicit lower-bound reservation.

    Returns:
        Public positional arguments and optional promise settings.
    """
    # Twelve frames cross the repair batch boundary and retain two leading axes.
    domains = np.tile(np.array([3, 1, 6, 7, 7, 7, 7, 7], np.uint32), (12, 1))
    valid = np.tile(np.array([True] * 3 + [False] * 5), (12, 1))
    capacities = np.zeros((12, 25), np.int8)
    capacities[:, :3] = 1
    capacities[1, :3] = 0
    valid[4] = False
    domains[5, 0] = 0
    promised = valid.copy()
    promised[:, 2] = False
    promised[6, 1] = False
    options = {"promised": jnp.asarray(promised.reshape(2, 6, 8))}
    if with_minimums:
        # Include a valid reservation, an unavailable supplier, and excess demand.
        minimums = np.zeros((12, 25), np.int8)
        minimums[0, 0] = 1
        minimums[2, 2] = 1
        minimums[3, 0] = 2
        options["promise_minimums"] = jnp.asarray(minimums.reshape(2, 6, 25))
    arrays = (domains.reshape(2, 6, 8), valid.reshape(2, 6, 8))
    arguments = (*map(jnp.asarray, arrays), jnp.asarray(capacities.reshape(2, 6, 25)))
    return arguments, options


def _fresh_case(case):
    """Choose empty, full-width, or mixed padded public input frames.

    Args:
        case: Named boundary case selected by the regression parameter.

    Returns:
        Public grounding arguments and optional promise settings.
    """
    # Keep the maximum packed width independent of lower-bound restrictions.
    if case.startswith("mixed"):
        return _mixed_frames(case == "mixed_minimums")
    count = 32 if case == "full_width" else 0
    identities = np.arange(count) % 16
    domains = jnp.asarray(np.left_shift(np.uint32(1), identities), jnp.uint32)
    capacities = jnp.full((25,), 2, jnp.int8)
    options = {}
    if case == "empty_minimums":
        options = {
            "promised": True,
            "promise_minimums": jnp.ones((25,), jnp.int8),
        }
    return (domains, jnp.ones((count,), jnp.bool_), capacities), options


@pytest.mark.jax
@pytest.mark.parametrize(
    "case", ["empty", "empty_minimums", "full_width", "mixed", "mixed_minimums"]
)
@pytest.mark.parametrize("duplicates", [False, True])
def test_fresh_grounding_preserves_original_assignment_order(case, duplicates):
    """Keep every public support field and witness under the shared solver.

    Args:
        case: Empty, full-width, or mixed padded input scenario.
        duplicates: Whether duplicate identity support is requested.
    """
    # Compare complete outputs, including deterministic witnesses and sentinels.
    arguments, options = _fresh_case(case)
    options["project_duplicate_trash"] = duplicates
    expected = jax.jit(functools.partial(_original_grounding, **options))(*arguments)
    actual = jax.jit(functools.partial(copy_grounding.ground_domains, **options))(
        *arguments
    )
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for result, reference in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        assert result.dtype == reference.dtype
        np.testing.assert_array_equal(result, reference)
    if case.startswith("mixed"):
        assert bool(jnp.any(actual.feasible))
        assert bool(jnp.any(~actual.feasible))
