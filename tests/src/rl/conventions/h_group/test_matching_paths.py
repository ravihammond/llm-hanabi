# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep deterministic public grounding unchanged when finished searches stop."""

from __future__ import annotations

import functools

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import matching_paths


def _fixed_search(problem, matching, loads, promise_loads, root, active):
    """Retain the original fixed-depth search as the scheduling oracle.

    Args:
        problem: Scalar card-assignment problem.
        matching: Existing card assignments.
        loads: Physical counts of those assignments.
        promise_loads: Useful counts of those assignments.
        root: Unmatched card requesting an assignment.
        active: Whether to attempt this search.

    Returns:
        Endpoint, depth, saved layers, and success after all fixed iterations.
    """
    # Keep the original traversal order, including its completed-search tail.
    count = problem.domains.shape[0]
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(count, dtype=jnp.uint32))
    first = jnp.where(active, jnp.uint32(1) << root.astype(jnp.uint32), 0)
    initial = (
        first, first, jnp.int32(0), jnp.int32(0),
        jnp.zeros((count,), dtype=jnp.uint32), jnp.asarray(False),
    )
    neighbors, free = matching_paths._search_tables(
        problem, matching, loads, promise_loads, bits
    )
    expand = functools.partial(
        matching_paths._expand_frontier, neighbors, free, bits, active
    )
    _, _, endpoint, depth, layers, found = lax.fori_loop(0, count, expand, initial)
    return endpoint, depth, layers, found


def _fixed_apply(problem, matching, loads, promise_loads, path):
    """Retain the original fixed-length backward assignment walk.

    Args:
        problem: Scalar card-assignment problem.
        matching: Existing card assignments.
        loads: Physical counts of those assignments.
        promise_loads: Useful counts of those assignments.
        path: Endpoint, depth, layers, and success from the search.

    Returns:
        Updated assignments and both copy-count vectors.
    """
    # Walk every card position even after the found path has been exhausted.
    endpoint, depth, layers, found = path
    count = problem.domains.shape[0]
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(count, dtype=jnp.uint32))
    flip = functools.partial(
        matching_paths._flip_path, problem, loads, promise_loads,
        bits, depth, layers, found,
    )
    updated, _, _ = lax.fori_loop(
        0, count, flip, (matching, endpoint, jnp.asarray(False))
    )
    physical, useful = matching_paths._matching_load_deltas(
        matching, updated, problem.promised
    )
    return updated, loads + physical, promise_loads + useful


def _fixed_repair(problem, initial, max_repairs):
    """Retain the original fixed-attempt repair loop for the public oracle.

    Args:
        problem: Scalar card-assignment problem.
        initial: Assignments, physical counts, useful counts, and feasibility.
        max_repairs: Allowed number of missing-card repairs.

    Returns:
        Repaired assignments, counts, and final feasibility.
    """
    # Failed or completed frames still visit the remaining original attempts.
    def repair(_, state):
        """Try the first missing card while preserving disabled attempts.

        Args:
            _: Unused fixed-loop attempt index.
            state: Assignments, physical counts, useful counts, and feasibility.

        Returns:
            Updated assignments, counts, and retained feasibility.
        """
        # The active flag makes all attempts after failure exact no-ops.
        matching, loads, useful, feasible = state
        missing = problem.card_valid & (matching < 0)
        present = jnp.any(missing)
        result = matching_paths.augment_matching(
            problem, matching, loads, useful,
            jnp.argmax(missing).astype(jnp.int32), feasible & present,
        )
        return (*result[:3], feasible & (~present | result[-1]))

    result = lax.fori_loop(0, max_repairs, repair, initial)
    return (*result[:3], result[-1] & ~jnp.any(problem.card_valid & (result[0] < 0)))


def _case(name):
    """Build a four-card problem with a deliberate repair outcome.

    Args:
        name: Direct, chain, saturated, inactive, or minimum scenario.

    Returns:
        Keyword arguments accepted by the public repair entry point.
    """
    # The final retained edge disappears, forcing either a short or long search.
    domains = {
        "direct": [1, 2, 4, 16],
        "chain": [3, 6, 12, 1],
        "saturated": [1, 1, 1, 1],
        "inactive": [3, 6, 12, 1],
        "minimum": [3, 3, 0, 0],
    }[name]
    minimum = name == "minimum"
    return dict(
        domains=jnp.asarray(domains, dtype=jnp.uint32),
        card_valid=jnp.asarray([True, True, not minimum, not minimum]),
        capacities=jnp.asarray([1] * 5 + [0] * 20, dtype=jnp.int8),
        base_feasible=jnp.asarray(name != "inactive"),
        base_matching=jnp.asarray(
            [1, 0, -1, -1] if minimum else [0, 1, 2, 3], dtype=jnp.int8
        ),
        promised=jnp.asarray([minimum, minimum, False, False]),
        promise_capacities=jnp.ones((25,), dtype=jnp.int8),
        promise_minimums=jnp.asarray([int(minimum)] + [0] * 24, dtype=jnp.int8),
    )


def _public_results(inputs):
    """Evaluate fresh support and both sufficient and exhausted repair budgets.

    Args:
        inputs: Public repair arguments containing one frame or mixed frames.

    Returns:
        Fresh grounding followed by full-budget and zero-budget repairs.
    """
    # Compare every published mask and deterministic witness, not just feasibility.
    fresh = {key: value for key, value in inputs.items() if not key.startswith("base_")}
    return (
        copy_grounding.ground_domains(**fresh, project_duplicate_trash=True),
        copy_grounding.repair_grounding(
            **inputs, max_repairs=4, project_duplicate_trash=True
        ),
        copy_grounding.repair_grounding(
            **inputs, max_repairs=0, project_duplicate_trash=True
        ),
    )


@pytest.mark.jax
@pytest.mark.parametrize(
    "scenario", ["direct", "chain", "saturated", "inactive", "minimum", "mixed"]
)
def test_public_grounding_preserves_fixed_loop_witnesses(monkeypatch, scenario):
    """Compare complete public results with the original fixed-loop schedule.

    Args:
        monkeypatch: Fixture temporarily restoring the fixed-loop oracle.
        scenario: Repair case, including one batch with different search depths.
    """
    # Mixed frames require completed lanes to retain their exact previous state.
    names = ["direct", "chain", "saturated", "inactive", "minimum"]
    inputs = (
        _case(scenario) if scenario != "mixed" else
        jax.tree.map(lambda *values: jnp.stack(values), *map(_case, names))
    )
    jax.clear_caches()
    actual = jax.jit(_public_results)(inputs)
    with monkeypatch.context() as reference:
        reference.setattr(matching_paths, "_find_augmenting_path", _fixed_search)
        reference.setattr(matching_paths, "_apply_augmenting_path", _fixed_apply)
        reference.setattr(copy_grounding, "_repair_unmatched", _fixed_repair)
        # Retrace nested shared solver kernels with the original loop functions.
        jax.clear_caches()
        try:
            expected = jax.jit(lambda values: _public_results(values))(inputs)
            for observed, original in zip(
                jax.tree.leaves(actual), jax.tree.leaves(expected)
            ):
                np.testing.assert_array_equal(observed, original)
        finally:
            jax.clear_caches()
    if scenario in ("direct", "chain", "minimum"):
        witnesses = {
            "direct": [0, 1, 2, 4],
            "chain": [1, 2, 3, 0],
            "minimum": [0, 1, -1, -1],
        }
        np.testing.assert_array_equal(actual[1].matching, witnesses[scenario])


@pytest.mark.jax
@pytest.mark.parametrize("failure", ("empty-domain", "prior-feasibility"))
def test_seeded_repairs_preserve_failed_public_sentinels(failure):
    """Reject impossible rows even when their useful-copy demand can be matched.

    Args:
        failure: Empty present-card domain or previously failed frame.
    """
    # Another promised card can meet the positive minimum in either case, but
    # reserving that copy cannot make the complete original frame feasible.
    inputs = _case("minimum")
    if failure == "empty-domain":
        inputs["domains"] = inputs["domains"].at[0].set(jnp.uint32(0))
    else:
        inputs["base_feasible"] = jnp.asarray(False)
    fresh, full_budget, exhausted_budget = jax.jit(_public_results)(inputs)

    # Fresh grounding may recover an old failed frame; repair must never do so.
    assert bool(fresh.feasible) is (failure == "prior-feasibility")
    for result in (full_budget, exhausted_budget):
        assert not bool(result.feasible)
        np.testing.assert_array_equal(result.identity_masks, np.zeros(4, np.uint32))
        np.testing.assert_array_equal(
            result.duplicate_identity_masks, np.zeros(4, np.uint32)
        )
        np.testing.assert_array_equal(result.matching, np.full(4, -1, np.int8))
