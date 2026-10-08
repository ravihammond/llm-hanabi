# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check complete grounding and seeded repair against independent assignments."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import copy_grounding
from tests.src.rl.conventions.h_group.test_copy_grounding import (
    _assignment_satisfies_capacities,
    _oracle,
)


def _case(name):
    """Build a four-card problem with a deliberate repair outcome.

    Args:
        name: Direct, chain, saturated, inactive, or minimum scenario.

    Returns:
        Keyword arguments accepted by the public repair entry point.
    """
    # Restrict the final old edge so a complete repair must reconsider its peers.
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


def assert_frame_matches_assignments(result, inputs, *, enabled=True):
    """Check every public support mask and the returned witness independently.

    Args:
        result: One scalar GroundedDomains result from either public entry point.
        inputs: Domains, validity, capacities, and optional useful-copy bounds.
        enabled: Whether prior feasibility allows this repair frame to succeed.
    """
    # Enumerate only these tiny fixtures, without borrowing the runtime solver.
    domains = tuple(map(int, inputs["domains"]))
    valid = tuple(map(bool, inputs["card_valid"]))
    capacities = tuple(map(int, inputs["capacities"]))
    promised = tuple(np.broadcast_to(inputs.get("promised", False), len(domains)))
    upper = tuple(np.broadcast_to(inputs.get("promise_capacities", 1), 25))
    lower = tuple(np.broadcast_to(inputs.get("promise_minimums", 0), 25))
    feasible, masks, duplicates = _oracle(
        domains, valid, capacities, promised, upper, lower
    )
    feasible &= enabled
    assert bool(result.feasible) is bool(feasible)
    assert result.identity_masks.dtype == jnp.uint32
    assert result.matching.dtype == jnp.int8
    np.testing.assert_array_equal(result.identity_masks, masks if feasible else 0)
    if result.duplicate_identity_masks is not None:
        assert result.duplicate_identity_masks.dtype == jnp.uint32
        np.testing.assert_array_equal(
            result.duplicate_identity_masks, duplicates if feasible else 0
        )

    # A witness may change with the algorithm, but it must satisfy every bound.
    matching = result.matching.tolist()
    if not feasible:
        assert matching == [-1] * len(domains)
        return
    rows = [slot for slot, occupied in enumerate(valid) if occupied]
    assert all(matching[slot] == -1 for slot, occupied in enumerate(valid) if not occupied)
    assert all(0 <= matching[slot] < 25 for slot in rows)
    assert all(domains[slot] & (1 << matching[slot]) for slot in rows)
    assert _assignment_satisfies_capacities(
        [matching[slot] for slot in rows], rows, promised, capacities, upper, lower
    )


def _public_results(inputs):
    """Evaluate fresh grounding and complete repair using the same constraints.

    Args:
        inputs: Public repair arguments containing one frame or mixed frames.

    Returns:
        Fresh grounding followed by seeded complete repair.
    """
    # Fresh grounding may recover a previously failed frame; repair may not.
    fresh = {key: value for key, value in inputs.items() if not key.startswith("base_")}
    return (
        copy_grounding.ground_domains(**fresh, project_duplicate_trash=True),
        copy_grounding.repair_grounding(**inputs, project_duplicate_trash=True),
    )


@pytest.mark.jax
@pytest.mark.parametrize(
    "scenario", ["direct", "chain", "saturated", "inactive", "minimum", "mixed"]
)
def test_public_grounding_matches_complete_assignments(scenario):
    """Preserve complete support, valid witnesses, and independent failed lanes.

    Args:
        scenario: Repair case, including a batch with different copy constraints.
    """
    # Mixed frames exercise successful, impossible, disabled, and padded lanes.
    names = ["direct", "chain", "saturated", "inactive", "minimum"]
    inputs = (
        _case(scenario) if scenario != "mixed" else
        jax.tree.map(lambda *values: jnp.stack(values), *map(_case, names))
    )
    evaluate = jax.jit(_public_results)
    actual = evaluate(inputs)
    repeated = evaluate(inputs)
    for left, right in zip(jax.tree.leaves(actual), jax.tree.leaves(repeated)):
        np.testing.assert_array_equal(left, right)

    # Compare support against enumeration rather than a previous traversal order.
    for index, name in enumerate(names if scenario == "mixed" else [scenario]):
        fresh, repaired = (
            jax.tree.map(lambda value: value[index], actual)
            if scenario == "mixed" else actual
        )
        frame = _case(name)
        assert_frame_matches_assignments(fresh, frame)
        assert_frame_matches_assignments(repaired, frame, enabled=name != "inactive")
        expected = {"direct": [0, 1, 2, 4], "chain": [1, 2, 3, 0]}
        if name in expected:
            np.testing.assert_array_equal(repaired.matching, expected[name])
        if name == "minimum":
            # This old witness already meets the positive minimum and is retained.
            np.testing.assert_array_equal(repaired.matching, frame["base_matching"])


@pytest.mark.jax
@pytest.mark.parametrize("failure", ("empty-domain", "prior-feasibility"))
def test_seeded_repairs_preserve_failed_public_sentinels(failure):
    """Reject impossible or previously failed frames despite satisfiable minima.

    Args:
        failure: Empty present-card domain or previously failed frame.
    """
    # Another promised card meeting the minimum cannot repair a contradictory row.
    inputs = _case("minimum")
    if failure == "empty-domain":
        inputs["domains"] = inputs["domains"].at[0].set(jnp.uint32(0))
    else:
        inputs["base_feasible"] = jnp.asarray(False)
    fresh, repaired = jax.jit(_public_results)(inputs)

    # A fresh question ignores prior failure, while repair keeps its sentinels.
    assert bool(fresh.feasible) is (failure == "prior-feasibility")
    assert_frame_matches_assignments(fresh, inputs)
    assert_frame_matches_assignments(repaired, inputs, enabled=False)
