# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check fresh support and deterministic witnesses across complete joint frames."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import copy_grounding
from tests.src.rl.conventions.h_group.test_matching_paths import (
    assert_frame_matches_assignments,
)


def _mixed_frames(with_minimums):
    """Create twelve padded frames with successful and conflicting promises.

    Args:
        with_minimums: Whether to exercise explicit useful-copy lower bounds.

    Returns:
        Public positional arguments and optional promise settings.
    """
    # Twelve frames retain two leading axes and several independently failed rows.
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
        # Demand can be fulfilled, lack an eligible supplier, or exceed capacity.
        minimums = np.zeros((12, 25), np.int8)
        minimums[0, 0] = 1
        minimums[2, 2] = 1
        minimums[3, 0] = 2
        options["promise_minimums"] = jnp.asarray(minimums.reshape(2, 6, 25))
    arrays = (domains.reshape(2, 6, 8), valid.reshape(2, 6, 8))
    arguments = (*map(jnp.asarray, arrays), jnp.asarray(capacities.reshape(2, 6, 25)))
    return arguments, options


def _fresh_case(case):
    """Choose empty, ten-card, or mixed padded public input frames.

    Args:
        case: Named boundary case selected by the regression parameter.

    Returns:
        Public grounding arguments and optional promise settings.
    """
    # A complete observer-owner joint frame has at most two five-card hands.
    if case.startswith("mixed"):
        return _mixed_frames(case == "mixed_minimums")
    count = 10 if case == "full_width" else 0
    identities = np.arange(count) % 5
    domains = jnp.asarray(np.left_shift(np.uint32(1), identities), jnp.uint32)
    capacities = jnp.full((25,), 2, jnp.int8)
    options = {}
    if case == "empty_minimums":
        options = {
            "promised": True,
            "promise_minimums": jnp.ones((25,), jnp.int8),
        }
    return (domains, jnp.ones((count,), jnp.bool_), capacities), options


def _check_frames(result, arguments, options):
    """Compare each independent frame with complete tiny assignment enumeration.

    Args:
        result: Batched or scalar public grounding result.
        arguments: Domains, validity, and physical capacities for the same frames.
        options: Optional useful-copy flags, bounds, and output selection.
    """
    # Keep padding and leading axes intact when selecting each independent case.
    domains, valid, capacities = arguments
    promised = np.broadcast_to(options.get("promised", False), domains.shape)
    minimums = np.broadcast_to(options.get("promise_minimums", 0), capacities.shape)
    for coordinate in np.ndindex(domains.shape[:-1]):
        frame = jax.tree.map(lambda value: value[coordinate], result)
        inputs = {
            "domains": domains[coordinate],
            "card_valid": valid[coordinate],
            "capacities": capacities[coordinate],
            "promised": promised[coordinate],
            "promise_minimums": minimums[coordinate],
        }
        assert_frame_matches_assignments(frame, inputs)


@pytest.mark.jax
@pytest.mark.parametrize(
    "case", ["empty", "empty_minimums", "full_width", "mixed", "mixed_minimums"]
)
@pytest.mark.parametrize("duplicates", [False, True])
def test_fresh_grounding_matches_independent_assignments(case, duplicates):
    """Return exact support and deterministic witnesses without traversal oracles.

    Args:
        case: Empty, full-width, or mixed padded input scenario.
        duplicates: Whether duplicate identity support is requested.
    """
    # Validate constraints independently and repeat the compiled call for determinism.
    arguments, options = _fresh_case(case)
    options["project_duplicate_trash"] = duplicates
    evaluate = jax.jit(functools.partial(copy_grounding.ground_domains, **options))
    actual = evaluate(*arguments)
    repeated = evaluate(*arguments)
    assert (actual.duplicate_identity_masks is not None) is duplicates
    _check_frames(actual, arguments, options)
    for left, right in zip(jax.tree.leaves(actual), jax.tree.leaves(repeated)):
        np.testing.assert_array_equal(left, right)

    # No cards meet a positive useful minimum; the ordinary empty assignment exists.
    if case in ("empty", "empty_minimums"):
        assert bool(actual.feasible) is (case == "empty")
    if case.startswith("mixed"):
        expected = [True, False, True, True, True, False, True, True, True, True, True, True]
        if case == "mixed_minimums":
            expected[2:4] = [False, False]
        assert actual.feasible.reshape(-1).tolist() == expected
