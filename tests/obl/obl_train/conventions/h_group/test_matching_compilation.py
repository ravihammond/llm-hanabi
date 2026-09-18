# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check reusable compilation through the public matching repair interface."""

import functools

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group import copy_grounding


def _repair_trace_count(caplog):
    """Count actual JAX tracing diagnostics for the public repair operation.

    Args:
        caplog: Captured logging from the current test.

    Returns:
        Number of repair traces reported by JAX's compilation diagnostics.
    """
    # Observe real compiler preparation without replacing any matching work.
    return sum(
        record.getMessage().startswith(
            "Finished tracing + transforming repair_grounding for pjit"
        )
        for record in caplog.records
    )


@pytest.mark.jax
def test_repair_reuses_tracing_for_values_and_specializes_configuration(caplog):
    """Reuse preparation while preserving dynamic repairs and static budgets.

    Args:
        caplog: Captured JAX diagnostics establishing actual trace reuse.
    """
    # Start independently of earlier tests, then force two assignments to swap.
    jax.clear_caches()
    valid = jnp.asarray([True, True])
    capacities = jnp.ones((25,), dtype=jnp.int8)
    feasible = jnp.asarray(True)
    matching = jnp.asarray([0, 1], dtype=jnp.int8)
    original = jnp.asarray([1, 2], dtype=jnp.uint32)
    changed = jnp.asarray([2, 1], dtype=jnp.uint32)
    arguments = (valid, capacities, feasible, matching)
    caplog.set_level("WARNING", logger="jax._src.dispatch")

    with jax.log_compiles(True):
        first = copy_grounding.repair_grounding(original, *arguments, max_repairs=2)
        second = copy_grounding.repair_grounding(changed, *arguments, max_repairs=2)
        jax.block_until_ready((first, second))
        assert first.matching.tolist() == [0, 1]
        assert second.matching.tolist() == [1, 0]
        assert _repair_trace_count(caplog) == 1

        # A smaller static budget rejects the same two-edge repair.
        limited = copy_grounding.repair_grounding(changed, *arguments, max_repairs=1)
        assert not bool(limited.feasible)
        assert limited.identity_masks.tolist() == [0, 0]
        assert _repair_trace_count(caplog) == 2

        duplicates = copy_grounding.repair_grounding(
            changed, *arguments, max_repairs=2, project_duplicate_trash=True
        )
        assert duplicates.matching.tolist() == [1, 0]
        assert duplicates.duplicate_identity_masks.tolist() == [0, 0]
        assert _repair_trace_count(caplog) == 3


@pytest.mark.jax
def test_mapped_repair_preserves_independent_bounded_frame_batches():
    """Keep sparse and full lanes independent when mapping the shared repair."""
    # The second lane needs two repair batches while the first needs only one.
    domains = jnp.broadcast_to(
        jnp.asarray([[1, 2], [2, 1]], dtype=jnp.uint32)[:, None], (2, 9, 2)
    )
    feasible = jnp.ones((2, 9), dtype=jnp.bool_)
    feasible = feasible.at[0, 1:8].set(False)
    matching = jnp.broadcast_to(jnp.asarray([0, 1], dtype=jnp.int8), (2, 9, 2))
    arguments = (
        domains, jnp.ones_like(domains, dtype=jnp.bool_),
        jnp.ones((2, 9, 25), dtype=jnp.int8), feasible, matching,
    )
    repair = functools.partial(
        copy_grounding.repair_grounding,
        max_repairs=2,
        project_duplicate_trash=True,
    )

    # Mapping callers and native leading axes must expose identical results.
    direct = repair(*arguments)
    mapped = jax.jit(jax.vmap(repair))(*arguments)
    for expected, actual in zip(jax.tree.leaves(direct), jax.tree.leaves(mapped)):
        assert jnp.array_equal(expected, actual)
    assert mapped.feasible.tolist() == [[True] + [False] * 7 + [True], [True] * 9]
    assert mapped.matching[0, 0].tolist() == [0, 1]
    assert mapped.matching[1].tolist() == [[1, 0]] * 9
