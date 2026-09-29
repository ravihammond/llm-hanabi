# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve supplier meanings when idle prerequisite stages are skipped."""

import functools
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import promise_ledger
from rl.conventions.h_group import promise_records


def _ledger_fixture(case):
    """Build ordered suppliers with a stage hole and retained absent candidates.

    Args:
        case: Inactive, completed, or unfinished supplier records.

    Returns:
        Two games with distinct observer memberships and four prerequisite stages.
    """
    # Prompt protects card zero before the later Play checks its useful promise.
    hands = jnp.asarray([[[0, 1, -1], [2, 3, -1]],
                         [[4, 5, -1], [6, 7, -1]]], jnp.int8)
    kinds = jnp.zeros((2, 4, 4), jnp.int8)
    kinds = kinds.at[:, 0, 0].set(hsm_types.RouteKind.PROMPT)
    kinds = kinds.at[:, 1, 2].set(hsm_types.RouteKind.PLAY)
    kinds = kinds.at[:, 2, 3].set(hsm_types.RouteKind.FINESSE)
    kinds = kinds.at[:, 3, 0].set(hsm_types.RouteKind.PROMPT)
    candidates = jnp.full((2, 4, 4, 3), -1, jnp.int8)
    candidates = candidates.at[:, :2, :, 0].set(hands[:, 0, 0, None, None])
    candidates = candidates.at[:, 2, :, 0].set(hands[:, 0, 1, None])
    membership = jnp.asarray([[1, 1, 5, 1], [2, 2, 6, 2]], jnp.uint32)
    counts = jnp.broadcast_to(jnp.asarray([1, 3, 4, 1], jnp.int8), (2, 4))
    cursors = jnp.broadcast_to(jnp.asarray([0, 2, 3, 0], jnp.int8), (2, 4))
    if case == "inactive":
        membership = jnp.zeros_like(membership)
    if case == "finished":
        cursors = counts

    # Unused candidate coordinates retain real geometry, including both -1 slots.
    return SimpleNamespace(
        hand_card_ids=hands, route_variant_bits=membership,
        route_group_id=jnp.broadcast_to(jnp.arange(4, dtype=jnp.int16), (2, 4)),
        route_focus_card_id=jnp.broadcast_to(hands[:, 1, 0, None], (2, 4)),
        route_identity_mask=jnp.ones((2, 4), jnp.uint32),
        route_final_kind=jnp.full((2, 4), hsm_types.RouteKind.PLAY, jnp.int8),
        route_cursor=cursors, route_prerequisite_count=counts,
        route_prerequisite_kinds=kinds,
        route_prerequisite_identity_masks=jnp.full((2, 4, 4), 2, jnp.uint32),
        route_candidate_card_ids=candidates,
        route_candidate_indices=jnp.zeros((2, 4, 4), jnp.int8),
        route_candidate_counts=jnp.ones((2, 4, 4), jnp.int8),
        good_touch_card_id=hands[:, 1, :1],
        good_touch_variant_bits=jnp.full((2, 1), 7, jnp.uint32),
        good_touch_identity_mask=jnp.ones((2, 1), jnp.uint32),
    )


def _full_traversal(memberships, apply_row, initial):
    """Visit every original coordinate, including all inactive stages and records.

    Args:
        memberships: Activity array supplying the original final-axis capacity.
        apply_row: Existing update for one original coordinate.
        initial: Original accumulated result.

    Returns:
        The result of the original fixed-capacity traversal.
    """
    # Preserve production updates while independently restoring the old loop bound.
    return jax.lax.fori_loop(0, memberships.shape[-1], apply_row, initial)


def _project_ledger(state, membership, defer):
    """Trace the ledger with dynamic memberships and fixed fixture geometry.

    Args:
        state: Fixture record bank and hands.
        membership: Dynamic per-Route observer bitsets.
        defer: Whether conditional prerequisites await a complete explanation.

    Returns:
        The complete ledger before any target-specific omission.
    """
    # Trace the implementation directly so the oracle can change only its iterator.
    fields = dict(vars(state), route_variant_bits=membership)
    return promise_ledger.build_ledger.__wrapped__(
        SimpleNamespace(**fields), 3, defer_conditional=defer
    )


def _reference_activation(original, defer, state, membership, remaining, raw):
    """Retain the original zero-membership traversal as an independent oracle.

    Args:
        original: Supplier activation before installing this reference wrapper.
        defer: Whether the original traversal receives zero membership.
        state: Fixture record bank and hands.
        membership: Dynamic supplier memberships.
        remaining: Unfinished prerequisite flags.
        raw: Direct meanings before supplier activation.

    Returns:
        Full traversal results, including inactive candidate geometry.
    """
    # Exercise every old stage even when production now skips the whole loop.
    if defer:
        membership = jnp.zeros_like(membership)
    return original(state, membership, remaining, raw)


def _assert_ledger_geometry(actual, expected, defer):
    """Check retained geometry or the explicitly empty deferred representation.

    Args:
        actual: Production ledger with inactive geometry omitted.
        expected: Full-stage reference ledger retaining all original coordinates.
        defer: Whether production represents every supplier stage as deferred.
    """
    # Deferred geometry is structurally empty; final promise equality is checked
    # separately against the reference that still visits every original stage.
    if defer:
        for name in (
            "candidate_bits", "candidate_cards", "candidate_valid", "required_masks"
        ):
            assert getattr(actual, name).shape[1] == 0
        for name in ("supplier_active", "absent_supplier_active"):
            assert getattr(actual, name).shape[2] == 0
        return

    # Nondeferred ledgers retain every active candidate's original coordinates.
    observed_geometry = jnp.any(
        actual.supplier_active | actual.absent_supplier_active, axis=1
    )
    np.testing.assert_array_equal(
        jnp.where(observed_geometry, actual.candidate_bits, 0),
        jnp.where(observed_geometry, expected.candidate_bits, 0),
    )
    comparable = actual._replace(candidate_bits=expected.candidate_bits)
    for observed, wanted in zip(jax.tree.leaves(comparable), jax.tree.leaves(expected)):
        np.testing.assert_array_equal(observed, wanted)


@pytest.mark.jax
@pytest.mark.parametrize("case", ["inactive", "finished", "ordered_holes"])
@pytest.mark.parametrize("defer", [False, True])
def test_active_stages_preserve_complete_ledger(case, defer, monkeypatch):
    """Preserve observed geometry, ordered activation, and omitted-target meanings.

    Args:
        case: Records with no active stages or ordered suppliers around a hole.
        defer: Whether to defer conditional supplier groups.
        monkeypatch: Fixture restoring the original traversal after comparison.
    """
    # A full traversal supplies independent geometry even for unused stages.
    state = _ledger_fixture(case)
    actual = jax.jit(lambda bits: _project_ledger(state, bits, defer))(
        state.route_variant_bits
    )
    monkeypatch.setattr(promise_records, "apply_active_records", _full_traversal)
    monkeypatch.setattr(
        promise_ledger, "_activate_supplier_stages",
        functools.partial(
            _reference_activation, promise_ledger._activate_supplier_stages, defer
        ),
    )
    expected = jax.jit(lambda bits: _project_ledger(state, bits, False))(
        state.route_variant_bits
    )
    _assert_ledger_geometry(actual, expected, defer)

    # Normal and absent-direct omission retain the same promises and restrictions.
    for target in (None, jnp.asarray([-1, -1]), jnp.asarray([0, 4])):
        observed = promise_ledger.derive_promises(actual, target)
        wanted = promise_ledger.derive_promises(expected, target)
        for left, right in zip(jax.tree.leaves(observed), jax.tree.leaves(wanted)):
            np.testing.assert_array_equal(left, right)
    assert bool(jnp.any(expected.candidate_bits != 0))
    if case == "ordered_holes" and not defer:
        assert bool(actual.supplier_active[0, 0, 0, 0])
        assert bool(actual.supplier_active[0, 0, 2, 1])
