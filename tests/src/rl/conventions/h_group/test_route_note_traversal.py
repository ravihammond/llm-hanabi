# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Compare sparse Route note traversal with the original full-capacity loops."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import card_notes
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import promise_records
from rl.conventions.h_group import route_projection


def _route_fixture(active_rows):
    """Build mixed observer support with inactive holes and populated sentinels.

    Args:
        active_rows: Original Route positions contributing to the first game.

    Returns:
        A minimal Route state, hand support, raw notes, and supported focuses.
    """
    # All rows have plausible cards and stored indices, even without membership.
    batch, variants, routes, stages = 2, 3, 70, 2
    hands = jnp.asarray([[[0, 1], [2, 3]], [[4, 5], [6, 7]]], jnp.int8)
    membership = jnp.zeros((batch, routes), jnp.uint32)
    for row in active_rows:
        membership = membership.at[0, row].set(5).at[1, routes - 1 - row].set(2)
    kinds = jnp.asarray([
        int(hsm_types.RouteKind.PLAY), int(hsm_types.RouteKind.PROMPT),
        int(hsm_types.RouteKind.FINESSE),
    ], jnp.int8)[jnp.arange(routes) % 3]
    state = SimpleNamespace(
        hand_card_ids=hands,
        route_variant_bits=membership,
        route_candidate_card_ids=jnp.broadcast_to(
            hands[:, 0, None, None, :], (batch, routes, stages, 2)
        ),
        route_candidate_indices=jnp.ones((batch, routes, stages), jnp.int8),
        route_candidate_counts=jnp.full((batch, routes, stages), 2, jnp.int8),
        route_prerequisite_identity_masks=jnp.full(
            (batch, routes, stages), 3, jnp.uint32
        ),
        route_prerequisite_kinds=jnp.broadcast_to(
            kinds[None, :, None], (batch, routes, stages)
        ),
        route_cursor=jnp.broadcast_to((jnp.arange(routes) % 3)[None], (batch, routes)),
        route_prerequisite_count=jnp.full((batch, routes), stages, jnp.int8),
        route_final_kind=jnp.full(
            (batch, routes), int(hsm_types.RouteKind.PLAY), jnp.int8
        ),
        route_focus_card_id=jnp.broadcast_to(hands[:, 1, 0, None], (batch, routes)),
    )
    support = jnp.full((batch, variants, 2, 2), 3, jnp.uint32).at[1, 1, 0, 1].set(0)
    focus = jnp.where(
        (membership[:, None] & (jnp.uint32(1) << jnp.arange(variants)[:, None])) != 0,
        jnp.uint32(2), jnp.uint32(0),
    )
    raw = promise_records.empty_promises(state, variants)
    raw = raw.replace(reason_masks=jnp.full_like(raw.reason_masks, 16))
    return state, support, raw, focus


def _full_record_traversal(memberships, apply_row, initial):
    """Apply every original row, including those that contribute no notes.

    Args:
        memberships: Memberships supplying the unchanged record capacity.
        apply_row: Original note update for one record.
        initial: Initial accumulated note arrays.

    Returns:
        Notes computed by the original full-capacity traversal.
    """
    # Deliberately ignore activity to retain the pre-optimization reference.
    return jax.lax.fori_loop(0, memberships.shape[-1], apply_row, initial)


@pytest.mark.jax
@pytest.mark.parametrize("active_rows", ((), (0,), (1, 7, 33), (0, 69)))
def test_sparse_route_notes_match_full_traversal(active_rows, monkeypatch):
    """Preserve notes, readiness, and inactive Route indices across both games.

    Args:
        active_rows: Live rows covering empty banks, holes, and the last record.
        monkeypatch: Fixture restoring the shared traversal after the oracle.
    """
    # Compile production against mixed game and observer memberships first.
    state, support, raw, focus = _route_fixture(active_rows)
    actual_routes = jax.jit(
        lambda masks: route_projection.project_routes(state, masks)
    )(support)
    actual_notes = jax.jit(
        lambda masks: card_notes.retain_supported_focus_notes(state, raw, masks)
    )(focus)

    # Trace distinct callables with the original full loop as an independent bound.
    monkeypatch.setattr(promise_records, "apply_active_records", _full_record_traversal)
    expected_routes = jax.jit(
        lambda masks: route_projection.project_routes(state, masks)
    )(support)
    expected_notes = jax.jit(
        lambda masks: card_notes.retain_supported_focus_notes(state, raw, masks)
    )(focus)
    for actual, expected in zip(
        jax.tree.leaves((actual_routes, actual_notes)),
        jax.tree.leaves((expected_routes, expected_notes)),
    ):
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))

    # Inactive rows still retain effective candidates; no global Route skip is safe.
    inactive = (state.route_variant_bits == 0) & (
        state.route_cursor < state.route_prerequisite_count
    )
    inactive = np.broadcast_to(np.asarray(inactive[:, None]), (2, 3, 70))
    assert np.all(np.asarray(actual_routes.effective_indices)[inactive] == 1)
