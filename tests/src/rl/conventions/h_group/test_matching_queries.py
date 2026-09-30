# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Exercise canonical scalar matching banks with real retained constraints."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import connection_semantics
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import promise_frames
from rl.conventions.h_group import query_frames
from tests.src.rl.conventions.h_group import (
    semantic_test_fixtures as semantic_cases,
)


def _single_card_state():
    """Keep one card and put the selected observer's facts in the last rows.

    Returns:
        Convention state with conflicting facts assigned to different variants.
    """
    # A small Route capacity makes accidental truncation or fixed sizes visible.
    topology = game_topology.Topology.standard(2)
    authority = semantic_cases.authority_boundary(
        2, {0: (0, 5, 10, 15, 20)}, fireworks=(0, 0, 0, 0, 0)
    )
    state = h_group.HSM(topology, route_capacity=2).initialize(authority)
    hands = jnp.full_like(state.hand_card_ids, -1).at[0, 0, 0].set(0)
    return state.replace(
        hand_card_ids=hands,
        variant_outer=state.variant_outer.at[0, 1].set(0),
        good_touch_card_id=(
            state.good_touch_card_id.at[0, 0].set(0).at[0, -1].set(0)
        ),
        good_touch_identity_mask=(
            state.good_touch_identity_mask.at[0, 0].set(1 << 10).at[0, -1].set(1)
        ),
        good_touch_variant_bits=(
            state.good_touch_variant_bits.at[0, 0].set(1).at[0, -1].set(2)
        ),
        route_focus_card_id=state.route_focus_card_id.at[0, -1].set(0),
        route_identity_mask=state.route_identity_mask.at[0, -1].set(1),
        route_variant_bits=state.route_variant_bits.at[0, -1].set(2),
        route_final_kind=state.route_final_kind.at[0, -1].set(
            int(hsm_types.RouteKind.PLAY)
        ),
    )


def _single_card_frame(state):
    """Give the sole hidden card an R1-or-Y1 literal assignment.

    Args:
        state: Current hand registry with only card zero present.

    Returns:
        Canonical frame, literal witness, and physical masks for that card.
    """
    # Padding remains absent rather than participating in omission comparisons.
    domains = jnp.zeros((1, 1, 1, 10), dtype=jnp.uint32).at[..., 0].set(33)
    valid = jnp.zeros_like(domains, dtype=jnp.bool_).at[..., 0].set(True)
    matching = jnp.full(domains.shape, -1, dtype=jnp.int8).at[..., 0].set(0)
    cards = state.hand_card_ids[:, 0, None, None]
    frame = promise_frames.AssignmentFrames(
        domains, valid, jnp.full((1, 1, 1, 25), 3, dtype=jnp.int8),
        cards, cards, jnp.asarray([[[False]]]),
    )
    literal = copy_grounding.GroundedDomains(
        domains, jnp.asarray([[[True]]]), matching
    )
    physical = jnp.zeros(state.hand_card_ids.shape, dtype=jnp.uint32)
    return frame, literal, physical.at[0, 0, 0].set(1)


@pytest.mark.jax
def test_query_bank_preserves_memberships_and_omits_only_present_target():
    """Preserve all records while normalizing ordinary and omitted queries."""
    state = _single_card_state()
    bank = grouped_grounding.prepare_query_bank(
        state, jnp.int32(0), jnp.int32(1)
    )
    routes = state.route_identity_mask.shape[1]
    touches = state.good_touch_identity_mask.shape[1]
    # Padding reserves the incoming clue's full capacity without claiming facts.
    assert bank.route_identity_mask.shape[1] == (
        routes + 1 + connection_semantics.MAX_CONNECTION_LANES
    )
    assert bank.good_touch_identity_mask.shape[1] == touches + 5
    np.testing.assert_array_equal(
        bank.route_identity_mask[:, :routes], state.route_identity_mask
    )
    np.testing.assert_array_equal(
        bank.good_touch_identity_mask[:, :touches], state.good_touch_identity_mask
    )
    assert bank.route_variant_bits[0, :routes].tolist() == [0, 1]
    assert int(bank.good_touch_variant_bits[0, 0]) == 0
    assert int(bank.good_touch_variant_bits[0, touches - 1]) == 1
    assert not bool(jnp.any(bank.route_variant_bits[:, routes:]))
    assert not bool(jnp.any(bank.good_touch_variant_bits[:, touches:]))

    frame, literal, physical = _single_card_frame(state)
    for omitted, expected in ((None, 1), (-1, 1), (-2, 1), (0, 33)):
        result = grouped_grounding.repair_query_frame(
            bank, frame, literal, physical, jnp.asarray([0], dtype=jnp.uint32),
            jnp.int8(0), omitted_card_id=omitted,
        )
        # Omitting card zero reopens Y1; absent IDs must leave its R1 fact intact.
        assert bool(result.grounding.feasible)
        assert not bool(result.overflow)
        assert result.grounding.identity_masks.tolist() == [expected] + [0] * 9
        assert result.grounding.matching[1:].tolist() == [-1] * 9


def _actor_query_inputs(owner):
    """Keep an invalidated original seed distinct from a repaired actor witness.

    Args:
        owner: Observer zero itself or a distinct modeled actor.

    Returns:
        Selected bank, original saved evidence, actor restrictions and repair.
    """
    # Card seven lost its original identity zero, so a repair must retain that
    # original seed independently of the newly restricted domains and baseline.
    bank = SimpleNamespace(
        variant_outer=jnp.asarray([[0]], jnp.int8),
        hand_card_ids=jnp.asarray([[[7, -1], [19, 23]]], jnp.int8),
    )
    grounding = SimpleNamespace(
        query_coordinates=jnp.asarray([[2, 4]], jnp.int32),
        subject_domains=jnp.asarray([[3, 0, 12, 16] if owner else [3, 0, 0, 0]], jnp.uint32),
        subject_valid=jnp.asarray([[True, False, bool(owner), bool(owner)]]),
        subject_capacities=(1 + jnp.arange(25, dtype=jnp.int8) % 3)[None],
        subject_feasible=jnp.asarray([True]),
        subject_matching=jnp.asarray([[0, -1, 2, 4] if owner else [0, -1, -1, -1]], jnp.int8),
    )
    # These actor-first arrays deliberately put the other hand before card seven.
    domains = jnp.asarray([[[8, 16, 2, 0] if owner else [2, 0, 0, 0]]], jnp.uint32)
    matching = jnp.asarray([[[3, 4, 1, -1] if owner else [1, -1, -1, -1]]], jnp.int8)
    baseline = copy_grounding.GroundedDomains(domains, jnp.asarray([[True]]), matching)
    return bank, grounding, domains, baseline


@pytest.mark.jax
@pytest.mark.parametrize("owner", (0, 1), ids=("same-owner", "different-owner"))
def test_actor_query_preparation_keeps_original_witness_with_card_geometry(owner):
    """Preserve original card evidence while restoring actor restrictions.

    Args:
        owner: Observer zero itself or a distinct modeled actor.
    """
    bank, grounding, domains, baseline = _actor_query_inputs(owner)
    query, ordinary = query_frames.actor_query(
        grounding, jnp.asarray([owner]), jnp.asarray([0]), domains,
        jnp.asarray([[True]]), baseline,
    )
    scalar = query._replace(**{name: value[0, 0] for name, value in query._asdict().items()})
    frame, witness = query_frames.prepare_query(bank, scalar)

    # Numeric card IDs name the original positions, including the absent slot.
    assert frame.outer_cards.ravel().tolist() == [7, -1]
    assert frame.owner_cards.ravel().tolist() == ([19, 23] if owner else [7, -1])
    assert bool(frame.distinct[0, 0, 0]) is bool(owner)
    assert frame.domains.ravel().tolist() == ([2, 0, 8, 16] if owner else [2, 0, 0, 0])
    np.testing.assert_array_equal(frame.valid[0, 0, 0], grounding.subject_valid[0])
    np.testing.assert_array_equal(frame.capacities[0, 0, 0], grounding.subject_capacities[0])
    np.testing.assert_array_equal(query.coordinates[0, 0], (2, 4))

    # The original seed can violate the new exclusion; the ordinary repair's
    # different assignment must never replace that original saved evidence.
    np.testing.assert_array_equal(witness.matching[0, 0, 0], grounding.subject_matching[0])
    np.testing.assert_array_equal(witness.identity_masks, frame.domains)
    assert ordinary.matching.ravel().tolist() == ([1, -1, 3, 4] if owner else [1, -1, -1, -1])
    np.testing.assert_array_equal(ordinary.identity_masks[0, 0], frame.domains[0, 0, 0])
    assert bool(witness.feasible[0, 0, 0])
