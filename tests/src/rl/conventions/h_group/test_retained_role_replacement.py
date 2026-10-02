# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Do not replace retained identity evidence as though its old role were live."""

import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import route_replacement
from tests.src.rl.conventions.h_group import semantic_test_fixtures


@pytest.mark.jax
def test_retired_save_identity_is_not_rewritten_by_incoming_play():
    """Keep an identity-only Save independent of a new focus prescription."""
    # The old clue still identifies its original card after R1 becomes Trash.
    # A new group arriving at replacement must not rewrite that retained fact.
    authority = semantic_test_fixtures.authority_boundary(
        2, {0: (0, 6, 12, 17, 22), 1: (11, 7, 13, 18, 23)},
        fireworks=(1, 0, 1, 0, 0),
    )
    machine = h_group.HSM(game_topology.Topology.standard(2))
    state = machine.initialize(authority)
    retired = int(hsm_types.RouteKind.SAVE) | hsm_types.ROUTE_IDENTITY_ONLY_FLAG
    state = state.replace(
        route_variant_bits=state.route_variant_bits.at[0, :2].set(3),
        route_group_id=state.route_group_id.at[0, :2].set(
            jnp.asarray([0, 1], dtype=jnp.int8)
        ),
        route_focus_card_id=state.route_focus_card_id.at[0, :2].set(0),
        route_identity_mask=state.route_identity_mask.at[0, :2].set(
            jnp.asarray([1, 1 | (1 << 11)], dtype=jnp.uint32)
        ),
        route_final_kind=state.route_final_kind.at[0, :2].set(
            jnp.asarray([retired, int(hsm_types.RouteKind.PLAY)], dtype=jnp.int8)
        ),
    )

    # Exercise the production replacement boundary used after clue insertion.
    changed = route_replacement.replace_focus_saves(
        state, jnp.asarray([1]), jnp.asarray([0]), jnp.asarray([3], dtype=jnp.uint32)
    )
    original_group = (changed.route_group_id[0] == 0) & (
        changed.route_variant_bits[0] != 0
    )
    assert changed.route_identity_mask[0, original_group].tolist() == [1]
    assert changed.route_final_kind[0, original_group].tolist() == [retired]
    assert changed.route_variant_bits[0, original_group].tolist() == [3]
    assert changed.capacity_overflow.tolist() == [False]
