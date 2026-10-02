# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep connector protection paired with its original identity explanation."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import semantic_model
from tests.src.rl.conventions.h_group import semantic_test_fixtures as fixtures


def _protected_blue_or_unprotected_white_boundary():
    """Give Bob two feasible explanations with different protection and identity.

    Returns:
        The HSM, authority, and stored alternatives before Alice's white clue.
    """
    # Alice's old B3 connection protects Bob's actual B2 in one explanation.
    # His alternative W2 has no literal clue or convention protection.
    authority = fixtures.authority_boundary(
        4, {0: (22, 0, 5, 10), 1: (21, 1, 6, 11),
            2: (3, 8, 23, 16), 3: (17, 2, 7, 12)},
        fireworks=(0, 0, 0, 1, 1),
    )
    machine = h_group.HSM(game_topology.Topology.standard(4))
    state = machine.initialize(authority)
    supplier = state.hand_card_ids[0, 1, 0]
    guards = state.variant_guard_masks.at[0, 1, 0].set(1 << 21)
    guards = guards.at[0, 4].set(hsm_types.FULL_IDENTITY_MASK)
    guards = guards.at[0, 4, 0].set(1 << 16)
    state = candidate_storage.update(state,
        variant_outer=state.variant_outer.at[0, 4].set(1),
        variant_guard_masks=guards,
        route_variant_bits=state.route_variant_bits.at[0, 0].set(15),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(state.hand_card_ids[0, 0, 0]),
        route_group_id=state.route_group_id.at[0, 0].set(0),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(1 << 22),
        route_final_kind=state.route_final_kind.at[0, 0].set(int(hsm_types.RouteKind.PLAY)),
        route_prerequisite_count=state.route_prerequisite_count.at[0, 0].set(1),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[0, 0, 0].set(1 << 21),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 0, 0].set(int(hsm_types.RouteKind.FINESSE)),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, 0, 0].set(1),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, 0, 0, 0].set(supplier),
        route_candidate_counts=state.route_candidate_counts.at[0, 0, 0].set(1),
        route_candidate_indices=state.route_candidate_indices.at[0, 0, 0].set(0),
    )
    return machine, authority, state


@pytest.mark.jax
def test_unprotected_sibling_identity_cannot_erase_an_independent_finesse():
    """Keep Cathy's W2 obligation after Bob publicly reveals his protected B2."""
    machine, authority, state = _protected_blue_or_unprotected_white_boundary()
    # Alice sees Cathy's blind W2 and clues Donald's W3. Bob's existing B2
    # protection cannot borrow W2 from his unrelated, unprotected alternative.
    clued, update = fixtures.selected_turn(state, authority, 21, num_players=4)
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]

    # Bob's successful B2 response resolves his original uncertainty through a
    # real public action; the independent W2 response must remain represented.
    played, response = fixtures.selected_turn(update.next_state, clued, 4, num_players=4)
    assert int(jnp.sum(played.fireworks[0, 4])) == 2
    assert response.capacity_overflow.tolist() == [False]
    bob_view = played.replace(cur_player_idx=jax.nn.one_hot(1, 4)[None])
    profile = jax.jit(
        semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
    )
    result = profile(
        response.next_state, bob_view, jnp.asarray([[4]]), jnp.asarray([[True]]),
        machine.topology,
    )
    cathy = result.evidence.card_note_masks[0, 2, 3]
    assert int(cathy[hsm_types.CardNoteKind.FINESSE]) & (1 << 16)
    assert int(result.evidence.ready_masks[0, 2, 3, 2]) & (1 << 16)
    assert result.result.capacity_overflow.tolist() == [[False]]
