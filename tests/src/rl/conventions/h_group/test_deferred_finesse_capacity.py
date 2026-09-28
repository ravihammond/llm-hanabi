# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep a deferred obligation atomic when its observer records cannot fit."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import hsm_types
from rl.conventions import h_group
from rl.conventions.h_group import semantic_model
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.conventions.h_group.test_deferred_finesse import _blue_chain_boundary


evaluate_actions = jax.jit(h_group.HSM.evaluate_actions, static_argnums=(0,))
profile_actions = jax.jit(
    semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
)


def _share_the_owners_original_window(state):
    """Store the owner's equivalent duty in the shared original candidate window.

    Args:
        state: Real generated blue chain with separate owner and observer routes.

    Returns:
        State sharing the conditional record with the already-established owner.
    """
    # Bob sees that Cathy's and Donald's original candidates are not B3. His
    # own original card is therefore the sole supported supplier in either form.
    kinds = state.route_prerequisite_kinds[0, :, 1]
    conditional = int(jnp.argmax(kinds == int(hsm_types.RouteKind.CONDITIONAL_FINESSE)))
    established = int(jnp.argmax(kinds == int(hsm_types.RouteKind.FINESSE)))
    owner = int(jnp.argmax(state.variant_outer[0] == 1))
    bit = jnp.left_shift(jnp.uint32(1), jnp.uint32(owner))
    memberships = state.route_variant_bits.at[0, established].set(
        state.route_variant_bits[0, established] & ~bit
    )
    memberships = memberships.at[0, conditional].set(
        memberships[0, conditional] | bit
    )
    return state.replace(route_variant_bits=memberships)


def _fill_unused_routes_with_saves(state, *, free_rows):
    """Fill available storage with independent surviving five protections.

    Args:
        state: Real blue-chain boundary before its B2 prerequisite plays.
        free_rows: Number of original unused rows to leave available.

    Returns:
        State containing the protections and their original storage rows.
    """
    # Emily's yellow five survives the blue prerequisite, so these independent
    # earlier protections cannot disappear merely to make space for refinement.
    unused = [row for row, bits in enumerate(state.route_variant_bits[0].tolist())
              if bits == 0]
    rows = jnp.asarray(unused[:len(unused) - free_rows], dtype=jnp.int32)
    members = sum(1 << row for row, outer in enumerate(state.variant_outer[0].tolist())
                  if outer >= 0)
    group_start = int(jnp.max(state.route_group_id)) + 1
    groups = jnp.arange(group_start, group_start + len(rows), dtype=jnp.int8)
    focus = state.hand_card_ids[0, 4, 0]
    filled = state.replace(
        route_variant_bits=state.route_variant_bits.at[0, rows].set(jnp.uint32(members)),
        route_group_id=state.route_group_id.at[0, rows].set(groups),
        route_focus_card_id=state.route_focus_card_id.at[0, rows].set(focus),
        route_identity_mask=state.route_identity_mask.at[0, rows].set(jnp.uint32(1 << 9)),
        route_final_kind=state.route_final_kind.at[0, rows].set(
            int(hsm_types.RouteKind.SAVE) | hsm_types.SAVE_FIVE_FLAG
        ),
    )
    return filled, rows


def _assert_protections_preserved(before, after, rows):
    """Check unrelated Save meanings and observer memberships remain intact.

    Args:
        before: State containing the original independent protections.
        after: Selected update's persistent result.
        rows: Original unchanged protection rows.
    """
    # A failed refinement must preserve both the meaning and who accepted it.
    for name in (
        "route_group_id", "route_focus_card_id", "route_identity_mask",
        "route_final_kind", "route_variant_bits",
    ):
        assert jnp.array_equal(getattr(after, name)[0, rows], getattr(before, name)[0, rows])


@pytest.mark.jax
def test_deferred_refinement_overflow_preserves_all_original_connections():
    """Reject a full-bank split without partially establishing its finesse."""
    # Generate the real connection before adding independent retained protections.
    machine, authority, state = _blue_chain_boundary()
    for action in (4, 46):
        authority, update = semantic_test_fixtures.selected_turn(
            state, authority, action, num_players=5
        )
        assert update.follows.tolist() == [True]
        assert update.capacity_overflow.tolist() == [False]
        state = update.next_state
    original_supplier = int(state.hand_card_ids[0, 1, 3])
    state = _share_the_owners_original_window(state)

    # The shared representation already gives Bob the same waiting B3 meaning.
    known = profile_actions(
        state, authority, jnp.asarray([[4]]), jnp.asarray([[True]]), machine.topology,
    )
    assert int(known.evidence.card_note_masks[0, 1, 3, hsm_types.CardNoteKind.FINESSE]) == 1 << 22

    # One available row allows the same public action to establish the supplier.
    roomy, protections = _fill_unused_routes_with_saves(state, free_rows=1)
    after, successful = semantic_test_fixtures.selected_turn(roomy, authority, 4, num_players=5)
    assert successful.follows.tolist() == [True]
    assert successful.capacity_overflow.tolist() == [False]
    _assert_protections_preserved(roomy, successful.next_state, protections)

    # Filling that final row changes allocation capacity, not action validity.
    full, protections = _fill_unused_routes_with_saves(state, free_rows=0)
    inspected = evaluate_actions(
        machine, full, authority, jnp.asarray([[4]]), jnp.asarray([[True]])
    )
    assert inspected.follows.tolist() == [[True]]
    assert inspected.capacity_overflow.tolist() == [[False]]
    failed_after, failed = semantic_test_fixtures.selected_turn(full, authority, 4, num_players=5)
    assert failed.capacity_overflow.tolist() == [True]
    assert failed.next_state.capacity_overflow.tolist() == [True]
    assert failed.follows.tolist() == [False]
    assert failed.violations.tolist() == [False]

    # Public card movement succeeds, while every original candidate window and
    # independent protection survives the rejected semantic allocation intact.
    assert int(failed.next_state.hand_card_ids[0, 1, 2]) == original_supplier
    assert jnp.array_equal(failed_after.player_hands, after.player_hands)
    assert jnp.array_equal(failed.next_state.route_candidate_card_ids, full.route_candidate_card_ids)
    _assert_protections_preserved(full, failed.next_state, jnp.arange(full.route_variant_bits.shape[1]))
