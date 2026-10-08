# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check a fixed Early Game alternative justified by different actor rules.

This is controlled stored-Route grammar with a complete physical deck, not a
claim that the precise observer variants arose from a reconstructed game.
"""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import semantic_test_fixtures as cases
from tests.src.rl.conventions.h_group.finesse_connection_test_support import complete_deck


def _mixed_alternative_boundary(*, different_actions=False):
    """Prepare the same B1 play under ordinary and Prompt actor evidence.

    Args:
        different_actions: Whether ordinary evidence names a different B1 card.

    Returns:
        Production HSM, physically complete authority, and two actor variants.
    """
    # Blue-clued cards may be B1 or unplayable B3 on the empty board. The
    # control uses two physical B1 cards so both actor interpretations fit truth.
    fourth = 20 if different_actions else 17
    hands = {0: (2, 7, 12, fourth, 20), 1: (21, 3, 8, 13, 18)}
    authority = cases.authority_boundary(2, hands, fireworks=(0, 0, 0, 0, 0))
    mask = jnp.uint32((1 << 20) | (1 << 22))
    first_clued = 3 if different_actions else 4
    authority = complete_deck(authority, hands).replace(
        card_knowledge=authority.card_knowledge.at[0, 0, first_clued:].set(
            (mask & hsm_types.IDENTITY_BITS) != 0
        ),
        colors_revealed=authority.colors_revealed.at[0, 0, first_clued:, 4].set(1),
        info_tokens=jnp.zeros_like(authority.info_tokens),
    )
    machine = h_group.HSM(game_topology.Topology.standard(2))
    state = machine.initialize(authority)
    # Interpretation zero knows B1 directly. Interpretation two retains B3
    # through a Save alternative to the B1-Prompt/B2-Play connection.
    guards = state.variant_guard_masks.at[0, 2].set(state.variant_guard_masks[0, 0])
    state = state.replace(
        variant_outer=state.variant_outer.at[0, 2].set(0),
        variant_guard_masks=guards.at[0, 0, first_clued].set(jnp.uint32(1 << 20)),
        early_game_active=jnp.ones_like(state.early_game_active),
    )
    return machine, authority, _install_alternative_routes(state)


def _install_alternative_routes(state):
    """Add a Prompt connection and an independent Save in the same clue group.

    Args:
        state: Initialized two-player state with actor variants zero and two.

    Returns:
        State with both alternatives applying only to actor interpretation two.
    """
    # Both Routes name Bob's positional Chop B2; only the Play needs Alice B1.
    kinds = jnp.asarray(
        [int(hsm_types.RouteKind.PLAY),
         int(hsm_types.RouteKind.SAVE) | hsm_types.SAVE_TWO_FLAG],
        dtype=state.route_final_kind.dtype,
    )
    return candidate_storage.update(
        state,
        route_variant_bits=state.route_variant_bits.at[0, :2].set(jnp.uint32(4)),
        route_focus_card_id=state.route_focus_card_id.at[0, :2].set(
            state.hand_card_ids[0, 1, 0]
        ),
        route_group_id=state.route_group_id.at[0, :2].set(0),
        route_identity_mask=state.route_identity_mask.at[0, :2].set(1 << 21),
        route_final_kind=state.route_final_kind.at[0, :2].set(kinds),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, 0, 0, 0].set(
            state.hand_card_ids[0, 0, 4]
        ),
        route_candidate_counts=state.route_candidate_counts.at[0, 0, 0].set(1),
        route_candidate_eligibility=state.route_candidate_eligibility.at[0, 0].set(1),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks
        .at[0, 0, 0].set(1 << 20),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 0, 0].set(
            int(hsm_types.RouteKind.PROMPT)
        ),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, 0, 0].set(0),
        route_prerequisite_count=state.route_prerequisite_count.at[0, 0].set(1),
    )


def _assert_alternative_evidence(machine, authority, state):
    """Check that neither a common ordinary reason nor a Finesse masks the case.

    Args:
        machine: Production HSM with two-player geometry.
        authority: Complete physical boundary before any action.
        state: Original observer alternatives and Route group.
    """
    # Project through the same production safe-view seam used by existing tests.
    views, _ = cases.project_views(
        state, authority, jnp.asarray([[0, 9]], jnp.int32), machine.topology,
        all_outer=True, variant_limit=3,
    )
    assert views.variant_active[0, jnp.asarray([0, 2])].tolist() == [True, True]
    assert not bool(jnp.any(views.capacity_overflow))
    assert views.semantic_identity_masks[0, jnp.asarray([0, 2]), 0, 4].tolist() == [
        1 << 20, (1 << 20) | (1 << 22)
    ]
    ready = views.card_notes.ready_masks[0, jnp.asarray([0, 2]), 0, 4]
    assert ready.tolist() == [[0, 0, 0], [0, 1 << 20, 0]]
    good_touch = views.card_notes.masks[..., int(hsm_types.CardNoteKind.GOOD_TOUCH)]
    assert good_touch[0, jnp.asarray([0, 2]), 0, 4].tolist() == [0, 0]
    assert not bool(jnp.any(views.card_notes.ready_masks[..., 2]))
    assert views.chop_slots[0, jnp.asarray([0, 2]), 0].tolist() == [0, 0]


@pytest.mark.jax
def test_one_fixed_play_blocks_chop_despite_different_follow_reasons():
    """Require one following action across variants, not one shared rule column."""
    machine, authority, state = _mixed_alternative_boundary()
    _assert_alternative_evidence(machine, authority, state)
    # Both queried moves are engine-legal at zero tokens. Clues are unavailable.
    actions = jnp.asarray([[0, 9]], jnp.int32)
    result = jax.jit(machine.evaluate_actions)(
        state, authority, actions, jnp.ones_like(actions, dtype=jnp.bool_)
    )
    assert result.capacity_overflow.tolist() == [[False, False]]
    assert result.follows.tolist() == [[False, True]]
    assert result.violations.tolist() == [[True, False]]


@pytest.mark.jax
def test_different_available_plays_do_not_establish_one_alternative():
    """Keep Chop when each interpretation permits a different physical action."""
    machine, authority, state = _mixed_alternative_boundary(different_actions=True)
    actions = jnp.asarray([[0, 8, 9]], jnp.int32)
    # One interpretation knows slot three playable; the other Prompts slot four.
    # Neither can substitute its own action for the action in the other view.
    views, _ = cases.project_views(
        state, authority, actions, machine.topology, all_outer=True, variant_limit=3,
    )
    actors = jnp.asarray([0, 2])
    assert views.variant_active[0, actors].tolist() == [True, True]
    assert not bool(jnp.any(views.capacity_overflow))
    assert views.semantic_identity_masks[0, actors, 0, 3:5].tolist() == [
        [1 << 20, (1 << 20) | (1 << 22)],
        [(1 << 20) | (1 << 22), (1 << 20) | (1 << 22)],
    ]
    assert views.card_notes.ready_masks[0, actors, 0, 3:5].tolist() == [
        [[0, 0, 0], [0, 0, 0]], [[0, 0, 0], [0, 1 << 20, 0]],
    ]
    result = jax.jit(machine.evaluate_actions)(
        state, authority, actions, jnp.ones_like(actions, dtype=jnp.bool_)
    )
    assert result.capacity_overflow.tolist() == [[False, False, False]]
    assert result.follows.tolist() == [[True, False, False]]
    assert result.violations.tolist() == [[False, True, True]]


@pytest.mark.jax
def test_selected_chop_uses_the_same_mixed_reason_alternative():
    """Reject the real Chop discard when the fixed B1 play remains available."""
    machine, authority, state = _mixed_alternative_boundary()
    _assert_alternative_evidence(machine, authority, state)
    # Keep the selected path tied to an actual engine discard, draw, and turn.
    _, update = cases.selected_turn(state, authority, 0, num_players=2)
    assert update.capacity_overflow.tolist() == [False]
    assert update.follows.tolist() == [False]
    assert update.violations.tolist() == [True]
