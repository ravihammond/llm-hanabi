# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Arrange established Play and Save boundaries for semantic and rendering tests."""

import jax
import jax.numpy as jnp
from rl.conventions import h_group
from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import semantic_test_fixtures


def _unknown_established_one_boundary(connector_color=4):
    """Give Bob a ready but color-ambiguous one beside a playable two.

    Args:
        connector_color: Physical color of Bob's still color-ambiguous one.

    Returns:
        A three-player HSM and literal boundary before Bob's rank-two clue.
    """
    # W2 is known off chop, excluding its Save while leaving its connection.
    authority = semantic_test_fixtures.authority_boundary(
        3,
        {0: (2, 8, 13, 18, 23), 1: (6, 5 * connector_color, 4, 9, 14),
         2: (3, 16, 12, 17, 22)},
        fireworks=(0, 1, 1, 0, 0),
    )
    ones = jnp.isin(jnp.arange(25), jnp.asarray([0, 15, 20]))
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 1, 1].set(ones).at[
            0, 2, 1
        ].set(jax.nn.one_hot(16, 25)),
        ranks_revealed=authority.ranks_revealed.at[0, 1, 1, 0].set(1),
    )
    return h_group.HSM(game_topology.Topology.standard(3)), authority


def _rank_three_supplier_boundary(supplier):
    """Place an established ambiguous two in the requested player's hand.

    Args:
        supplier: Seat holding the already-clued R2/W2/B2 possibility.

    Returns:
        HSM and a boundary before Alice clues Bob's physical Y3.
    """
    # Swapping the supplier preserves the physical deck while changing which
    # observer must hide its identity in the joint recipient interpretation.
    hands = [[3, 8, 13, 18, 23], [7, 21, 4, 9, 14], [3, 8, 13, 19, 24]]
    hands[1][1], hands[supplier][1] = hands[supplier][1], hands[1][1]
    authority = semantic_test_fixtures.authority_boundary(
        3, {seat: tuple(hand) for seat, hand in enumerate(hands)},
        fireworks=(1, 2, 2, 1, 1),
    )
    twos = jnp.isin(jnp.arange(25), jnp.asarray([1, 16, 21]))
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, supplier, 1].set(twos),
        ranks_revealed=authority.ranks_revealed.at[0, supplier, 1, 1].set(1),
    )
    return h_group.HSM(game_topology.Topology.standard(3)), authority


def _delayed_save_boundary(save_class):
    """Arrange immediate and connected Plays beside a protective meaning.

    Args:
        save_class: Five Save or Critical Save configuration.

    Returns:
        HSM, authority, clue rank, save note kind, and independent expected masks.
    """
    # Public discards make only red and blue threes critical. Bob's ambiguous
    # two can still support white three without making it a Critical Save.
    if save_class == "critical":
        machine, authority = _rank_three_supplier_boundary(1)
        authority = authority.replace(
            discard_pile=authority.discard_pile.at[0, 0, 0, 2].set(1)
            .at[0, 1, 4, 2].set(1)
        )
        return (
            machine, authority, 2, hsm_types.CardNoteKind.CRITICAL_SAVE,
            128 | 4096, 4 | 131072 | 4194304, 4 | 4194304,
        )

    # The remaining single-copy fives stay out of visible hands. Bob's clued
    # four supplies the delayed colors, while yellow and green are ready now.
    authority = semantic_test_fixtures.authority_boundary(
        3, {0: (0, 5, 10, 15, 20), 1: (9, 23, 1, 6, 11),
            2: (0, 5, 10, 15, 20)},
        fireworks=(3, 4, 4, 3, 3),
    )
    fours = jnp.isin(jnp.arange(25), jnp.asarray([3, 18, 23]))
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 1, 1].set(fours),
        ranks_revealed=authority.ranks_revealed.at[0, 1, 1, 3].set(1),
    )
    return (
        h_group.HSM(game_topology.Topology.standard(3)), authority, 4,
        hsm_types.CardNoteKind.FIVE_SAVE, 512 | 16384,
        16 | 524288 | 16777216, 16 | 524288 | 16777216,
    )


def _two_stage_established_boundary():
    """Retain a waiting two that shares its color with an established one.

    Returns:
        HSM, retained state, and a boundary before Cathy's rank-three clue.
    """
    # Bob's waiting two is already a Play; the next clue may reuse both stages
    # without turning that second established supplier into a new Prompt.
    authority = semantic_test_fixtures.authority_boundary(
        3, {0: (3, 8, 13, 18, 23), 1: (0, 1, 4, 9, 14),
            2: (2, 8, 13, 19, 24)},
        fireworks=(0, 0, 0, 0, 0),
    )
    ones = jnp.asarray([1, 32768, 1048576], dtype=jnp.uint32)
    twos = ones << jnp.uint32(1)
    masks = jnp.asarray([1081345, 2162690], dtype=jnp.uint32)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 1, :2].set(
            (masks[:, None] & hsm_types.IDENTITY_BITS) != 0
        ),
        ranks_revealed=authority.ranks_revealed.at[
            0, 1, jnp.arange(2), jnp.arange(2)
        ].set(1),
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    cards = state.hand_card_ids[0, 1, :2]
    play = int(hsm_types.RouteKind.PLAY)
    state = candidate_storage.update(state,
        good_touch_card_id=state.good_touch_card_id.at[0, :2].set(cards),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, :2].set(masks),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, :2].set(7),
        route_variant_bits=state.route_variant_bits.at[0, :3].set(7),
        route_group_id=state.route_group_id.at[0, :3].set(0),
        route_focus_card_id=state.route_focus_card_id.at[0, :3].set(cards[1]),
        route_identity_mask=state.route_identity_mask.at[0, :3].set(twos),
        route_final_kind=state.route_final_kind.at[0, :3].set(play),
        route_prerequisite_count=state.route_prerequisite_count.at[0, :3].set(1),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, :3, 0, 0].set(cards[0]),
        route_candidate_counts=state.route_candidate_counts.at[0, :3, 0].set(1),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[
            0, :3, 0
        ].set(ones),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, :3, 0].set(play),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, :3, 0].set(1),
    )
    return machine, state, authority
