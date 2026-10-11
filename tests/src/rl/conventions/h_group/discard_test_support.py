# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Build complete Save and Finesse boundaries for discard regressions."""

import jax.numpy as jnp

from rl.conventions import h_group
from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import observer_state
from tests.src.rl.conventions.h_group import semantic_test_fixtures as cases
from tests.src.rl.conventions.h_group.finesse_connection_test_support import complete_deck


def saved_two_boundary():
    """Arrange a saved R2/G2 beside Alice's independently known R2.

    Returns:
        Machine, physically consistent authority, and retained convention state.
    """
    # Both physical R2 copies are in hands. Bob can still imagine G2 because
    # Alice's visible R2 leaves one physical copy available in either case.
    hands = {0: (5, 1, 12, 18, 24), 1: (0, 1, 7, 16, 22)}
    authority = complete_deck(cases.authority_boundary(
        2, hands, fireworks=(0, 0, 0, 0, 0)
    ), hands)
    red_two, either_two = 1 << 1, (1 << 1) | (1 << 11)
    masks = jnp.asarray([red_two, either_two], jnp.uint32)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, :, 1].set(
            (masks[:, None] & hsm_types.IDENTITY_BITS) != 0
        ),
        ranks_revealed=authority.ranks_revealed.at[0, :, 1, 1].set(1),
        info_tokens=jnp.zeros_like(authority.info_tokens).at[0, :5].set(1),
    )
    machine = h_group.HSM(game_topology.Topology.standard(2))
    state = machine.initialize(authority).replace(early_game_active=jnp.asarray([False]))

    # A clue stores its positive touch separately from its Save meaning. Keep
    # both original masks intact without demanding two distinct useful copies.
    for owner, mask in enumerate((red_two, either_two)):
        state = observer_state.insert_good_touch_facts(
            state, valid=jnp.asarray([True]), card_id=state.hand_card_ids[:, owner, 1],
            identity_mask=jnp.asarray([mask], jnp.uint32),
            variant_bits=jnp.asarray([3], jnp.uint32), requires_useful_copy=False,
        )
    state = state.replace(
        route_variant_bits=state.route_variant_bits.at[0, 0].set(3),
        route_group_id=state.route_group_id.at[0, 0].set(0),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(state.hand_card_ids[0, 1, 1]),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(either_two),
        route_final_kind=state.route_final_kind.at[0, 0].set(
            int(hsm_types.RouteKind.SAVE) | hsm_types.SAVE_TWO_FLAG
        ),
    )
    return machine, authority, state


def finesse_saved_two_boundary():
    """Add a required Y1 response without resolving Bob's saved R2/G2.

    Returns:
        Machine, consistent authority, and the Save plus its unrelated Finesse.
    """
    # Alice must play Y1 to connect Bob's Y2. Her duplicated R2 alone would
    # permit an ordinary discard, so the Finesse supplies the real prohibition.
    machine, authority, state = saved_two_boundary()
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 1, 2].set(cases.card(6))
    )
    authority = complete_deck(authority, {
        0: (5, 1, 12, 18, 24), 1: (0, 1, 6, 16, 22),
    })
    state = candidate_storage.update(
        state,
        route_variant_bits=state.route_variant_bits.at[0, 1].set(3),
        route_group_id=state.route_group_id.at[0, 1].set(1),
        route_focus_card_id=state.route_focus_card_id.at[0, 1].set(state.hand_card_ids[0, 1, 2]),
        route_identity_mask=state.route_identity_mask.at[0, 1].set(1 << 6),
        route_final_kind=state.route_final_kind.at[0, 1].set(int(hsm_types.RouteKind.PLAY)),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, 1, 0, 0].set(
            state.hand_card_ids[0, 0, 0]
        ),
        route_candidate_counts=state.route_candidate_counts.at[0, 1, 0].set(1),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[0, 1, 0].set(1 << 5),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 1, 0].set(
            int(hsm_types.RouteKind.FINESSE)
        ),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, 1, 0].set(0),
        route_prerequisite_count=state.route_prerequisite_count.at[0, 1].set(1),
    )
    return machine, authority, state


