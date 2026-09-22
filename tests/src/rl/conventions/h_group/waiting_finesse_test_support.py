# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Arrange established green plays around one proposed blind connection."""

import jax
import jax.numpy as jnp

from rl.conventions import h_group
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import semantic_test_fixtures


def _retain_established_plays(state, authority, supplier, identities):
    """Retain ordinary Play promises independently of the new finesse clue.

    Args:
        state: Initialized five-player convention state.
        authority: Matching literal boundary before the proposed clue.
        supplier: Owner of the pre-existing ordinary Play promises.
        identities: Exact identities promised in that owner's oldest slots.

    Returns:
        Authority and state containing those existing ordinary meanings.
    """
    # Seed only prior ordinary plays; the tested clue must discover its finesse.
    count = len(identities)
    masks = jnp.asarray([1 << identity for identity in identities], jnp.uint32)
    cards = state.hand_card_ids[0, supplier, :count]
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, supplier, :count].set(
            jax.nn.one_hot(jnp.asarray(identities), 25)
        ),
        colors_revealed=authority.colors_revealed.at[0, supplier, :count, 2].set(1),
    )
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, :count].set(cards),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, :count].set(masks),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, :count].set(31),
        route_variant_bits=state.route_variant_bits.at[0, :count].set(31),
        route_group_id=state.route_group_id.at[0, :count].set(
            jnp.arange(count, dtype=jnp.int8)
        ),
        route_focus_card_id=state.route_focus_card_id.at[0, :count].set(cards),
        route_identity_mask=state.route_identity_mask.at[0, :count].set(masks),
        route_final_kind=state.route_final_kind.at[0, :count].set(
            int(hsm_types.RouteKind.PLAY)
        ),
    )
    return authority, state


def established_chain_boundary(missing_rank=3, *, excluded=None):
    """Place G5 beyond retained green plays and the requested blind gap.

    Args:
        missing_rank: Rank two, three, or four proposed as the single finesse.
        excluded: Optional self, reverse, multiple, or prompt exclusion case.

    Returns:
        Machine, authority, state, rank-five clue, and original blind card ID.
    """
    # Keep every extra green identity out of unrelated hands and positions.
    hands = {
        0: [0, 5, 15, 20], 1: [1, 6, 16, 21],
        2: [2, 7, 17, 0], 3: [3, 8, 18, 5], 4: [3, 8, 23, 19],
    }
    target = 2 if excluded == "reverse" else 4
    supplier = 4 if excluded == "reverse" else 2
    responder = (
        target if excluded == "self" else (3 if excluded == "reverse" else 1)
    )
    focus_slot = 2 if excluded == "self" else 3
    hands[target][focus_slot] = 14
    hands[responder][3] = missing_rank + 9
    established = [
        identity for identity in (11, 12, 13) if identity != missing_rank + 9
    ]
    if excluded == "multiple":
        established = [11]
        hands[3][3] = 13
    if excluded == "prompt":
        established = [11]
        hands[supplier][1] = 13
    hands[supplier][:len(established)] = established
    authority = semantic_test_fixtures.authority_boundary(
        5, {seat: tuple(hand) for seat, hand in hands.items()},
        fireworks=(0, 0, 1, 0, 0),
    )
    machine = h_group.HSM(game_topology.Topology.standard(5))
    authority, state = _retain_established_plays(
        machine.initialize(authority), authority, supplier, established
    )

    # A clued but unpromised G4 requires a new Prompt, which cannot join the finesse.
    if excluded == "prompt":
        authority = authority.replace(
            card_knowledge=authority.card_knowledge.at[0, supplier, 1].set(
                (jnp.arange(25) // 5 == 2).astype(jnp.float32)
            ),
            colors_revealed=authority.colors_revealed.at[0, supplier, 1, 2].set(1),
        )
    clue = 28 + (target - 1) * 5 + 4
    original = int(state.hand_card_ids[0, responder, 3])
    return machine, authority, state, clue, original
