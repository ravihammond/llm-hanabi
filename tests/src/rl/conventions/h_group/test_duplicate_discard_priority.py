# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep duplicate discards independent of ordinary Trash and Chop priority."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import semantic_test_fixtures as cases
from tests.src.rl.conventions.h_group.finesse_connection_test_support import complete_deck


_evaluate_actions = jax.jit(h_group.HSM.evaluate_actions, static_argnums=(0,))


def _duplicate_discard_boundary(target_is_public_trash):
    """Arrange two independently known duplicates before an ordinary discard.

    Args:
        target_is_public_trash: Whether Chop is an exactly known played B1.

    Returns:
        Machine, physically consistent authority, and shared positive evidence.
    """
    # Alice's two touched ones each have an independent copy in Bob's hand.
    target = 20 if target_is_public_trash else 2
    hands = {0: (0, 5, target, 11, 24), 1: (0, 5, 7, 16, 22)}
    authority = cases.authority_boundary(2, hands, fireworks=(0, 0, 0, 0, 1))
    authority = complete_deck(authority, {**hands, 2: (20,)})
    identities = jnp.asarray([[0, 5], [0, 5]])
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, :, :2].set(
            jax.nn.one_hot(identities, 25)
        ),
        ranks_revealed=authority.ranks_revealed.at[0, :, :2, 0].set(1),
        info_tokens=jnp.zeros_like(authority.info_tokens),
        num_cards_dealt=authority.num_cards_dealt + 1,
        remaining_deck_size=authority.remaining_deck_size - 1,
    )
    if target_is_public_trash:
        authority = authority.replace(card_knowledge=authority.card_knowledge.at[
            0, 0, 2
        ].set(jax.nn.one_hot(20, 25)))

    # Weak positive records identify both copies without charging two useful ones.
    machine = h_group.HSM(game_topology.Topology.standard(2))
    state = machine.initialize(authority)
    state = state.replace(
        early_game_active=jnp.asarray([False]),
        good_touch_card_id=state.good_touch_card_id.at[0, :4].set(
            state.hand_card_ids[0, :, :2].reshape(-1)
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, :4].set(
            jnp.asarray([1, 32, 1, 32], jnp.uint32)
        ),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, :4].set(3),
        good_touch_evidence_kind=state.good_touch_evidence_kind.at[0, :4].set(
            int(hsm_types.EvidenceKind.WEAK_POSITIVE)
        ),
    )
    return machine, authority, state


@pytest.mark.jax
@pytest.mark.parametrize("target_is_public_trash", [False, True], ids=["chop", "trash"])
def test_duplicate_discards_are_unordered_and_do_not_block_trash_or_chop(
    target_is_public_trash,
):
    """Allow either duplicate and the independently permitted ordinary discard.

    Args:
        target_is_public_trash: Whether the ordinary target is Trash or just Chop.
    """
    # Query both duplicate slots and Chop through the public action classifier.
    machine, authority, state = _duplicate_discard_boundary(target_is_public_trash)
    actions = jnp.asarray([[0, 1, 2]], jnp.int32)
    result = _evaluate_actions(
        machine, state, authority, actions, jnp.ones_like(actions, bool)
    )

    assert result.capacity_overflow.tolist() == [[False, False, False]]
    assert result.follows.tolist() == [[True, True, True]]
    assert result.violations.tolist() == [[False, False, False]]

    # Real selected transitions must use the same priority as the catalogue.
    for action_id in (0, 1, 2):
        _, update = cases.selected_turn(state, authority, action_id, num_players=2)
        assert update.capacity_overflow.tolist() == [False]
        assert update.follows.tolist() == [True]
        assert update.violations.tolist() == [False]


@pytest.mark.jax
def test_mixed_trash_and_duplicate_support_keeps_independent_discard_permission():
    """Allow a fully expendable mixed card alongside an ordered public Trash."""
    # Alice's first card might be duplicated R1 or public-dead B1. Neither
    # possibility prevents discarding it or the separate exact public Trash.
    machine, authority, state = _duplicate_discard_boundary(True)
    either = jnp.uint32((1 << 0) | (1 << 20))
    authority = authority.replace(card_knowledge=authority.card_knowledge.at[
        0, 0, 0
    ].set((either & hsm_types.IDENTITY_BITS) != 0))
    state = state.replace(
        variant_guard_masks=state.variant_guard_masks.at[0, 0, 0].set(either),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(either),
    )
    actions = jnp.asarray([[0, 1, 2]], jnp.int32)
    result = _evaluate_actions(
        machine, state, authority, actions, jnp.ones_like(actions, bool)
    )

    assert result.capacity_overflow.tolist() == [[False, False, False]]
    assert result.follows.tolist() == [[True, True, True]]
    assert result.violations.tolist() == [[False, False, False]]
