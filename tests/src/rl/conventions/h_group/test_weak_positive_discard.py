# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Require every supported identity to be expendable before a clued discard."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import semantic_model
from tests.src.rl.conventions.h_group import semantic_test_fixtures


_profile_actions = jax.jit(
    semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
)


def _duplicate_boundary(ambiguous: bool):
    """Give the actor a clued R3 possibility beside another owner's known R3.

    Args:
        ambiguous: Whether the actor's card can also be a still-needed B3.

    Returns:
        HSM, authority boundary, convention state, and actor's positive mask.
    """
    # Both physical R3 copies exist, but the actor only receives its supported
    # clue information. A possible B3 must remain hidden from physical truth.
    authority = semantic_test_fixtures.authority_boundary(
        2,
        {0: (6, 2, 11, 16, 21), 1: (7, 2, 12, 17, 22)},
        fireworks=(2, 0, 0, 0, 0),
    )
    positive = (1 << 2) | ((1 << 22) if ambiguous else 0)
    masks = (positive, 1 << 2)
    for owner, mask in enumerate(masks):
        authority = authority.replace(
            card_knowledge=authority.card_knowledge.at[0, owner, 1].set(
                (hsm_types.IDENTITY_BITS & mask) != 0
            ),
            ranks_revealed=authority.ranks_revealed.at[0, owner, 1, 2].set(1),
        )
    authority = authority.replace(
        info_tokens=jnp.zeros_like(authority.info_tokens).at[0, :5].set(1)
    )
    machine = h_group.HSM(game_topology.Topology.standard(2))
    state = machine.initialize(authority).replace(
        early_game_active=jnp.asarray([False])
    )

    # The weak facts retain positive meanings without demanding distinct copies.
    # Both observers share the same facts; slot zero remains positional Chop.
    for owner, mask in enumerate(masks):
        state = observer_state.insert_good_touch_facts(
            state, valid=jnp.asarray([True]),
            card_id=state.hand_card_ids[:, owner, 1],
            identity_mask=jnp.asarray([mask], jnp.uint32),
            variant_bits=jnp.asarray([3], jnp.uint32),
            requires_useful_copy=False,
        )
    return machine, authority, state, positive


@pytest.mark.jax
@pytest.mark.parametrize("ambiguous", (False, True), ids=("exact-r3", "r3-or-b3"))
def test_conditional_duplicate_trash_does_not_authorize_discard(ambiguous: bool):
    """Permit a clued discard only when no supported useful identity remains.

    Args:
        ambiguous: Whether B3 remains a supported alternative to duplicate R3.
    """
    # Ask the production classifier about the actor's clued, non-Chop card.
    machine, authority, state, positive = _duplicate_boundary(ambiguous)
    result = _profile_actions(
        state, authority, jnp.asarray([[1]], jnp.int32),
        jnp.asarray([[True]]), machine.topology,
    )

    # Retained identity information survives duplication, but Good Touch omits R3.
    # When B3 remains,
    # the actor cannot discard safely merely because the real hidden card is R3.
    notes = result.evidence.card_note_masks[0, 0, 1]
    assert int(notes[hsm_types.CardNoteKind.GROUNDED]) == positive
    assert int(notes[hsm_types.CardNoteKind.GOOD_TOUCH]) == positive & ~(1 << 2)
    assert int(notes[hsm_types.CardNoteKind.DUPLICATED]) == 1 << 2
    assert int(notes[hsm_types.CardNoteKind.TRASH]) == 0
    assert result.evidence.chop.tolist() == [[False]]
    assert result.evidence.known_trash.tolist() == [[not ambiguous]]
    assert result.result.follows.tolist() == [[not ambiguous]]
    assert result.result.violations.tolist() == [[ambiguous]]
    assert result.result.capacity_overflow.tolist() == [[False]]
