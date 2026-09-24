# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep aligned hand evidence equal to the original Stable Card ID queries."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import play_semantics
from rl.conventions.h_group import route_state


def _hand_evidence_fixture(recipient):
    """Mix playable, waiting, Trash, and absent cards across two viewpoints.

    Args:
        recipient: Whether hidden-card support uses a recipient interpretation.

    Returns:
        Minimal observer view, actor inputs, and required-identity context.
    """
    # Absent slots deliberately contain nonzero notes to test gather sentinels.
    hands = jnp.asarray([[[0, 1, -1], [2, 3, 4]], [[5, -1, 6], [7, 8, 9]]])
    beliefs = jnp.asarray(
        [[[1, 3, 4], [2, 32, 64]], [[2, 1, 64], [1, 32, 96]]], jnp.uint32
    )
    reasons = jnp.zeros(hands.shape + (hsm_types.NUM_CARD_NOTES,), jnp.uint32)
    reasons = reasons.at[..., int(hsm_types.CardNoteKind.PLAY)].set(beliefs)
    reasons = reasons.at[..., int(hsm_types.CardNoteKind.FINESSE)].set(beliefs << 1)
    reasons = reasons.at[..., int(hsm_types.CardNoteKind.GOOD_TOUCH)].set(beliefs & 33)
    reasons = reasons.at[0, 1, 1, int(hsm_types.CardNoteKind.TRASH)].set(32)
    ready = jnp.stack((beliefs, beliefs >> 1, beliefs << 1), axis=-1)
    domains = jnp.zeros((2, hsm_types.MAX_CARDS), jnp.uint32)
    domains = domains.at[0, :5].set(jnp.asarray([1, 3, 2, 32, 64], jnp.uint32))
    domains = domains.at[1, 5:10].set(jnp.asarray([2, 64, 1, 32, 96], jnp.uint32))
    if recipient:
        domains = domains.at[0, 0].set(3).at[1, 7].set(33)
    view = SimpleNamespace(
        hand_card_ids=hands,
        semantic_identity_masks=beliefs,
        card_notes=SimpleNamespace(masks=reasons, ready_masks=ready),
        public_fireworks=jnp.asarray([[0, 0, 0, 0, 0], [1, 1, 0, 0, 0]]),
        gotten=jnp.ones((2, hsm_types.MAX_CARDS), jnp.bool_),
        subject_identity_masks=domains,
        conditional_finesses=SimpleNamespace(
            card_ids=hands[..., :2],
            identity_masks=jnp.full((2, 2, 2), 2, jnp.uint32),
        ),
    )
    # Keep the compact context literal so the old ID lookup stays an independent oracle.
    return view, SimpleNamespace(actor=jnp.asarray([0, 1])), SimpleNamespace(
        actor_required_identity_mask=jnp.asarray([3, 33], jnp.uint32),
        unresolved_response_masks=jnp.asarray(
            [[[2, 2, 0], [2, 2, 0]], [[2, 0, 0], [2, 2, 0]]], jnp.uint32
        ),
    )


def _queried_hand_proof(view, pre, context):
    """Reproduce original established evidence through Stable Card ID lookups.

    Args:
        view: Hand-aligned evidence with possibly absent slots.
        pre: Acting seats for each viewpoint.
        context: Required identities in the acting hands.

    Returns:
        Original gathered eligibility and complete established owner proof.
    """
    # Query the physical IDs even though the values already occupy hand slots.
    cards = view.hand_card_ids.reshape(view.hand_card_ids.shape[0], -1)
    ready = play_semantics.ordinary_play_supported(
        play_semantics.play_reasons(view, cards)
    )
    ready = jnp.where(ready, hsm_types.FULL_IDENTITY_MASK, jnp.uint32(0))
    notes = route_state.gather_card_values(
        view.hand_card_ids, view.card_notes.masks, cards
    )
    retained = (
        notes[..., int(hsm_types.CardNoteKind.PLAY)]
        | notes[..., int(hsm_types.CardNoteKind.FINESSE)]
    )
    masks = jnp.where(ready != 0, hsm_types.FULL_IDENTITY_MASK, retained).reshape(
        view.hand_card_ids.shape
    )
    conditional = view.conditional_finesses
    pending = mask_reductions.lookup(
        conditional.card_ids, conditional.identity_masks, view.hand_card_ids
    )
    proof = play_semantics.EstablishedPlayProof(
        play_semantics._owner_play_membership(view, pre, context, ready),
        play_semantics._owner_play_membership(
            view, pre, context, masks.reshape(cards.shape)
        ),
        masks,
        play_semantics._owner_play_membership(
            view, pre, context, (masks & ~pending).reshape(cards.shape)
        ),
    )
    return masks, proof


@pytest.mark.jax
@pytest.mark.parametrize("recipient", (False, True))
def test_established_hand_evidence_matches_card_queries(recipient):
    """Preserve ready, retained, and independent owner proof in both viewpoints.

    Args:
        recipient: Whether to test the distinct recipient-relative identities.
    """
    # The original ID lookup remains an independent reference for hand alignment.
    view, pre, context = _hand_evidence_fixture(recipient)
    expected = jax.jit(lambda: _queried_hand_proof(view, pre, context))()
    actual = jax.jit(lambda: (
        play_semantics.established_card_masks(view),
        play_semantics.established_play_membership(view, pre, context),
    ))()
    for observed, reference in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        np.testing.assert_array_equal(np.asarray(observed), np.asarray(reference))

    # Padding must remain empty despite the deliberately populated absent notes.
    assert not np.asarray(actual[0])[np.asarray(view.hand_card_ids) < 0].any()
