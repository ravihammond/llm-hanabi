# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check discard targets against the actor's Known Trash and Chop.

Use discard_facts to check whether each proposed discard selects an occupied
card, Known Trash, or Chop. It also checks the lowest-slot Trash discard order
before allowing Chop; rule_hierarchy uses these facts for classification.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import hsm_types


class DiscardFacts(NamedTuple):
    """Store the facts used to classify a discard.

    Keep the Known Trash, Chop, and discard-order results for each queried
    action. Also keep the original Known Trash flags for all hands so other
    checks can use the same knowledge.

    Attributes:
        known_trash: Whether the selected discard is established Known Trash.
        chop: Whether the selected discard targets positional Chop.
        trash_before_chop: Whether the target is the lowest Known Trash slot,
            or Chop when no Known Trash exists.
        known_trash_by_card: Established Known Trash flags by owner and hand
            slot.
    """

    known_trash: jax.Array
    chop: jax.Array
    trash_before_chop: jax.Array
    known_trash_by_card: jax.Array


def discard_facts(
    views: hsm_types.SafeProjection,
    action_ids: jax.Array,
    legal_mask: jax.Array,
    known_by_card: jax.Array,
) -> DiscardFacts:
    """Check which discard targets are Known Trash or Chop.

    Read the actor's hand and Known Trash flags. Keep only legal discards of
    occupied slots, then check each target against Known Trash and the Chop
    slot. Prefer the lowest Known Trash slot and allow Chop only when the actor
    has no Known Trash card.

    Args:
        views: Native boundary projections indexed by game and variant.
        action_ids: Canonical action IDs indexed by game and query.
        legal_mask: Authority legality for those action IDs.
        known_by_card: Established actor trash facts by game, player, and slot.

    Returns:
        DiscardFacts with Boolean [games, queries] target and priority checks,
        plus the original [games, players, hand_size] known_by_card array.
        Invalid or unoccupied discard targets have false checks.
    """

    # Read the actor's hand and Known Trash flags.
    batch = jnp.arange(action_ids.shape[0])
    actor = views.subject_player[:, 0].astype(jnp.int32)
    known_hand = known_by_card[batch, actor]
    hand_size = known_hand.shape[-1]
    slots = jnp.clip(action_ids, 0, hand_size - 1)
    hands = views.hand_card_ids[:, 0][batch, actor]
    valid = legal_mask & (action_ids >= 0) & (action_ids < hand_size)
    valid &= jnp.take_along_axis(hands, slots, axis=1) >= 0
    known = valid & jnp.take_along_axis(known_hand, slots, axis=1)
    chop = valid & (action_ids == views.chop_slots[:, 0][batch, actor, None])
    has_trash = jnp.any(known_hand, axis=1, keepdims=True)

    # Choose from the whole hand, even when the query omits the preferred slot.
    # Known guards argmax's zero fallback when the hand contains no Known Trash.
    first_trash_slot = jnp.argmax(known_hand, axis=1, keepdims=True)
    preferred_trash = known & (action_ids == first_trash_slot)
    return DiscardFacts(
        known, chop, preferred_trash | (chop & ~has_trash), known_by_card
    )
