"""Actor-known discard targets and checks computed once per boundary."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .types import _SafeProjection


class DiscardFacts(NamedTuple):
    """Same-call target facts for each requested action and each modeled hand."""

    known_trash: jax.Array
    chop: jax.Array
    trash_before_chop: jax.Array
    known_trash_by_card: jax.Array


def discard_facts(
    views: _SafeProjection,
    action_ids: jax.Array,
    legal_mask: jax.Array,
    known_by_card: jax.Array,
) -> DiscardFacts:
    """Gather discard evidence after establishing the acting subject's knowledge.

    Args:
        views: Native boundary projections indexed by game and variant.
        action_ids: Canonical action IDs indexed by game and query.
        legal_mask: Authority legality for those action IDs.
        known_by_card: Established actor trash facts by game, player, and slot.

    Returns:
        Independent targets and their target-conditioned trash priority.
    """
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
    return DiscardFacts(known, chop, known | (chop & ~has_trash), known_by_card)
