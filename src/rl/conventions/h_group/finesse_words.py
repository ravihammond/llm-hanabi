# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check a held focus against the five candidates of a stage together."""

import jax
import jax.numpy as jnp

from . import window_words


def _conditional(cards, enabled, masks, lookup):
    """Count eligible positions, even if two of them name the same card."""
    # Only conditional duties need to count compatible alternatives.
    shifts = jnp.arange(5, dtype=jnp.uint32)
    ids = (cards[..., None] >> (6 * shifts)) & 63
    indices = jnp.maximum(ids.astype(jnp.int32) - 1, 0)
    words = jnp.take_along_axis(lookup, indices.reshape((*lookup.shape[:2], -1)), -1)
    use = (enabled[..., None] & (1 << shifts)) != 0
    use &= (ids != 0) & ((words.reshape(ids.shape) & masks[..., None]) != 0)
    return jnp.sum(use, -1) == 1


def _check(needed, cards, enabled, masks, lookup):
    """Read individual positions for conditional matches with alternatives."""
    # When a reader has just one contested stage, gather that stage directly.
    # The complete branch handles any number of duties covering the same ID.
    shape = (*lookup.shape[:2], -1)
    selected = needed.reshape(shape)
    count = selected.sum(-1)

    def gather():
        """Inspect just the one unresolved stage for each reader."""
        # Empty rows borrow stage zero and never qualify for publication.
        index = jnp.argmax(selected, -1)[..., None]

        def pick(words):
            """Select the contested stage in each physical reader."""
            # The same address selects the candidates, membership and identity.
            return jnp.take_along_axis(words.reshape(shape), index, -1)

        unique = _conditional(pick(cards), pick(enabled), pick(masks), lookup)
        return (count != 0) & unique[..., 0]

    def complete():
        """Apply the same uniqueness test to every matching original stage."""
        # Keep repeated labels distinct until uniqueness has been established.
        unique = _conditional(cards, enabled, masks, lookup)
        return jnp.any(needed & unique, axis=(2, 3, 4))

    return jax.lax.cond(jnp.any(count > 1), complete, gather)


def pending(routes, old_focus, alive, focus, lookup, possible):
    """Return readers whose new focus has an active Finesse reservation."""
    # Only a compatible held focus in a different original group can count.
    words = jnp.take_along_axis(lookup, jnp.maximum(focus, 0)[..., None], -1)
    eligible = alive & (focus[..., None, None] != old_focus[..., None])
    eligible &= (possible & (focus >= 0))[..., None, None]
    mask = routes.stage_identity_masks
    stage = (routes.stage_roles == 3) & ~routes.done & ~routes.stage_retired
    stage &= eligible[..., None] & ((words[..., None, None] & mask) != 0)

    # Remove positions already passed, then spread five bits into six-bit lanes.
    enabled = routes.candidate_enabled.astype(jnp.uint32) & 31
    enabled &= jnp.uint32(31) << routes.cursor.astype(jnp.uint32)
    label = (focus + 1).astype(jnp.uint32)[..., None, None, None]
    same = window_words.matches(routes.originals, label)
    match = stage & ((same & window_words.enabled_fields(enabled)) != 0)
    certain = ~routes.conditional | ((enabled & (enabled - 1)) == 0)
    yes = jnp.any(match & certain, axis=(2, 3, 4))
    needs = match & ~certain & ~yes[..., None, None, None]
    return yes | _check(needs, routes.originals, enabled, mask, lookup)
