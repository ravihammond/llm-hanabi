# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Extract card facts without confusing retained identities with useful roles."""

import jax.numpy as jnp


def known_playable(retained_support, good_touch, playable):
    """Accept strict knowledge or legitimate Good Touch as a playability proof.

    Args:
        retained_support: Complete retained possibilities for each card.
        good_touch: Legitimate useful identities from the same interpretation.
        playable: Immediately playable identity masks, broadcastable to support.

    Returns:
        Whether either nonempty identity set consists entirely of playable cards.
    """
    # Keep the complete identities intact while checking the two independent reasons.
    strict = (retained_support != 0) & ((retained_support & ~playable) == 0)
    positive = (good_touch != 0) & ((good_touch & ~playable) == 0)
    return strict | positive


def singleton_identities(support):
    """Keep identities that a nonempty supported card identifies uniquely.

    Args:
        support: Packed identity masks from the relevant owner's knowledge.

    Returns:
        The original singleton masks, with ambiguous or empty masks cleared.
    """
    # One surviving bit identifies the card; no surviving bits prove nothing.
    support = jnp.asarray(support, dtype=jnp.uint32)
    singleton = (support != 0) & ((support & (support - jnp.uint32(1))) == 0)
    return jnp.where(singleton, support, jnp.uint32(0))


def live_support(retained_support, public_trash):
    """Read remaining live possibilities without erasing retained knowledge.

    Args:
        retained_support: Packed supported identities, including historical ones.
        public_trash: Publicly dead identities, broadcastable to the support.

    Returns:
        Supported live identities, retaining any live Duplicated alternatives.
    """
    # Public progress retires usefulness; it does not rewrite what the card can be.
    return retained_support & ~jnp.asarray(public_trash, dtype=jnp.uint32)


def identity_witnesses(retained_support, established_positive, public_trash):
    """Identify strict copies and independently established live-role suppliers.

    Args:
        retained_support: Owner-safe identities from the same compatible context.
        established_positive: Strong role established independently of the target.
        public_trash: Publicly dead identities, broadcastable to the support.

    Returns:
        Singleton strict identities or singleton established live-role identities.
    """
    # Historical alternatives cannot weaken a surviving established live role,
    # but identity-only ambiguity cannot create that role in the first place.
    strict = singleton_identities(retained_support)
    live = singleton_identities(live_support(retained_support, public_trash))
    return strict | jnp.where(established_positive, live, jnp.uint32(0))
