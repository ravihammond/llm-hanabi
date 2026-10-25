"""Separate a card's identity evidence from its receiver's useful beliefs."""

import jax.numpy as jnp

from . import duplicates


def witnessed(domain, visible, dead, useful_copy_guaranteed):
    """Read a known identity without turning a useful belief into certainty.

    Args:
        domain: Complete possibilities in the caller's permitted reader frame.
        visible: Whether that frame supplies the actual visible identity.
        dead: Broadcastable public Trash identity words.
        useful_copy_guaranteed: Independent retained useful-copy promises.

    Returns:
        Witnessed identity words, or zero when the card remains uncertain.
    """
    # A mixed domain can lose Trash only through an independent useful promise.
    # Good Touch and named responses remain permissions, not physical evidence.
    live = domain & ~dead
    known = visible | duplicates.singleton(domain)
    useful = useful_copy_guaranteed & duplicates.singleton(live)
    return jnp.where(known, domain, jnp.where(useful, live, 0))
