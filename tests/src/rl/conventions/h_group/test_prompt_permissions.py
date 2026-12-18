"""Check retained outside waits at the ordered Prompt boundary."""

import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import prompt_waits, storage


@pytest.mark.jax
def test_packed_predecessors_grant_the_same_replies_in_every_suit():
    """Exercise every packed wait pattern with the missing colour in each position."""
    # All four ranks of each outside suit can be present independently.
    codes = jnp.arange(65536, dtype=jnp.uint32).astype(jnp.uint16)
    suits = jnp.arange(5, dtype=jnp.uint32)
    required = (jnp.uint32(1) << (suits * 5 + 2))[:, None]
    outside = jnp.uint32(0x12A9549)
    expanded = storage.expand(suits, codes[None])
    granted, blocked = prompt_waits.permissions(required, codes[None], outside)
    np.testing.assert_array_equal(granted, (expanded & outside) << 1)
    np.testing.assert_array_equal(blocked, (expanded & ~outside) << 1)


@pytest.mark.jax
def test_lost_source_must_not_artificially_resolve_an_ambiguous_reply():
    """A delayed rank remains possible until an earlier action makes it playable."""
    # Yellow lost its independent source, while the green source survived.
    # A playable Yellow Two requires no such source at this attempt.
    yellow, green = jnp.uint32(1 << 5), jnp.uint32(1 << 10)
    required = jnp.uint32(1)
    words = (yellow | green) << 1
    allowed, blocked = prompt_waits.permissions(required, yellow | green, green)
    safe, _, valid = prompt_waits.respond(words, required, required, allowed, blocked)
    assert not bool(valid)
    assert int(safe) == int(green << 1)
    playable = required | (yellow << 1)
    safe, future, valid = prompt_waits.respond(words, required, playable, allowed, blocked)
    assert bool(valid)
    assert int(safe) == int(words)
    assert int(future) == int(playable | words)


@pytest.mark.jax
def test_standalone_attempt_uses_expanded_identity_positions_for_small_words():
    """Use the same public identity layout for any integer input width."""
    # The stage reader already decoded this Yellow One into its original bit.
    yellow = jnp.uint32(1 << 5)
    required = jnp.uint32(1)
    reply = yellow << 1
    safe, future, valid = prompt_waits.attempt(
        reply, required, required, yellow.astype(jnp.uint16), yellow
    )
    assert bool(valid)
    assert int(safe) == int(reply)
    assert int(future) == int(required | reply)
