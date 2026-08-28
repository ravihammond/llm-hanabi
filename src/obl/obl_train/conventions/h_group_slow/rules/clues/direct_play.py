"""Own direct Play interpretation shared by current and historical clues."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp


class DirectPlayMeaning(NamedTuple):
    """Action-local direct Play meaning and its two existing forms.

    Attributes:
        play: Whether either supported direct-Play form applies.
        ready: Whether the focused identity is immediately playable.
        waiting: Whether an established connection supports a waiting Play.
    """

    play: jnp.ndarray
    ready: jnp.ndarray
    waiting: jnp.ndarray


def direct_play_meaning(
    *,
    ready: jnp.ndarray,
    waiting: jnp.ndarray,
    connection_supported: jnp.ndarray | None = None,
) -> DirectPlayMeaning:
    """Interpret one direct Play clue from ready and waiting support."""

    supported_waiting = (
        waiting if connection_supported is None else waiting & connection_supported
    )
    return DirectPlayMeaning(
        play=ready | supported_waiting,
        ready=ready,
        waiting=supported_waiting,
    )
