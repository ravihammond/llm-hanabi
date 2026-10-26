# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep Hanabi authority counters stable across reset and step compilation."""

from typing import Any

import jax.numpy as jnp


def normalize_authority(state: Any) -> Any:
    """Give public authority scalars explicit dtypes without changing values.

    Args:
        state: Raw JAXMARL Hanabi authority, optionally carrying batch axes.

    Returns:
        The same immutable authority record with strong int32 counters and
        Boolean flags. Physical card arrays and all shapes remain unchanged.
    """
    # Reset begins with Python scalar literals, while later transitions use
    # array arithmetic. Fix their common signature before either reaches an
    # executable so the first action does not change its expected input types.
    return state.replace(
        num_cards_dealt=jnp.asarray(state.num_cards_dealt, dtype=jnp.int32),
        num_cards_discarded=jnp.asarray(state.num_cards_discarded, dtype=jnp.int32),
        last_round_count=jnp.asarray(state.last_round_count, dtype=jnp.int32),
        turn=jnp.asarray(state.turn, dtype=jnp.int32),
        score=jnp.asarray(state.score, dtype=jnp.int32),
        terminal=jnp.asarray(state.terminal, dtype=jnp.bool_),
        out_of_lives=jnp.asarray(state.out_of_lives, dtype=jnp.bool_),
        bombed=jnp.asarray(state.bombed, dtype=jnp.bool_),
    )
