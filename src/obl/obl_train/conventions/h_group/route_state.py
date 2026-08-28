"""Shared projections from active bounded convention routes."""

from __future__ import annotations

import jax.numpy as jnp

from .types import MAX_CARDS, HSMState, RouteKind


def effective_gotten(summary: HSMState) -> jnp.ndarray:
    """Treat every current Prompt/Finesse candidate as effectively gotten."""

    batch = jnp.arange(summary.early_game.shape[0], dtype=jnp.int32)[:, None]
    relationship = summary.route_active & (summary.route_kind >= int(RouteKind.PROMPT))
    cards = jnp.where(relationship, summary.route_candidate_card_id, MAX_CARDS)
    obligated = jnp.zeros_like(summary.literal_gotten)
    obligated = obligated.at[batch, cards].set(relationship, mode="drop")
    return summary.literal_gotten | obligated
