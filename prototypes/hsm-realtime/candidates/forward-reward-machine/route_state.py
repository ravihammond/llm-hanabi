"""Shared projections from active bounded convention routes."""

from __future__ import annotations

import jax.numpy as jnp

from reward_types import MAX_CARDS, RewardSummary, RouteKind


def effective_gotten(summary: RewardSummary) -> jnp.ndarray:
    """Treat every current Prompt/Finesse candidate as effectively gotten."""

    batch = jnp.arange(summary.turn.shape[0], dtype=jnp.int32)[:, None]
    relationship = summary.route_active & (summary.route_kind >= int(RouteKind.PROMPT))
    cards = jnp.where(relationship, summary.route_candidate_card_id, MAX_CARDS)
    obligated = jnp.zeros_like(summary.literal_gotten)
    obligated = obligated.at[batch, cards].set(relationship, mode="drop")
    return summary.literal_gotten | obligated
