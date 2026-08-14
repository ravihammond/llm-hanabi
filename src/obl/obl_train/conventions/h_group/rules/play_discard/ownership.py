"""Boundary between exact support and final current Play/Discard rules."""

from __future__ import annotations

import jax.numpy as jnp

from ...replay.limits import MAX_ACTIONS
from ..evidence import ActionClassification


def remove_provisional_play_discard_rows(
    classification: ActionClassification,
    hand_size: jnp.ndarray,
) -> ActionClassification:
    """Delete exact-program final rows owned by current Play/Discard rules.

    The exact program remains the sole source of feasibility, supported card
    domains, matching, and relationship outputs. Its internal hierarchy values
    are also required for historical Mistaken Action proofs. Current Play and
    Discard actions, however, receive their public rule rows exactly once from
    the canonical current-rule projection after the exact solve.
    """

    action_axis = jnp.arange(MAX_ACTIONS, dtype=jnp.int32)
    owned_action = action_axis < 2 * hand_size.astype(jnp.int32)
    return classification.replace(
        rule_follow_mask=jnp.where(
            owned_action[None, :],
            False,
            classification.rule_follow_mask,
        ),
        rule_violation_mask=jnp.where(
            owned_action[None, :],
            False,
            classification.rule_violation_mask,
        ),
        final_follow_mask=jnp.where(
            owned_action,
            False,
            classification.final_follow_mask,
        ),
        final_violation_mask=jnp.where(
            owned_action,
            False,
            classification.final_violation_mask,
        ),
    )
