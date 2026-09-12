"""Per-rule evidence and sole hierarchy reduction for the forward HSM."""

from __future__ import annotations

from enum import IntEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .types import _PreAction


class RuleKind(IntEnum):
    """Canonical Level-1 H-Group classification rows."""

    FOCUSED_CLUE = 0
    PLAY_RESPONSE = 1
    PROMPT_RESPONSE = 2
    FINESSE_RESPONSE = 3
    GOOD_TOUCH = 4
    SAVE_PRINCIPLE = 5
    EARLY_GAME = 6
    DISCARD = 7


NUM_RULES = len(RuleKind)


class HierarchyResult(NamedTuple):
    """Final mutually exclusive Follow and Violation results."""

    follows: jnp.ndarray
    violates: jnp.ndarray


def empty_rule_bits(batch_size: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return empty batch-first Follow and Violation rule matrices."""

    shape = (batch_size, NUM_RULES)
    return (
        jnp.zeros(shape, dtype=jnp.bool_),
        jnp.zeros(shape, dtype=jnp.bool_),
    )


def reduce_hierarchy(
    rule_follow: jnp.ndarray,
    rule_violation: jnp.ndarray,
) -> HierarchyResult:
    """Reduce batch-first per-rule facts with violation precedence."""

    violates = jnp.any(rule_violation, axis=-1)
    follows = jnp.any(rule_follow, axis=-1) & ~violates
    return HierarchyResult(follows=follows, violates=violates)


def actor_variant_mask(pre: _PreAction, shape: tuple[int, int, int]) -> jax.Array:
    """Select active interpretations belonging to the acting subject.

    Args:
        pre: Flattened action and observer inputs.
        shape: Game, action, and observer-variant dimensions.

    Returns:
        A Boolean mask with the supplied dimensions.
    """

    active = pre.active & (pre.view.outer_observer == pre.view.subject_player)
    return active.reshape(shape)


def all_actor_variants(
    value: jax.Array, pre: _PreAction, shape: tuple[int, int, int]
) -> jax.Array:
    """Require each Boolean fact in every active actor interpretation.

    Args:
        value: Facts with flattened game/action/variant rows and optional tails.
        pre: Inputs identifying active actor interpretations.
        shape: Game, action, and observer-variant dimensions.

    Returns:
        Universally established facts with the variant dimension removed.
        Actions without any active interpretation have no established facts.
    """

    active = actor_variant_mask(pre, shape)
    tail = value.shape[1:]
    mask = active.reshape(shape + (1,) * len(tail))
    universal = jnp.all(~mask | value.reshape(shape + tail), axis=2)
    return universal & jnp.any(active, axis=2).reshape(shape[:2] + (1,) * len(tail))
