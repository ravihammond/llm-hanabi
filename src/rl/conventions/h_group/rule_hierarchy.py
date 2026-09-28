# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Combine individual H-Group rule checks into a final decision.

Store rule results in RuleKind order and call reduce_hierarchy to produce
final Follow and Violation flags. The actor-interpretation helpers select
the acting player's kept views and check whether a fact holds in all of
them.
"""

from __future__ import annotations

import enum
from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import hsm_types


class RuleKind(enum.IntEnum):
    """Define the order of H-Group rules in result arrays and reports.

    Use each integer to select one entry in the last dimension of a
    rule-result array. The values also set display order; final decisions
    give any unexcused Violation priority over every Follow result.
    """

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
    """Store the final Follow and Violation flags.

    Keep two Boolean arrays with the rule dimension removed. A violation
    makes Follow false, and a row with no rule evidence has both flags
    false.

    Attributes:
        follows: Whether any Follow remains after Violation precedence.
        violates: Whether the resolved hierarchy establishes a Violation.
    """

    follows: jax.Array
    violates: jax.Array


def empty_rule_bits(batch_size: int) -> tuple[jax.Array, jax.Array]:
    """Create empty Follow and Violation arrays for the rule checks.

    Build two Boolean arrays with one row per input and one column per
    RuleKind, initially all false. Callers fill these separate arrays before
    combining the individual checks into a final decision.

    Args:
        batch_size: Number of independent action or game rows.

    Returns:
        A tuple (follows, violations) of false Boolean arrays shaped
        [batch_size, NUM_RULES].
    """

    # Build two Boolean arrays with one row per input and one column per RuleKind,
    # initially all false.
    shape = (batch_size, NUM_RULES)
    return (
        jnp.zeros(shape, dtype=jnp.bool_),
        jnp.zeros(shape, dtype=jnp.bool_),
    )


def reduce_hierarchy(
    rule_follow: jax.Array,
    rule_violation: jax.Array,
) -> HierarchyResult:
    """Let any rule violation override Follow for the same action.

    Check the last dimension for at least one Violation and at least one
    Follow. Return Follow only when it has evidence and no rule violates; if
    neither has evidence, leave both final flags false.

    Args:
        rule_follow: Boolean Follow facts with a final axis in RuleKind
            order.
        rule_violation: Boolean unexcused Violation facts, after per-interpretation
            exceptions, with the same shape as rule_follow.

    Returns:
        HierarchyResult with the rule axis removed. Any Violation suppresses
        Follow; otherwise at least one Follow fact establishes Follow.
    """

    # Check the last dimension for at least one Violation and at least one Follow.
    violates = jnp.any(rule_violation, axis=-1)
    follows = jnp.any(rule_follow, axis=-1) & ~violates
    return HierarchyResult(follows=follows, violates=violates)


def actor_variant_mask(
    pre: hsm_types.PreAction, shape: tuple[int, int, int]
) -> jax.Array:
    """Select the active interpretations owned by the acting player.

    Keep rows where pre.active is true and the outer observer equals the
    modeled subject. Reshape that selection into the given game, action, and
    interpretation dimensions for later checks.

    Args:
        pre: Flattened action and observer inputs.
        shape: Game, action, and observer-variant dimensions.

    Returns:
        A Boolean mask with the given dimensions.
    """

    # Keep rows where pre.active is true and the outer observer equals the modeled
    # subject.
    active = pre.active & (pre.view.outer_observer == pre.view.subject_player)
    return active.reshape(shape)


def all_actor_variants(
    value: jax.Array, pre: hsm_types.PreAction, shape: tuple[int, int, int]
) -> jax.Array:
    """Require the fact in every active actor interpretation.

    Select the actor's kept interpretations and check all their Boolean
    values, preserving any trailing fact dimensions. Also require at least
    one such interpretation, so actions with none return false.

    Args:
        value: Facts with flattened game/action/variant rows and optional
            tails.
        pre: Inputs identifying active actor interpretations.
        shape: Game, action, and observer-variant dimensions.

    Returns:
        True in every kept interpretation facts with the variant dimension
        removed. Actions without any active interpretation have no
        established facts.
    """

    # Select the actor's kept interpretations and check all their Boolean values,
    # preserving any trailing fact dimensions.
    active = actor_variant_mask(pre, shape)
    tail = value.shape[1:]
    mask = active.reshape(shape + (1,) * len(tail))
    universal = jnp.all(~mask | value.reshape(shape + tail), axis=2)
    return universal & jnp.any(active, axis=2).reshape(
        shape[:2] + (1,) * len(tail)
    )
