"""Per-rule evidence and sole hierarchy reduction for the prototype."""

from __future__ import annotations

from enum import IntEnum
from typing import NamedTuple

import jax.numpy as jnp


class RuleKind(IntEnum):
    """Canonical Level-1 H-Group classification rows."""

    FOCUSED_CLUE = 0
    PLAY_RESPONSE = 1
    PROMPT_RESPONSE = 2
    FINESSE_RESPONSE = 3
    GOOD_TOUCH = 4
    SAVE_PRINCIPLE = 5
    MCVP = 6
    EARLY_GAME = 7
    TRASH_BEFORE_CHOP = 8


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
