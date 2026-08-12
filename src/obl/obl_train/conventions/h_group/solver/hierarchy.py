"""Sole Follow/Violation hierarchy reduction for shared H-Group semantics."""

from __future__ import annotations


import jax.numpy as jnp
from flax import struct

from ..rules.evidence import ActionClassification


@struct.dataclass
class HierarchyResult:
    """A hierarchy-resolved Follow/Violation pair.

    Attributes:
        follow: Whether at least one Follow fact survives violation precedence.
        violation: Whether any Violation fact applies.
    """

    follow: jnp.ndarray
    violation: jnp.ndarray


def reduce_hierarchy(
    rule_follow: jnp.ndarray,
    rule_violation: jnp.ndarray,
) -> HierarchyResult:
    """Reduce per-rule facts with exact violation precedence.

    Empty rule axes reduce to neither. A Violation suppresses every Follow,
    including an otherwise valid Follow contributed by a different rule.

    Args:
        rule_follow: Follow facts with the rule axis first.
        rule_violation: Violation facts with the rule axis first.

    Returns:
        The hierarchy-resolved pair over every non-rule axis.
    """

    violation = jnp.any(rule_violation, axis=0)
    follow = jnp.any(rule_follow, axis=0) & ~violation
    return HierarchyResult(follow=follow, violation=violation)


def project_action_hierarchy(
    classification: ActionClassification,
    rule_follow: jnp.ndarray,
    rule_violation: jnp.ndarray,
) -> ActionClassification:
    """Store the sole reducer's pair on the retained action table.

    Args:
        classification: Existing classification metadata and evidence.
        rule_follow: Per-rule Follow facts for every action.
        rule_violation: Per-rule Violation facts for every action.

    Returns:
        The classification with rule facts and final hierarchy masks replaced.
    """

    hierarchy = reduce_hierarchy(rule_follow, rule_violation)
    return classification.replace(
        final_follow_mask=hierarchy.follow,
        final_violation_mask=hierarchy.violation,
        rule_follow_mask=rule_follow,
        rule_violation_mask=rule_violation,
    )
