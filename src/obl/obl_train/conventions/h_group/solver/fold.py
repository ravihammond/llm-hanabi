"""Fold verified physical Semantic Cells into one action-local meaning."""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct
from jax import lax

from .activation import activate_action_licenses, activate_selected_action_licenses
from .hierarchy import reduce_hierarchy
from .plan import ActionLocalPlan
from .state import SolverState
from .vocabulary import NUM_CLASSIFIERS
from .work import saturating_add_count


@struct.dataclass
class ProfiledWorldFold:
    """Profiler-only exact fold retained across feasible physical worlds."""

    count: jnp.ndarray
    rule_follow: jnp.ndarray
    rule_violation: jnp.ndarray
    final_follow: jnp.ndarray
    final_violation: jnp.ndarray
    output_active: jnp.ndarray
    output_identity_mask: jnp.ndarray
    supported_output_active: jnp.ndarray


@struct.dataclass
class SelectedWorldFold:
    """Narrow exact reducer for selected and accepted historical actions."""

    count: jnp.ndarray
    universal_rule_violation: jnp.ndarray
    final_follow: jnp.ndarray
    final_violation: jnp.ndarray
    universal_final_violation: jnp.ndarray


def empty_selected_world_fold() -> SelectedWorldFold:
    """Return the action-width-one selected collector."""

    return SelectedWorldFold(
        count=jnp.asarray(0, dtype=jnp.int32),
        universal_rule_violation=jnp.zeros(
            (NUM_CLASSIFIERS,), dtype=jnp.bool_
        ),
        final_follow=jnp.asarray(False),
        final_violation=jnp.asarray(False),
        universal_final_violation=jnp.asarray(False),
    )


def fold_selected_semantic_cell(
    current: SelectedWorldFold,
    plan: ActionLocalPlan,
    frame_id: jnp.ndarray,
    state: SolverState,
    physical_identity_domains: jnp.ndarray,
    selected_action_id: jnp.ndarray,
) -> SelectedWorldFold:
    """Fold one verified cell without profiler evidence or diagnostics."""

    rule_follow, rule_violation = activate_selected_action_licenses(
        plan,
        frame_id,
        state,
        physical_identity_domains,
        selected_action_id=selected_action_id,
    )
    hierarchy = reduce_hierarchy(rule_follow, rule_violation)
    first = current.count == 0
    return current.replace(
        count=saturating_add_count(current.count, jnp.int32(1)),
        universal_rule_violation=jnp.where(
            first,
            rule_violation,
            current.universal_rule_violation & rule_violation,
        ),
        final_follow=jnp.where(
            first, hierarchy.follow, current.final_follow & hierarchy.follow
        ),
        final_violation=current.final_violation | hierarchy.violation,
        universal_final_violation=jnp.where(
            first,
            hierarchy.violation,
            current.universal_final_violation & hierarchy.violation,
        ),
    )


def empty_profiled_world_fold(output_capacity: int) -> ProfiledWorldFold:
    """Return the empty profiler evidence fold for one candidate."""

    return ProfiledWorldFold(
        count=jnp.asarray(0, dtype=jnp.int32),
        rule_follow=jnp.zeros((NUM_CLASSIFIERS,), dtype=jnp.bool_),
        rule_violation=jnp.zeros((NUM_CLASSIFIERS,), dtype=jnp.bool_),
        final_follow=jnp.asarray(False),
        final_violation=jnp.asarray(False),
        output_active=jnp.zeros((output_capacity,), dtype=jnp.bool_),
        output_identity_mask=jnp.zeros((output_capacity,), dtype=jnp.uint32),
        supported_output_active=jnp.zeros((output_capacity,), dtype=jnp.bool_),
    )


def fold_profiled_semantic_cell(
    current: ProfiledWorldFold,
    plan: ActionLocalPlan,
    frame_id: jnp.ndarray,
    state: SolverState,
    physical_identity_domains: jnp.ndarray,
    selected_action_id: jnp.ndarray,
) -> ProfiledWorldFold:
    """Fold one verified cell into the profiler's rich evidence collector."""

    (
        action_rule_follow,
        action_rule_violation,
        _,
        retained_output_active,
        retained_output_identity_mask,
    ) = activate_action_licenses(
        plan,
        frame_id,
        state,
        physical_identity_domains,
        selected_action_id=selected_action_id,
    )
    rule_follow = action_rule_follow
    rule_violation = action_rule_violation
    collector_width = current.output_active.size
    output_active = retained_output_active[:collector_width]
    output_identity_mask = retained_output_identity_mask[:collector_width]
    hierarchy = reduce_hierarchy(rule_follow, rule_violation)
    first = current.count == 0
    return current.replace(
        count=saturating_add_count(current.count, jnp.int32(1)),
        rule_follow=jnp.where(first, rule_follow, current.rule_follow & rule_follow),
        rule_violation=current.rule_violation | rule_violation,
        final_follow=jnp.where(
            first, hierarchy.follow, current.final_follow & hierarchy.follow
        ),
        final_violation=current.final_violation | hierarchy.violation,
        output_active=jnp.where(
            first, output_active, current.output_active & output_active
        ),
        output_identity_mask=jnp.where(
            first,
            output_identity_mask,
            current.output_identity_mask | output_identity_mask,
        ),
        supported_output_active=jnp.where(
            first,
            output_active,
            current.supported_output_active | output_active,
        ),
    )


def merge_profiled_world_fold(
    aggregate: ProfiledWorldFold,
    contribution: ProfiledWorldFold,
) -> ProfiledWorldFold:
    """Merge one completely solved residual into the profiler world fold."""

    def merge(current: ProfiledWorldFold) -> ProfiledWorldFold:
        first = current.count == 0
        return current.replace(
            count=saturating_add_count(current.count, contribution.count),
            rule_follow=jnp.where(
                first,
                contribution.rule_follow,
                current.rule_follow & contribution.rule_follow,
            ),
            rule_violation=current.rule_violation | contribution.rule_violation,
            final_follow=jnp.where(
                first,
                contribution.final_follow,
                current.final_follow & contribution.final_follow,
            ),
            final_violation=current.final_violation | contribution.final_violation,
            output_active=jnp.where(
                first,
                contribution.output_active,
                current.output_active & contribution.output_active,
            ),
            output_identity_mask=jnp.where(
                first,
                contribution.output_identity_mask,
                current.output_identity_mask | contribution.output_identity_mask,
            ),
            supported_output_active=jnp.where(
                first,
                contribution.supported_output_active,
                current.supported_output_active | contribution.supported_output_active,
            ),
        )

    return lax.cond(
        contribution.count > 0,
        merge,
        lambda current: current,
        aggregate,
    )
