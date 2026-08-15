"""Connect one action-local plan to the exact profile collector."""

from __future__ import annotations

import jax.numpy as jnp

from .action_licenses import compact_action_licenses
from .cache import DEFAULT_COMPLETED_STATE_CAPACITY, DEFAULT_KNOWLEDGE_CACHE_CAPACITY
from .plan import ActionLocalPlan
from .profile_collector import ProfileSolve, collect_profiled_actions


def solve_profiled_plan(
    plan: ActionLocalPlan,
    *,
    frame_id: jnp.ndarray,
    target_boundary: jnp.ndarray,
    disabled_sources: jnp.ndarray,
    legal_action_mask: jnp.ndarray,
    merge_cache_capacity: int = DEFAULT_COMPLETED_STATE_CAPACITY,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
) -> tuple[ProfileSolve, jnp.ndarray]:
    """Solve every legal candidate after one canonical Source reduction."""

    sources = plan.sources
    if disabled_sources.shape != sources.valid.shape:
        raise ValueError("disabled Source mask must match the canonical Source axis")
    disabled = sources.valid & ~sources.literal & disabled_sources
    active_plan = plan.replace(
        sources=sources.replace(
            available_from_boundary=jnp.where(
                disabled,
                target_boundary + jnp.int16(1),
                sources.available_from_boundary,
            ).astype(jnp.int16)
        )
    )
    licenses = active_plan.action_licenses
    target_rows = licenses.valid & (licenses.root_boundary == target_boundary)
    compact = compact_action_licenses(licenses, target_rows)
    licenses_fit = compact.count <= compact.valid.size
    active_plan = active_plan.replace(action_licenses=compact)
    return (
        collect_profiled_actions(
            active_plan,
            frame_id=frame_id,
            legal_action_mask=legal_action_mask,
            merge_cache_capacity=merge_cache_capacity,
            knowledge_cache_capacity=knowledge_cache_capacity,
        ),
        licenses_fit,
    )
