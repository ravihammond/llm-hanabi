"""Own the single read-only semantic inspection of a Replay Boundary."""

from __future__ import annotations

from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp

from ..projections.profile_result import (
    HSMProfileTelemetry,
    empty_hsm_profile_telemetry,
)
from ..projections.profiler import evaluate_profiled_catalogue
from ..replay import CanonicalReplay
from .preset import ProfileStepState, acting_legal_actions


class BoundaryInspectionMetrics(NamedTuple):
    """Status and same-solve telemetry for the sole semantic dispatch."""

    hsm_evaluated: jnp.ndarray
    hsm_failure_valid: jnp.ndarray
    acting_roster_player: jnp.ndarray
    hsm_profile_telemetry: HSMProfileTelemetry


def make_boundary_inspection(
    environment: Any,
    replay: CanonicalReplay,
    *,
    num_players: int,
    include_decisions: bool,
) -> Callable[[ProfileStepState], tuple[ProfileStepState, BoundaryInspectionMetrics]]:
    """Build one unchanged-boundary, all-legal-candidate semantic operation."""

    def evaluate_boundary(
        state: ProfileStepState,
    ) -> tuple[ProfileStepState, BoundaryInspectionMetrics]:
        archive = state.hsm_lane.archive
        acting_roster_player, acting_legal = acting_legal_actions(
            environment,
            state.authority_state,
        )
        fixed_legal = replay.project_legal_actions(archive, acting_legal)
        perspective = archive.current_player[archive.transition_count].astype(jnp.int8)
        _, success, profile_telemetry = evaluate_profiled_catalogue(
            state.hsm_lane,
            perspective_player=perspective,
            legal_action_mask=fixed_legal,
            include_decisions=include_decisions,
            num_players=num_players,
        )
        return state, BoundaryInspectionMetrics(
            hsm_evaluated=jnp.asarray(True, dtype=jnp.bool_),
            hsm_failure_valid=~success,
            acting_roster_player=acting_roster_player,
            hsm_profile_telemetry=profile_telemetry,
        )

    def reject_boundary(
        state: ProfileStepState,
    ) -> tuple[ProfileStepState, BoundaryInspectionMetrics]:
        return state, BoundaryInspectionMetrics(
            hsm_evaluated=jnp.asarray(False, dtype=jnp.bool_),
            hsm_failure_valid=jnp.asarray(False, dtype=jnp.bool_),
            acting_roster_player=jnp.asarray(-1, dtype=jnp.int8),
            hsm_profile_telemetry=empty_hsm_profile_telemetry(
                include_decisions=include_decisions
            ),
        )

    def inspect_boundary(
        state: ProfileStepState,
    ) -> tuple[ProfileStepState, BoundaryInspectionMetrics]:
        return jax.lax.cond(
            state.replay_valid,
            evaluate_boundary,
            reject_boundary,
            state,
        )

    return inspect_boundary
