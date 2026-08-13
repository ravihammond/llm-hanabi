"""Own lane-local archive advancement and terminal generation replacement.

This module is the durable replay interface for selected-training and profiler
composition. It records accepted Canonical Transitions before any requested
authority reset and keeps the completed Archive Generation observable while a
replacement Boundary zero becomes active.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from .archive import ArchiveReplay
from .normalization import canonical_transition_from_action_id
from .state import BoundaryZeroGame, GroundedRepair, HSMArchiveState


@struct.dataclass
class HGroupLaneState:
    """HSM Archive State owned by exactly one environment lane.

    Attributes:
        archive: Current generation-scoped archive for this lane.
    """

    archive: HSMArchiveState


@struct.dataclass
class HGroupAdvanceResult:
    """Accepted transition retained beside the active post-reset lane.

    Attributes:
        active_lane: Lane used by the next selected-action training step.
        completed_lane: Lane after recording the accepted action and before any
            authority-requested replacement generation.
        generation_was_reset: Whether ``active_lane`` is a new generation.
    """

    active_lane: HGroupLaneState
    completed_lane: HGroupLaneState
    generation_was_reset: jnp.ndarray


def initialize_h_group_lane(
    replay: ArchiveReplay,
    *,
    generation_id: jnp.ndarray,
    boundary_zero_game: BoundaryZeroGame,
) -> HGroupLaneState:
    """Initialize one Archive Generation without evaluating HSM semantics.

    Args:
        replay: Canonical physical replay owner.
        generation_id: Nonzero opaque identity for this lane generation.
        boundary_zero_game: Authority-normalized initial physical layout.

    Returns:
        Fixed-shape lane state suitable for ``jit``, ``vmap``, and ``scan``.
    """

    archive = replay.initialize_archive(generation_id, boundary_zero_game)
    return HGroupLaneState(archive=jax.lax.stop_gradient(archive))


def advance_h_group_lane(
    replay: ArchiveReplay,
    lane: HGroupLaneState,
    *,
    selected_action_id: jnp.ndarray,
) -> HGroupLaneState:
    """Record one accepted authority-legal action.

    Args:
        replay: Canonical physical replay owner.
        lane: Lane whose current archive governed policy choice.
        selected_action_id: Accepted Canonical Action ID selected by the policy.

    Returns:
        Advanced lane.
    """

    transition = canonical_transition_from_action_id(
        lane.archive,
        selected_action_id,
    )
    archive = replay.record_transition(lane.archive, transition)
    return jax.lax.stop_gradient(lane.replace(archive=archive))


def advance_h_group_lane_with_reset(
    replay: ArchiveReplay,
    lane: HGroupLaneState,
    *,
    selected_action_id: jnp.ndarray,
    reset_requested: jnp.ndarray,
    reset_generation_id: jnp.ndarray,
    reset_boundary_zero_game: BoundaryZeroGame,
) -> HGroupAdvanceResult:
    """Record an accepted action before selecting the active generation.

    The completed pre-reset lane remains observable even when authority asks
    the wrapper to activate a freshly initialized generation.

    Args:
        replay: Canonical physical replay owner.
        lane: Lane whose pre-action boundary governed policy choice.
        selected_action_id: Accepted authority-legal Canonical Action ID.
        reset_requested: Whether authority terminal handling requests reset.
        reset_generation_id: Nonzero identity for a replacement generation.
        reset_boundary_zero_game: Authority-normalized replacement layout.

    Returns:
        Both the completed lane and the lane active after optional reset.
    """

    completed_lane = advance_h_group_lane(
        replay,
        lane,
        selected_action_id=selected_action_id,
    )

    def initialize_reset_lane(_: None) -> HGroupLaneState:
        """Initialize replacement replay only on the authority reset branch."""

        return initialize_h_group_lane(
            replay,
            generation_id=reset_generation_id,
            boundary_zero_game=reset_boundary_zero_game,
        )

    # Eager nonterminal steps carry the current, non-Boundary-zero authority
    # layout in the unused reset argument, so they must not initialize it.
    # Traced execution retains one fixed-shape conditional for compiled rollout.
    if isinstance(reset_requested, jax.core.Tracer):
        active_lane = jax.lax.cond(
            reset_requested,
            initialize_reset_lane,
            lambda _: completed_lane,
            operand=None,
        )
    elif bool(reset_requested):
        active_lane = initialize_reset_lane(None)
    else:
        active_lane = completed_lane
    return HGroupAdvanceResult(
        active_lane=jax.lax.stop_gradient(active_lane),
        completed_lane=jax.lax.stop_gradient(completed_lane),
        generation_was_reset=reset_requested,
    )


def admit_h_group_repair(
    replay: ArchiveReplay,
    lane: HGroupLaneState,
    repair: GroundedRepair,
) -> HGroupLaneState:
    """Admit one applicable Grounded Repair into the lane-owned archive."""

    archive = jax.lax.stop_gradient(replay.admit_grounded_repair(lane.archive, repair))
    return lane.replace(archive=archive)
