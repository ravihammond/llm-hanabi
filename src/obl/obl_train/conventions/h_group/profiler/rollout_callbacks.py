"""Bracket one concurrent selected-action evaluation with ordered callbacks."""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
from jax.experimental import io_callback

from ..projections.selected import FollowViolation
from ..replay import HGroupLaneState
from .timing_collector import TimedTurnCollector

Classification = Callable[[HGroupLaneState, jnp.ndarray, jnp.ndarray], FollowViolation]


def bracket_selected_action(
    turn: jnp.ndarray,
    lane: HGroupLaneState,
    action: jnp.ndarray,
    active: jnp.ndarray,
    *,
    classify: Classification,
    collector: TimedTurnCollector,
) -> tuple[jnp.ndarray, FollowViolation]:
    """Bracket one batched selected-action projection with ordered callbacks.

    Args:
        turn: Scalar zero-based Timed Turn index passed to both host callbacks.
        lane: Fixed-width HSM lane pytree whose leaves have leading batch shape
            ``[num_lanes, ...]``.
        action: Selected Canonical Action IDs with shape ``[num_lanes]``.
        active: Boolean execution mask with shape ``[num_lanes]``. At least one
            lane must be active when the compiled branch invokes this function.
        classify: Static HSM-on or instrumentation-floor projection. It consumes
            the batched lane, callback-returned actions, and active mask, and
            returns Follow and Violation arrays with shape ``[num_lanes]``.
        collector: Worker-local timing owner whose start and stop callbacks run
            on the host exactly once for this concurrent Timed Turn.

    Returns:
        The stop-callback-returned action array and Follow/Violation result. All
        three arrays have shape ``[num_lanes]`` and preserve value ancestry from
        start through classification and stop for the downstream transition.

    Raises:
        Exception: Propagates callback protocol failures and JAX callback,
            tracing, shape, or dtype failures when the dispatched computation is
            synchronized.

    Notes:
        The callbacks are ordered JAX effects, but this function does not itself
        synchronize them. The rollout owner must make the complete result tree
        ready and execute ``jax.effects_barrier()`` before reading the collector.
    """

    action_shape = jax.ShapeDtypeStruct(action.shape, action.dtype)
    bool_shape = jax.ShapeDtypeStruct(active.shape, jnp.bool_)
    started_action = io_callback(
        collector.start_callback,
        action_shape,
        turn,
        action,
        active,
        ordered=True,
    )
    classification = classify(lane, started_action, active)
    stopped_action, follows, violates = io_callback(
        collector.stop_callback,
        (action_shape, bool_shape, bool_shape),
        turn,
        started_action,
        classification.follows,
        classification.violates,
        ordered=True,
    )
    return stopped_action, FollowViolation(follows=follows, violates=violates)
