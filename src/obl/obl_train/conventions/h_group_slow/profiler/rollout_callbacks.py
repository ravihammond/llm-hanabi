"""Control-gate and time one concurrent selected-action evaluation."""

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
    """Control one batched selected-action projection between ordered callbacks.

    Args:
        turn: Scalar zero-based Timed Turn index passed to both host callbacks.
        lane: Fixed-width HSM lane pytree whose leaves have leading batch shape
            ``[num_lanes, ...]``.
        action: Selected Canonical Action IDs with shape ``[num_lanes]``.
        active: Boolean execution mask with shape ``[num_lanes]``. At least one
            lane must be active when the compiled branch invokes this function.
        classify: Static HSM-on or instrumentation-floor projection. It consumes
            the batched lane, actions, and active mask inside the permitted
            conditional branch, and returns
            Follow and Violation arrays with shape ``[num_lanes]``.
        collector: Worker-local timing owner whose start and stop callbacks run
            on the host exactly once for this concurrent Timed Turn.

    Returns:
        The stop-callback-returned action array and Follow/Violation result. All
        three arrays have shape ``[num_lanes]`` and gate the downstream
        transition and result carry.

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
    scalar_bool_shape = jax.ShapeDtypeStruct((), jnp.bool_)
    started = io_callback(
        collector.start_callback,
        scalar_bool_shape,
        turn,
        active,
        ordered=True,
    )
    failure = jnp.zeros_like(active)

    def classify_then_stop(operands):
        selected_lane, selected_action, selected_active, _failure = operands
        classification = classify(selected_lane, selected_action, selected_active)
        return io_callback(
            collector.stop_callback,
            (action_shape, bool_shape, bool_shape),
            turn,
            selected_action,
            classification.follows,
            classification.violates,
            ordered=True,
        )

    def unstarted_failure_values(operands):
        _lane, selected_action, _active, failed = operands
        return selected_action, failed, failed

    stopped_action, follows, violates = jax.lax.cond(
        started,
        classify_then_stop,
        unstarted_failure_values,
        (lane, action, active, failure),
    )
    return stopped_action, FollowViolation(follows=follows, violates=violates)
