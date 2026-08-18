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
    """Return callback-ordered values whose ancestry reaches the transition."""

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
