"""Shared private records for modular OBL training."""

from __future__ import annotations

from typing import Any, Callable, NamedTuple

from rl.metrics.training import TrainingMetrics


class RunnerState(NamedTuple):
    """Learning state, live games and recurrent memory for one policy."""

    actor: Any
    belief: Any
    game: Any
    action: Any
    observations: Any
    done: Any
    actor_hidden: Any
    belief_hidden: Any
    controller: Any
    key: Any


class TrainingContext(NamedTuple):
    """Static dependencies shared by one compiled training run."""

    config: Any
    env: Any
    h_group_runtime: Any | None
    production_step: Callable[..., Any]
    fictitious_step: Callable[..., Any] | None
    actor_critic_params: Any
    belief_model_params: Any
    run_name: str
    metrics: TrainingMetrics
    frozen_policy: Any | None


class CollectedTrajectory(NamedTuple):
    """One on-policy rollout and the boundary facts needed for targets."""

    runner_state: RunnerState
    trajectory: Any
    actor_hidden: Any
    belief_hidden: Any


class TrainingTrajectory(NamedTuple):
    """Trajectory, targets, advantages, and belief diagnostics for updates."""

    trajectory: Any
    targets: Any
    advantages: Any
    cost_advantages: Any | None
    belief_metrics: Any
    controller_state: Any
    constraint_metrics: Any
