"""Shared private records for modular OBL training."""

from __future__ import annotations

from typing import Any, Callable, NamedTuple


class RunOutputs(NamedTuple):
    """Settings and names shared by policy evaluation and inference exports."""

    config: Any
    run_name: str
    wandb_run_name: str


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
    wandb_run_name: str


class CollectedTrajectory(NamedTuple):
    """One on-policy rollout and the boundary facts needed for targets."""

    runner_state: Any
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
    env_reward: Any
