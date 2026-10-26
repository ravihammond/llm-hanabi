"""Shared private records for modular OBL training."""

from __future__ import annotations

from typing import Any, Callable, NamedTuple


class TrainingContext(NamedTuple):
    """Static dependencies shared by one compiled training run."""

    config: Any
    env: Any
    h_group_route: bool
    h_group_runtime: Any | None
    verifier: Any
    shaping_mode: str
    production_step: Callable[..., Any]
    actor_critic_params: Any
    belief_model_params: Any
    legacy_convention_names: tuple[str, ...]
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
    cost_advantages: Any
    belief_metrics: Any
    controller_state: Any
    constraint_metrics: Any
    env_reward: Any
    convention_reward: Any
