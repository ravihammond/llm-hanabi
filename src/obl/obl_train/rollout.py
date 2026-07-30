"""Small array-shape adapters shared by rollout execution."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp


def batchify(
    values_by_agent: dict[str, Any],
    agents: list[str],
    num_actors: int,
) -> jnp.ndarray:
    """Flatten player-major environment values onto the actor axis."""

    player_environment = jnp.stack([values_by_agent[agent] for agent in agents])
    return player_environment.reshape((num_actors, -1))


def unbatchify(
    actor_values: jnp.ndarray,
    agents: list[str],
    num_envs: int,
    num_agents: int,
) -> dict[str, jnp.ndarray]:
    """Restore actor-axis values to a per-agent environment mapping."""

    player_environment = actor_values.reshape((num_agents, num_envs, -1))
    return {agent: player_environment[index] for index, agent in enumerate(agents)}
