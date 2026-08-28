"""Batch-native selected-action training integration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from flax import struct

from .machine import HSM
from .topology import Topology
from .types import HSMState, HSMUpdate


@struct.dataclass
class HGroupTrainingState:
    """Logged environment state paired with one batched forward HSM state."""

    env_state: Any
    hsm_state: HSMState


@dataclass(frozen=True)
class HGroupRuntime:
    """Statically configured batch-native HSM training owner."""

    hsm: HSM
    labels: tuple[str, ...] = ("HSM",)

    @classmethod
    def from_environment(cls, environment: Any) -> HGroupRuntime:
        """Configure the HSM from a raw standard-Hanabi environment."""

        topology = Topology.standard(int(environment.num_agents))
        if int(environment.hand_size) != topology.hand_size:
            raise ValueError("Hanabi hand size does not match standard topology")
        if int(environment.num_moves) != topology.action_count:
            raise ValueError("Hanabi action count does not match standard topology")
        return cls(HSM(topology))

    @property
    def topology(self) -> Topology:
        """Return the statically compiled environment topology."""

        return self.hsm.topology

    def initialize(self, authority_state: Any) -> HSMState:
        """Initialize one batched HSM state from reset authority buffers."""

        return self.hsm.initialize(authority_state)

    def step_selected(
        self,
        state: HSMState,
        authority_before: Any,
        authority_after: Any,
        selected_action_ids: jax.Array,
        selected_legal: jax.Array,
        reset_mask: jax.Array,
    ) -> HSMUpdate:
        """Run one selected-action HSM call for the complete game batch."""

        return self.hsm.step_selected(
            state,
            authority_before,
            authority_after,
            selected_action_ids,
            selected_legal,
            reset_mask,
        )

    def project_acting_metrics(
        self, update: HSMUpdate, acting_roster_player: jax.Array
    ) -> dict[str, jax.Array]:
        """Project selected outputs onto the acting roster-player axis."""

        players = jnp.arange(self.topology.num_players, dtype=jnp.int32)
        acting = players[None, :] == acting_roster_player[:, None]
        mask = acting.astype(jnp.float32)
        return jax.lax.stop_gradient(
            {
                "is_acting_player": acting,
                "hsm_follow": mask * update.follows[:, None].astype(jnp.float32),
                "hsm_violation": mask
                * update.violations[:, None].astype(jnp.float32),
                "hsm_capacity_overflow": mask
                * update.capacity_overflow[:, None].astype(jnp.float32),
            }
        )
