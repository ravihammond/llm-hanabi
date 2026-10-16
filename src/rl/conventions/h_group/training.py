# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Connect the shared tracker to real batched training transitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from flax import struct
import jax
import jax.numpy as jnp

from . import game_topology, hsm_types, semantic_model


@struct.dataclass
class HGroupTrainingState:
    """Keep the logged environment and convention state on matching game lanes.

    Attributes:
        env_state: Logged environment state owned by the training wrapper.
        hsm_state: Immutable tracker state for the same batch of games.
    """

    env_state: Any
    hsm_state: hsm_types.HSMState


@dataclass(frozen=True)
class HGroupRuntime:
    """Delegate training updates to the shared state machine.

    Attributes:
        hsm: State machine configured for the environment's standard geometry.
        labels: Convention family names used by the existing training metrics.
    """

    hsm: semantic_model.HSM
    labels: tuple[str, ...] = ("HSM",)

    @classmethod
    def from_environment(cls, environment: Any) -> HGroupRuntime:
        """Build a tracker after checking the authority's standard dimensions.

        Args:
            environment: Hanabi environment exposing player, hand and move counts.

        Returns:
            Runtime whose state machine matches that authority's geometry.

        Raises:
            ValueError: The player, hand or action counts are not standard.
        """
        # Validate physical geometry once, before these dimensions become static
        # compilation settings shared by every independent training game.
        topology = game_topology.Topology.standard(int(environment.num_agents))
        if int(environment.hand_size) != topology.hand_size:
            raise ValueError("Hanabi hand size does not match standard topology")
        if int(environment.num_moves) != topology.action_count:
            raise ValueError("Hanabi action count does not match standard topology")
        return cls(semantic_model.HSM(topology))

    @property
    def topology(self) -> game_topology.Topology:
        """Return the fixed geometry shared by the authority and state machine.

        Returns:
            The wrapped state machine's standard player and action dimensions.
        """
        # Keep one geometry owner instead of duplicating settings in the adapter.
        return self.hsm.topology

    def initialize(self, authority_state: Any) -> hsm_types.HSMState:
        """Prepare observer knowledge for freshly reset training games.

        Args:
            authority_state: Reset authority arrays with a leading game axis.

        Returns:
            Immutable tracker state for those same game lanes.
        """
        # The authority remains the only physical world; the tracker receives
        # its public ledger and prepares each observer's concealed-hand facts.
        return self.hsm.initialize(authority_state)

    def step_selected(
        self, state: hsm_types.HSMState, authority_before: Any, authority_after: Any,
        selected_action_ids: jax.Array, selected_legal: jax.Array,
        reset_mask: jax.Array,
    ) -> hsm_types.HSMUpdate:
        """Advance the real selected actions and preserve their original verdicts.

        Args:
            state: Current immutable tracker state for the batch.
            authority_before: Matching authority before each selected action.
            authority_after: Actual after-states, or fresh authority on reset lanes.
            selected_action_ids: One canonical selected action ID per game [B].
            selected_legal: Authority legality for those actual actions [B].
            reset_mask: Games whose after-state starts a new game [B].

        Returns:
            HSMUpdate with fresh state and original selected feedback [B].
        """
        # Reset precedence, public reveals and evidence lifetime all belong to
        # the shared transition. This adapter adds no second interpretation.
        return self.hsm.step_selected(state, authority_before, authority_after,
                                       selected_action_ids, selected_legal, reset_mask)

    def project_acting_metrics(
        self, update: hsm_types.HSMUpdate, acting_roster_player: jax.Array,
    ) -> dict[str, jax.Array]:
        """Place selected feedback only on the roster player who actually acted.

        Args:
            update: Original selected HSMUpdate with Boolean feedback [B].
            acting_roster_player: Acting roster indices [B], not physical seats.

        Returns:
            Stopped-gradient [B, P] arrays: Boolean is_acting_player and float32
            hsm_follow, hsm_violation, hsm_unresolved and hsm_capacity_overflow.
        """
        # The training policy is indexed by roster. Seat shuffling must not send
        # one player's convention feedback to a different policy row.
        players = jnp.arange(self.topology.num_players, dtype=jnp.int32)
        acting = players[None] == acting_roster_player[:, None]
        weight = acting.astype(jnp.float32)
        feedback = {
            "hsm_follow": update.follows,
            "hsm_violation": update.violations,
            "hsm_unresolved": update.unresolved,
            "hsm_capacity_overflow": update.capacity_overflow,
        }
        metrics = {name: weight * value[:, None].astype(jnp.float32)
                   for name, value in feedback.items()}
        # Operational incompleteness stays separate from an established
        # violation, and none of these environment-derived signals has a gradient.
        return jax.lax.stop_gradient({"is_acting_player": acting, **metrics})
