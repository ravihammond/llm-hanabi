# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Use the shared HSM while stepping a batch of training games.

Create HGroupRuntime.from_environment from the standard Hanabi game engine.
Initialize its HSM state after reset, call step_selected after each real
game transition, and place the resulting feedback on the player who acted.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from flax import struct
import jax
import jax.numpy as jnp

from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import semantic_model


@struct.dataclass
class HGroupTrainingState:
    """Keep the training wrapper's game state with its matching HSM state.

    Keep the logged environment state and HSM state for the same batch
    together. This Flax record is immutable and can be passed through JAX
    calculations; use replace to build a new record with updated fields.

    Attributes:
        env_state: Logged environment state owned by the training wrapper.
        hsm_state: Batched fixed-size convention state for those games.
    """

    env_state: Any
    hsm_state: hsm_types.HSMState


@dataclasses.dataclass(frozen=True)
class HGroupRuntime:
    """Provide the HSM settings and calls used by training.

    Build this frozen wrapper with from_environment to check the player,
    hand, and action counts. The wrapper keeps those settings; callers pass
    in the game and HSM states and keep the updated states returned by its
    methods.

    Attributes:
        hsm: The shared HSM configured for this player count.
        labels: Names used to label the convention family in training
            metrics.
    """

    hsm: semantic_model.HSM
    labels: tuple[str, ...] = ("HSM",)

    @classmethod
    def from_environment(cls, environment: Any) -> HGroupRuntime:
        """Build a training HSM with the game engine's layout.

        Read the number of players and create the matching standard game
        layout. Check that the engine's hand size and action count agree,
        then return this runtime class with an HSM built for that layout.

        Args:
            environment: Standard JAXMARL Hanabi environment with
                num_agents, hand_size, and num_moves attributes.

        Returns:
            A runtime using the environment's player, hand, and action
            counts.

        Raises:
            ValueError: Those counts do not match a supported standard game.
        """

        # Read the number of players and create the matching standard game layout.
        topology = game_topology.Topology.standard(int(environment.num_agents))
        if int(environment.hand_size) != topology.hand_size:
            raise ValueError(
                "Hanabi hand size does not match standard topology"
            )
        if int(environment.num_moves) != topology.action_count:
            raise ValueError(
                "Hanabi action count does not match standard topology"
            )
        return cls(semantic_model.HSM(topology))

    @property
    def topology(self) -> game_topology.Topology:
        """Read the player, hand, and action layout used by this HSM.

        Return the layout stored on the wrapped HSM. Training code uses
        these fixed counts when building its game batches and player or
        action arrays.

        Returns:
            The Topology object stored on this runtime's HSM.
        """

        # Return the layout stored on the wrapped HSM.
        return self.hsm.topology

    def initialize(self, authority_state: Any) -> hsm_types.HSMState:
        """Create HSM state for newly reset training games.

        Pass the batched reset state to the shared HSM initializer. Return
        its new convention state for the same games, with Early Game active,
        so the caller can keep it for the next real action.

        Args:
            authority_state: JAXMARL reset state for this player count, with
                a leading game dimension on each array.

        Returns:
            New HSMState for the same games, with Early Game active.
        """

        # Pass the batched reset state to the shared HSM initializer.
        return self.hsm.initialize(authority_state)

    def step_selected(
        self,
        state: hsm_types.HSMState,
        authority_before: Any,
        authority_after: Any,
        selected_action_ids: jax.Array,
        selected_legal: jax.Array,
        reset_mask: jax.Array,
    ) -> hsm_types.HSMUpdate:
        """Check the real selected actions and update the HSM state.

        Pass the current HSM state, before and after game states, selected
        actions, legality, and reset flags to the shared HSM. Return its new
        state and feedback for each game; selected resets take priority over
        an ordinary action update.

        Args:
            state: Current HSM state for the game batch.
            authority_before: Batched game-engine state before the real
                actions.
            authority_after: Batched state after the actions, or a fresh
                reset state for games selected by reset_mask.
            selected_action_ids: One action ID per game, shaped [batch].
            selected_legal: Boolean [batch] flags from the game's legality
                checks.
            reset_mask: Boolean [batch] flags selecting resets instead of
                ordinary action updates.

        Returns:
            HSMUpdate with the new state and per-game Follow, Violation, and
            overflow flags. The input states are not changed.
        """

        # Pass the current HSM state, before and after game states, selected actions,
        # legality, and reset flags to the shared HSM.
        return self.hsm.step_selected(
            state,
            authority_before,
            authority_after,
            selected_action_ids,
            selected_legal,
            reset_mask,
        )

    def project_acting_metrics(
        self, update: hsm_types.HSMUpdate, acting_roster_player: jax.Array
    ) -> dict[str, jax.Array]:
        """Put HSM feedback on the roster player who acted.

        Compare each roster player number with the actor for that game.
        Multiply the Follow, Violation, and overflow values by that mask,
        leaving other players at zero, and stop gradients through all
        returned feedback arrays.

        Args:
            update: Selected HSM update with Boolean flags shaped [batch].
            acting_roster_player: Acting roster player numbers shaped
                [batch]. These are roster numbers, not physical seat
                numbers.

        Returns:
            A dictionary of [batch, players] arrays: Boolean
            is_acting_player and float32 hsm_follow, hsm_violation, and
            hsm_capacity_overflow. Other players' entries are zero;
            gradients through every array are stopped.
        """

        # Compare each roster player number with the actor for that game.
        players = jnp.arange(self.topology.num_players, dtype=jnp.int32)
        acting = players[None, :] == acting_roster_player[:, None]
        mask = acting.astype(jnp.float32)
        return jax.lax.stop_gradient(
            {
                "is_acting_player": acting,
                "hsm_follow": mask
                * update.follows[:, None].astype(jnp.float32),
                "hsm_violation": mask
                * update.violations[:, None].astype(jnp.float32),
                "hsm_capacity_overflow": mask
                * update.capacity_overflow[:, None].astype(jnp.float32),
            }
        )
