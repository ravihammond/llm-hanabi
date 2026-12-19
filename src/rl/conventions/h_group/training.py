# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Connect the shared tracker to real batched training transitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from flax import struct
import jax
import jax.numpy as jnp

from . import game_topology, hsm_types, jobs, preview_history, semantic_model
from . import storage
from .turn_carry import Carry


@struct.dataclass
class HGroupTrainingState:
    """Keep the logged environment and convention state on matching game lanes.

    Attributes:
        env_state: Logged environment state owned by the training wrapper.
        hsm_state: Immutable tracker state for the same batch of games.
        history: Optional donor inputs for the next shared training preview.
    """

    env_state: Any
    hsm_state: hsm_types.HSMState
    history: preview_history.PreviewHistory | None = None

    @classmethod
    def initialize(cls, runtime, authority):
        """Deal the tracker and its optional training workspace together.

        Args:
            runtime: Configured tracker or a compatible training adapter.
            authority: Newly dealt games in their original batch order.

        Returns:
            A training state with no donor evidence from an earlier game.
        """
        # Only the shared GPU queue consumes previous donor inputs. Keep the
        # usual two-argument adapter contract for other runtime implementations.
        tracker = runtime.initialize(authority)
        history = None
        if isinstance(runtime, HGroupRuntime) and isinstance(tracker, hsm_types.HSMState):
            batch, players, hand = tracker.hand_card_ids.shape
            if jobs._parallel_queue(batch):
                # Save the real boundary once. Only a changed response or
                # a missing donor requires another deduction before a clue.
                history = preview_history.empty(batch, players, hand)
                # Only standard games obey the bound on the private clue ledger.
                if players == 5 and authority.info_tokens.shape[-1] <= 8:
                    from . import index_kernel, record_geometry

                    # Pair the initial committed bank with its own empty index.
                    tracker = storage.trim(tracker)
                    seats = jnp.broadcast_to(jnp.arange(5), (batch, 5))
                    geometry = record_geometry.prepare(tracker, seats)
                    history = history._replace(indexed=index_kernel.snapshot(geometry))
                    return _PackedTrainingState.deal(authority, tracker, history, runtime.topology)
        return cls(authority, tracker, history)

    def advance(self, runtime, after, actions, legal, resets):
        """Advance the paired training carry and return the public verdict.

        Args:
            runtime: Tracker that prepared this training batch.
            after: Physical games after the real actions and automatic resets.
            actions: One selected action ID per game.
            legal: Whether each selected action is legal.
            resets: Games whose physical authority was newly dealt.

        Returns:
            Updated training carry and the ordinary selected-action update.
        """
        # A public tracker remains sufficient for standalone transitions.
        # Only the training loop owns and replaces the optional history.
        inputs = self.hsm_state, self.env_state, after, actions, legal, resets
        history = self.history
        if history is None:
            update = runtime.step_selected(*inputs)
        else:
            update, history = semantic_model._step_selected(
                *inputs, runtime.topology, history=history)
        return HGroupTrainingState(after, update.next_state, history), update


@struct.dataclass
class _PackedTrainingState:
    """Keep the compact ledger private to five-player GPU training."""

    env_state: Any
    carry: Carry

    topology: object = struct.field(pytree_node=False)

    @classmethod
    def deal(cls, authority, tracker, history, topology):
        """Carry the public history and the index, with no prior decisions."""
        from . import index_kernel

        # The empty bank has no dependency on any previously dealt card.
        games = tracker.hand_card_ids.shape[0]
        delta = index_kernel.Transition(
            history.indexed, jnp.ones((games,), bool), tracker.clues.count,
            jnp.zeros((games, 2), jnp.uint32), jnp.zeros_like(tracker.clues.play_routes.alive))
        previous = (tracker.hand_card_ids, tracker.ready.grounded_masks,
                    jnp.zeros((games,), bool), jnp.zeros((games,), bool))
        boundary = tracker.replace(ready=None, unresolved=None)
        return cls(authority, Carry.pack(boundary, (previous, delta)),
                   topology)

    def read(self, capture, actions=None):
        """Resolve the current evidence only at the boundary that needs it.

        Args:
            capture: Whether to prepare facts shared with a clue response.
            actions: Actual selected actions, or None for complete inspection.

        Returns:
            The prepared tracker and its optional temporary clue evidence.
        """
        from . import knowledge, consumers

        # Input evidence is always the pre-move ledger. Never consult a later
        # draw to judge the selected action, including a terminal one.
        tracker, (previous, index) = self.carry.unpack()
        query = None
        if actions is not None:
            query = consumers.request(tracker, self.env_state, actions)
        result = knowledge.prepare_ready(
            tracker, self.env_state, self.topology, capture=capture, index=index, query=query,
            previous=previous)
        facts, donors = result if capture else (result, None)
        return tracker.replace(ready=facts.ready, unresolved=facts.unresolved), donors

    @property
    @jax.jit
    def hsm_state(self):
        """Return the full public view through the same inference routine."""
        # Inspection needs no prospective donor history.
        return storage.publish(self.read(False)[0])

    def advance(self, runtime, after, actions, legal, resets):
        """Resolve the actual move before exposing the next boundary.

        Args:
            runtime: H-Group adapter for this game's dimensions.
            after: Physical boundary following the move or a fresh deal.
            actions: One selected action per game.
            legal: Authority legality before the move.
            resets: Games starting a new deal.

        Returns:
            The updated training carry and the original public verdict.
        """
        # The selected move and prospective questions share the original calculation.
        state, donors = self.read(True, actions)
        update, changes = semantic_model._step_selected(
            state, self.env_state, after, actions, legal, resets,
            runtime.topology, history=donors, defer=True)
        current = _PackedTrainingState(
            after, Carry.pack(update.next_state, changes), self.topology)
        return current, update.replace(next_state=current.hsm_state)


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
