"""Canonical chronology-to-observer-semantics boundary.

``CanonicalReplay`` is the durable interface used by runtime composition.  It
owns the order in which authority normalization, accepted-transition replay,
generation replacement, Grounded Repair admission, generation-scoped
inspection, and observer-relative preparation occur.  The fixed-shape reducers
behind it are implementation details of this package.

The owner preserves four invariants: one Archive Generation ID scopes every
boundary and repair; accepted transitions append exactly one boundary; reset
records the terminal transition before replacing the active generation; and
semantic preparation sees only Observer-Legal Evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from flax import struct

from .archive import ArchiveReplay
from .normalization import (
    JAXMARLHSMAdapter,
    boundary_zero_from_jaxmarl_state,
    canonical_transition_from_action_id,
)
from .limits import MAX_ACTIONS
from .preparation import PreparedReplayBoundary, prepare_observer_boundary
from .projection import HSMEvaluationRequest
from .state import (
    BoundaryZeroGame,
    CardZone,
    GroundedRepair,
    HSMArchiveState,
    ReplayBoundaryRef,
    ReplayBoundaryState,
    generation_id_from_game_seed_key,
)


@struct.dataclass
class HGroupLaneState:
    """Immutable HSM Archive State for exactly one environment lane.

    Attributes:
        archive: Current generation-scoped archive value for this lane.
    """

    archive: HSMArchiveState


@struct.dataclass
class HGroupAdvanceResult:
    """Completed transition retained beside the post-reset active lane.

    Attributes:
        active_lane: Lane used by the next selected-training action.
        completed_lane: Lane after the accepted action and before any reset.
        generation_was_reset: Scalar Boolean reset sentinel.
    """

    active_lane: HGroupLaneState
    completed_lane: HGroupLaneState
    generation_was_reset: jnp.ndarray


@dataclass(frozen=True)
class StableCardLocation:
    """Durable read-only location of one born Stable Card.

    Attributes:
        card_id: Archive-Generation-local Stable Card ID.
        zone: One of ``hand``, ``discard``, or ``firework``.
        player: Owning Seat ID while the card is in a hand, otherwise ``None``.
        slot: HSM Hand Slot while the card is in a hand, otherwise ``None``.
    """

    card_id: int
    zone: str
    player: int | None
    slot: int | None


class CanonicalReplay:
    """Deep owner of canonical replay and observer-boundary choreography.

    The object is stateless with respect to game lanes.  Every mutating method
    returns a new immutable archive or lane, so one owner may safely serve
    interleaved eager, ``jit``, ``vmap``, and ``scan`` executions.
    """

    def __init__(self) -> None:
        """Create one stateless replay owner and its private reducer."""

        self._archive = ArchiveReplay()
        self._authority = JAXMARLHSMAdapter(self._archive)

    def initialize(
        self,
        *,
        generation_id: jnp.ndarray,
        boundary_zero_game: BoundaryZeroGame,
    ) -> HGroupLaneState:
        """Initialize one Archive Generation at Replay Boundary zero."""

        archive = self._archive.initialize_archive(generation_id, boundary_zero_game)
        return HGroupLaneState(archive=jax.lax.stop_gradient(archive))

    def initialize_from_authority(
        self,
        *,
        generation_id: jnp.ndarray,
        authority_state: Any,
    ) -> HGroupLaneState:
        """Normalize one supported JAXMARL reset state and initialize replay."""

        return self.initialize(
            generation_id=generation_id,
            boundary_zero_game=boundary_zero_from_jaxmarl_state(authority_state),
        )

    def advance(
        self,
        lane: HGroupLaneState,
        *,
        selected_action_id: jnp.ndarray,
    ) -> HGroupLaneState:
        """Normalize and append one accepted authority-legal action."""

        archive = self.record_action(lane.archive, action_id=selected_action_id)
        return jax.lax.stop_gradient(lane.replace(archive=archive))

    def record_action(
        self,
        archive: HSMArchiveState,
        *,
        action_id: jnp.ndarray,
    ) -> HSMArchiveState:
        """Normalize and append one accepted action to an archive value."""

        transition = canonical_transition_from_action_id(archive, action_id)
        return self._archive.record_transition(archive, transition)

    def advance_with_reset(
        self,
        lane: HGroupLaneState,
        *,
        selected_action_id: jnp.ndarray,
        reset_requested: jnp.ndarray,
        reset_generation_id: jnp.ndarray,
        reset_authority_state: Any,
    ) -> HGroupAdvanceResult:
        """Append the accepted action before optional generation replacement."""

        completed_lane = self.advance(lane, selected_action_id=selected_action_id)

        def initialize_reset_lane(_: None) -> HGroupLaneState:
            """Normalize and initialize replacement state on the reset branch."""

            return self.initialize_from_authority(
                generation_id=reset_generation_id,
                authority_state=reset_authority_state,
            )

        if isinstance(reset_requested, jax.core.Tracer):
            active_lane = jax.lax.cond(
                reset_requested,
                initialize_reset_lane,
                lambda _: completed_lane,
                operand=None,
            )
        elif bool(reset_requested):
            active_lane = initialize_reset_lane(None)
        else:
            active_lane = completed_lane
        return HGroupAdvanceResult(
            active_lane=jax.lax.stop_gradient(active_lane),
            completed_lane=jax.lax.stop_gradient(completed_lane),
            generation_was_reset=reset_requested,
        )

    def admit_grounded_repair(
        self,
        archive: HSMArchiveState,
        repair: GroundedRepair,
    ) -> HSMArchiveState:
        """Validate and monotonically admit one Grounded Repair."""

        return self._archive.admit_grounded_repair(archive, repair)

    def boundary(
        self,
        archive: HSMArchiveState,
        reference: ReplayBoundaryRef,
    ) -> ReplayBoundaryState:
        """Resolve an exact generation-scoped Replay Boundary."""

        return self._archive.replay_boundary(archive, reference)

    def prepare(
        self,
        archive: HSMArchiveState,
        request: HSMEvaluationRequest,
    ) -> PreparedReplayBoundary:
        """Produce the sole observer-relative semantic boundary."""

        return prepare_observer_boundary(archive, request)

    def selected_evaluation_request(
        self,
        archive: HSMArchiveState,
        *,
        boundary: jnp.ndarray,
        perspective_player: jnp.ndarray,
        selected_action_id: jnp.ndarray,
        mcvp_enabled: bool,
    ) -> HSMEvaluationRequest:
        """Build width-one selected-training coordinates from replay topology."""

        legal = (
            jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
            .at[selected_action_id.astype(jnp.int32)]
            .set(True)
        )
        return self._evaluation_request(
            archive,
            target_boundary=boundary,
            evidence_boundary=boundary,
            perspective_player=perspective_player,
            legal_action_mask=legal,
            mcvp_enabled=mcvp_enabled,
        )

    def profile_evaluation_request(
        self,
        archive: HSMArchiveState,
        *,
        boundary: jnp.ndarray,
        perspective_player: jnp.ndarray,
        legal_action_mask: jnp.ndarray,
    ) -> HSMEvaluationRequest:
        """Build profiler catalogue coordinates from replay topology."""

        return self._evaluation_request(
            archive,
            target_boundary=boundary,
            evidence_boundary=boundary,
            perspective_player=perspective_player,
            legal_action_mask=legal_action_mask,
            mcvp_enabled=False,
        )

    @staticmethod
    def _evaluation_request(
        archive: HSMArchiveState,
        *,
        target_boundary: jnp.ndarray,
        evidence_boundary: jnp.ndarray,
        perspective_player: jnp.ndarray,
        legal_action_mask: jnp.ndarray,
        mcvp_enabled: bool,
    ) -> HSMEvaluationRequest:
        """Derive fixed action geometry from trusted archive topology."""

        hand_size = archive.hand_size.astype(jnp.int8)
        num_players = archive.num_players.astype(jnp.int8)
        action_count = 2 * hand_size + 10 * (num_players - 1) + 1
        return HSMEvaluationRequest(
            target_boundary=target_boundary,
            evidence_boundary=evidence_boundary,
            perspective_player=perspective_player,
            action_count=action_count.astype(jnp.int8),
            noop_action_id=(action_count - 1).astype(jnp.int8),
            legal_action_mask=legal_action_mask,
            mcvp_enabled=mcvp_enabled,
        )

    def grounded_identity_domain(
        self,
        archive: HSMArchiveState,
        reference: ReplayBoundaryRef,
        *,
        card_id: int,
    ) -> int:
        """Inspect accumulated Grounded Facts for one born Stable Card."""

        return int(
            self._archive.grounded_identity_domain(archive, reference, card_id=card_id)
        )

    def observer_identity_domain(
        self,
        archive: HSMArchiveState,
        request: HSMEvaluationRequest,
        *,
        card_id: int,
    ) -> int:
        """Inspect one prepared observer-legal Candidate Identity Mask."""

        prepared = self.prepare(archive, request)
        if card_id < 0 or card_id >= prepared.replay.card_identity_mask.shape[0]:
            raise ValueError("Stable Card ID is outside replay capacity")
        return int(prepared.replay.card_identity_mask[card_id])

    def hand(
        self,
        archive: HSMArchiveState,
        reference: ReplayBoundaryRef,
        *,
        player: int,
    ) -> tuple[int, ...]:
        """Inspect live Stable Card IDs in canonical HSM Hand Slot order."""

        boundary = self.boundary(archive, reference)
        if player < 0 or player >= int(archive.num_players):
            raise ValueError("player is outside the archive topology")
        return tuple(
            int(card_id) for card_id in boundary.hand_card_ids[player] if card_id >= 0
        )

    def card_location(
        self,
        archive: HSMArchiveState,
        reference: ReplayBoundaryRef,
        *,
        card_id: int,
    ) -> StableCardLocation:
        """Inspect the durable physical location of one born Stable Card."""

        boundary = self.boundary(archive, reference)
        if (
            card_id < 0
            or card_id >= boundary.card_valid.shape[0]
            or not bool(boundary.card_valid[card_id])
        ):
            raise ValueError("Stable Card does not exist at the Replay Boundary")
        zone = CardZone(int(boundary.card_zone[card_id]))
        return StableCardLocation(
            card_id=card_id,
            zone={
                CardZone.HAND: "hand",
                CardZone.DISCARD: "discard",
                CardZone.FIREWORK: "firework",
            }[zone],
            player=(
                int(boundary.card_owner_seat[card_id])
                if zone is CardZone.HAND
                else None
            ),
            slot=(int(boundary.card_slot[card_id]) if zone is CardZone.HAND else None),
        )

    def accepted_action_ids(self, archive: HSMArchiveState) -> tuple[int, ...]:
        """Inspect the accepted Canonical Action ID chronology."""

        count = int(archive.transition_count)
        return tuple(
            int(action_id) for action_id in archive.transition_action_id[:count]
        )

    def record_authority_action(
        self,
        archive: HSMArchiveState,
        action_id: jnp.ndarray,
    ) -> HSMArchiveState:
        """Append one profiler preset action through canonical normalization."""

        return self._authority.record_action_archive(archive, action_id)

    def project_legal_actions(
        self,
        archive: HSMArchiveState,
        authority_legal_mask: jnp.ndarray,
    ) -> jnp.ndarray:
        """Normalize an authority legal-action mask to canonical capacity."""

        return self._authority.project_legal_actions_archive(
            archive, authority_legal_mask
        )

    @staticmethod
    def generation_id(game_seed_key: jnp.ndarray) -> jnp.ndarray:
        """Derive the nonzero Archive Generation ID for an authority reset."""

        return generation_id_from_game_seed_key(game_seed_key)


__all__ = [
    "BoundaryZeroGame",
    "CanonicalReplay",
    "GroundedRepair",
    "HGroupAdvanceResult",
    "HGroupLaneState",
    "HSMArchiveState",
    "HSMEvaluationRequest",
    "ReplayBoundaryRef",
    "StableCardLocation",
]
