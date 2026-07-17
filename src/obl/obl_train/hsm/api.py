"""Single public operation boundary for production HSM implementations."""

from __future__ import annotations

from typing import Protocol, TypeVar

import jax.numpy as jnp

from .config import SemanticProfile
from .contract import (
    BoundaryZeroGame,
    CanonicalTransition,
    GroundedRepair,
    HSMEvaluationRequest,
    HSMResult,
)

ArchiveState = TypeVar("ArchiveState")


class HSMImplementation(Protocol[ArchiveState]):
    """Backend contract implemented by the production replay-and-solve module."""

    def initialize_archive(
        self,
        generation_id: jnp.ndarray,
        boundary_zero_game: BoundaryZeroGame,
    ) -> ArchiveState:
        """Initialize Boundary 0 for one Archive Generation."""

    def record_transition(
        self,
        archive: ArchiveState,
        transition: CanonicalTransition,
    ) -> ArchiveState:
        """Record one accepted action and advance one Replay Boundary."""

    def admit_grounded_repair(
        self,
        archive: ArchiveState,
        repair: GroundedRepair,
    ) -> ArchiveState:
        """Admit one authority-validated Grounded Repair."""

    def evaluate_hsm(
        self,
        archive: ArchiveState,
        request: HSMEvaluationRequest,
    ) -> HSMResult:
        """Return the complete observer-relative exact HSM Result."""


def initialize_archive(
    implementation: HSMImplementation[ArchiveState],
    *,
    generation_id: jnp.ndarray,
    boundary_zero_game: BoundaryZeroGame,
) -> ArchiveState:
    """Initialize an Archive Generation through the public HSM boundary."""

    return implementation.initialize_archive(generation_id, boundary_zero_game)


def record_transition(
    implementation: HSMImplementation[ArchiveState],
    archive: ArchiveState,
    transition: CanonicalTransition,
) -> ArchiveState:
    """Record one accepted Canonical Transition through the public boundary."""

    return implementation.record_transition(archive, transition)


def admit_grounded_repair(
    implementation: HSMImplementation[ArchiveState],
    archive: ArchiveState,
    repair: GroundedRepair,
) -> ArchiveState:
    """Admit one Grounded Repair through the public HSM boundary."""

    return implementation.admit_grounded_repair(archive, repair)


def evaluate_hsm(
    implementation: HSMImplementation[ArchiveState],
    archive: ArchiveState,
    *,
    target_boundary: jnp.ndarray,
    evidence_boundary: jnp.ndarray,
    perspective_player: jnp.ndarray,
    action_count: jnp.ndarray,
    noop_action_id: jnp.ndarray,
    legal_action_mask: jnp.ndarray,
    semantic_profile: SemanticProfile,
) -> HSMResult:
    """Evaluate one archive coordinate through the unified semantic operation.

    Args:
        implementation: Production replay-and-solve implementation.
        archive: One implementation-owned HSM Archive State.
        target_boundary: Replay Boundary whose action meaning is interpreted.
        evidence_boundary: Equal or later boundary supplying grounded evidence.
        perspective_player: Observer whose projection is interpreted.
        action_count: Number of real action slots for the selected topology.
        noop_action_id: Canonical NOOP slot, which is never classified.
        legal_action_mask: Sole physical-action legality projection.
        semantic_profile: Stable Level-1 semantic identity and MCVP option.

    Returns:
        The sole complete HSM Result shared by every workflow.
    """

    request = HSMEvaluationRequest(
        target_boundary=target_boundary,
        evidence_boundary=evidence_boundary,
        perspective_player=perspective_player,
        action_count=action_count,
        noop_action_id=noop_action_id,
        legal_action_mask=legal_action_mask,
        semantic_profile=semantic_profile,
    )
    return implementation.evaluate_hsm(archive, request)
