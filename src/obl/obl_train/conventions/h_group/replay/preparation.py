"""Prepare observer-relative replay inputs for shared H-Group semantics.

``PreparedReplayBoundary`` is the sole action-independent semantic input, and
``prepare_observer_boundary`` constructs it through the private projection.
Preparation uses only Observer-Legal Evidence; archive truth and Physical Truth
Overlay data must remain outside this module's inputs.
"""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from .projection import (
    HSMEvaluationRequest,
    ObserverReplayProjection,
    build_observer_projection,
)
from .copy_evidence import known_duplicate_identity_mask, unreachable_identity_mask
from ..contract import (
    MAX_CARDS,
    MAX_HAND_SIZE,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from .state import HSMArchiveState


@struct.dataclass
class CardinalityRelations:
    """Inclusive copy bounds prepared for exact physical solving.

    Attributes:
        cell_membership: Active symbolic cells participating in each row.
        identity_membership: Physical Card Identities counted by each row.
        minimum_counts: Inclusive minimum matching-cell counts.
        maximum_counts: Inclusive maximum matching-cell counts.
        cell_incidence: Rows whose result can change with each cell domain.
    """

    cell_membership: jnp.ndarray
    identity_membership: jnp.ndarray
    minimum_counts: jnp.ndarray
    maximum_counts: jnp.ndarray
    cell_incidence: jnp.ndarray


@struct.dataclass
class PhysicalDomains:
    """Observer-relative physical feasibility inputs prepared for solving.

    Attributes:
        identity_membership: Candidate Identity Mask membership by hand cell.
        cell_valid: Structural validity for each symbolic hand cell.
        remaining_identity_counts: Observer-possible copies by identity.
        cardinalities: Exact inclusive relations over cells and identities.
        fixed_evidence_feasible: Whether all born cards retain evidence domains.
    """

    identity_membership: jnp.ndarray
    cell_valid: jnp.ndarray
    remaining_identity_counts: jnp.ndarray
    cardinalities: CardinalityRelations
    fixed_evidence_feasible: jnp.ndarray


@struct.dataclass
class PreparedReplayBoundary:
    """Action-independent literal and grounded input for one observer.

    Attributes:
        replay: Privacy-safe public chronology for the requested evidence prefix,
            including the single prepared representation of clue-touch chronology
            and per-recipient positive/negative clue domains.
        active: Whether the first semantic tracer applies to this coordinate.
        actor: Seat acting at the target Replay Boundary.
        hand_size: Number of live HSM Hand Slots in the selected topology.
        hand_card_ids: Stable Card IDs in the actor's current hand.
        literal_gotten: Whether each current hand card has been literally touched.
        playable_identity_membership: Identities immediately playable at the
            target Replay Boundary.
        trash_identity_membership: Identities already played, unreachable
            through a dead suit, or duplicated by two known literally gotten
            copies.
        physical: Canonical Candidate Identity Masks, structural cell validity,
            and exact remaining copy multiplicities for the actor's hand.
    """

    replay: ObserverReplayProjection
    active: jnp.ndarray
    actor: jnp.ndarray
    hand_size: jnp.ndarray
    hand_card_ids: jnp.ndarray
    literal_gotten: jnp.ndarray
    playable_identity_membership: jnp.ndarray
    trash_identity_membership: jnp.ndarray
    physical: PhysicalDomains


def prepare_observer_boundary(
    archive: HSMArchiveState,
    request: HSMEvaluationRequest,
) -> PreparedReplayBoundary:
    """Project and prepare the sole observer-relative semantic boundary.

    Args:
        archive: Authority-neutral physical chronology for one generation.
        request: Observer, target, evidence, and authority-legality coordinate.

    Returns:
        Prepared semantic input containing no hidden scalar identity truth.
    """

    projection = build_observer_projection(archive, request)
    return _prepare_projected_boundary(projection, request)


def remaining_identity_counts(
    domains: jnp.ndarray,
    hand_card_ids: jnp.ndarray,
    hand_valid: jnp.ndarray,
) -> jnp.ndarray:
    """Return copy multiplicities after observer-visible cards are removed.

    Cards in the modeled hand remain part of the available multiplicity even
    when their domains are singletons. Every other singleton domain represents
    an identity the observer can exclude from that hand's remaining copies.

    Args:
        domains: Packed Candidate Identity Masks indexed by Stable Card ID.
        hand_card_ids: Stable Card IDs in the modeled hand.
        hand_valid: Structural validity mask aligned with ``hand_card_ids``.

    Returns:
        Remaining standard-deck multiplicity for every Physical Card Identity.
    """

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis)
    safe_hand_card_ids = jnp.clip(hand_card_ids, 0, MAX_CARDS - 1)
    singleton = (domains != 0) & ((domains & (domains - 1)) == 0)
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int16)
    hand_membership = jnp.any(
        hand_valid[None, :]
        & (
            card_axis[:, None]
            == safe_hand_card_ids.astype(jnp.int16)[None, :]
        ),
        axis=1,
    )
    visible_counts = jnp.sum(
        singleton[:, None]
        & ~hand_membership[:, None]
        & (domains[:, None] == identity_bits[None, :]),
        axis=0,
        dtype=jnp.int8,
    )
    return jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.int8) - visible_counts


def _prepare_projected_boundary(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
) -> PreparedReplayBoundary:
    """Prepare one fixed-shape plan without exposing hidden authority truth.

    The migrated current-action family is active only when the target actor is
    the outer observer and the target boundary is nonterminal. Candidate
    domains and deck multiplicities use only Observer-Legal Evidence from
    ``projection``.

    Args:
        projection: Privacy-safe replay at the request's evidence coordinate.
        request: Target/evidence boundaries and selected observer perspective.

    Returns:
        Action-independent masks, chronology, and actor hand geometry prepared
        once for either retained workflow.
    """

    actor = projection.current_player[request.target_boundary]
    hand_card_ids = projection.hand_card_ids[request.target_boundary, actor]
    hand_valid = hand_card_ids >= 0
    safe_card_ids = jnp.clip(hand_card_ids, 0, MAX_CARDS - 1)
    candidate_masks = jnp.where(
        hand_valid,
        projection.card_identity_mask[safe_card_ids],
        jnp.asarray(0, dtype=jnp.uint32),
    )

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.asarray(1, dtype=jnp.uint32), identity_axis)
    domains = projection.card_identity_mask
    remaining_counts = remaining_identity_counts(
        domains,
        hand_card_ids,
        hand_valid,
    )
    cell_valid = hand_valid & (
        jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8) < projection.hand_size
    )
    playable = (
        projection.fireworks[request.target_boundary, identity_axis // 5]
        == identity_axis % 5
    )
    literal_gotten = (
        projection.literal_gotten_before[request.target_boundary][safe_card_ids]
        & hand_valid
    )
    trash_identity_mask = unreachable_identity_mask(
        projection.fireworks[request.target_boundary],
        projection.discard_counts[request.target_boundary],
    ) | known_duplicate_identity_mask(
        projection,
        request.target_boundary,
        actor,
        candidate_masks,
        projection.card_identity_mask,
        projection.literal_gotten_before[request.target_boundary],
    )
    return PreparedReplayBoundary(
        replay=projection,
        active=(actor == request.perspective_player)
        & ~projection.terminal[request.target_boundary],
        actor=actor,
        hand_size=projection.hand_size,
        hand_card_ids=hand_card_ids,
        literal_gotten=literal_gotten,
        playable_identity_membership=playable,
        trash_identity_membership=(trash_identity_mask & identity_bits) != 0,
        physical=PhysicalDomains(
            identity_membership=(candidate_masks[:, None] & identity_bits) != 0,
            cell_valid=cell_valid,
            remaining_identity_counts=remaining_counts,
            cardinalities=CardinalityRelations(
                cell_membership=jnp.broadcast_to(
                    cell_valid[None, :],
                    (NUM_IDENTITIES, MAX_HAND_SIZE),
                ),
                identity_membership=jnp.eye(NUM_IDENTITIES, dtype=jnp.bool_),
                minimum_counts=jnp.zeros((NUM_IDENTITIES,), dtype=jnp.int8),
                maximum_counts=remaining_counts,
                cell_incidence=(
                    cell_valid[:, None]
                    & ((candidate_masks[:, None] & identity_bits[None, :]) != 0)
                ),
            ),
            fixed_evidence_feasible=jnp.all(
                (projection.card_birth_boundary < 0)
                | jnp.any((domains[:, None] & identity_bits) != 0, axis=1)
            ),
        ),
    )
