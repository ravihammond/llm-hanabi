"""Prepare observer-relative replay inputs for shared H-Group semantics.

``PreparedReplayBoundary`` is the sole action-independent semantic input, and
``prepare_observer_boundary`` constructs it through the private projection.
Preparation uses only Observer-Legal Evidence; archive truth and Physical Truth
Overlay data must remain outside this module's inputs.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from .projection import (
    HSMEvaluationRequest,
    ObserverReplayProjection,
    build_observer_projection,
    observer_identity_domains,
)
from .copy_evidence import known_duplicate_identity_mask, unreachable_identity_mask
from ..contract import (
    MAX_CARDS,
    MAX_BOUNDARIES,
    MAX_HAND_SIZE,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from .state import HSMArchiveState


@struct.dataclass
class PreparedActorBoundaries:
    """Observer-relative preparation for each chronological actor.

    Every valid row describes the player acting at that pre-action Replay
    Boundary using only evidence available to that player at that boundary.
    The target row is therefore the ordinary current-observer case, while the
    preceding rows are the accepted actions' historical-actor cases.

    Attributes:
        valid: Rows through the requested target Replay Boundary.
        actor: Acting seat for each valid row.
        hand_card_ids: Stable Card IDs in each actor's pre-action hand.
        hand_valid: Structural HSM Hand Slot validity.
        candidate_identity_masks: Actor-relative Candidate Identity Masks.
        literal_gotten: Literal clue-touch facts for each actor hand.
        remaining_identity_counts: Actor-relative visible-copy multiplicities.
        trash_identity_membership: Observer-legal Trash identities by row.
    """

    valid: jnp.ndarray
    actor: jnp.ndarray
    hand_card_ids: jnp.ndarray
    hand_valid: jnp.ndarray
    candidate_identity_masks: jnp.ndarray
    literal_gotten: jnp.ndarray
    remaining_identity_counts: jnp.ndarray
    trash_identity_membership: jnp.ndarray


@struct.dataclass
class PreparedReplayBoundary:
    """Action-independent literal and grounded input for one observer.

    Attributes:
        replay: Privacy-safe public chronology for the requested evidence prefix,
            including the single prepared representation of clue-touch chronology
            and per-recipient positive/negative clue domains.
        actors: Canonical preparation for current and historical actors.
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
        candidate_identity_masks: Canonical Candidate Identity Masks.
        cell_valid: Structural validity of the actor's hand cells.
        remaining_identity_counts: Observer-visible copy multiplicities.
        fixed_evidence_feasible: Whether every born card retains a domain.
    """

    replay: ObserverReplayProjection
    actors: PreparedActorBoundaries
    active: jnp.ndarray
    actor: jnp.ndarray
    hand_size: jnp.ndarray
    hand_card_ids: jnp.ndarray
    literal_gotten: jnp.ndarray
    playable_identity_membership: jnp.ndarray
    trash_identity_membership: jnp.ndarray
    candidate_identity_masks: jnp.ndarray
    cell_valid: jnp.ndarray
    remaining_identity_counts: jnp.ndarray
    fixed_evidence_feasible: jnp.ndarray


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
        & (card_axis[:, None] == safe_hand_card_ids.astype(jnp.int16)[None, :]),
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

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.asarray(1, dtype=jnp.uint32), identity_axis)
    boundary_axis = jnp.arange(MAX_BOUNDARIES, dtype=jnp.int16)

    def prepare_actor(boundary: jnp.ndarray) -> tuple[jnp.ndarray, ...]:
        """Prepare one historical actor row from observer-legal evidence.

        Args:
            boundary: Scalar Replay Boundary indexing the actor and pre-action
                hand. Rows after ``request.target_boundary`` are structural
                padding and therefore invalid.

        Returns:
            A tuple containing row validity, actor seat, Stable Card IDs,
            HSM-Hand-Slot validity, Candidate Identity Masks, literal-gotten
            flags, remaining copy counts, and Trash identity membership. Hand
            arrays use ``MAX_HAND_SIZE`` oldest/rightmost-first order; identity
            arrays use the canonical ``NUM_IDENTITIES`` color-major axis.

        Notes:
            The actor's own cards use only that actor's literal knowledge.
            Cards visible to the actor are restricted by the selected outer
            observer's evidence. Later evidence, archive-only Physical Card
            Identities, convention-derived assumptions, and Physical Truth
            Overlay never enter the row.
        """

        valid = boundary <= request.target_boundary
        actor = projection.current_player[boundary]
        hands = projection.hand_card_ids[boundary, actor]
        hand_valid = valid & (hands >= 0)
        safe_hands = jnp.clip(hands, 0, MAX_CARDS - 1)
        domains = observer_identity_domains(
            projection,
            evidence_boundary=boundary,
            perspective_player=actor,
        )
        candidate_masks = jnp.where(hand_valid, domains[safe_hands], jnp.uint32(0))
        literal_gotten = (
            projection.literal_gotten_before[boundary][safe_hands] & hand_valid
        )
        remaining_counts = remaining_identity_counts(domains, hands, hand_valid)
        trash_mask = unreachable_identity_mask(
            projection.fireworks[boundary],
            projection.discard_counts[boundary],
        ) | known_duplicate_identity_mask(
            projection,
            boundary,
            actor,
            candidate_masks,
            domains,
            projection.literal_gotten_before[boundary],
        )
        return (
            valid,
            jnp.where(valid, actor, jnp.int8(-1)),
            jnp.where(hand_valid, hands, jnp.int8(-1)),
            hand_valid,
            candidate_masks,
            literal_gotten,
            jnp.where(valid, remaining_counts, jnp.int8(0)),
            jnp.where(
                valid,
                (trash_mask & identity_bits) != 0,
                jnp.zeros((NUM_IDENTITIES,), dtype=jnp.bool_),
            ),
        )

    (
        actor_valid,
        actors,
        actor_hands,
        actor_hand_valid,
        actor_candidate_masks,
        actor_literal_gotten,
        actor_remaining_counts,
        actor_trash_membership,
    ) = jax.vmap(prepare_actor)(boundary_axis)
    prepared_actors = PreparedActorBoundaries(
        valid=actor_valid,
        actor=actors,
        hand_card_ids=actor_hands,
        hand_valid=actor_hand_valid,
        candidate_identity_masks=actor_candidate_masks,
        literal_gotten=actor_literal_gotten,
        remaining_identity_counts=actor_remaining_counts,
        trash_identity_membership=actor_trash_membership,
    )
    actor = actors[request.target_boundary]
    hand_card_ids = actor_hands[request.target_boundary]
    hand_valid = actor_hand_valid[request.target_boundary]
    candidate_masks = actor_candidate_masks[request.target_boundary]
    domains = projection.card_identity_mask
    remaining_counts = actor_remaining_counts[request.target_boundary]
    cell_valid = hand_valid & (
        jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8) < projection.hand_size
    )
    playable = (
        projection.fireworks[request.target_boundary, identity_axis // 5]
        == identity_axis % 5
    )
    literal_gotten = actor_literal_gotten[request.target_boundary]
    return PreparedReplayBoundary(
        replay=projection,
        actors=prepared_actors,
        active=(actor == request.perspective_player)
        & ~projection.terminal[request.target_boundary],
        actor=actor,
        hand_size=projection.hand_size,
        hand_card_ids=hand_card_ids,
        literal_gotten=literal_gotten,
        playable_identity_membership=playable,
        trash_identity_membership=actor_trash_membership[request.target_boundary],
        candidate_identity_masks=candidate_masks,
        cell_valid=cell_valid,
        remaining_identity_counts=remaining_counts,
        fixed_evidence_feasible=jnp.all(
            (projection.card_birth_boundary < 0)
            | jnp.any((domains[:, None] & identity_bits) != 0, axis=1)
        ),
    )
