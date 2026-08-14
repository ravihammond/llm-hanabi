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

from .copy_evidence import known_duplicate_identity_mask, unreachable_identity_mask
from .limits import (
    MAX_BOUNDARIES,
    MAX_CARDS,
    MAX_HAND_SIZE,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from .projection import (
    HSMEvaluationRequest,
    ObserverReplayProjection,
    build_observer_projection,
    observer_identity_domains,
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
        valid: Boolean boundary axis with shape ``[MAX_BOUNDARIES]``; rows
            through the requested target Replay Boundary are true.
        actor: Acting-seat scalar for each boundary, shape ``[MAX_BOUNDARIES]``.
        hand_card_ids_by_player: Stable Card IDs with axes
            ``[boundary, player, hand_slot]``. This is the canonical public hand
            geometry used by historical rule compilation.
        hand_valid_by_player: Structural validity aligned with
            ``hand_card_ids_by_player``.
        hand_card_ids: Stable Card IDs with axes ``[boundary, hand_slot]``.
        hand_valid: Structural validity with axes ``[boundary, hand_slot]``.
        candidate_identity_masks: Packed actor-relative Candidate Identity
            Masks with axes ``[boundary, hand_slot]``; identity is the bit axis
            within each unsigned scalar mask.
        literal_gotten: Literal clue-touch facts with axes
            ``[boundary, hand_slot]``.
        remaining_identity_counts: Visible-copy multiplicities with axes
            ``[boundary, identity]``.
        unplayed_identity_counts: Standard-deck multiplicities minus public
            discards, with axes ``[boundary, identity]``. Unlike remaining
            counts, visible in-hand copies are not removed.
        identity_domains: Actor-relative Candidate Identity Masks for every born
            Stable Card ID, with axes ``[boundary, card]``. Cards visible to a
            historical actor remain bounded by the outer observer's evidence.
        outer_identity_domains: Candidate Identity Masks available to the
            selected outer observer at each boundary, with axes
            ``[boundary, card]``.
        literal_owner_identity_domains: Literal Candidate Identity Mask for
            each card from its hand owner's perspective, with axes
            ``[boundary, card]``. Non-hand cards retain the clipped sentinel
            owner row and are ignored by structurally masked consumers.
        playable_identity_membership: Public immediately-playable identities
            with axes ``[boundary, identity]``.
        trash_identity_membership: Observer-legal Trash membership with axes
            ``[boundary, identity]``.
    """

    valid: jnp.ndarray
    actor: jnp.ndarray
    hand_card_ids_by_player: jnp.ndarray
    hand_valid_by_player: jnp.ndarray
    hand_card_ids: jnp.ndarray
    hand_valid: jnp.ndarray
    candidate_identity_masks: jnp.ndarray
    literal_gotten: jnp.ndarray
    remaining_identity_counts: jnp.ndarray
    unplayed_identity_counts: jnp.ndarray
    identity_domains: jnp.ndarray
    outer_identity_domains: jnp.ndarray
    literal_owner_identity_domains: jnp.ndarray
    playable_identity_membership: jnp.ndarray
    trash_identity_membership: jnp.ndarray


@struct.dataclass
class PreparedReplayBoundary:
    """Action-independent literal and grounded input for one observer.

    Attributes:
        replay: Privacy-safe public chronology for the requested evidence prefix,
            including the single prepared representation of clue-touch chronology
            and per-recipient positive/negative clue domains.
        actors: Canonical preparation for current and historical actors.
        active: Boolean scalar indicating whether current-action semantics apply.
        actor: Scalar seat acting at the target Replay Boundary.
        hand_size: Scalar number of live HSM Hand Slots.
        hand_card_ids: Stable Card IDs on the ``[hand_slot]`` axis.
        literal_gotten: Literal touch facts on the ``[hand_slot]`` axis.
        playable_identity_membership: Identities immediately playable at the
            target Replay Boundary, shape ``[identity]``.
        trash_identity_membership: Identities already played, unreachable
            through a dead suit, or duplicated by two known literally gotten
            copies, shape ``[identity]``.
        candidate_identity_masks: Packed Candidate Identity Masks on the
            ``[hand_slot]`` axis; identity is the bit axis within each scalar.
        cell_valid: Structural validity on the ``[hand_slot]`` axis.
        remaining_identity_counts: Observer-visible multiplicities on the
            ``[identity]`` axis.
        fixed_evidence_feasible: Boolean scalar indicating whether every born
            card retains a nonempty Candidate Identity Mask.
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
            A tuple containing row validity, actor seat, public hand geometry,
            actor hand evidence, remaining copy counts, all-card actor-relative
            domains, and Trash identity membership. Hand arrays use
            ``MAX_HAND_SIZE`` oldest/rightmost-first order; identity arrays use
            the canonical ``NUM_IDENTITIES`` color-major axis.

        Notes:
            The actor's own cards use only that actor's literal knowledge.
            Cards visible to the actor are restricted by the selected outer
            observer's evidence. Later evidence, archive-only Physical Card
            Identities, convention-derived assumptions, and Physical Truth
            Overlay never enter the row.
        """

        valid = boundary <= request.target_boundary
        actor = projection.current_player[boundary]
        hands_by_player = projection.hand_card_ids[boundary]
        hands_by_player_valid = valid & (hands_by_player >= 0)
        hands = hands_by_player[actor]
        hand_valid = valid & (hands >= 0)
        safe_hands = jnp.clip(hands, 0, MAX_CARDS - 1)
        domains = observer_identity_domains(
            projection,
            evidence_boundary=boundary,
            perspective_player=actor,
        )
        outer_domains = observer_identity_domains(
            projection,
            evidence_boundary=boundary,
            perspective_player=request.perspective_player,
        )
        candidate_masks = jnp.where(hand_valid, domains[safe_hands], jnp.uint32(0))
        safe_owner = jnp.clip(
            projection.card_owner_seat[boundary], 0, projection.num_players - 1
        )
        card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)
        owner_domains = projection.literal_identity_mask_before[
            boundary, safe_owner, card_axis
        ]
        literal_gotten = (
            projection.literal_gotten_before[boundary][safe_hands] & hand_valid
        )
        remaining_counts = remaining_identity_counts(domains, hands, hand_valid)
        unplayed_counts = jnp.asarray(
            STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.int8
        ) - projection.discard_counts[boundary].astype(jnp.int8)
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
        playable_membership = (
            projection.fireworks[boundary, identity_axis // 5] == identity_axis % 5
        )
        return (
            valid,
            jnp.where(valid, actor, jnp.int8(-1)),
            jnp.where(hands_by_player_valid, hands_by_player, jnp.int8(-1)),
            hands_by_player_valid,
            jnp.where(hand_valid, hands, jnp.int8(-1)),
            hand_valid,
            candidate_masks,
            literal_gotten,
            jnp.where(valid, remaining_counts, jnp.int8(0)),
            jnp.where(valid, unplayed_counts, jnp.int8(0)),
            jnp.where(valid, domains, jnp.uint32(0)),
            jnp.where(valid, outer_domains, jnp.uint32(0)),
            jnp.where(valid, owner_domains, jnp.uint32(0)),
            jnp.where(
                valid,
                playable_membership,
                jnp.zeros((NUM_IDENTITIES,), dtype=jnp.bool_),
            ),
            jnp.where(
                valid,
                (trash_mask & identity_bits) != 0,
                jnp.zeros((NUM_IDENTITIES,), dtype=jnp.bool_),
            ),
        )

    (
        actor_valid,
        actors,
        actor_hands_by_player,
        actor_hands_by_player_valid,
        actor_hands,
        actor_hand_valid,
        actor_candidate_masks,
        actor_literal_gotten,
        actor_remaining_counts,
        actor_unplayed_counts,
        actor_identity_domains,
        outer_identity_domains,
        literal_owner_identity_domains,
        actor_playable_membership,
        actor_trash_membership,
    ) = jax.vmap(prepare_actor)(boundary_axis)
    prepared_actors = PreparedActorBoundaries(
        valid=actor_valid,
        actor=actors,
        hand_card_ids_by_player=actor_hands_by_player,
        hand_valid_by_player=actor_hands_by_player_valid,
        hand_card_ids=actor_hands,
        hand_valid=actor_hand_valid,
        candidate_identity_masks=actor_candidate_masks,
        literal_gotten=actor_literal_gotten,
        remaining_identity_counts=actor_remaining_counts,
        unplayed_identity_counts=actor_unplayed_counts,
        identity_domains=actor_identity_domains,
        outer_identity_domains=outer_identity_domains,
        literal_owner_identity_domains=literal_owner_identity_domains,
        playable_identity_membership=actor_playable_membership,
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
    playable = actor_playable_membership[request.target_boundary]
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
