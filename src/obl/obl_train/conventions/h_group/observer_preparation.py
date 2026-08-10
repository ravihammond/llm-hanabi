"""Prepare the canonical observer-relative input for shared H-Group semantics."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from .archive import ObserverReplayProjection
from .canonical_semantics import (
    canonical_trash_identity_mask,
    known_duplicate_trash_identity_mask,
)
from .contract import (
    HSMEvaluationRequest,
    MAX_CARDS,
    MAX_HAND_SIZE,
    NUM_IDENTITIES,
    ActionKind,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from .focused_clues import select_chop_slot
from ._shared_core.physical import (
    CardinalityRelations,
    PhysicalDomains,
    copy_supported_identity_membership,
)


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
        early_game: Whether no prior non-Trash chop discard has occurred.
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
    early_game: jnp.ndarray
    physical: PhysicalDomains


def _known_trash(
    candidate_membership: jnp.ndarray,
    trash_identity_membership: jnp.ndarray,
    valid: jnp.ndarray,
) -> jnp.ndarray:
    """Return cards whose every observer-possible identity is Trash."""

    return (
        valid
        & jnp.any(candidate_membership, axis=-1)
        & jnp.all(
            ~candidate_membership | trash_identity_membership,
            axis=-1,
        )
    )


def _is_early_game(
    projection: ObserverReplayProjection,
    target: jnp.ndarray,
) -> jnp.ndarray:
    """Determine whether public history contains a non-Trash chop discard.

    Historical hands use the acting player's pre-action literal knowledge.
    Padded transitions and slots are clipped only for fixed-shape indexing and
    remain excluded from semantics by their validity masks.

    Args:
        projection: Observer Replay Projection containing public chronology.
        target: Replay Boundary after the history being classified.

    Returns:
        Whether no earlier ordinary chop discard ended Early Game.
    """

    def classify_prior(
        index: jnp.ndarray,
        early_game: jnp.ndarray,
    ) -> jnp.ndarray:
        """Inspect one prior discard while Early Game can still end."""

        def classify_discard(current: jnp.ndarray) -> jnp.ndarray:
            """Return whether one historical discard preserves Early Game.

            The historical actor's pre-action knowledge combines literal clue
            domains, remembered visible identities, and Grounded Repairs that
            were available at this Replay Boundary. Exact copy support is then
            solved jointly before reconstructing that actor's ordinary chop.

            Args:
                current: Whether no earlier discard has ended Early Game.

            Returns:
                ``current`` cleared only by a non-Trash ordinary chop discard.
            """

            actor = jnp.clip(
                projection.transition_actor[index],
                0,
                projection.hand_card_ids.shape[1] - 1,
            )
            hands = projection.hand_card_ids[index, actor]
            valid = hands >= 0
            safe_hands = jnp.clip(hands, 0, MAX_CARDS - 1)
            literal_domains = projection.literal_identity_mask_before[index, actor]
            remembered_domains = projection.remembered_identity_mask_before[
                index, actor
            ]
            grounded_valid = projection.grounded_repair_valid[index]
            full_identity_mask = jnp.asarray(
                (1 << NUM_IDENTITIES) - 1,
                dtype=jnp.uint32,
            )
            grounded_domains = jnp.where(
                grounded_valid,
                projection.grounded_allowed_identity_mask[index],
                full_identity_mask,
            ) & ~jnp.where(
                grounded_valid,
                projection.grounded_excluded_identity_mask[index],
                jnp.uint32(0),
            )
            actor_domains = (
                jnp.where(
                    remembered_domains != 0,
                    remembered_domains,
                    literal_domains,
                )
                & grounded_domains
            )
            candidate_masks = actor_domains[safe_hands]
            singleton = (actor_domains != 0) & (
                (actor_domains & (actor_domains - 1)) == 0
            )
            identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
            identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis)
            card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int16)
            hand_membership = jnp.any(
                valid[None, :]
                & (card_axis[:, None] == safe_hands.astype(jnp.int16)[None, :]),
                axis=1,
            )
            visible_counts = jnp.sum(
                singleton[:, None]
                & ~hand_membership[:, None]
                & (actor_domains[:, None] == identity_bits[None, :]),
                axis=0,
                dtype=jnp.int8,
            )
            remaining_counts = (
                jnp.asarray(
                    STANDARD_IDENTITY_COPY_COUNTS,
                    dtype=jnp.int8,
                )
                - visible_counts
            )
            # Historical known-Trash uses the same exact copy-capacity CSP as
            # current selected and profiler action folds.
            candidate_membership = copy_supported_identity_membership(
                (candidate_masks[:, None] & identity_bits[None, :]) != 0,
                valid,
                remaining_counts,
            )
            trash_mask = canonical_trash_identity_mask(
                projection.fireworks[index],
                projection.discard_counts[index],
            )
            # Canonical semantic helpers still consume the archive's packed
            # Candidate Identity Mask. Repack only at that boundary, then return
            # immediately to the CSP's sole Boolean membership representation.
            supported_masks = jnp.bitwise_or.reduce(
                jnp.where(
                    candidate_membership,
                    identity_bits[None, :],
                    jnp.uint32(0),
                ),
                axis=1,
            )
            trash_mask |= known_duplicate_trash_identity_mask(
                projection,
                index,
                actor,
                supported_masks,
                actor_domains,
                projection.literal_gotten_before[index],
            )
            trash_membership = (trash_mask & identity_bits) != 0
            known_trash = _known_trash(
                candidate_membership,
                trash_membership,
                valid,
            )
            gotten = projection.literal_gotten_before[index][safe_hands]
            chop_slot = select_chop_slot(valid, gotten | known_trash)
            safe_chop = jnp.clip(chop_slot, 0, MAX_HAND_SIZE - 1)
            is_non_trash_chop = (
                (chop_slot < projection.hand_size)
                & (projection.transition_card_id[index] == hands[safe_chop])
                & ~known_trash[safe_chop]
            )
            return current & ~is_non_trash_chop

        inspect = early_game & (
            projection.transition_action_kind[index] == int(ActionKind.DISCARD)
        )
        return jax.lax.cond(
            inspect, classify_discard, lambda current: current, early_game
        )

    return jax.lax.fori_loop(
        0,
        target.astype(jnp.int32),
        classify_prior,
        jnp.asarray(True, dtype=jnp.bool_),
    )


def prepare_replay_boundary(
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
    singleton = (domains != 0) & ((domains & (domains - 1)) == 0)
    visible_identity = domains[:, None] == identity_bits[None, :]
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int16)
    hand_membership = jnp.any(
        hand_valid[None, :]
        & (card_axis[:, None] == safe_card_ids.astype(jnp.int16)[None, :]),
        axis=1,
    )
    visible_counts = jnp.sum(
        singleton[:, None] & ~hand_membership[:, None] & visible_identity,
        axis=0,
        dtype=jnp.int8,
    )
    standard_counts = jnp.asarray(
        STANDARD_IDENTITY_COPY_COUNTS,
        dtype=jnp.int8,
    )
    remaining_counts = standard_counts - visible_counts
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
    trash_identity_mask = canonical_trash_identity_mask(
        projection.fireworks[request.target_boundary],
        projection.discard_counts[request.target_boundary],
    ) | known_duplicate_trash_identity_mask(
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
        early_game=_is_early_game(projection, request.target_boundary),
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
