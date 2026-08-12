"""Classify whether observer-relative history remains in Early Game."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..contract import MAX_CARDS, MAX_HAND_SIZE, NUM_IDENTITIES
from ..replay.copy_evidence import (
    known_duplicate_identity_mask,
    unreachable_identity_mask,
)
from ..replay.hand_geometry import select_chop_slot
from ..replay.preparation import remaining_identity_counts
from ..replay.projection import ObserverReplayProjection, observer_identity_domains
from ..replay.state import ActionKind
from ..solving.copy_matching import copy_supported_identity_membership


def _known_trash(
    candidate_membership: jnp.ndarray,
    trash_identity_membership: jnp.ndarray,
    valid: jnp.ndarray,
) -> jnp.ndarray:
    """Return cards whose every observer-possible identity is Trash.

    Args:
        candidate_membership: Exact-supported identities by historical hand cell.
        trash_identity_membership: Identities that are Trash at the checkpoint.
        valid: Structural validity by historical HSM Hand Slot.

    Returns:
        Whether each valid historical hand card is known Trash.
    """

    return (
        valid
        & jnp.any(candidate_membership, axis=-1)
        & jnp.all(~candidate_membership | trash_identity_membership, axis=-1)
    )


def is_early_game(
    projection: ObserverReplayProjection,
    target: jnp.ndarray,
) -> jnp.ndarray:
    """Return whether no prior non-Trash ordinary chop discard occurred.

    Historical hands use the acting player's pre-action literal knowledge,
    outer-observer-safe visible domains, and Grounded Repairs available at that
    Replay Boundary. Exact copy support is solved downstream of replay before
    reconstructing the actor's ordinary chop.

    Args:
        projection: Observer Replay Projection containing evidence-bound history.
        target: Replay Boundary after the history being classified.

    Returns:
        Whether the history remains in Early Game at ``target``.
    """

    def classify_prior(
        index: jnp.ndarray,
        early_game: jnp.ndarray,
    ) -> jnp.ndarray:
        """Inspect one prior transition while Early Game can still end."""

        def classify_discard(current: jnp.ndarray) -> jnp.ndarray:
            """Clear Early Game for one non-Trash ordinary chop discard."""

            actor = jnp.clip(
                projection.transition_actor[index],
                0,
                projection.hand_card_ids.shape[1] - 1,
            )
            hands = projection.hand_card_ids[index, actor]
            valid = hands >= 0
            safe_hands = jnp.clip(hands, 0, MAX_CARDS - 1)
            actor_domains = observer_identity_domains(
                projection,
                evidence_boundary=index,
                perspective_player=actor,
            )
            candidate_masks = actor_domains[safe_hands]
            identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
            identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis)
            remaining_counts = remaining_identity_counts(
                actor_domains,
                hands,
                valid,
            )
            candidate_membership = copy_supported_identity_membership(
                (candidate_masks[:, None] & identity_bits[None, :]) != 0,
                valid,
                remaining_counts,
            )
            trash_mask = unreachable_identity_mask(
                projection.fireworks[index],
                projection.discard_counts[index],
            )
            supported_masks = jnp.bitwise_or.reduce(
                jnp.where(
                    candidate_membership,
                    identity_bits[None, :],
                    jnp.uint32(0),
                ),
                axis=1,
            )
            trash_mask |= known_duplicate_identity_mask(
                projection,
                index,
                actor,
                supported_masks,
                actor_domains,
                projection.literal_gotten_before[index],
            )
            known_trash = _known_trash(
                candidate_membership,
                (trash_mask & identity_bits) != 0,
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
            inspect,
            classify_discard,
            lambda current: current,
            early_game,
        )

    return jax.lax.fori_loop(
        0,
        target.astype(jnp.int32),
        classify_prior,
        jnp.asarray(True, dtype=jnp.bool_),
    )
