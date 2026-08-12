"""Classify whether observer-relative history remains in Early Game."""

from __future__ import annotations


import jax
import jax.numpy as jnp

from ...replay.limits import (
    MAX_HAND_SIZE,
    NUM_IDENTITIES,
)
from ...replay.hand_geometry import select_chop_slot
from ...replay.preparation import PreparedReplayBoundary
from ...replay.state import ActionKind
from ...solver.copy_matching import copy_supported_identity_membership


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
    boundary: PreparedReplayBoundary,
    target: jnp.ndarray,
) -> jnp.ndarray:
    """Return whether no prior non-Trash ordinary chop discard occurred.

    Historical hands use the acting player's pre-action literal knowledge,
    outer-observer-safe visible domains, and Grounded Repairs available at that
    Replay Boundary. Exact copy support is solved downstream of replay before
    reconstructing the actor's ordinary chop.

    Args:
        boundary: Canonically prepared current and historical actor rows.
        target: Replay Boundary after the history being classified.

    Returns:
        Whether the history remains in Early Game at ``target``.
    """

    projection = boundary.replay

    def classify_prior(
        index: jnp.ndarray,
        early_game: jnp.ndarray,
    ) -> jnp.ndarray:
        """Inspect one prior transition while Early Game can still end."""

        def classify_discard(current: jnp.ndarray) -> jnp.ndarray:
            """Classify one historical discard from its actor-relative row.

            Args:
                current: Scalar Boolean indicating that every earlier discard
                    remained compatible with Early Game.

            Returns:
                ``current`` cleared exactly when this transition discarded the
                actor's ordinary chop and exact copy support does not prove the
                card Trash.

            Notes:
                Prepared arrays use HSM Hand Slot order. Candidate masks are
                expanded to ``[hand_slot, physical_identity]`` before exact
                copy support. The calculation consumes only the historical
                actor row prepared for ``index``; it cannot inspect the actor's
                hidden Physical Card Identities or evidence from later Replay
                Boundaries.
            """

            prepared = boundary.actors
            hands = prepared.hand_card_ids[index]
            valid = prepared.hand_valid[index]
            candidate_masks = prepared.candidate_identity_masks[index]
            identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
            identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis)
            candidate_membership = copy_supported_identity_membership(
                (candidate_masks[:, None] & identity_bits[None, :]) != 0,
                valid,
                prepared.remaining_identity_counts[index],
            )
            known_trash = _known_trash(
                candidate_membership,
                prepared.trash_identity_membership[index],
                valid,
            )
            gotten = prepared.literal_gotten[index]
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
