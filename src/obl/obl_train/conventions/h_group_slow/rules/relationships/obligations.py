"""Own live Connection Obligation state and effective-gotten geometry."""

from __future__ import annotations

import jax.numpy as jnp

from ...replay.limits import MAX_CARDS, MAX_HAND_SIZE, MAX_PLAYERS
from .schema import ObligationKind


def current_obligation_candidate_card_ids(
    *,
    obligation_valid: jnp.ndarray,
    obligation_candidate_card_ids: jnp.ndarray,
    obligation_current_candidate_index: jnp.ndarray,
) -> jnp.ndarray:
    """Return each surviving Connection Obligation's live Stable Card ID."""

    safe_candidate_index = jnp.clip(
        obligation_current_candidate_index,
        0,
        MAX_HAND_SIZE - 1,
    )
    current_candidate = jnp.take_along_axis(
        obligation_candidate_card_ids,
        safe_candidate_index[..., None],
        axis=-1,
    )[..., 0]
    return jnp.where(
        obligation_valid & (current_candidate >= 0),
        current_candidate,
        jnp.asarray(-1, dtype=current_candidate.dtype),
    )


def effective_gotten(
    literal_gotten_by_card: jnp.ndarray,
    *,
    obligation_valid: jnp.ndarray,
    obligation_kind: jnp.ndarray,
    obligation_candidate_card_ids: jnp.ndarray,
    obligation_current_candidate_index: jnp.ndarray,
) -> jnp.ndarray:
    """Combine literal clues with each surviving obligation's live candidate."""

    current_candidate = current_obligation_candidate_card_ids(
        obligation_valid=obligation_valid,
        obligation_candidate_card_ids=obligation_candidate_card_ids,
        obligation_current_candidate_index=obligation_current_candidate_index,
    )
    supported_kind = (obligation_kind == int(ObligationKind.PROMPT)) | (
        obligation_kind == int(ObligationKind.FINESSE)
    )
    active_candidate = supported_kind & (current_candidate >= 0)
    card_axis = jnp.arange(MAX_CARDS, dtype=current_candidate.dtype)
    obligated = jnp.any(
        active_candidate[..., :, None]
        & (current_candidate[..., :, None] == card_axis),
        axis=-2,
    )
    return literal_gotten_by_card | obligated


def unresolved_finesse_owner_mask(
    obligation_valid: jnp.ndarray,
    obligation_kind: jnp.ndarray,
    obligation_owner: jnp.ndarray,
) -> jnp.ndarray:
    """Return owners blocked by a surviving Finesse on any leading row."""

    owner_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
    return jnp.any(
        obligation_valid[..., None]
        & (obligation_kind[..., None] == int(ObligationKind.FINESSE))
        & (obligation_owner[..., None] == owner_axis),
        axis=tuple(range(obligation_valid.ndim)),
    )
