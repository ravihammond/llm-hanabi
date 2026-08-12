"""Bounded Play Connection and obligation state."""

from __future__ import annotations


from enum import IntEnum

import jax.numpy as jnp
from flax import struct

from ...replay.limits import MAX_CARDS

MAX_CONNECTIONS = MAX_CARDS
MAX_OBLIGATIONS = MAX_CARDS


class ObligationKind(IntEnum):
    """Kinds of bounded replay-derived obligation projections."""

    NONE = 0
    PROMPT = 1
    FINESSE = 2


@struct.dataclass
class PlayConnections:
    """Complete bounded Play paths and their ordered prerequisites.

    Attributes:
        valid: Valid Play connection rows.
        source_transition_index: Canonical Transition that established the Play.
        available_from_boundary: First Replay Boundary containing its evidence.
        provenance_id: Stable bounded provenance row for the explanation.
        focus_card_id: Stable Card ID promised to become playable.
        focus_identity_mask: Supported identities for the focused card.
        prerequisite_count: Number of ordered prerequisites in each row.
        prerequisite_card_ids: Ordered prerequisite Stable Card IDs.
        prerequisite_identity_masks: Supported identities for prerequisites.
    """

    valid: jnp.ndarray
    source_transition_index: jnp.ndarray
    available_from_boundary: jnp.ndarray
    provenance_id: jnp.ndarray
    focus_card_id: jnp.ndarray
    focus_identity_mask: jnp.ndarray
    prerequisite_count: jnp.ndarray
    prerequisite_card_ids: jnp.ndarray
    prerequisite_identity_masks: jnp.ndarray


@struct.dataclass
class Obligations:
    """Complete bounded Prompt and Finesse obligation projections.

    Attributes:
        valid: Valid obligation rows.
        source_transition_index: Canonical Transition that established the obligation.
        available_from_boundary: First Replay Boundary containing its evidence.
        provenance_id: Stable bounded provenance row for the obligation.
        kind: Numeric Prompt or Finesse obligation kind.
        owner_player: Unique player that owns the obligation.
        focus_card_id: Stable Card ID whose Play path owns the obligation.
        focus_identity_mask: Supported identities for the focused card.
        candidate_count: Number of ordered candidates in the owner's hand.
        current_candidate_index: Candidate currently expected to respond.
        candidate_card_ids: Ordered candidate Stable Card IDs.
        candidate_identity_masks: Supported identities for candidates.
    """

    valid: jnp.ndarray
    source_transition_index: jnp.ndarray
    available_from_boundary: jnp.ndarray
    provenance_id: jnp.ndarray
    kind: jnp.ndarray
    owner_player: jnp.ndarray
    focus_card_id: jnp.ndarray
    focus_identity_mask: jnp.ndarray
    candidate_count: jnp.ndarray
    current_candidate_index: jnp.ndarray
    candidate_card_ids: jnp.ndarray
    candidate_identity_masks: jnp.ndarray
