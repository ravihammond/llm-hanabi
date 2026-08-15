"""Own chronological Source graph schemas and their invariants."""

from __future__ import annotations

from enum import IntEnum

import jax.numpy as jnp
from flax import struct

from ..rules.relationships.schema import RelationshipState, SourceGraphBoundary


class SourceNodeKind(IntEnum):
    """Stable node coordinates in the chronological dependency graph."""

    CONVENTION_APPLICATION = 0
    DERIVED_BELIEF = 1
    PLAY_CONNECTION = 2
    CONNECTION_OBLIGATION = 3
    JUSTIFICATION_FORMULA = 4
    MEANING_CONSTRAINT = 5


@struct.dataclass
class SourceChronology:
    """Effective relationship geometry before every represented boundary."""

    focus_card_id: jnp.ndarray
    already_gotten_before: jnp.ndarray
    effective_identity_mask_before: jnp.ndarray
    blocked_finesse_owner_before: jnp.ndarray


@struct.dataclass
class ConventionSourceNodes:
    """Creation facts for relationship identities owned by clue Sources."""

    relationship_id: jnp.ndarray
    active: jnp.ndarray
    play_established: jnp.ndarray
    good_touch_accepted: jnp.ndarray
    focus_card_id: jnp.ndarray
    focus_identity_mask: jnp.ndarray
    prerequisite_count: jnp.ndarray
    prerequisite_identities: jnp.ndarray
    prerequisite_kinds: jnp.ndarray
    prerequisite_owners: jnp.ndarray
    candidate_card_ids: jnp.ndarray
    candidate_counts: jnp.ndarray


@struct.dataclass
class ChronologicalSourceGraph:
    """One chronological graph of accepted convention-derived Sources."""

    built_through_boundary: jnp.ndarray
    sources: ConventionSourceNodes
    boundary_projections: SourceGraphBoundary
    chronology: SourceChronology
    node_valid: jnp.ndarray
    node_kind: jnp.ndarray
    node_source_transition: jnp.ndarray
    node_relationship_id: jnp.ndarray
    edge_valid: jnp.ndarray
    edge_from: jnp.ndarray
    edge_to: jnp.ndarray


@struct.dataclass
class SourceGraphView:
    """Active Source and relationship view at one pre-action boundary."""

    relationships: RelationshipState
    sources: ConventionSourceNodes
    target: SourceGraphBoundary
    chronology: SourceChronology
    ready_play_source_by_card: jnp.ndarray
