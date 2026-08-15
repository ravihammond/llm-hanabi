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
    """Effective relationship geometry before every represented boundary.

    Attributes:
        focus_card_id: ``[transition]`` canonical focus Stable Card, or ``-1``.
        already_gotten_before: ``[boundary, MAX_CARDS]`` effective gotten mask.
        effective_identity_mask_before: Candidate Identity Masks on the same
            boundary and Stable Card axes.
        blocked_finesse_owner_before: ``[boundary, MAX_PLAYERS]`` owner mask.
    """

    focus_card_id: jnp.ndarray
    already_gotten_before: jnp.ndarray
    effective_identity_mask_before: jnp.ndarray
    blocked_finesse_owner_before: jnp.ndarray


@struct.dataclass
class ConventionSourceNodes:
    """Creation facts for relationship identities owned by clue Sources.

    Attributes:
        relationship_id: ``[source, 5]`` stable relationship keys, or ``-1``.
        active: Valid creation lanes on the Source and focus-lane axes.
        play_established: Whether each lane establishes Play meaning.
        good_touch_accepted: Whether each lane survives Good Touch.
        focus_card_id: Focus Stable Card per lane, or ``-1``.
        focus_identity_mask: Creation-time focus Candidate Identity Masks.
        prerequisite_count: Ordered prerequisite count per lane.
        prerequisite_identities: ``[..., MAX_HAND_SIZE]`` identity sequence.
        prerequisite_kinds: Valid-gated Prompt/Finesse kinds per prerequisite.
        prerequisite_owners: Owning players per prerequisite, or ``-1``.
        candidate_card_ids: Candidate Stable Cards by prerequisite and slot.
        candidate_counts: Candidate counts by prerequisite.
    """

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
    """One chronological graph of accepted convention-derived Sources.

    Attributes:
        built_through_boundary: Greatest materialized Replay Boundary.
        sources: Relationship creation facts on Source and focus-lane axes.
        boundary_projections: Lifecycle state for every represented boundary.
        chronology: Effective relationship geometry before each boundary.
        node_valid: Validity mask for transition/lane-major Source nodes.
        node_kind: Valid-gated ``SourceNodeKind`` values.
        node_source_transition: Emitting Canonical Transition per node.
        node_relationship_id: Stable relationship key per node, or ``-1``.
        edge_valid: Validity mask for dependency edges.
        edge_from: Parent Source-node indices for dependency edges.
        edge_to: Derived Source-node indices for dependency edges.
    """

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
    """Active Source and relationship view at one pre-action boundary.

    Attributes:
        relationships: Compact surviving Play Connections and obligations.
        sources: Original creation facts preserving stable identities.
        target: Unpacked Source-lane state at the selected boundary.
        chronology: Effective geometry through the graph boundary.
        ready_play_source_by_card: ``[MAX_CARDS]`` earliest ready Source
            transition per Stable Card, or ``-1``.
    """

    relationships: RelationshipState
    sources: ConventionSourceNodes
    target: SourceGraphBoundary
    chronology: SourceChronology
    ready_play_source_by_card: jnp.ndarray
