"""Executable Source, evidence-availability, and provenance relations."""

import jax.numpy as jnp
from flax import struct


@struct.dataclass
class SourceTable:
    """Boundary-aware literal and convention sources.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        literal: Whether the source records immutable literal history.
        source_transition_index: Emitting Canonical Transition index.
        available_from_boundary: First Replay Boundary containing the source.
        provenance_id: Optional supporting Provenance row. Raw accepted
            transition Sources are self-identifying through
            ``source_transition_index``.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    literal: jnp.ndarray
    source_transition_index: jnp.ndarray
    available_from_boundary: jnp.ndarray
    provenance_id: jnp.ndarray


@struct.dataclass
class EvidenceAvailabilityTable:
    """Frame-specific source-evidence availability.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        available: Whether the source is evidence in this frame.
        source_id: Evaluated Source row.
        frame_id: Evaluating Knowledge Frame row.
        guard_id: Optional activating Guard row.
        provenance_id: Supporting Provenance row.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    available: jnp.ndarray
    source_id: jnp.ndarray
    frame_id: jnp.ndarray
    guard_id: jnp.ndarray
    provenance_id: jnp.ndarray


@struct.dataclass
class ProvenanceTable:
    """Acyclic source-guarded provenance with bounded parent slices.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        source_id: Owning Source row.
        guard_id: Optional activating Guard row.
        parent_count: Length of the parent-ID prefix.
        output_row_id: Derived Output Contribution row.
        inherited_decision_id: Optional inherited Decision row.
        evidence_id: Optional Evidence Availability row.
        boundary: Replay Boundary at which the relation applies.
        parent_ids: Earlier supporting Provenance rows.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    source_id: jnp.ndarray
    guard_id: jnp.ndarray
    parent_count: jnp.ndarray
    output_row_id: jnp.ndarray
    inherited_decision_id: jnp.ndarray
    evidence_id: jnp.ndarray
    boundary: jnp.ndarray
    parent_ids: jnp.ndarray
