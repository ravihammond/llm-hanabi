"""Frame-local knowledge and cardinality relations owned by exact solving."""

import jax.numpy as jnp
from flax import struct


@struct.dataclass
class KnowledgeFrameTable:
    """Ontic and observer-relative temporal reasoning frames.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        kind: Numeric Knowledge Frame kind.
        boundary: Replay Boundary interpreted by the frame.
        observer_player: Perspective player for the frame.
        source_id: Optional owning Source row.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    kind: jnp.ndarray
    boundary: jnp.ndarray
    observer_player: jnp.ndarray
    source_id: jnp.ndarray


@struct.dataclass
class IdentityRestrictionTable:
    """Frame-local joint Physical Card Identity restrictions.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        frame_id: Owning Knowledge Frame row.
        card_id: Restricted Stable Card ID.
        guard_id: Optional activating Guard row.
        evidence_id: Optional Evidence Availability row.
        source_id: Optional owning Source row.
        allowed_identity_mask: Allowed Physical Card Identities.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    frame_id: jnp.ndarray
    card_id: jnp.ndarray
    guard_id: jnp.ndarray
    evidence_id: jnp.ndarray
    source_id: jnp.ndarray
    allowed_identity_mask: jnp.ndarray


@struct.dataclass
class KnowledgeQueryTable:
    """Exact POSSIBLE and KNOWN query requests.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        kind: Numeric exact-query kind.
        frame_id: Queried Knowledge Frame row.
        card_id: Queried Stable Card ID.
        result_decision_id: Decision row receiving the Boolean result.
        guard_id: Optional activating Guard row.
        source_id: Optional owning Source row.
        identity_mask: Physical Card Identities being queried.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    kind: jnp.ndarray
    frame_id: jnp.ndarray
    card_id: jnp.ndarray
    result_decision_id: jnp.ndarray
    guard_id: jnp.ndarray
    source_id: jnp.ndarray
    identity_mask: jnp.ndarray


@struct.dataclass
class CardinalityTable:
    """Joint copy-limit and general cardinality constraints.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        frame_id: Owning Knowledge Frame row.
        guard_id: Optional activating Guard row.
        source_id: Optional owning Source row.
        member_count: Length of the member-card prefix.
        member_card_ids: Joint Stable Card ID members.
        minimum_count: Inclusive lower cardinality bound.
        maximum_count: Inclusive upper cardinality bound.
        identity_mask: Physical Card Identities counted jointly.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    frame_id: jnp.ndarray
    guard_id: jnp.ndarray
    source_id: jnp.ndarray
    member_count: jnp.ndarray
    member_card_ids: jnp.ndarray
    minimum_count: jnp.ndarray
    maximum_count: jnp.ndarray
    identity_mask: jnp.ndarray
