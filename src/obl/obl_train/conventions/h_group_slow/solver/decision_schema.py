"""Decision and Guard relations owned by exact search."""

import jax.numpy as jnp
from flax import struct


@struct.dataclass
class DecisionTable:
    """Finite Identity, Branch, Witness, Owner, Progress, and Trust decisions.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        kind: Numeric Decision kind.
        domain_size: Number of values in the finite domain axis.
        domain_mask: Currently allowed values in that axis.
        source_id: Optional owning Source row.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    kind: jnp.ndarray
    domain_size: jnp.ndarray
    domain_mask: jnp.ndarray
    source_id: jnp.ndarray


@struct.dataclass
class GuardTable:
    """Decision-domain predicates guarding relational rows.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        decision_id: Referenced Decision row.
        allowed_value_mask: Decision values that activate the guard.
        source_id: Optional owning Source row.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    decision_id: jnp.ndarray
    allowed_value_mask: jnp.ndarray
    source_id: jnp.ndarray
