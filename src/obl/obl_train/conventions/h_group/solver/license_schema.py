"""Executable Action License relation owned by hierarchy evaluation."""

import jax.numpy as jnp
from flax import struct


@struct.dataclass
class ActionLicenseTable:
    """Guarded follow and violation action licenses.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        positive: Whether this contribution asserts rather than retracts.
        root_boundary: Replay Boundary whose semantic root owns the row.
        action_id: Canonical Action ID being licensed.
        classifier_id: HSM Classification Row receiving the license.
        decision_id: Optional licensing Decision row. Root-local physical
            predicates may be unconditional.
        guard_id: Optional activating Guard row.
        source_id: Optional owning convention Source row. Root-local
            counterfactual actions have no accepted source transition.
        required_source_count: Number of conjunctive prerequisite Sources.
        required_source_ids: Complete fixed-arity Source conjunction. Every
            referenced Source must be active for the license contribution to
            apply; padding uses the null sentinel.
        physical_predicate_count: Number of conjunctive physical predicates.
        physical_card_ids: Stable Cards owning the physical predicates. Every
            declared predicate must hold for the contribution to apply;
            padding uses the null sentinel.
        physical_identity_masks: Allowed identities for each declared physical
            predicate. Padding uses the empty mask.
        physical_predicate_set_count: Number of conjunctive physical sets.
        physical_predicate_set_ids: Referenced physical predicate sets.
        physical_predicate_set_expected: Required truth of each referenced set.
        formula_id: Optional shared Predicate Formula row.
        formula_expected: Required truth of the shared Predicate Formula.
        kind: Numeric follow or violation license kind.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    positive: jnp.ndarray
    root_boundary: jnp.ndarray
    action_id: jnp.ndarray
    classifier_id: jnp.ndarray
    decision_id: jnp.ndarray
    guard_id: jnp.ndarray
    source_id: jnp.ndarray
    required_source_count: jnp.ndarray
    required_source_ids: jnp.ndarray
    physical_predicate_count: jnp.ndarray
    physical_card_ids: jnp.ndarray
    physical_identity_masks: jnp.ndarray
    physical_predicate_set_count: jnp.ndarray
    physical_predicate_set_ids: jnp.ndarray
    physical_predicate_set_expected: jnp.ndarray
    formula_id: jnp.ndarray
    formula_expected: jnp.ndarray
    kind: jnp.ndarray
