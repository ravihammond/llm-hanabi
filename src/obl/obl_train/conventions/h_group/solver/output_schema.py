"""Executable semantic output contribution relation."""

import jax.numpy as jnp
from flax import struct


@struct.dataclass
class OutputContributionTable:
    """Guarded contributions to fixed-shape HSM Result reducers.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        positive: Whether this contribution asserts rather than retracts.
        kind: Numeric output reducer destination.
        target_index: Primary fixed-result axis index.
        identity_decision_id: Optional contributing Identity Decision row.
        physical_card_id: Optional Stable Card whose exact physical assignment
            controls this contribution's identity-valued semantic application.
        connection_id: Optional associated Play Connection row whose correlated
            semantic package owns this contribution.
        physical_predicate_set_count: Number of conjunctive physical sets.
        physical_predicate_set_ids: Referenced physical predicate sets.
        physical_predicate_set_expected: Required truth of each referenced set.
        formula_id: Optional shared Predicate Formula row.
        formula_expected: Required truth of the shared Predicate Formula.
        guard_id: Optional activating Guard row.
        provenance_id: Optional supporting Provenance row. Root-local physical
            contributions need no derived provenance.
        source_id: Optional owning Source row. Root-local physical
            contributions are not convention-source dependent.
        auxiliary_index: Secondary fixed-result axis index.
        identity_mask: Contributed Physical Card Identity mask.
        source_transition_index: Canonical Transition that declared the application.
        historical_actor: Actor at the originating transition.
        outer_observer: Observer whose convention meaning is compiled.
        application_rule_id: Stable compiler-declared application rule.
        application_meaning_id: Stable compiler-declared application meaning.
        application_subject_kind: Stable kind of the semantic subject.
        application_subject_id: Stable identifier of the semantic subject.
        application_provenance_id: Stable result-level semantic provenance row.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    positive: jnp.ndarray
    kind: jnp.ndarray
    target_index: jnp.ndarray
    identity_decision_id: jnp.ndarray
    physical_card_id: jnp.ndarray
    connection_id: jnp.ndarray
    physical_predicate_set_count: jnp.ndarray
    physical_predicate_set_ids: jnp.ndarray
    physical_predicate_set_expected: jnp.ndarray
    formula_id: jnp.ndarray
    formula_expected: jnp.ndarray
    guard_id: jnp.ndarray
    provenance_id: jnp.ndarray
    source_id: jnp.ndarray
    auxiliary_index: jnp.ndarray
    identity_mask: jnp.ndarray
    source_transition_index: jnp.ndarray
    historical_actor: jnp.ndarray
    outer_observer: jnp.ndarray
    application_rule_id: jnp.ndarray
    application_meaning_id: jnp.ndarray
    application_subject_kind: jnp.ndarray
    application_subject_id: jnp.ndarray
    application_provenance_id: jnp.ndarray
