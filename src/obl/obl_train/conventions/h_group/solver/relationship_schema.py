"""Executable Play Connection, prerequisite, witness, and obligation relations."""

import jax.numpy as jnp
from flax import struct


@struct.dataclass
class FocusedInterpretationTable:
    """Guarded peer focused-meaning packages.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        source_id: Owning Source row.
        action_id: Canonical Action ID being interpreted.
        focus_card_id: Focused Stable Card ID.
        meaning_decision_id: Decision selecting the peer meaning.
        guard_id: Optional activating Guard row.
        provenance_id: Supporting Provenance row.
        output_start: First associated Output Contribution row.
        meaning: Numeric focused meaning.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    source_id: jnp.ndarray
    action_id: jnp.ndarray
    focus_card_id: jnp.ndarray
    meaning_decision_id: jnp.ndarray
    guard_id: jnp.ndarray
    provenance_id: jnp.ndarray
    output_start: jnp.ndarray
    meaning: jnp.ndarray


@struct.dataclass
class PlayConnectionTable:
    """Complete Play relationships with ordered child slices.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        source_id: Owning Source row.
        focus_card_id: Promised Stable Card ID.
        identity_decision_id: Decision for the promised identity.
        prerequisite_start: First ordered prerequisite row.
        prerequisite_count: Number of ordered prerequisite rows.
        progress_decision_id: Decision for replay-derived progress.
        guard_id: Optional activating Guard row.
        physical_predicate_set_count: Number of conjunctive physical sets.
        physical_predicate_set_ids: Referenced physical predicate sets.
        physical_predicate_set_expected: Required truth of each referenced set.
        formula_id: Optional shared Predicate Formula row.
        formula_expected: Required truth of the shared Predicate Formula.
        focus_identity_mask: Candidate identities for the focused card.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    source_id: jnp.ndarray
    focus_card_id: jnp.ndarray
    identity_decision_id: jnp.ndarray
    prerequisite_start: jnp.ndarray
    prerequisite_count: jnp.ndarray
    progress_decision_id: jnp.ndarray
    guard_id: jnp.ndarray
    physical_predicate_set_count: jnp.ndarray
    physical_predicate_set_ids: jnp.ndarray
    physical_predicate_set_expected: jnp.ndarray
    formula_id: jnp.ndarray
    formula_expected: jnp.ndarray
    focus_identity_mask: jnp.ndarray


@struct.dataclass
class PlayPrerequisiteTable:
    """Ordered prerequisite rows owned by Play connections.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        connection_id: Owning Play Connection row.
        order: Zero-based position in the prerequisite path.
        card_id: Prerequisite Stable Card ID.
        identity_decision_id: Decision for its identity.
        witness_decision_id: Decision selecting a witness.
        guard_id: Optional activating Guard row.
        source_id: Owning Source row.
        kind: Numeric witness kind.
        identity_mask: Candidate identities for the prerequisite.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    connection_id: jnp.ndarray
    order: jnp.ndarray
    card_id: jnp.ndarray
    identity_decision_id: jnp.ndarray
    witness_decision_id: jnp.ndarray
    guard_id: jnp.ndarray
    source_id: jnp.ndarray
    kind: jnp.ndarray
    identity_mask: jnp.ndarray


@struct.dataclass
class WitnessTable:
    """Prompt and Finesse witness alternatives.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        source_id: Owning Source row.
        connection_id: Related Play Connection row.
        owner_decision_id: Decision selecting the witness owner.
        card_id: Candidate Stable Card ID.
        identity_decision_id: Decision for its identity.
        guard_id: Optional activating Guard row.
        provenance_id: Supporting Provenance row.
        kind: Numeric witness kind.
        identity_mask: Candidate identities for the witness.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    source_id: jnp.ndarray
    connection_id: jnp.ndarray
    owner_decision_id: jnp.ndarray
    card_id: jnp.ndarray
    identity_decision_id: jnp.ndarray
    guard_id: jnp.ndarray
    provenance_id: jnp.ndarray
    kind: jnp.ndarray
    identity_mask: jnp.ndarray


@struct.dataclass
class ObligationTable:
    """Prompt and Finesse obligations with ordered witness slices.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        source_id: Owning Source row.
        connection_id: Related Play Connection row.
        owner_decision_id: Decision selecting the obligated player.
        progress_decision_id: Decision for replay-derived progress.
        witness_start: First ordered Witness row.
        witness_count: Number of ordered Witness rows.
        guard_id: Optional activating Guard row.
        provenance_id: Supporting Provenance row.
        kind: Numeric obligation kind.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    source_id: jnp.ndarray
    connection_id: jnp.ndarray
    owner_decision_id: jnp.ndarray
    progress_decision_id: jnp.ndarray
    witness_start: jnp.ndarray
    witness_count: jnp.ndarray
    guard_id: jnp.ndarray
    provenance_id: jnp.ndarray
    kind: jnp.ndarray


@struct.dataclass
class ProgressTable:
    """Replay-derived connection and obligation progress.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        connection_id: Related Play Connection row.
        progress_decision_id: Decision for the progress state.
        satisfied_prefix: Completed prerequisite prefix length.
        active_witness_id: Optional current Witness row.
        guard_id: Optional activating Guard row.
        state: Numeric progress state.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    connection_id: jnp.ndarray
    progress_decision_id: jnp.ndarray
    satisfied_prefix: jnp.ndarray
    active_witness_id: jnp.ndarray
    guard_id: jnp.ndarray
    state: jnp.ndarray
