"""Executable physical-set and acyclic predicate-formula relations."""

import jax.numpy as jnp
from flax import struct


@struct.dataclass
class PhysicalPredicateSetTable:
    """Canonical fixed-shape disjunctions of signed physical identity atoms.

    Each valid row is an OR of a nonempty clause prefix. Each active clause is
    an AND of a nonempty atom prefix. A MATCH atom requires its Stable Card to
    belong to ``identity_masks``; an EXCLUDE atom requires non-membership.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        clause_count: Number of disjunctive clauses in each set.
        atom_count: Number of conjunctive atoms in each clause.
        physical_card_ids: Stable Card owning each atom.
        identity_masks: Identity subset tested by each atom.
        polarity: MATCH or EXCLUDE for each atom.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    clause_count: jnp.ndarray
    atom_count: jnp.ndarray
    physical_card_ids: jnp.ndarray
    identity_masks: jnp.ndarray
    polarity: jnp.ndarray


@struct.dataclass
class PredicateFormulaTable:
    """Topologically ordered shared Boolean formulas over semantic leaves.

    Every row uses exactly the operands defined by its ``kind``. Physical-set
    and Source leaves carry one typed reference, NOT carries ``left_id``, and
    AND/OR carry both child IDs. Operator children always precede their parent,
    which makes evaluation fixed-shape and cycle-free.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        kind: Numeric :class:`PredicateFormulaKind`.
        physical_predicate_set_id: Physical-set leaf reference or null.
        source_id: Source-active leaf reference or null.
        left_id: Unary/binary left child or null.
        right_id: Binary right child or null.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    kind: jnp.ndarray
    physical_predicate_set_id: jnp.ndarray
    source_id: jnp.ndarray
    left_id: jnp.ndarray
    right_id: jnp.ndarray
