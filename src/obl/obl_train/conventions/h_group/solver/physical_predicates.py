"""Canonical signed physical predicates shared by behavioral owners."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from ..replay.limits import MAX_CARDS
from .limits import MAX_PHYSICAL_PREDICATE_ATOMS, MAX_PHYSICAL_PREDICATE_CLAUSES


class CanonicalSignedDNF(NamedTuple):
    """Fixed-shape disjunction of signed physical-identity clauses.

    Attributes:
        clause_valid: Valid prefix mask on the disjunction's clause axis.
        atom_valid: Per-clause mask selecting participating atom rows.
        atom_card_id: Stable Card ID referenced by each valid atom.
        atom_identity_mask: Candidate identities tested by each atom.
        atom_is_match: Whether each atom requires membership; false means
            exclusion. Invalid atoms and clauses are structural padding.
    """

    clause_valid: jnp.ndarray
    atom_valid: jnp.ndarray
    atom_card_id: jnp.ndarray
    atom_identity_mask: jnp.ndarray
    atom_is_match: jnp.ndarray


class CanonicalSignedDNFTruth(NamedTuple):
    """Possible and proven truth of a signed DNF under observer domains."""

    clause_possible: jnp.ndarray
    clause_proven: jnp.ndarray
    possible: jnp.ndarray
    proven: jnp.ndarray


def signed_dnf_truth(
    clauses: CanonicalSignedDNF,
    outer_identity_domains: jnp.ndarray,
) -> CanonicalSignedDNFTruth:
    """Evaluate signed identity clauses without selecting hidden identities."""

    expected_clause_shape = (MAX_PHYSICAL_PREDICATE_CLAUSES,)
    expected_atom_shape = (
        MAX_PHYSICAL_PREDICATE_CLAUSES,
        MAX_PHYSICAL_PREDICATE_ATOMS,
    )
    if clauses.clause_valid.shape[-1:] != expected_clause_shape:
        raise ValueError("signed DNF must use the canonical clause width")
    for atoms in (
        clauses.atom_valid,
        clauses.atom_card_id,
        clauses.atom_identity_mask,
        clauses.atom_is_match,
    ):
        if atoms.shape[-2:] != expected_atom_shape:
            raise ValueError("signed DNF must use the canonical atom shape")
    if outer_identity_domains.shape[-1:] != (MAX_CARDS,):
        raise ValueError("outer identity domains must use the Stable Card axis")

    safe_card_ids = jnp.clip(clauses.atom_card_id, 0, MAX_CARDS - 1)
    expanded_domains = jnp.broadcast_to(
        outer_identity_domains[..., None, None, :],
        clauses.atom_card_id.shape + (MAX_CARDS,),
    )
    atom_domains = jnp.take_along_axis(
        expanded_domains, safe_card_ids[..., None], axis=-1
    )[..., 0]
    atom_reference_valid = (
        (clauses.atom_card_id >= 0)
        & (clauses.atom_card_id < MAX_CARDS)
        & (clauses.atom_identity_mask != 0)
    )
    domain_nonempty = atom_domains != 0
    inside_mask = atom_domains & clauses.atom_identity_mask
    outside_mask = atom_domains & ~clauses.atom_identity_mask
    signed_possible = atom_reference_valid & jnp.where(
        clauses.atom_is_match,
        inside_mask != 0,
        outside_mask != 0,
    )
    signed_proven = atom_reference_valid & jnp.where(
        clauses.atom_is_match,
        domain_nonempty & (outside_mask == 0),
        domain_nonempty & (inside_mask == 0),
    )
    clause_has_atom = jnp.any(clauses.atom_valid, axis=-1)
    clause_possible = (
        clauses.clause_valid
        & clause_has_atom
        & jnp.all(~clauses.atom_valid | signed_possible, axis=-1)
    )
    clause_proven = (
        clauses.clause_valid
        & clause_has_atom
        & jnp.all(~clauses.atom_valid | signed_proven, axis=-1)
    )
    return CanonicalSignedDNFTruth(
        clause_possible=clause_possible,
        clause_proven=clause_proven,
        possible=jnp.any(clause_possible, axis=-1),
        proven=jnp.any(clause_proven, axis=-1),
    )
