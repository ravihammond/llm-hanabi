"""Own focused 5 Save, 2 Save, and Critical Save interpretation."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from ...replay.hand_geometry import select_chop_slot
from ...replay.limits import MAX_CARDS, MAX_HAND_SIZE
from ...solver.limits import (
    MAX_PHYSICAL_PREDICATE_ATOMS,
    MAX_PHYSICAL_PREDICATE_CLAUSES,
)
from ...solver.physical_predicates import CanonicalSignedDNF, signed_dnf_truth


class FocusedSaveMeanings(NamedTuple):
    """Focused Save meanings for one action-local identity domain.

    Attributes:
        five_save: Whether each identity has focused Five-Save meaning.
        two_save: Whether each identity has focused Two-Save meaning.
        critical_save: Whether each identity has focused Critical-Save meaning.
    """

    five_save: jnp.ndarray
    two_save: jnp.ndarray
    critical_save: jnp.ndarray


class TwoSaveVisibleCopyProjection(NamedTuple):
    """Signed visible-copy clauses and observer-relative truth.

    Attributes:
        clauses: Canonical signed DNF encoding exact visible-copy alternatives.
        clause_possible: Whether each clause has an observer-possible witness.
        clause_proven: Whether each clause is true in every possible identity world.
        possible: Whether any visible-copy clause can hold.
        proven: Whether the visible-copy requirement holds in every world.
    """

    clauses: CanonicalSignedDNF
    clause_possible: jnp.ndarray
    clause_proven: jnp.ndarray
    possible: jnp.ndarray
    proven: jnp.ndarray


def clue_identity_bits(
    clue_value: jnp.ndarray,
    clue_is_color: jnp.ndarray,
) -> jnp.ndarray:
    """Return the five singleton identities compatible with one clue."""

    component = jnp.arange(5, dtype=jnp.int32)
    safe_value = jnp.clip(clue_value, 0, 4).astype(jnp.int32)
    identity = jnp.where(
        clue_is_color[..., None],
        safe_value[..., None] * 5 + component,
        component * 5 + safe_value[..., None],
    )
    return jnp.left_shift(jnp.uint32(1), identity.astype(jnp.uint32))


def clue_identity_mask(
    clue_value: jnp.ndarray,
    clue_is_color: jnp.ndarray,
) -> jnp.ndarray:
    """Return the complete Candidate Identity Mask named by one clue."""

    return jnp.bitwise_or.reduce(
        clue_identity_bits(clue_value, clue_is_color),
        axis=-1,
    )


def visible_copy_matches(
    *,
    visible_to_giver: jnp.ndarray,
    visible_identity_domains: jnp.ndarray,
    visible_card_ids: jnp.ndarray,
    identity_bits: jnp.ndarray,
    focus_card_id: jnp.ndarray,
    focus_can_be_identity: jnp.ndarray,
) -> jnp.ndarray:
    """Match giver-visible copies without choosing an ambiguous identity."""

    exact_match = visible_identity_domains == identity_bits[..., None, None]
    guarded_focus_match = (
        visible_card_ids == focus_card_id[..., None, None]
    ) & focus_can_be_identity[..., None, None]
    return visible_to_giver & (exact_match | guarded_focus_match)


def two_save_eligible(
    visible_copy_count: jnp.ndarray,
    every_visible_copy_is_chop: jnp.ndarray,
) -> jnp.ndarray:
    """Apply ordinary and double-chop visible-copy 2-Save eligibility."""

    return (visible_copy_count == 1) | (
        (visible_copy_count == 2) & every_visible_copy_is_chop
    )


def two_save_visible_copy_eligibility(
    matching_visible_copies: jnp.ndarray,
    visible_card_ids: jnp.ndarray,
    already_gotten: jnp.ndarray,
) -> jnp.ndarray:
    """Evaluate 2-Save copy eligibility from shared visible-hand geometry."""

    visible_chop_slot = select_chop_slot(visible_card_ids >= 0, already_gotten)
    visible_chop_card = jnp.take_along_axis(
        visible_card_ids,
        jnp.clip(visible_chop_slot, 0, MAX_HAND_SIZE - 1)[..., None],
        axis=-1,
    )[..., 0]
    visible_copy_is_chop = visible_card_ids == visible_chop_card[..., None]
    added_axes = matching_visible_copies.ndim - visible_card_ids.ndim
    expanded_chop_shape = (
        visible_copy_is_chop.shape[:-2]
        + (1,) * added_axes
        + visible_copy_is_chop.shape[-2:]
    )
    every_visible_copy_is_chop = jnp.all(
        ~matching_visible_copies | visible_copy_is_chop.reshape(expanded_chop_shape),
        axis=(-2, -1),
    )
    visible_copy_count = jnp.sum(matching_visible_copies, axis=(-2, -1))
    return two_save_eligible(visible_copy_count, every_visible_copy_is_chop)


def two_save_visible_copy_dnf(
    *,
    focus_card_id: jnp.ndarray,
    identity_mask: jnp.ndarray,
    giver_visible_card_ids: jnp.ndarray,
    giver_visible_is_chop: jnp.ndarray,
    outer_identity_domains: jnp.ndarray,
) -> TwoSaveVisibleCopyProjection:
    """Build exact visible-copy clauses for one possible 2-Save identity.

    Raises:
        ValueError: If visible cards or chop flags do not use the canonical
            physical-predicate atom axis, or outer domains do not use the
            Stable Card axis.
    """

    expected_visible_shape = (MAX_PHYSICAL_PREDICATE_ATOMS,)
    if giver_visible_card_ids.shape[-1:] != expected_visible_shape:
        raise ValueError("visible cards must use the canonical atom axis")
    if giver_visible_is_chop.shape[-1:] != expected_visible_shape:
        raise ValueError("visible chop flags must use the canonical atom axis")
    if outer_identity_domains.shape[-1:] != (MAX_CARDS,):
        raise ValueError("outer identity domains must use the Stable Card axis")

    visible_valid = (giver_visible_card_ids >= 0) & (
        giver_visible_card_ids < MAX_CARDS
    )
    focus_atom = visible_valid & (giver_visible_card_ids == focus_card_id[..., None])
    focus_visible_once = jnp.sum(focus_atom, axis=-1, dtype=jnp.int8) == 1
    focus_is_chop = jnp.any(focus_atom & giver_visible_is_chop, axis=-1)
    other_visible_chop = visible_valid & giver_visible_is_chop & ~focus_atom
    other_chop_count = jnp.sum(other_visible_chop, axis=-1, dtype=jnp.int8)
    other_chop_position = jnp.cumsum(other_visible_chop.astype(jnp.int8), axis=-1) - 1
    double_clause_axis = jnp.arange(
        MAX_PHYSICAL_PREDICATE_CLAUSES - 1,
        dtype=jnp.int8,
    )
    selected_other_chop = other_visible_chop[..., None, :] & (
        other_chop_position[..., None, :] == double_clause_axis[:, None]
    )
    double_clause_valid = (
        focus_visible_once[..., None]
        & focus_is_chop[..., None]
        & (other_chop_count <= MAX_PHYSICAL_PREDICATE_CLAUSES - 1)[..., None]
        & jnp.any(selected_other_chop, axis=-1)
    )
    clause_valid = jnp.concatenate(
        (focus_visible_once[..., None], double_clause_valid), axis=-1
    )
    matched_atoms = jnp.concatenate(
        (focus_atom[..., None, :], focus_atom[..., None, :] | selected_other_chop),
        axis=-2,
    )
    atom_valid = clause_valid[..., :, None] & visible_valid[..., None, :]
    clauses = CanonicalSignedDNF(
        clause_valid=clause_valid,
        atom_valid=atom_valid,
        atom_card_id=jnp.where(
            atom_valid, giver_visible_card_ids[..., None, :], -1
        ).astype(jnp.int32),
        atom_identity_mask=jnp.where(
            atom_valid, identity_mask[..., None, None], jnp.uint32(0)
        ).astype(jnp.uint32),
        atom_is_match=matched_atoms,
    )
    truth = signed_dnf_truth(clauses, outer_identity_domains)
    return TwoSaveVisibleCopyProjection(
        clauses=clauses,
        clause_possible=truth.clause_possible,
        clause_proven=truth.clause_proven,
        possible=truth.possible,
        proven=truth.proven,
    )


def focused_save_meanings(
    *,
    focus_on_chop: jnp.ndarray,
    clue_is_color: jnp.ndarray,
    clue_value: jnp.ndarray,
    focus_rank: jnp.ndarray,
    focus_ready: jnp.ndarray,
    focus_critical: jnp.ndarray,
    focus_trash: jnp.ndarray,
    focus_firework_rank: jnp.ndarray,
    two_save_visible_copy_eligible: jnp.ndarray,
    clue_matches_focus: jnp.ndarray,
) -> FocusedSaveMeanings:
    """Classify 5-, 2-, and Critical-Save meanings for one clue context."""

    save_eligible = focus_on_chop & ~focus_trash
    rank_clue = ~clue_is_color
    five_save = (
        save_eligible
        & rank_clue
        & (clue_value == 4)
        & (focus_rank == 4)
        & ~focus_ready
    )
    two_save = (
        save_eligible
        & rank_clue
        & (clue_value == 1)
        & (focus_rank == 1)
        & ~focus_critical
        & (focus_firework_rank < 1)
        & two_save_visible_copy_eligible
    )
    critical_save = (
        save_eligible
        & focus_critical
        & (focus_rank != 4)
        & ~focus_ready
        & clue_matches_focus
    )
    return FocusedSaveMeanings(
        five_save=five_save,
        two_save=two_save,
        critical_save=critical_save,
    )
