"""Normalize current-emitted physical license predicates to four-axis boxes."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.replay.limits import MAX_CARDS, NUM_IDENTITIES
from obl.obl_train.conventions.h_group.solver.limits import (
    MAX_PHYSICAL_PREDICATE_ATOMS,
    MAX_PHYSICAL_PREDICATE_CLAUSES,
)
from obl.obl_train.conventions.h_group.solver.vocabulary import (
    PhysicalPredicatePolarity,
)

MAX_RECTANGLES_PER_LICENSE = MAX_PHYSICAL_PREDICATE_CLAUSES
_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_FULL = jnp.uint32(_FULL_IDENTITY_MASK)


class RectangleIR(NamedTuple):
    """Fixed-row exact rectangle IR with its source license row."""

    valid_input: jax.Array
    rectangle_valid: jax.Array
    rectangle_license_id: jax.Array
    axis_masks: jax.Array


class _PredicateSetRows(NamedTuple):
    """Gathered expected-true DNF rows plus canonical-structure status."""

    safe_set: jax.Array
    clause_active: jax.Array
    atom_active: jax.Array
    valid: jax.Array


def _valid_prefix(valid, count):
    """Return whether a fixed table has one canonical counted prefix."""

    axis = jnp.arange(valid.size, dtype=jnp.int32)
    count_in_range = (count >= 0) & (count <= valid.size)
    return count_in_range & jnp.all(valid == (axis < count))


def _require_array(name, value, shape, *, dtype=None, integer=False):
    """Validate one static array field without adding runtime work."""

    if value.shape != shape:
        raise ValueError(f"{name} has shape {value.shape}, expected {shape}")
    if dtype is not None and value.dtype != dtype:
        raise ValueError(f"{name} has dtype {value.dtype}, expected {dtype}")
    if integer and not jnp.issubdtype(value.dtype, jnp.integer):
        raise ValueError(f"{name} must have an integer dtype")


def _check_license_shapes(licenses, license_active):
    """Validate every Action License field's fixed geometry and key dtype."""

    rows = licenses.valid.size
    direct_width = licenses.physical_card_ids.shape[1]
    set_width = licenses.physical_predicate_set_ids.shape[1]
    vector_fields = (
        "valid", "positive", "root_boundary", "action_id", "classifier_id",
        "decision_id", "guard_id", "source_id", "required_source_count",
        "physical_predicate_count", "physical_predicate_set_count", "formula_id",
        "formula_expected", "kind",
    )
    for name in vector_fields:
        _require_array(f"licenses.{name}", getattr(licenses, name), (rows,))
    _require_array("licenses.count", licenses.count, (), integer=True)
    _require_array("license_active", license_active, (rows,), dtype=jnp.bool_)
    _require_array("licenses.valid", licenses.valid, (rows,), dtype=jnp.bool_)
    _require_array("licenses.positive", licenses.positive, (rows,), dtype=jnp.bool_)
    _require_array(
        "licenses.formula_expected", licenses.formula_expected, (rows,), dtype=jnp.bool_
    )
    _require_array(
        "licenses.required_source_ids", licenses.required_source_ids,
        (rows, licenses.required_source_ids.shape[1]), integer=True,
    )
    _require_array(
        "licenses.physical_card_ids", licenses.physical_card_ids,
        (rows, direct_width), integer=True,
    )
    _require_array(
        "licenses.physical_identity_masks", licenses.physical_identity_masks,
        (rows, direct_width), dtype=jnp.uint32,
    )
    _require_array(
        "licenses.physical_predicate_set_ids", licenses.physical_predicate_set_ids,
        (rows, set_width), integer=True,
    )
    _require_array(
        "licenses.physical_predicate_set_expected",
        licenses.physical_predicate_set_expected, (rows, set_width), dtype=jnp.bool_,
    )


def _check_shapes(
    licenses, predicate_sets, license_active, frontier_valid, frontier_cards,
    domains, card_valid, base_satisfiable,
):
    """Reject incompatible static table geometry while tracing."""

    _check_license_shapes(licenses, license_active)
    _require_array("frontier_valid", frontier_valid, (4,), dtype=jnp.bool_)
    _require_array("frontier_cards", frontier_cards, (4,), integer=True)
    _require_array("identity_domains", domains, (MAX_CARDS,), dtype=jnp.uint32)
    _require_array("card_valid", card_valid, (MAX_CARDS,), dtype=jnp.bool_)
    _require_array("base_satisfiable", base_satisfiable, (), dtype=jnp.bool_)
    sets = predicate_sets.valid.size
    clauses = MAX_PHYSICAL_PREDICATE_CLAUSES
    atoms = MAX_PHYSICAL_PREDICATE_ATOMS
    _require_array("predicate_sets.count", predicate_sets.count, (), integer=True)
    _require_array("predicate_sets.valid", predicate_sets.valid, (sets,), dtype=jnp.bool_)
    _require_array("predicate_sets.clause_count", predicate_sets.clause_count, (sets,), integer=True)
    _require_array("predicate_sets.atom_count", predicate_sets.atom_count, (sets, clauses), integer=True)
    cube = (sets, clauses, atoms)
    _require_array("predicate_sets.physical_card_ids", predicate_sets.physical_card_ids, cube, integer=True)
    _require_array("predicate_sets.identity_masks", predicate_sets.identity_masks, cube, dtype=jnp.uint32)
    _require_array("predicate_sets.polarity", predicate_sets.polarity, cube, integer=True)


def _frontier_is_valid(
    frontier_valid, frontier_cards, domains, card_valid, base_satisfiable
):
    """Check prefix, uniqueness, range, and singleton complement."""

    prior_false = jnp.cumsum((~frontier_valid).astype(jnp.int8)) > 0
    prefix = ~jnp.any(frontier_valid & prior_false)
    in_range = (frontier_cards >= 0) & (frontier_cards < MAX_CARDS)
    safe_cards = jnp.clip(frontier_cards, 0, MAX_CARDS - 1)
    distinct = ~jnp.any(
        frontier_valid[:, None]
        & frontier_valid[None, :]
        & ~jnp.eye(4, dtype=jnp.bool_)
        & (frontier_cards[:, None] == frontier_cards[None, :])
    )
    widths = jax.lax.population_count(domains).astype(jnp.int32)
    active_ambiguous = jnp.all(
        ~frontier_valid
        | (card_valid[safe_cards] & (widths[safe_cards] > 1))
    )
    low_bits = jnp.all((domains & ~_FULL) == 0)
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)
    is_frontier = jnp.any(
        frontier_valid[:, None] & (frontier_cards[:, None] == card_axis), axis=0
    )
    singleton_complement = jnp.all(
        is_frontier | ~card_valid | (widths <= 1)
    )
    card_domain_consistency = jnp.all(card_valid | (domains == 0)) & jnp.all(
        ~base_satisfiable | ~card_valid | (domains != 0)
    )
    canonical_padding = jnp.all(frontier_valid | (frontier_cards == -1))
    return (
        prefix
        & jnp.all(~frontier_valid | in_range)
        & distinct
        & active_ambiguous
        & low_bits
        & singleton_complement
        & card_domain_consistency
        & canonical_padding
    )


def _atom_rectangles(
    cards, masks, active, frontier_valid, frontier_cards, domains, card_valid,
    base_satisfiable,
):
    """Reduce signed or direct atoms to axis masks and fixed-card truth."""

    card_in_range = (cards >= 0) & (cards < MAX_CARDS)
    safe_cards = jnp.clip(cards, 0, MAX_CARDS - 1)
    axis_match = (
        active[..., None]
        & frontier_valid
        & (cards[..., None] == frontier_cards)
    )
    on_frontier = jnp.any(axis_match, axis=-1)
    fixed_domains = domains[safe_cards]
    referenced_card_valid = card_valid[safe_cards]
    fixed_singleton = (fixed_domains != 0) & (
        jax.lax.population_count(fixed_domains) == 1
    )
    low_bits = (masks & ~_FULL) == 0
    valid = jnp.all(
        ~active
        | (
            card_in_range
            & referenced_card_valid
            & low_bits
            & (jnp.sum(axis_match, axis=-1) <= 1)
            & (~base_satisfiable | on_frontier | fixed_singleton)
        )
    )
    truth = jnp.all(
        ~active | on_frontier | ((fixed_domains & masks) != 0), axis=-1
    )
    contribution = jnp.where(axis_match, masks[..., None], _FULL)
    axis_masks = jnp.bitwise_and.reduce(contribution, axis=-2)
    return axis_masks, truth, valid


def _predicate_set_rows(licenses, predicate_sets, license_active):
    """Gather the sole supported expected-true DNF set for every license."""

    set_count = licenses.physical_predicate_set_count.astype(jnp.int32)
    set_ids = licenses.physical_predicate_set_ids[:, 0].astype(jnp.int32)
    set_in_range = (set_ids >= 0) & (set_ids < predicate_sets.valid.size)
    safe_set = jnp.clip(set_ids, 0, predicate_sets.valid.size - 1)
    has_set = license_active & (set_count == 1)
    set_exists = ~has_set | (set_in_range & predicate_sets.valid[safe_set])
    clause_count = jnp.where(has_set, predicate_sets.clause_count[safe_set], 1)
    clause_axis = jnp.arange(MAX_RECTANGLES_PER_LICENSE, dtype=jnp.int32)
    clause_active = has_set[:, None] & (
        clause_axis[None, :] < clause_count[:, None]
    )
    atom_count = predicate_sets.atom_count[safe_set]
    atom_axis = jnp.arange(MAX_PHYSICAL_PREDICATE_ATOMS, dtype=jnp.int32)
    atom_active = clause_active[:, :, None] & (
        atom_axis[None, None, :] < atom_count[:, :, None]
    )
    active_atom_count = jnp.where(clause_active, atom_count, 0)
    clause_structure = jnp.all(
        ~clause_active
        | (
            (active_atom_count >= 1)
            & (active_atom_count <= MAX_PHYSICAL_PREDICATE_ATOMS)
        )
    )
    clause_range = jnp.all(
        ~has_set
        | (
            (clause_count >= 1)
            & (clause_count <= MAX_RECTANGLES_PER_LICENSE)
        )
    )
    polarity = predicate_sets.polarity[safe_set]
    polarity_valid = jnp.all(
        ~atom_active
        | (polarity == int(PhysicalPredicatePolarity.MATCH))
        | (polarity == int(PhysicalPredicatePolarity.EXCLUDE))
    )
    masks = predicate_sets.identity_masks[safe_set]
    stored_masks_valid = jnp.all(~atom_active | ((masks & ~_FULL) == 0))
    return _PredicateSetRows(
        safe_set,
        clause_active,
        atom_active,
        set_exists
        & clause_range
        & clause_structure
        & polarity_valid
        & stored_masks_valid,
    )


def _license_rows_are_canonical(licenses, license_active):
    """Validate compact row counts, null references, and ignored padding."""

    predicate_width = licenses.physical_card_ids.shape[1]
    set_width = licenses.physical_predicate_set_ids.shape[1]
    predicate_axis = jnp.arange(predicate_width, dtype=jnp.int32)
    set_axis = jnp.arange(set_width, dtype=jnp.int32)
    predicate_live = license_active[:, None] & (
        predicate_axis[None, :] < licenses.physical_predicate_count[:, None]
    )
    set_live = license_active[:, None] & (
        set_axis[None, :] < licenses.physical_predicate_set_count[:, None]
    )
    physical_padding = (
        jnp.all(
            predicate_live
            | (
                (licenses.physical_card_ids == -1)
                & (licenses.physical_identity_masks == 0)
            )
        )
        & jnp.all(set_live | (licenses.physical_predicate_set_ids == -1))
        & jnp.all(set_live | licenses.physical_predicate_set_expected)
        & jnp.all(licenses.required_source_ids == -1)
    )
    inactive = ~license_active
    semantic_padding = jnp.all(
        ~inactive
        | (
            ~licenses.positive
            & (licenses.root_boundary == -1)
            & (licenses.action_id == -1)
            & (licenses.classifier_id == -1)
            & (licenses.decision_id == -1)
            & (licenses.guard_id == -1)
            & (licenses.source_id == -1)
            & (licenses.required_source_count == 0)
            & (licenses.physical_predicate_count == 0)
            & (licenses.physical_predicate_set_count == 0)
            & (licenses.formula_id == -1)
            & licenses.formula_expected
            & (licenses.kind == 0)
        )
    )
    supported = (
        (licenses.physical_predicate_count >= 0)
        & (licenses.physical_predicate_count <= predicate_width)
        & (licenses.physical_predicate_set_count >= 0)
        & (licenses.physical_predicate_set_count <= 1)
        & (licenses.required_source_count == 0)
        & (licenses.decision_id == -1)
        & (licenses.guard_id == -1)
        & (licenses.source_id >= -1)
        & (licenses.formula_id == -1)
        & licenses.formula_expected
    )
    return (
        _valid_prefix(licenses.valid, licenses.count)
        & jnp.array_equal(license_active, licenses.valid)
        & jnp.all(~license_active | supported)
        & physical_padding
        & semantic_padding
    )


def normalize_action_license_rectangles(
    licenses,
    predicate_sets,
    license_active: jax.Array,
    frontier_valid: jax.Array,
    frontier_cards: jax.Array,
    identity_domains: jax.Array,
    card_valid: jax.Array,
    base_satisfiable: jax.Array,
) -> RectangleIR:
    """Return at most five exact boxes for every active supported license."""

    _check_shapes(
        licenses, predicate_sets, license_active, frontier_valid, frontier_cards,
        identity_domains, card_valid, base_satisfiable,
    )
    row_count = licenses.valid.size
    predicate_width = licenses.physical_card_ids.shape[1]
    set_width = licenses.physical_predicate_set_ids.shape[1]
    row_axis = jnp.arange(row_count, dtype=jnp.int32)
    direct_axis = jnp.arange(predicate_width, dtype=jnp.int32)
    direct_active = license_active[:, None] & (
        direct_axis[None, :] < licenses.physical_predicate_count[:, None]
    )
    direct_cards = jnp.broadcast_to(
        licenses.physical_card_ids[:, None, :],
        (row_count, MAX_RECTANGLES_PER_LICENSE, predicate_width),
    )
    direct_masks = jnp.broadcast_to(
        licenses.physical_identity_masks[:, None, :], direct_cards.shape
    )
    direct_live = jnp.broadcast_to(direct_active[:, None, :], direct_cards.shape)
    direct_box, direct_truth, direct_valid = _atom_rectangles(
        direct_cards,
        direct_masks,
        direct_live,
        frontier_valid,
        frontier_cards,
        identity_domains,
        card_valid,
        base_satisfiable,
    )
    set_rows = _predicate_set_rows(
        licenses, predicate_sets, license_active
    )
    set_masks = predicate_sets.identity_masks[set_rows.safe_set]
    excludes = (
        predicate_sets.polarity[set_rows.safe_set]
        == int(PhysicalPredicatePolarity.EXCLUDE)
    )
    allowed = jnp.where(excludes, _FULL & ~set_masks, set_masks)
    set_box, set_truth, atoms_valid = _atom_rectangles(
        predicate_sets.physical_card_ids[set_rows.safe_set],
        allowed,
        set_rows.atom_active,
        frontier_valid,
        frontier_cards,
        identity_domains,
        card_valid,
        base_satisfiable,
    )
    axis_masks = direct_box & set_box
    rectangles = (
        license_active[:, None]
        & jnp.where(
            licenses.physical_predicate_set_count[:, None] == 0,
            jnp.arange(MAX_RECTANGLES_PER_LICENSE)[None, :] == 0,
            set_rows.clause_active,
        )
        & direct_truth
        & set_truth
        & jnp.all(axis_masks != 0, axis=-1)
    )
    set_axis = jnp.arange(set_width, dtype=jnp.int32)
    declared_set = set_axis[None, :] < licenses.physical_predicate_set_count[:, None]
    expected_true = jnp.all(
        ~declared_set | licenses.physical_predicate_set_expected, axis=1
    )
    valid_input = (
        _frontier_is_valid(
            frontier_valid, frontier_cards, identity_domains, card_valid,
            base_satisfiable,
        )
        & _license_rows_are_canonical(licenses, license_active)
        & _valid_prefix(predicate_sets.valid, predicate_sets.count)
        & jnp.all(~license_active | expected_true)
        & jnp.all(set_rows.valid)
        & direct_valid
        & atoms_valid
    )
    rectangle_license = jnp.broadcast_to(
        row_axis[:, None], (row_count, MAX_RECTANGLES_PER_LICENSE)
    )
    return RectangleIR(
        valid_input,
        jnp.where(valid_input, rectangles.reshape(-1), False),
        rectangle_license.reshape(-1),
        jnp.where(valid_input, axis_masks.reshape(-1, 4), jnp.uint32(0)),
    )


normalize_action_license_rectangles_jit = jax.jit(
    normalize_action_license_rectangles
)
