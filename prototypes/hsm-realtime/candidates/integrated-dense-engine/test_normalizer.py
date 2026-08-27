"""Exact scalar-world differentials for the Action License normalizer."""

from __future__ import annotations

import importlib.util
import itertools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from obl.obl_train.conventions.h_group.solver.license_schema import ActionLicenseTable
from obl.obl_train.conventions.h_group.solver.predicate_schema import (
    PhysicalPredicateSetTable,
)
from obl.obl_train.conventions.h_group.solver.predicates import (
    physical_predicate_conjunction_holds,
    physical_predicate_set_conjunction_truth,
)
from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    knowledge_frame_id,
)
from obl.obl_train.conventions.h_group.solver.state import restore_solver_state
from obl.obl_train.conventions.h_group.solver.vocabulary import (
    DecisionKind,
    KnowledgeFrameKind,
)

_ROOT = Path(__file__).parent
_SPEC = importlib.util.spec_from_file_location(
    "integrated_normalizer", _ROOT / "normalizer.py"
)
assert _SPEC is not None and _SPEC.loader is not None
normalizer = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(normalizer)


def _load_sibling(name: str):
    """Load one isolated prototype sibling without installing a package."""

    path = _ROOT / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"integrated_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _mask(*identities: int) -> np.uint32:
    return np.uint32(sum(1 << identity for identity in identities))


def _tables() -> tuple[ActionLicenseTable, PhysicalPredicateSetTable]:
    """Build two canonical rows with direct, MATCH, and EXCLUDE atoms."""

    licenses = ActionLicenseTable(
        count=jnp.int32(2),
        valid=jnp.asarray([True, True]),
        positive=jnp.asarray([True, True]),
        root_boundary=jnp.asarray([0, 0]),
        action_id=jnp.asarray([5, 5]),
        classifier_id=jnp.asarray([0, 1]),
        decision_id=jnp.asarray([-1, -1]),
        guard_id=jnp.asarray([-1, -1]),
        source_id=jnp.asarray([-1, -1]),
        required_source_count=jnp.asarray([0, 0]),
        required_source_ids=jnp.full((2, 5), -1),
        physical_predicate_count=jnp.asarray([1, 1]),
        physical_card_ids=jnp.asarray([[10, -1, -1, -1], [3, -1, -1, -1]]),
        physical_identity_masks=jnp.asarray(
            [[_mask(1, 2), 0, 0, 0], [_mask(4), 0, 0, 0]], dtype=jnp.uint32
        ),
        physical_predicate_set_count=jnp.asarray([1, 0]),
        physical_predicate_set_ids=jnp.asarray([[0, -1, -1, -1, -1], [-1] * 5]),
        physical_predicate_set_expected=jnp.asarray(
            [[True, True, True, True, True], [True] * 5]
        ),
        formula_id=jnp.asarray([-1, -1]),
        formula_expected=jnp.asarray([True, True]),
        kind=jnp.asarray([1, 1]),
    )
    cards = np.full((1, 5, 20), -1, dtype=np.int32)
    masks = np.zeros((1, 5, 20), dtype=np.uint32)
    polarity = np.zeros((1, 5, 20), dtype=np.int8)
    cards[0, 0, :2] = [3, 11]
    masks[0, 0, :2] = [_mask(5), _mask(7)]
    polarity[0, 0, 1] = 1
    cards[0, 1, 0] = 12
    masks[0, 1, 0] = _mask(8, 9)
    sets = PhysicalPredicateSetTable(
        count=jnp.int32(1),
        valid=jnp.asarray([True]),
        clause_count=jnp.asarray([2]),
        atom_count=jnp.asarray([[2, 1, 0, 0, 0]]),
        physical_card_ids=jnp.asarray(cards),
        identity_masks=jnp.asarray(masks),
        polarity=jnp.asarray(polarity),
    )
    return licenses, sets


def _domains() -> jnp.ndarray:
    """Return one singleton complement and four-card frontier."""

    domains = jnp.zeros((50,), dtype=jnp.uint32).at[3].set(_mask(5))
    for card in range(10, 14):
        domains = domains.at[card].set(_mask(*range(10)))
    return domains


def _card_valid() -> jnp.ndarray:
    """Mark every Stable Card represented by the synthetic domains."""

    return _domains() != 0


def _rectangle_truth(ir, row: int, assignment: tuple[int, ...]) -> bool:
    """Evaluate one normalized row on a complete frontier assignment."""

    indices = np.flatnonzero(np.asarray(ir.rectangle_license_id) == row)
    valid = np.asarray(ir.rectangle_valid)
    masks = np.asarray(ir.axis_masks)
    return any(
        valid[index]
        and all(masks[index, axis] & (1 << identity) for axis, identity in enumerate(assignment))
        for index in indices
    )


def test_normalized_rectangles_match_protected_scalar_truth() -> None:
    """Compare every assignment in a reduced four-axis Cartesian domain."""

    licenses, sets = _tables()
    domains = _domains()
    frontier_cards = jnp.asarray([10, 11, 12, 13])
    ir = normalizer.normalize_action_license_rectangles_jit(
        licenses,
        sets,
        jnp.asarray([True, True]),
        jnp.asarray([True, True, True, True]),
        frontier_cards,
        domains,
        _card_valid(),
        jnp.asarray(True),
    )
    assert bool(ir.valid_input)
    assignments = np.asarray(
        list(itertools.product(range(10), repeat=4)), dtype=np.int32
    )

    def reference(assignment):
        world = domains.at[frontier_cards].set(
            jnp.left_shift(jnp.uint32(1), assignment.astype(jnp.uint32))
        )
        direct = physical_predicate_conjunction_holds(
            licenses.physical_predicate_count,
            licenses.physical_card_ids,
            licenses.physical_identity_masks,
            world,
        )
        set_truth = physical_predicate_set_conjunction_truth(
            sets,
            licenses.physical_predicate_set_count,
            licenses.physical_predicate_set_ids,
            licenses.physical_predicate_set_expected,
            world,
        )[1]
        return direct & set_truth

    expected = np.asarray(jax.jit(jax.vmap(reference))(jnp.asarray(assignments)))
    for index, assignment in enumerate(assignments):
        for row in range(2):
            assert _rectangle_truth(ir, row, tuple(assignment)) == bool(
                expected[index, row]
            )


def test_expected_false_and_nonsingleton_complement_reject_fragment() -> None:
    """Reject unsupported complement-DNF and omitted frontier axes."""

    licenses, sets = _tables()
    expected = licenses.physical_predicate_set_expected.at[0, 0].set(False)
    bad_expected = licenses.replace(physical_predicate_set_expected=expected)
    args = (
        sets,
        jnp.asarray([True, True]),
        jnp.asarray([True, True, True, True]),
        jnp.asarray([10, 11, 12, 13]),
        _domains(),
        _card_valid(),
        jnp.asarray(True),
    )
    assert bool(
        normalizer.normalize_action_license_rectangles(licenses, *args).valid_input
    )
    assert not bool(
        normalizer.normalize_action_license_rectangles(bad_expected, *args).valid_input
    )
    bad_domains = _domains().at[4].set(_mask(1, 2))
    bad_card_valid = _card_valid().at[4].set(True)
    assert not bool(
        normalizer.normalize_action_license_rectangles(
            licenses, sets, args[1], args[2], args[3], bad_domains,
            bad_card_valid, args[6]
        ).valid_input
    )


def test_malformed_dnf_and_noncanonical_padding_are_rejected() -> None:
    """Reject empty clauses and ignored cells that violate compact storage."""

    licenses, sets = _tables()
    args = (
        jnp.asarray([True, True]),
        jnp.asarray([True, True, True, True]),
        jnp.asarray([10, 11, 12, 13]),
        _domains(),
        _card_valid(),
        jnp.asarray(True),
    )
    empty_clause = sets.replace(atom_count=sets.atom_count.at[0, 0].set(0))
    assert not bool(
        normalizer.normalize_action_license_rectangles(
            licenses, empty_clause, *args
        ).valid_input
    )
    bad_padding = licenses.replace(
        physical_card_ids=licenses.physical_card_ids.at[1, 1].set(7)
    )
    assert not bool(
        normalizer.normalize_action_license_rectangles(
            bad_padding, sets, *args
        ).valid_input
    )


def test_high_bits_reject_direct_match_and_exclude_masks() -> None:
    """Reject active stored masks before signed EXCLUDE conversion."""

    licenses, sets = _tables()
    args = (
        jnp.asarray([True, True]),
        jnp.asarray([True, True, True, True]),
        jnp.asarray([10, 11, 12, 13]),
        _domains(),
        _card_valid(),
        jnp.asarray(True),
    )
    high = jnp.uint32(1 << 31)
    direct = licenses.replace(
        physical_identity_masks=licenses.physical_identity_masks.at[0, 0].set(high)
    )
    match = sets.replace(identity_masks=sets.identity_masks.at[0, 0, 0].set(high))
    exclude = sets.replace(identity_masks=sets.identity_masks.at[0, 0, 1].set(high))
    assert not bool(
        normalizer.normalize_action_license_rectangles(direct, sets, *args).valid_input
    )
    assert not bool(
        normalizer.normalize_action_license_rectangles(licenses, match, *args).valid_input
    )
    assert not bool(
        normalizer.normalize_action_license_rectangles(licenses, exclude, *args).valid_input
    )


def test_empty_base_has_shape_independent_validity() -> None:
    """Keep canonical scalar and physical rows valid over no feasible worlds."""

    licenses, sets = _tables()
    card_valid = _card_valid()
    ir = normalizer.normalize_action_license_rectangles(
        licenses,
        sets,
        jnp.asarray([True, True]),
        jnp.asarray([False, False, False, False]),
        jnp.asarray([-1, -1, -1, -1]),
        jnp.zeros((50,), dtype=jnp.uint32),
        card_valid,
        jnp.asarray(False),
    )
    assert bool(ir.valid_input)
    assert not bool(jnp.any(ir.rectangle_valid))


def test_captured_turn_zero_clue_rows_match_protected_predicates() -> None:
    """Compare a real compact selected plan on fixed-seed physical worlds."""

    fixture = _load_sibling("trusted_fixture")
    frame_solver = _load_sibling("frame_solver")
    plan, _, request, _, fit = fixture.finalized_selected_plan(8)
    assert bool(fit)
    branch = plan.decisions.valid & (
        plan.decisions.kind == int(DecisionKind.BRANCH)
    )
    decision_domains = jnp.where(
        branch, jnp.uint32(1), plan.decisions.domain_mask
    )
    state = restore_solver_state(plan, decision_domains)
    frame_id = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        jnp.asarray(5, dtype=jnp.int32),
        KnowledgeFrameKind.ONTIC,
    )
    frame = frame_solver.solve_knowledge_frame_fast(plan, frame_id, state)
    domains = jnp.where(
        frame.solution.card_valid,
        frame.solution.identity_domains,
        jnp.uint32(0),
    )
    widths = jax.lax.population_count(domains).astype(jnp.int32)
    frontier_count = jnp.sum(
        frame.solution.card_valid & (widths > 1), dtype=jnp.int32
    )
    frontier_cards = jnp.nonzero(
        frame.solution.card_valid & (widths > 1), size=4, fill_value=-1
    )[0]
    frontier_valid = jnp.arange(4, dtype=jnp.int32) < frontier_count
    ir = normalizer.normalize_action_license_rectangles_jit(
        plan.action_licenses,
        plan.physical_predicate_sets,
        plan.action_licenses.valid,
        frontier_valid,
        frontier_cards,
        domains,
        frame.solution.card_valid,
        frame.solution.satisfiable,
    )
    assert bool(frame.valid_input & frame.frontier_within_bound & ir.valid_input)
    assert int(frontier_count) == 4

    rng = np.random.default_rng(20260826)
    options = [
        np.flatnonzero(int(domains[card]) & (1 << np.arange(25)))
        for card in np.asarray(frontier_cards)
    ]
    assignments = np.column_stack(
        [rng.choice(axis, size=4096, replace=True) for axis in options]
    ).astype(np.int32)

    def reference(assignment):
        world = domains.at[frontier_cards].set(
            jnp.left_shift(jnp.uint32(1), assignment.astype(jnp.uint32))
        )
        direct = physical_predicate_conjunction_holds(
            plan.action_licenses.physical_predicate_count,
            plan.action_licenses.physical_card_ids,
            plan.action_licenses.physical_identity_masks,
            world,
        )
        sets = physical_predicate_set_conjunction_truth(
            plan.physical_predicate_sets,
            plan.action_licenses.physical_predicate_set_count,
            plan.action_licenses.physical_predicate_set_ids,
            plan.action_licenses.physical_predicate_set_expected,
            world,
        )[1]
        return direct & sets

    expected = np.asarray(jax.jit(jax.vmap(reference))(jnp.asarray(assignments)))
    active_count = int(plan.action_licenses.count)
    for sample_id, assignment in enumerate(assignments):
        for row in range(active_count):
            assert _rectangle_truth(ir, row, tuple(assignment)) == bool(
                expected[sample_id, row]
            )
