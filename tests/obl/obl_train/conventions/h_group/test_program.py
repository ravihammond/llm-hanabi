"""Typed Guarded Temporal Constraint Program schema tests."""

from __future__ import annotations

from dataclasses import fields, replace
from math import prod

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group import (
    _runtime_shapes as h_group_shapes,
    program as h_group_program,
)


def _one_decision_program():
    """Return the smallest structurally valid numeric compiled program."""

    shape = h_group_shapes.retained_runtime_shape(
        2, h_group_shapes.RetainedProjection.SELECTED
    )
    program = h_group_program.empty_constraint_program(shape)
    decisions = program.decisions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.decisions.valid.at[0].set(True),
        kind=program.decisions.kind.at[0].set(int(h_group_program.DecisionKind.BRANCH)),
        domain_size=program.decisions.domain_size.at[0].set(2),
        domain_mask=program.decisions.domain_mask.at[0].set(jnp.uint32(3)),
    )
    return program.replace(decisions=decisions)


def test_jitted_compiled_invariant_accepts_a_valid_program() -> None:
    """The typed device validator returns VALID without host coercion."""

    defect = jax.jit(h_group_program.compiled_program_invariant_defect)(
        _one_decision_program()
    )

    assert int(defect) == int(h_group_program.CompiledProgramInvariantDefect.VALID)


def test_action_license_sources_are_optional_but_must_precede_their_root() -> None:
    """Counterfactual rows are sourceless; historical dependencies are temporal."""

    shape = h_group_shapes.retained_runtime_shape(
        2, h_group_shapes.RetainedProjection.SELECTED
    )
    program = _one_decision_program()
    licenses = program.action_licenses.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.action_licenses.valid.at[0].set(True),
        positive=program.action_licenses.positive.at[0].set(True),
        root_boundary=program.action_licenses.root_boundary.at[0].set(0),
        action_id=program.action_licenses.action_id.at[0].set(0),
        classifier_id=program.action_licenses.classifier_id.at[0].set(0),
        kind=program.action_licenses.kind.at[0].set(
            int(h_group_program.LicenseKind.FOLLOW)
        ),
    )
    sourceless = program.replace(action_licenses=licenses)

    h_group_program.validate_constraint_program(sourceless, shape)
    assert int(h_group_program.compiled_program_invariant_defect(sourceless)) == int(
        h_group_program.CompiledProgramInvariantDefect.VALID
    )

    sources = program.sources.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.sources.valid.at[0].set(True),
        source_transition_index=program.sources.source_transition_index.at[0].set(0),
        available_from_boundary=program.sources.available_from_boundary.at[0].set(1),
    )
    sourced_licenses = licenses.replace(
        root_boundary=licenses.root_boundary.at[0].set(1),
        source_id=licenses.source_id.at[0].set(0),
    )
    sourced = program.replace(
        action_licenses=sourced_licenses,
        sources=sources,
    )
    h_group_program.validate_constraint_program(sourced, shape)

    nonchronological = sourced.replace(
        action_licenses=sourced_licenses.replace(
            root_boundary=sourced_licenses.root_boundary.at[0].set(0)
        )
    )
    assert int(
        h_group_program.compiled_program_invariant_defect(nonchronological)
    ) == int(
        h_group_program.CompiledProgramInvariantDefect.MALFORMED_COMPILED_STRUCTURE
    )
    with pytest.raises(ValueError, match="source must precede"):
        h_group_program.validate_constraint_program(nonchronological, shape)


def test_action_license_required_sources_form_a_validated_conjunction() -> None:
    """Every prerequisite Source is real, earlier than the root, and unpadded."""

    shape = h_group_shapes.retained_runtime_shape(
        2, h_group_shapes.RetainedProjection.SELECTED
    )
    program = _one_decision_program()
    sources = program.sources.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.sources.valid.at[:2].set(True),
        source_transition_index=program.sources.source_transition_index.at[:2].set(
            jnp.asarray([0, 1], dtype=jnp.int16)
        ),
        available_from_boundary=program.sources.available_from_boundary.at[:2].set(
            jnp.asarray([1, 2], dtype=jnp.int16)
        ),
    )
    required_source_ids = (
        jnp.full_like(program.action_licenses.required_source_ids[0], -1)
        .at[0]
        .set(0)
        .at[1]
        .set(1)
    )
    licenses = program.action_licenses.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.action_licenses.valid.at[0].set(True),
        positive=program.action_licenses.positive.at[0].set(True),
        root_boundary=program.action_licenses.root_boundary.at[0].set(2),
        action_id=program.action_licenses.action_id.at[0].set(0),
        classifier_id=program.action_licenses.classifier_id.at[0].set(0),
        required_source_count=program.action_licenses.required_source_count.at[0].set(
            2
        ),
        required_source_ids=program.action_licenses.required_source_ids.at[0].set(
            required_source_ids
        ),
        kind=program.action_licenses.kind.at[0].set(
            int(h_group_program.LicenseKind.FOLLOW)
        ),
    )
    valid = program.replace(sources=sources, action_licenses=licenses)

    h_group_program.validate_constraint_program(valid, shape)
    assert int(h_group_program.compiled_program_invariant_defect(valid)) == int(
        h_group_program.CompiledProgramInvariantDefect.VALID
    )

    dangling = valid.replace(
        action_licenses=licenses.replace(
            required_source_ids=licenses.required_source_ids.at[0, 1].set(2)
        )
    )
    with pytest.raises(ValueError, match="dangling required Source"):
        h_group_program.validate_constraint_program(dangling, shape)
    assert int(h_group_program.compiled_program_invariant_defect(dangling)) == int(
        h_group_program.CompiledProgramInvariantDefect.MALFORMED_COMPILED_STRUCTURE
    )

    noncanonical_padding = valid.replace(
        action_licenses=licenses.replace(
            required_source_count=licenses.required_source_count.at[0].set(1),
        )
    )
    with pytest.raises(ValueError, match="padding must use the sentinel"):
        h_group_program.validate_constraint_program(noncanonical_padding, shape)
    assert int(
        h_group_program.compiled_program_invariant_defect(noncanonical_padding)
    ) == int(
        h_group_program.CompiledProgramInvariantDefect.MALFORMED_COMPILED_STRUCTURE
    )

    future_source = valid.replace(
        action_licenses=licenses.replace(
            root_boundary=licenses.root_boundary.at[0].set(1)
        )
    )
    with pytest.raises(ValueError, match="required Sources must precede"):
        h_group_program.validate_constraint_program(future_source, shape)
    assert int(h_group_program.compiled_program_invariant_defect(future_source)) == int(
        h_group_program.CompiledProgramInvariantDefect.MALFORMED_COMPILED_STRUCTURE
    )


def _five_predicate_action_license_program():
    """Return one valid maximum-arity conjunctive physical license."""

    shape = h_group_shapes.retained_runtime_shape(
        2, h_group_shapes.RetainedProjection.SELECTED
    )
    program = _one_decision_program()
    licenses = program.action_licenses.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.action_licenses.valid.at[0].set(True),
        positive=program.action_licenses.positive.at[0].set(True),
        root_boundary=program.action_licenses.root_boundary.at[0].set(0),
        action_id=program.action_licenses.action_id.at[0].set(0),
        classifier_id=program.action_licenses.classifier_id.at[0].set(0),
        physical_predicate_count=(
            program.action_licenses.physical_predicate_count.at[0].set(5)
        ),
        physical_card_ids=program.action_licenses.physical_card_ids.at[0].set(
            jnp.arange(5, dtype=jnp.int32)
        ),
        physical_identity_masks=(
            program.action_licenses.physical_identity_masks.at[0].set(
                jnp.left_shift(
                    jnp.uint32(1),
                    jnp.arange(5, dtype=jnp.uint32),
                )
            )
        ),
        kind=program.action_licenses.kind.at[0].set(
            int(h_group_program.LicenseKind.FOLLOW)
        ),
    )
    return shape, program.replace(action_licenses=licenses)


def test_action_license_physical_predicates_form_a_maximum_arity_conjunction() -> None:
    """All five declared card predicates validate without truncation."""

    shape, program = _five_predicate_action_license_program()

    h_group_program.validate_constraint_program(program, shape)
    assert int(h_group_program.compiled_program_invariant_defect(program)) == int(
        h_group_program.CompiledProgramInvariantDefect.VALID
    )
    assert tuple(
        int(value) for value in program.action_licenses.physical_card_ids[0]
    ) == (0, 1, 2, 3, 4)


def _physical_predicate_set_program():
    """Build one two-clause MATCH/EXCLUDE physical predicate set."""

    shape = h_group_shapes.retained_runtime_shape(
        2, h_group_shapes.RetainedProjection.SELECTED
    )
    program = h_group_program.empty_constraint_program(shape)
    predicates = program.physical_predicate_sets.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.physical_predicate_sets.valid.at[0].set(True),
        clause_count=program.physical_predicate_sets.clause_count.at[0].set(2),
        atom_count=(
            program.physical_predicate_sets.atom_count.at[0, :2].set(
                jnp.asarray((2, 1), dtype=jnp.int32)
            )
        ),
        physical_card_ids=(
            program.physical_predicate_sets.physical_card_ids.at[0, 0, :2]
            .set(jnp.asarray((0, 1), dtype=jnp.int32))
            .at[0, 1, 0]
            .set(2)
        ),
        identity_masks=(
            program.physical_predicate_sets.identity_masks.at[0, 0, :2]
            .set(jnp.asarray((1, 1), dtype=jnp.uint32))
            .at[0, 1, 0]
            .set(jnp.uint32(2))
        ),
        polarity=(
            program.physical_predicate_sets.polarity.at[0, 0, :2].set(
                jnp.asarray(
                    (
                        h_group_program.PhysicalPredicatePolarity.MATCH,
                        h_group_program.PhysicalPredicatePolarity.EXCLUDE,
                    ),
                    dtype=jnp.uint8,
                )
            )
        ),
    )
    return shape, program.replace(physical_predicate_sets=predicates)


def test_physical_predicate_set_validates_canonical_dnf_storage() -> None:
    """One fixed-shape set represents OR clauses containing signed atoms."""

    shape, program = _physical_predicate_set_program()

    h_group_program.validate_constraint_program(program, shape)
    assert int(h_group_program.compiled_program_invariant_defect(program)) == int(
        h_group_program.CompiledProgramInvariantDefect.VALID
    )
    assert program.physical_predicate_sets.atom_count[0, :2].tolist() == [2, 1]


@pytest.mark.parametrize(
    ("defect", "message"),
    (
        pytest.param("clause-count", "clause count", id="clause-count"),
        pytest.param("empty-clause", "atom count", id="empty-clause"),
        pytest.param("atom-count", "atom count", id="atom-count"),
        pytest.param("card", "Stable Card", id="card"),
        pytest.param("mask", "identity mask", id="mask"),
        pytest.param("polarity", "polarity", id="polarity"),
        pytest.param("clause-padding", "clause padding", id="clause-padding"),
        pytest.param("atom-padding", "atom padding", id="atom-padding"),
        pytest.param("duplicate-card", "distinct Stable Cards", id="duplicate-card"),
    ),
)
def test_physical_predicate_set_rejects_noncanonical_structure(
    defect: str,
    message: str,
) -> None:
    """DNF counts, atoms, enum values, uniqueness, and padding are structural."""

    shape, program = _physical_predicate_set_program()
    predicates = program.physical_predicate_sets
    if defect == "clause-count":
        predicates = predicates.replace(
            clause_count=predicates.clause_count.at[0].set(0)
        )
    elif defect == "empty-clause":
        predicates = predicates.replace(
            atom_count=predicates.atom_count.at[0, 1].set(0)
        )
    elif defect == "atom-count":
        predicates = predicates.replace(
            atom_count=predicates.atom_count.at[0, 0].set(
                predicates.physical_card_ids.shape[2] + 1
            )
        )
    elif defect == "card":
        predicates = predicates.replace(
            physical_card_ids=predicates.physical_card_ids.at[0, 0, 0].set(50)
        )
    elif defect == "mask":
        predicates = predicates.replace(
            identity_masks=predicates.identity_masks.at[0, 0, 0].set(0)
        )
    elif defect == "polarity":
        predicates = predicates.replace(polarity=predicates.polarity.at[0, 0, 0].set(2))
    elif defect == "clause-padding":
        predicates = predicates.replace(
            atom_count=predicates.atom_count.at[0, 2].set(1)
        )
    elif defect == "atom-padding":
        predicates = predicates.replace(
            physical_card_ids=predicates.physical_card_ids.at[0, 0, 2].set(3)
        )
    else:
        predicates = predicates.replace(
            physical_card_ids=predicates.physical_card_ids.at[0, 0, 1].set(0)
        )
    malformed = program.replace(physical_predicate_sets=predicates)

    with pytest.raises(ValueError, match=message):
        h_group_program.validate_constraint_program(malformed, shape)
    assert int(h_group_program.compiled_program_invariant_defect(malformed)) == int(
        h_group_program.CompiledProgramInvariantDefect.MALFORMED_COMPILED_STRUCTURE
    )


def _predicate_formula_program():
    """Build all formula kinds over one physical set and one Source."""

    shape, program = _physical_predicate_set_program()
    table_rows = list(shape.compiler.table_rows)
    table_rows[h_group_shapes.ProgramTable.PREDICATE_FORMULAS] = 5
    shape = replace(
        shape,
        compiler=h_group_shapes.CompilerShape(table_rows=tuple(table_rows)),
    )
    program = h_group_program.empty_constraint_program(shape).replace(
        physical_predicate_sets=program.physical_predicate_sets,
    )
    sources = program.sources.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.sources.valid.at[0].set(True),
        source_transition_index=program.sources.source_transition_index.at[0].set(0),
        available_from_boundary=program.sources.available_from_boundary.at[0].set(1),
    )
    formulas = program.predicate_formulas.replace(
        count=jnp.asarray(5, dtype=jnp.int32),
        valid=program.predicate_formulas.valid.at[:5].set(True),
        kind=program.predicate_formulas.kind.at[:5].set(
            jnp.asarray(
                (
                    h_group_program.PredicateFormulaKind.PHYSICAL_SET,
                    h_group_program.PredicateFormulaKind.SOURCE_ACTIVE,
                    h_group_program.PredicateFormulaKind.NOT,
                    h_group_program.PredicateFormulaKind.AND,
                    h_group_program.PredicateFormulaKind.OR,
                ),
                dtype=jnp.uint8,
            )
        ),
        physical_predicate_set_id=(
            program.predicate_formulas.physical_predicate_set_id.at[0].set(0)
        ),
        source_id=program.predicate_formulas.source_id.at[1].set(0),
        left_id=(
            program.predicate_formulas.left_id.at[2].set(0).at[3].set(0).at[4].set(2)
        ),
        right_id=program.predicate_formulas.right_id.at[3].set(1).at[4].set(3),
    )
    return shape, program.replace(sources=sources, predicate_formulas=formulas)


def test_predicate_formulas_validate_typed_topological_rows() -> None:
    """Every formula kind has canonical operands and backward-only references."""

    shape, program = _predicate_formula_program()

    h_group_program.validate_constraint_program(program, shape)
    assert int(h_group_program.compiled_program_invariant_defect(program)) == int(
        h_group_program.CompiledProgramInvariantDefect.VALID
    )


@pytest.mark.parametrize(
    "defect",
    (
        "physical-leaf-extra-source",
        "source-leaf-dangling",
        "not-forward",
        "and-missing-right",
        "or-forward",
        "unknown-kind",
    ),
)
def test_predicate_formulas_reject_malformed_or_forward_references(
    defect: str,
) -> None:
    """Typed leaves and operators cannot carry ambiguous or cyclic operands."""

    shape, program = _predicate_formula_program()
    formulas = program.predicate_formulas
    if defect == "physical-leaf-extra-source":
        formulas = formulas.replace(source_id=formulas.source_id.at[0].set(0))
    elif defect == "source-leaf-dangling":
        formulas = formulas.replace(source_id=formulas.source_id.at[1].set(1))
    elif defect == "not-forward":
        formulas = formulas.replace(left_id=formulas.left_id.at[2].set(4))
    elif defect == "and-missing-right":
        formulas = formulas.replace(right_id=formulas.right_id.at[3].set(-1))
    elif defect == "or-forward":
        formulas = formulas.replace(right_id=formulas.right_id.at[4].set(4))
    else:
        formulas = formulas.replace(kind=formulas.kind.at[4].set(5))
    malformed = program.replace(predicate_formulas=formulas)

    with pytest.raises(ValueError, match="predicate formula"):
        h_group_program.validate_constraint_program(malformed, shape)
    assert int(h_group_program.compiled_program_invariant_defect(malformed)) == int(
        h_group_program.CompiledProgramInvariantDefect.MALFORMED_COMPILED_STRUCTURE
    )


@pytest.mark.parametrize(
    ("defect", "message"),
    (
        ("count", "predicate count"),
        ("card", "invalid physical predicate"),
        ("mask", "invalid physical predicate"),
        ("padding", "padding must be canonical"),
        ("duplicate", "distinct Stable Cards"),
    ),
)
def test_action_license_rejects_malformed_physical_conjunctions(
    defect: str,
    message: str,
) -> None:
    """Counts, declared rows, padding, and card uniqueness are structural."""

    shape, program = _five_predicate_action_license_program()
    licenses = program.action_licenses
    if defect == "count":
        licenses = licenses.replace(
            physical_predicate_count=licenses.physical_predicate_count.at[0].set(6)
        )
    elif defect == "card":
        licenses = licenses.replace(
            physical_card_ids=licenses.physical_card_ids.at[0, 4].set(50)
        )
    elif defect == "mask":
        licenses = licenses.replace(
            physical_identity_masks=licenses.physical_identity_masks.at[0, 4].set(0)
        )
    elif defect == "padding":
        licenses = licenses.replace(
            physical_predicate_count=licenses.physical_predicate_count.at[0].set(4)
        )
    else:
        licenses = licenses.replace(
            physical_card_ids=licenses.physical_card_ids.at[0, 4].set(0)
        )
    malformed = program.replace(action_licenses=licenses)

    with pytest.raises(ValueError, match=message):
        h_group_program.validate_constraint_program(malformed, shape)
    assert int(h_group_program.compiled_program_invariant_defect(malformed)) == int(
        h_group_program.CompiledProgramInvariantDefect.MALFORMED_COMPILED_STRUCTURE
    )


def test_runtime_capacity_invariant_trace_never_materializes_query_squared() -> None:
    """Structural validation stays linear-memory at the reviewed 2p capacity."""

    program = _one_decision_program()
    query_capacity = program.knowledge_queries.valid.shape[0]
    traced = jax.make_jaxpr(h_group_program.compiled_program_invariant_defect)(program)

    largest_intermediate = 0
    pending = [traced]
    while pending:
        closed = pending.pop()
        for equation in closed.jaxpr.eqns:
            for variable in (*equation.invars, *equation.outvars):
                shape = getattr(getattr(variable, "aval", None), "shape", ())
                largest_intermediate = max(largest_intermediate, prod(shape))
                assert shape != (query_capacity, query_capacity)
            for value in equation.params.values():
                if isinstance(value, jax.core.ClosedJaxpr):
                    pending.append(value)
                elif isinstance(value, (tuple, list)):
                    pending.extend(
                        item for item in value if isinstance(item, jax.core.ClosedJaxpr)
                    )

    assert largest_intermediate < query_capacity * query_capacity


@pytest.mark.parametrize("defect_kind", ("count", "prefix", "reference"))
def test_jitted_compiled_invariant_rejects_malformed_structure(
    defect_kind: str,
) -> None:
    """Dynamic count, prefix, and reference defects share one typed category."""

    program = _one_decision_program()
    if defect_kind == "count":
        decisions = program.decisions.replace(
            count=jnp.asarray(
                program.decisions.valid.shape[0] + 1,
                dtype=jnp.int32,
            )
        )
        malformed = program.replace(decisions=decisions)
    elif defect_kind == "prefix":
        decisions = program.decisions.replace(
            valid=program.decisions.valid.at[0].set(False)
        )
        malformed = program.replace(decisions=decisions)
    else:
        guards = program.guards.replace(
            count=jnp.asarray(1, dtype=jnp.int32),
            valid=program.guards.valid.at[0].set(True),
            decision_id=program.guards.decision_id.at[0].set(1),
            allowed_value_mask=program.guards.allowed_value_mask.at[0].set(
                jnp.uint32(1)
            ),
        )
        malformed = program.replace(guards=guards)

    defect = jax.jit(h_group_program.compiled_program_invariant_defect)(malformed)

    assert int(defect) == int(
        h_group_program.CompiledProgramInvariantDefect.MALFORMED_COMPILED_STRUCTURE
    )


def test_jitted_compiled_invariant_detects_data_dependent_query_cycle() -> None:
    """A query whose guard consumes its own answer is a typed cycle defect."""

    program = _one_decision_program()
    frames = program.knowledge_frames.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.knowledge_frames.valid.at[0].set(True),
        kind=program.knowledge_frames.kind.at[0].set(
            int(h_group_program.KnowledgeFrameKind.ONTIC)
        ),
    )
    guards = program.guards.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.guards.valid.at[0].set(True),
        decision_id=program.guards.decision_id.at[0].set(0),
        allowed_value_mask=program.guards.allowed_value_mask.at[0].set(jnp.uint32(1)),
    )
    queries = program.knowledge_queries.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.knowledge_queries.valid.at[0].set(True),
        kind=program.knowledge_queries.kind.at[0].set(
            int(h_group_program.KnowledgeQueryKind.POSSIBLE)
        ),
        frame_id=program.knowledge_queries.frame_id.at[0].set(0),
        card_id=program.knowledge_queries.card_id.at[0].set(0),
        identity_mask=program.knowledge_queries.identity_mask.at[0].set(jnp.uint32(1)),
        result_decision_id=program.knowledge_queries.result_decision_id.at[0].set(0),
        guard_id=program.knowledge_queries.guard_id.at[0].set(0),
    )
    cyclic = program.replace(
        knowledge_frames=frames,
        guards=guards,
        knowledge_queries=queries,
    )

    defect = jax.jit(h_group_program.compiled_program_invariant_defect)(cyclic)

    assert int(defect) == int(
        h_group_program.CompiledProgramInvariantDefect.QUERY_DEPENDENCY_CYCLE
    )


def test_program_has_one_typed_table_per_accepted_concept() -> None:
    """Joint semantic relations are represented without a universal row table."""

    shape = h_group_shapes.retained_runtime_shape(
        3, h_group_shapes.RetainedProjection.SELECTED
    )
    program = h_group_program.empty_constraint_program(shape)
    table_fields = tuple(field.name for field in fields(program))

    assert table_fields == (
        "decisions",
        "guards",
        "knowledge_frames",
        "identity_restrictions",
        "knowledge_queries",
        "cardinalities",
        "focused_interpretations",
        "play_connections",
        "play_prerequisites",
        "witnesses",
        "obligations",
        "progress",
        "action_licenses",
        "sources",
        "evidence_availability",
        "provenance",
        "output_contributions",
        "physical_predicate_sets",
        "predicate_formulas",
    )
    assert [member.name for member in h_group_program.DecisionKind] == [
        "IDENTITY",
        "BRANCH",
        "WITNESS",
        "OWNER",
        "PROGRESS",
    ]
    assert [member.name for member in h_group_program.KnowledgeFrameKind] == [
        "ONTIC",
        "PRE_ACTION",
        "COUNTERFACTUAL_POST_CLUE",
        "CURRENT_ACTOR",
    ]
    assert [member.name for member in h_group_program.KnowledgeQueryKind] == [
        "POSSIBLE",
        "KNOWN",
    ]
    table_types = {type(getattr(program, field.name)) for field in fields(program)}
    assert len(table_types) == len(h_group_shapes.ProgramTable)
    assert all(table_type.__name__ != "UniversalRowTable" for table_type in table_types)


def test_empty_program_is_a_numeric_canonically_padded_pytree() -> None:
    """Every unused row is invalid with zero values or guarded sentinels."""

    shape = h_group_shapes.retained_runtime_shape(
        2, h_group_shapes.RetainedProjection.SELECTED
    )
    program = h_group_program.empty_constraint_program(shape)

    h_group_program.validate_constraint_program(program, shape)
    leaves = jax.tree_util.tree_leaves(program)
    assert leaves
    assert all(hasattr(leaf, "dtype") and leaf.dtype.kind in "biu" for leaf in leaves)
    for index, table in enumerate(fields(program)):
        storage = getattr(program, table.name)
        assert int(storage.count) == 0
        assert storage.valid.shape == (shape.compiler.table_rows[index],)
        assert not bool(jnp.any(storage.valid))


@pytest.mark.parametrize("projection", tuple(h_group_shapes.RetainedProjection))
def test_maximum_program_reaches_every_final_row_and_validates_references(
    projection: h_group_shapes.RetainedProjection,
) -> None:
    """The generated maximum shape exercises all rows and child ranges."""

    shape = h_group_shapes.retained_runtime_shape(2, projection)
    program = h_group_program.maximum_constraint_program(shape)

    h_group_program.validate_constraint_program(program, shape)
    for index, table_field in enumerate(fields(program)):
        storage = getattr(program, table_field.name)
        capacity = shape.compiler.table_rows[index]
        assert int(storage.count) == capacity
        assert bool(storage.valid[capacity - 1])


def test_program_validation_rejects_nonprefix_validity() -> None:
    """A hole in a valid prefix is a fatal structural defect."""

    shape = h_group_shapes.retained_runtime_shape(
        2, h_group_shapes.RetainedProjection.SELECTED
    )
    program = h_group_program.maximum_constraint_program(shape)
    decisions = program.decisions.replace(
        valid=program.decisions.valid.at[0].set(False)
    )

    with pytest.raises(ValueError, match="valid prefix"):
        h_group_program.validate_constraint_program(
            program.replace(decisions=decisions), shape
        )


def test_program_validation_rejects_noncanonical_padding() -> None:
    """Invalid rows cannot hide data behind their validity bit."""

    shape = h_group_shapes.retained_runtime_shape(
        2, h_group_shapes.RetainedProjection.SELECTED
    )
    program = h_group_program.empty_constraint_program(shape)
    decisions = program.decisions.replace(
        source_id=program.decisions.source_id.at[-1].set(0)
    )

    with pytest.raises(ValueError, match="canonical padding"):
        h_group_program.validate_constraint_program(
            program.replace(decisions=decisions), shape
        )


def test_program_validation_rejects_dangling_required_reference() -> None:
    """A valid relation cannot use a sentinel for a required parent."""

    shape = h_group_shapes.retained_runtime_shape(
        2, h_group_shapes.RetainedProjection.SELECTED
    )
    program = h_group_program.maximum_constraint_program(shape)
    guards = program.guards.replace(
        decision_id=program.guards.decision_id.at[0].set(-1)
    )

    with pytest.raises(ValueError, match="required reference"):
        h_group_program.validate_constraint_program(
            program.replace(guards=guards), shape
        )


def test_output_connection_references_are_optional_and_structurally_validated() -> None:
    """Semantic outputs may name one real Play Connection or use the sentinel."""

    shape = h_group_shapes.retained_runtime_shape(
        2, h_group_shapes.RetainedProjection.SELECTED
    )
    program = _one_decision_program()
    outputs = program.output_contributions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.output_contributions.valid.at[0].set(True),
        positive=program.output_contributions.positive.at[0].set(True),
        target_index=program.output_contributions.target_index.at[0].set(0),
    )
    valid = program.replace(output_contributions=outputs)

    assert outputs.connection_id.dtype == jnp.int32
    assert bool(jnp.all(outputs.connection_id == h_group_program.NULL_ROW_ID))
    h_group_program.validate_constraint_program(valid, shape)
    assert int(h_group_program.compiled_program_invariant_defect(valid)) == int(
        h_group_program.CompiledProgramInvariantDefect.VALID
    )

    dangling_outputs = outputs.replace(connection_id=outputs.connection_id.at[0].set(0))
    dangling = program.replace(output_contributions=dangling_outputs)
    with pytest.raises(
        ValueError, match="output_contributions.connection_id.*dangling"
    ):
        h_group_program.validate_constraint_program(dangling, shape)
    assert int(h_group_program.compiled_program_invariant_defect(dangling)) == int(
        h_group_program.CompiledProgramInvariantDefect.MALFORMED_COMPILED_STRUCTURE
    )

    noncanonical_outputs = outputs.replace(
        connection_id=outputs.connection_id.at[-1].set(0)
    )
    with pytest.raises(ValueError, match="connection_id violates canonical padding"):
        h_group_program.validate_constraint_program(
            program.replace(output_contributions=noncanonical_outputs), shape
        )


def test_program_validation_rejects_provenance_cycle() -> None:
    """Inherited current evidence cannot form a provenance cycle."""

    shape = h_group_shapes.retained_runtime_shape(
        2, h_group_shapes.RetainedProjection.SELECTED
    )
    program = h_group_program.maximum_constraint_program(shape)
    provenance = program.provenance.replace(
        parent_count=program.provenance.parent_count.at[0].set(1),
        parent_ids=program.provenance.parent_ids.at[0, 0].set(0),
    )

    with pytest.raises(ValueError, match="acyclic"):
        h_group_program.validate_constraint_program(
            program.replace(provenance=provenance), shape
        )


def test_program_validation_rejects_child_slice_overflow() -> None:
    """Ordered prerequisite and witness slices must fit their child tables."""

    shape = h_group_shapes.retained_runtime_shape(
        2, h_group_shapes.RetainedProjection.SELECTED
    )
    program = h_group_program.maximum_constraint_program(shape)
    connections = program.play_connections.replace(
        prerequisite_start=program.play_connections.prerequisite_start.at[-1].set(
            program.play_prerequisites.valid.shape[0]
        )
    )

    with pytest.raises(ValueError, match="prerequisite child range"):
        h_group_program.validate_constraint_program(
            program.replace(play_connections=connections), shape
        )


def test_program_validation_rejects_dangling_joint_relation_reference() -> None:
    """Every required identity, witness, owner, and progress link is checked."""

    shape = h_group_shapes.retained_runtime_shape(
        2, h_group_shapes.RetainedProjection.SELECTED
    )
    program = h_group_program.maximum_constraint_program(shape)
    prerequisites = program.play_prerequisites.replace(
        identity_decision_id=program.play_prerequisites.identity_decision_id.at[0].set(
            -1
        )
    )

    with pytest.raises(ValueError, match="required reference"):
        h_group_program.validate_constraint_program(
            program.replace(play_prerequisites=prerequisites), shape
        )


def test_program_validation_rejects_unknown_numeric_enum() -> None:
    """Typed rows cannot smuggle an unreviewed decision kind into the solver."""

    shape = h_group_shapes.retained_runtime_shape(
        2, h_group_shapes.RetainedProjection.SELECTED
    )
    program = h_group_program.maximum_constraint_program(shape)
    decisions = program.decisions.replace(kind=program.decisions.kind.at[0].set(255))

    with pytest.raises(ValueError, match="decision kind"):
        h_group_program.validate_constraint_program(
            program.replace(decisions=decisions), shape
        )


@pytest.mark.parametrize(
    ("table_name", "field_name"),
    (
        ("identity_restrictions", "card_id"),
        ("knowledge_queries", "card_id"),
        ("focused_interpretations", "focus_card_id"),
        ("play_connections", "focus_card_id"),
        ("play_prerequisites", "card_id"),
        ("witnesses", "card_id"),
    ),
)
def test_program_validation_rejects_out_of_range_stable_card_references(
    table_name: str, field_name: str
) -> None:
    """Stable Card references must fit the standard 50-card registry."""

    shape = h_group_shapes.retained_runtime_shape(
        2, h_group_shapes.RetainedProjection.SELECTED
    )
    program = h_group_program.maximum_constraint_program(shape)
    table = getattr(program, table_name)
    invalid_table = table.replace(
        **{field_name: getattr(table, field_name).at[0].set(50)}
    )

    with pytest.raises(ValueError, match="Stable Card ID"):
        h_group_program.validate_constraint_program(
            program.replace(**{table_name: invalid_table}), shape
        )


@pytest.mark.parametrize(
    ("field_name", "value"), (("boundary", 90), ("observer_player", 2))
)
def test_program_validation_rejects_out_of_range_knowledge_frame_coordinates(
    field_name: str, value: int
) -> None:
    """Knowledge Frames remain within the archive and selected player topology."""

    shape = h_group_shapes.retained_runtime_shape(
        2, h_group_shapes.RetainedProjection.SELECTED
    )
    program = h_group_program.maximum_constraint_program(shape)
    frames = program.knowledge_frames
    invalid_frames = frames.replace(
        **{field_name: getattr(frames, field_name).at[0].set(value)}
    )

    with pytest.raises(ValueError, match="Knowledge Frame"):
        h_group_program.validate_constraint_program(
            program.replace(knowledge_frames=invalid_frames), shape
        )


def test_program_validation_rejects_source_availability_before_its_transition() -> None:
    """A source cannot be available before its emitting transition completes."""

    shape = h_group_shapes.retained_runtime_shape(
        2, h_group_shapes.RetainedProjection.SELECTED
    )
    program = h_group_program.maximum_constraint_program(shape)
    sources = program.sources.replace(
        source_transition_index=program.sources.source_transition_index.at[0].set(1),
        available_from_boundary=program.sources.available_from_boundary.at[0].set(1),
    )

    with pytest.raises(ValueError, match="source availability"):
        h_group_program.validate_constraint_program(
            program.replace(sources=sources), shape
        )


@pytest.mark.parametrize(
    ("domain_size", "domain_mask"),
    ((0, 0), (2, 0), (2, 4), (33, 1)),
)
def test_program_validation_rejects_inconsistent_decision_domains(
    domain_size: int, domain_mask: int
) -> None:
    """Finite decisions have a nonempty mask bounded by their declared domain."""

    shape = h_group_shapes.retained_runtime_shape(
        2, h_group_shapes.RetainedProjection.SELECTED
    )
    program = h_group_program.maximum_constraint_program(shape)
    decisions = program.decisions.replace(
        domain_size=program.decisions.domain_size.at[0].set(domain_size),
        domain_mask=program.decisions.domain_mask.at[0].set(domain_mask),
    )

    with pytest.raises(ValueError, match="decision domain"):
        h_group_program.validate_constraint_program(
            program.replace(decisions=decisions), shape
        )


@pytest.mark.parametrize(
    ("table_name", "field_name"),
    (
        ("identity_restrictions", "allowed_identity_mask"),
        ("knowledge_queries", "identity_mask"),
        ("cardinalities", "identity_mask"),
        ("play_connections", "focus_identity_mask"),
        ("play_prerequisites", "identity_mask"),
        ("witnesses", "identity_mask"),
    ),
)
def test_program_validation_rejects_identity_masks_outside_the_identity_axis(
    table_name: str, field_name: str
) -> None:
    """Constraint identity masks are nonempty subsets of the 25 identities."""

    shape = h_group_shapes.retained_runtime_shape(
        2, h_group_shapes.RetainedProjection.SELECTED
    )
    program = h_group_program.maximum_constraint_program(shape)
    table = getattr(program, table_name)
    invalid_table = table.replace(
        **{field_name: getattr(table, field_name).at[0].set(1 << 25)}
    )

    with pytest.raises(ValueError, match="identity mask"):
        h_group_program.validate_constraint_program(
            program.replace(**{table_name: invalid_table}), shape
        )


@pytest.mark.parametrize(
    ("member_count", "minimum_count", "maximum_count"),
    ((50, 51, 50), (50, 0, 51)),
)
def test_program_validation_rejects_inconsistent_cardinality_bounds(
    member_count: int, minimum_count: int, maximum_count: int
) -> None:
    """Cardinality bounds form an ordered interval within the member set."""

    shape = h_group_shapes.retained_runtime_shape(
        2, h_group_shapes.RetainedProjection.SELECTED
    )
    program = h_group_program.maximum_constraint_program(shape)
    cardinalities = program.cardinalities.replace(
        member_count=program.cardinalities.member_count.at[0].set(member_count),
        minimum_count=program.cardinalities.minimum_count.at[0].set(minimum_count),
        maximum_count=program.cardinalities.maximum_count.at[0].set(maximum_count),
    )

    with pytest.raises(ValueError, match="cardinality bounds"):
        h_group_program.validate_constraint_program(
            program.replace(cardinalities=cardinalities), shape
        )


def test_program_validation_rejects_out_of_range_focused_action() -> None:
    """Focused interpretation actions fit the selected topology's action axis."""

    shape = h_group_shapes.retained_runtime_shape(
        2, h_group_shapes.RetainedProjection.SELECTED
    )
    program = h_group_program.maximum_constraint_program(shape)
    focused = program.focused_interpretations.replace(
        action_id=program.focused_interpretations.action_id.at[0].set(21)
    )

    with pytest.raises(ValueError, match="focused action"):
        h_group_program.validate_constraint_program(
            program.replace(focused_interpretations=focused), shape
        )


@pytest.mark.parametrize(
    ("kind", "target_index"),
    (
        (h_group_program.OutputKind.CARD_NOTE, 50),
        (h_group_program.OutputKind.PLAY_CONNECTION, 50),
        (h_group_program.OutputKind.OBLIGATION, 50),
        (h_group_program.OutputKind.ACTION_CLASSIFICATION, 21),
        (h_group_program.OutputKind.FOCUSED_MEANING, 21),
        (h_group_program.OutputKind.SEMANTIC_EVIDENCE, 21),
    ),
)
def test_program_validation_rejects_out_of_range_output_targets(
    kind: h_group_program.OutputKind, target_index: int
) -> None:
    """Output contributions fit their fixed HSM Result destination axes."""

    shape = h_group_shapes.retained_runtime_shape(
        2, h_group_shapes.RetainedProjection.SELECTED
    )
    program = h_group_program.maximum_constraint_program(shape)
    outputs = program.output_contributions.replace(
        kind=program.output_contributions.kind.at[0].set(int(kind)),
        target_index=program.output_contributions.target_index.at[0].set(target_index),
    )

    with pytest.raises(ValueError, match="output target"):
        h_group_program.validate_constraint_program(
            program.replace(output_contributions=outputs), shape
        )


def test_program_validation_rejects_guard_values_outside_its_decision_domain() -> None:
    """A guard cannot admit a value absent from its referenced decision."""

    shape = h_group_shapes.retained_runtime_shape(
        2, h_group_shapes.RetainedProjection.SELECTED
    )
    program = h_group_program.maximum_constraint_program(shape)
    guards = program.guards.replace(
        allowed_value_mask=program.guards.allowed_value_mask.at[0].set(4)
    )

    with pytest.raises(ValueError, match="guard value mask"):
        h_group_program.validate_constraint_program(
            program.replace(guards=guards), shape
        )
