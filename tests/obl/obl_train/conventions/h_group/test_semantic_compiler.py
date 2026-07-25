"""Exact Convention Application and justification compilation scenarios."""

from __future__ import annotations

import pytest

from obl.obl_train.conventions.h_group import (
    ApplicationState,
    ConventionApplication,
    ConventionApplicationCoordinate,
    ConventionApplicationSpec,
    ConventionProgram,
    DerivedBelief,
    FormulaKind,
    FormulaNode,
    GroundedFact,
    LiteralFact,
    MeaningConstraint,
    MistakenAction,
    RecordKind,
    SymbolicGuard,
    canonical_formula,
    compile_convention_program,
)


def test_later_evidence_resolves_the_same_convention_application() -> None:
    """Hindsight narrows a stable application without changing its identity."""

    coordinate = ConventionApplicationCoordinate(
        source_transition=0,
        historical_actor=0,
        outer_observer=1,
        rule="Focused Clue",
        meaning="Play",
        subject_kind="card",
        subject_id=4,
        guard=SymbolicGuard("focus-is-playable", frozenset({1, 3})),
    )
    program = ConventionProgram(
        applications=(ConventionApplicationSpec(coordinate),),
    )

    historical = compile_convention_program(
        program,
        evidence_boundary=1,
        surviving_worlds=frozenset({1, 2, 3}),
    )
    hindsight = historical.with_evidence(
        evidence_boundary=2,
        surviving_worlds=frozenset({1, 3}),
    )

    assert historical.applications[coordinate].state is ApplicationState.UNRESOLVED
    assert hindsight.applications[coordinate].state is ApplicationState.TRUE
    assert next(iter(historical.applications)) == next(iter(hindsight.applications))


def test_alternate_justification_survives_selective_retraction() -> None:
    """A false application retracts only beliefs with no remaining support."""

    play = ConventionApplicationCoordinate(
        source_transition=0,
        historical_actor=0,
        outer_observer=1,
        rule="Focused Clue",
        meaning="Play",
        subject_kind="card",
        subject_id=4,
        guard=SymbolicGuard("play-world", frozenset({1})),
    )
    save = ConventionApplicationCoordinate(
        source_transition=0,
        historical_actor=0,
        outer_observer=1,
        rule="Focused Clue",
        meaning="Save",
        subject_kind="card",
        subject_id=4,
        guard=SymbolicGuard("save-world", frozenset({2})),
    )
    unrelated = ConventionApplicationCoordinate(
        source_transition=0,
        historical_actor=0,
        outer_observer=1,
        rule="Good Touch",
        meaning="Future Play",
        subject_kind="card",
        subject_id=5,
        guard=SymbolicGuard("unrelated-worlds", frozenset({1, 2})),
    )
    play_formula = canonical_formula(
        FormulaKind.APPLICATION, application=play
    )
    save_formula = canonical_formula(
        FormulaKind.APPLICATION, application=save
    )
    alternate_formula = canonical_formula(
        FormulaKind.ANY,
        children=(play_formula.formula_id, save_formula.formula_id),
    )
    unrelated_formula = canonical_formula(
        FormulaKind.APPLICATION, application=unrelated
    )
    program = ConventionProgram(
        literal_facts=(LiteralFact("clue-0", "transition", 0),),
        grounded_facts=(GroundedFact("repair-4", "card", 4),),
        applications=(
            ConventionApplicationSpec(play),
            ConventionApplicationSpec(save),
            ConventionApplicationSpec(unrelated),
        ),
        formulas=(
            play_formula,
            save_formula,
            alternate_formula,
            unrelated_formula,
        ),
        derived_beliefs=(
            DerivedBelief("play-only", "card", 4, play_formula.formula_id),
            DerivedBelief("play-or-save", "card", 4, alternate_formula.formula_id),
            DerivedBelief("unrelated", "card", 5, unrelated_formula.formula_id),
        ),
    )

    historical = compile_convention_program(
        program,
        evidence_boundary=1,
        surviving_worlds=frozenset({1, 2}),
    )
    hindsight = historical.with_evidence(
        evidence_boundary=2,
        surviving_worlds=frozenset({2}),
    )

    assert set(historical.active_beliefs) == {
        "play-only",
        "play-or-save",
        "unrelated",
    }
    assert set(hindsight.active_beliefs) == {"play-or-save", "unrelated"}
    assert unrelated_formula.formula_id not in hindsight.reevaluated_formula_ids
    assert hindsight.literal_facts == historical.literal_facts
    assert hindsight.grounded_facts == historical.grounded_facts


def test_peer_meanings_coexist_unless_an_explicit_constraint_rejects_them() -> None:
    """The compiler never invents a one-hot rule for peer applications."""

    peers = tuple(
        ConventionApplicationCoordinate(
            source_transition=0,
            historical_actor=0,
            outer_observer=1,
            rule="Focused Clue",
            meaning=meaning,
            subject_kind="card",
            subject_id=4,
            guard=SymbolicGuard(f"{meaning}-guard", frozenset({1})),
        )
        for meaning in ("Play", "Save")
    )
    constraint = MeaningConstraint(
        constraint_id="one-peer-at-most",
        applications=peers,
        minimum_true=0,
        maximum_true=1,
    )
    constraint_formula = canonical_formula(
        FormulaKind.MEANING_CONSTRAINT,
        reference=constraint.constraint_id,
    )
    compilation = compile_convention_program(
        ConventionProgram(
            applications=tuple(ConventionApplicationSpec(peer) for peer in peers),
            meaning_constraints=(constraint,),
            formulas=(constraint_formula,),
            derived_beliefs=(
                DerivedBelief(
                    "constraint-satisfied",
                    "transition",
                    0,
                    constraint_formula.formula_id,
                ),
            ),
        ),
        evidence_boundary=1,
        surviving_worlds=frozenset({1}),
    )

    assert [application.state for application in compilation.applications.values()] == [
        ApplicationState.TRUE,
        ApplicationState.TRUE,
    ]
    assert not compilation.active_beliefs


def test_compilation_rejects_malformed_justification_graphs() -> None:
    """No dangling, noncanonical, duplicate, or cyclic formula can compile."""

    literal = LiteralFact("clue-0", "transition", 0)
    leaf = canonical_formula(FormulaKind.LITERAL_FACT, reference=literal.fact_id)
    dangling_belief = ConventionProgram(
        literal_facts=(literal,),
        derived_beliefs=(DerivedBelief("belief", "card", 4, "missing"),),
    )
    noncanonical = ConventionProgram(
        literal_facts=(literal,),
        formulas=(FormulaNode("wrong", leaf.kind, reference=leaf.reference),),
    )
    duplicate = ConventionProgram(
        literal_facts=(literal,),
        formulas=(leaf, leaf),
    )
    cyclic = ConventionProgram(
        literal_facts=(literal,),
        formulas=(
            leaf,
            FormulaNode("a", FormulaKind.ALL, children=("b", leaf.formula_id)),
            FormulaNode("b", FormulaKind.ANY, children=("a", leaf.formula_id)),
        ),
    )

    for program, message in (
        (dangling_belief, "dangling"),
        (noncanonical, "noncanonical"),
        (duplicate, "duplicate"),
        (cyclic, "cycle"),
    ):
        with pytest.raises(ValueError, match=message):
            compile_convention_program(
                program,
                evidence_boundary=1,
                surviving_worlds=frozenset({1}),
            )


def test_physical_and_semantic_records_have_distinct_kinds() -> None:
    """Physical facts cannot be confused with retractable semantic records."""

    coordinate = ConventionApplicationCoordinate(
        source_transition=0,
        historical_actor=0,
        outer_observer=1,
        rule="Focused Clue",
        meaning="Play",
        subject_kind="card",
        subject_id=4,
        guard=SymbolicGuard("play", frozenset({1})),
    )
    formula = canonical_formula(FormulaKind.APPLICATION, application=coordinate)
    records = (
        LiteralFact("clue-0", "transition", 0),
        GroundedFact("repair-4", "card", 4),
        ConventionApplication(coordinate, ApplicationState.TRUE),
        DerivedBelief("play", "card", 4, formula.formula_id),
        MistakenAction(0, formula.formula_id),
    )

    assert [record.record_kind for record in records] == list(RecordKind)
    assert not hasattr(records[0], "formula_id")
    assert not hasattr(records[1], "formula_id")
