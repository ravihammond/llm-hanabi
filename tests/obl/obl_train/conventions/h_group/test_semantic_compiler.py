"""Exact Convention Application and justification compilation scenarios."""

from __future__ import annotations

import pytest

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group import semantics as semantic_compiler
from obl.obl_train.conventions.h_group.semantics import (
    ApplicationState,
    ClassificationKind,
    ClassificationSpec,
    ConventionApplication,
    ConventionApplicationCoordinate,
    ConventionApplicationSpec,
    ConventionProgram,
    DerivedBelief,
    DerivedBeliefKind,
    DiagnosisOutputSpec,
    FormulaKind,
    FormulaNode,
    GroundedFact,
    LiteralFact,
    MeaningConstraint,
    MistakenAction,
    MistakenActionCandidate,
    RecordKind,
    SemanticValueSpec,
    SymbolicGuard,
    canonical_formula,
    compile_convention_program,
    compile_selected_classification,
)


def test_semantic_records_do_not_add_a_projection_bypassing_public_compiler() -> None:
    """Only evaluate_hsm remains the public projection-driven compiler seam."""

    assert not hasattr(h_group, "compile_convention_program")
    assert not hasattr(h_group, "ConventionProgram")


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
    play_formula = canonical_formula(FormulaKind.APPLICATION, application=play)
    save_formula = canonical_formula(FormulaKind.APPLICATION, application=save)
    alternate_formula = canonical_formula(
        FormulaKind.ANY,
        children=(play_formula, save_formula),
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


def test_formula_and_constraint_states_preserve_world_correlation() -> None:
    """Exact formulas retain complementary application guards."""

    peers = tuple(
        ConventionApplicationCoordinate(
            source_transition=0,
            historical_actor=0,
            outer_observer=1,
            rule="Focused Clue",
            meaning=meaning,
            subject_kind="card",
            subject_id=4,
            guard=SymbolicGuard(f"{meaning}-guard", frozenset({world})),
        )
        for meaning, world in (("Play", 1), ("Save", 2))
    )
    leaves = tuple(
        canonical_formula(FormulaKind.APPLICATION, application=peer) for peer in peers
    )
    all_formula = canonical_formula(
        FormulaKind.ALL,
        children=leaves,
    )
    any_formula = canonical_formula(
        FormulaKind.ANY,
        children=leaves,
    )
    constraint = MeaningConstraint(
        constraint_id="exactly-one",
        applications=peers,
        minimum_true=1,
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
            formulas=(*leaves, all_formula, any_formula, constraint_formula),
            derived_beliefs=(
                DerivedBelief("all", "card", 4, all_formula.formula_id),
                DerivedBelief("any", "card", 4, any_formula.formula_id),
                DerivedBelief(
                    "constraint",
                    "card",
                    4,
                    constraint_formula.formula_id,
                ),
            ),
        ),
        evidence_boundary=1,
        surviving_worlds=frozenset({1, 2}),
    )

    assert compilation.formula_states[all_formula.formula_id] is ApplicationState.FALSE
    assert compilation.formula_states[any_formula.formula_id] is ApplicationState.TRUE
    assert (
        compilation.formula_states[constraint_formula.formula_id]
        is ApplicationState.TRUE
    )
    assert set(compilation.active_beliefs) == {"any", "constraint"}


def test_compilation_preserves_correlated_diagnoses_and_merges_equal_signatures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Equal semantic worlds share a guard without synthesizing mixed diagnoses."""

    monkeypatch.setattr(
        semantic_compiler,
        "_semantic_signature_hash",
        lambda _: "adversarial-collision",
    )
    play = ConventionApplicationCoordinate(
        source_transition=0,
        historical_actor=0,
        outer_observer=1,
        rule="Focused Clue",
        meaning="Play",
        subject_kind="card",
        subject_id=4,
        guard=SymbolicGuard("play-worlds", frozenset({1, 3})),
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
    play_formula = canonical_formula(FormulaKind.APPLICATION, application=play)
    save_formula = canonical_formula(FormulaKind.APPLICATION, application=save)

    compilation = compile_convention_program(
        ConventionProgram(
            applications=(
                ConventionApplicationSpec(play),
                ConventionApplicationSpec(save),
            ),
            formulas=(play_formula, save_formula),
            derived_beliefs=(
                DerivedBelief("play-belief", "card", 4, play_formula.formula_id),
                DerivedBelief("save-belief", "card", 4, save_formula.formula_id),
                DerivedBelief(
                    "play-path",
                    "card",
                    4,
                    play_formula.formula_id,
                    DerivedBeliefKind.PLAY_CONNECTION,
                ),
                DerivedBelief(
                    "play-obligation",
                    "card",
                    5,
                    play_formula.formula_id,
                    DerivedBeliefKind.CONNECTION_OBLIGATION,
                ),
            ),
            classifications=(
                ClassificationSpec(
                    "action-7",
                    follow_formula_id=play_formula.formula_id,
                    violation_formula_id=save_formula.formula_id,
                ),
            ),
        ),
        evidence_boundary=1,
        surviving_worlds=frozenset({1, 2, 3}),
    )

    assert len(compilation.diagnoses) == 2
    play_diagnosis, save_diagnosis = compilation.diagnoses
    assert play_diagnosis.physical_guard.worlds == frozenset({1, 3})
    assert set(play_diagnosis.active_beliefs) == {
        "play-belief",
        "play-path",
        "play-obligation",
    }
    assert set(play_diagnosis.play_connections) == {"play-path"}
    assert set(play_diagnosis.connection_obligations) == {"play-obligation"}
    assert play_diagnosis.classifications["action-7"].follow
    assert not play_diagnosis.classifications["action-7"].violation
    assert save_diagnosis.physical_guard.worlds == frozenset({2})
    assert play_diagnosis.physical_guard.name != save_diagnosis.physical_guard.name
    assert set(save_diagnosis.active_beliefs) == {"save-belief"}
    assert not save_diagnosis.classifications["action-7"].follow
    assert save_diagnosis.classifications["action-7"].violation
    assert not compilation.consensus.applications
    assert not compilation.consensus.active_beliefs
    assert not compilation.aggregate_classifications["action-7"].follow
    assert compilation.aggregate_classifications["action-7"].violation

    reversed_rows = compile_convention_program(
        ConventionProgram(
            applications=tuple(reversed(compilation.program.applications)),
            formulas=tuple(reversed(compilation.program.formulas)),
            derived_beliefs=tuple(reversed(compilation.program.derived_beliefs)),
            classifications=compilation.program.classifications,
        ),
        evidence_boundary=1,
        surviving_worlds=frozenset({3, 2, 1}),
    )
    assert reversed_rows.diagnoses == compilation.diagnoses
    assert reversed_rows.consensus == compilation.consensus
    assert (
        reversed_rows.aggregate_classifications == compilation.aggregate_classifications
    )


def test_semantic_signature_label_survives_unrelated_world_retraction() -> None:
    """A retained exact signature keeps its stable diagnosis label."""

    earlier = ConventionApplicationCoordinate(
        source_transition=0,
        historical_actor=0,
        outer_observer=1,
        rule="Focused Clue",
        meaning="Play",
        subject_kind="card",
        subject_id=4,
        guard=SymbolicGuard("earlier-signature", frozenset({1})),
    )
    retained = ConventionApplicationCoordinate(
        source_transition=0,
        historical_actor=0,
        outer_observer=1,
        rule="Focused Clue",
        meaning="Save",
        subject_kind="card",
        subject_id=4,
        guard=SymbolicGuard("retained-signature", frozenset({2})),
    )
    historical = compile_convention_program(
        ConventionProgram(
            applications=(
                ConventionApplicationSpec(earlier),
                ConventionApplicationSpec(retained),
            ),
        ),
        evidence_boundary=1,
        surviving_worlds=frozenset({1, 2}),
    )
    retained_label = next(
        diagnosis.physical_guard.name
        for diagnosis in historical.diagnoses
        if diagnosis.physical_guard.worlds == frozenset({2})
    )

    hindsight = historical.with_evidence(
        evidence_boundary=2,
        surviving_worlds=frozenset({2}),
    )

    assert hindsight.diagnoses[0].physical_guard.name == retained_label


def test_requested_outputs_define_the_minimum_complete_semantic_partition() -> None:
    """Unrequested differences merge without dropping declared semantic values."""

    shared_play = ConventionApplicationCoordinate(
        source_transition=0,
        historical_actor=0,
        outer_observer=1,
        rule="Focused Clue",
        meaning="Play",
        subject_kind="card",
        subject_id=4,
        guard=SymbolicGuard("shared-play", frozenset({1, 2})),
    )
    unrequested_save = ConventionApplicationCoordinate(
        source_transition=0,
        historical_actor=0,
        outer_observer=1,
        rule="Focused Clue",
        meaning="Save",
        subject_kind="card",
        subject_id=4,
        guard=SymbolicGuard("world-one-save", frozenset({1})),
    )
    play_formula = canonical_formula(
        FormulaKind.APPLICATION,
        application=shared_play,
    )
    false_formula = canonical_formula(FormulaKind.FALSE)
    compilation = compile_convention_program(
        ConventionProgram(
            applications=(
                ConventionApplicationSpec(shared_play),
                ConventionApplicationSpec(unrequested_save),
            ),
            formulas=(play_formula, false_formula),
            classifications=(
                ClassificationSpec(
                    "focused-clue-play",
                    follow_formula_id=play_formula.formula_id,
                    violation_formula_id=false_formula.formula_id,
                    classification_kind=ClassificationKind.RULE_LEVEL,
                ),
            ),
            semantic_values=(
                SemanticValueSpec("focus-is-play", play_formula.formula_id),
            ),
            outputs=DiagnosisOutputSpec(
                applications=(shared_play,),
                classifications=("focused-clue-play",),
                semantic_values=("focus-is-play",),
            ),
        ),
        evidence_boundary=1,
        surviving_worlds=frozenset({1, 2}),
    )

    assert len(compilation.diagnoses) == 1
    diagnosis = compilation.diagnoses[0]
    assert diagnosis.physical_guard.worlds == frozenset({1, 2})
    assert set(diagnosis.applications) == {shared_play}
    assert diagnosis.semantic_values == {"focus-is-play": True}
    assert (
        diagnosis.classifications["focused-clue-play"].classification_kind
        is ClassificationKind.RULE_LEVEL
    )


def test_exact_solver_is_invariant_to_branch_and_query_policy() -> None:
    """Permitted exact policies match the bounded canonical partition."""

    play = ConventionApplicationCoordinate(
        source_transition=0,
        historical_actor=0,
        outer_observer=1,
        rule="Focused Clue",
        meaning="Play",
        subject_kind="card",
        subject_id=4,
        guard=SymbolicGuard("play-worlds", frozenset({1, 3})),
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
    play_formula = canonical_formula(FormulaKind.APPLICATION, application=play)
    save_formula = canonical_formula(FormulaKind.APPLICATION, application=save)
    program = ConventionProgram(
        applications=(
            ConventionApplicationSpec(play),
            ConventionApplicationSpec(save),
        ),
        formulas=(play_formula, save_formula),
        derived_beliefs=(
            DerivedBelief("play-belief", "card", 4, play_formula.formula_id),
            DerivedBelief("save-belief", "card", 4, save_formula.formula_id),
        ),
        classifications=(
            ClassificationSpec(
                "action-7",
                play_formula.formula_id,
                save_formula.formula_id,
            ),
        ),
    )
    canonical = semantic_compiler._compile_convention_program(
        program,
        evidence_boundary=1,
        surviving_worlds=frozenset({1, 2, 3}),
        previous=None,
        solver_policy=semantic_compiler._ExactSolverPolicy(),
    )
    alternate = semantic_compiler._compile_convention_program(
        program,
        evidence_boundary=1,
        surviving_worlds=frozenset({1, 2, 3}),
        previous=None,
        solver_policy=semantic_compiler._ExactSolverPolicy(
            branch_order=(3, 2, 1),
            query_mode=semantic_compiler._ExactQueryMode.SEPARATE,
        ),
    )

    assert alternate.diagnoses == canonical.diagnoses
    assert alternate.consensus == canonical.consensus
    assert alternate.aggregate_classifications == canonical.aggregate_classifications
    assert {
        (
            diagnosis.physical_guard.worlds,
            frozenset(diagnosis.active_beliefs),
            diagnosis.classifications["action-7"].follow,
            diagnosis.classifications["action-7"].violation,
        )
        for diagnosis in canonical.diagnoses
    } == {
        (frozenset({1, 3}), frozenset({"play-belief"}), True, False),
        (frozenset({2}), frozenset({"save-belief"}), False, True),
    }


def test_selected_classification_matches_full_projection_without_diagnoses() -> None:
    """Selected mode returns only exact witness/exhaustion classification."""

    follow = ConventionApplicationCoordinate(
        source_transition=0,
        historical_actor=0,
        outer_observer=1,
        rule="Focused Clue",
        meaning="Play",
        subject_kind="action",
        subject_id=7,
        guard=SymbolicGuard("follow-world", frozenset({1})),
    )
    violation = ConventionApplicationCoordinate(
        source_transition=0,
        historical_actor=0,
        outer_observer=1,
        rule="Good Touch",
        meaning="Violation",
        subject_kind="action",
        subject_id=7,
        guard=SymbolicGuard("violation-world", frozenset({2})),
    )
    follow_formula = canonical_formula(FormulaKind.APPLICATION, application=follow)
    violation_formula = canonical_formula(
        FormulaKind.APPLICATION, application=violation
    )
    program = ConventionProgram(
        applications=(
            ConventionApplicationSpec(follow),
            ConventionApplicationSpec(violation),
        ),
        formulas=(follow_formula, violation_formula),
        classifications=(
            ClassificationSpec(
                "action-7",
                follow_formula_id=follow_formula.formula_id,
                violation_formula_id=violation_formula.formula_id,
            ),
        ),
    )

    full = compile_convention_program(
        program,
        evidence_boundary=1,
        surviving_worlds=frozenset({1, 2}),
    )
    selected = compile_selected_classification(
        program,
        evidence_boundary=1,
        surviving_worlds=frozenset({1, 2}),
        classification_id="action-7",
    )

    assert selected == full.aggregate_classifications["action-7"]
    assert not hasattr(selected, "diagnoses")


def test_only_a_universal_violation_disables_its_action_wide_semantics() -> None:
    """A Mistaken Action is proven before all of its derived meaning is disabled."""

    universal_violation = ConventionApplicationCoordinate(
        source_transition=0,
        historical_actor=0,
        outer_observer=1,
        rule="Good Touch",
        meaning="Violation",
        subject_kind="action",
        subject_id=7,
        guard=SymbolicGuard("universal-violation", frozenset({1, 2})),
    )
    ambiguous_violation = ConventionApplicationCoordinate(
        source_transition=1,
        historical_actor=1,
        outer_observer=1,
        rule="Good Touch",
        meaning="Violation",
        subject_kind="action",
        subject_id=8,
        guard=SymbolicGuard("ambiguous-violation", frozenset({1})),
    )
    universal_formula = canonical_formula(
        FormulaKind.APPLICATION,
        application=universal_violation,
    )
    ambiguous_formula = canonical_formula(
        FormulaKind.APPLICATION,
        application=ambiguous_violation,
    )
    false_formula = canonical_formula(FormulaKind.FALSE)
    literal = LiteralFact("accepted-transition-0", "transition", 0)
    grounded = GroundedFact("revealed-card-4", "card", 4)
    compilation = compile_convention_program(
        ConventionProgram(
            literal_facts=(literal,),
            grounded_facts=(grounded,),
            applications=(
                ConventionApplicationSpec(universal_violation),
                ConventionApplicationSpec(ambiguous_violation),
            ),
            formulas=(universal_formula, ambiguous_formula, false_formula),
            derived_beliefs=(
                DerivedBelief(
                    "mistaken-connection",
                    "card",
                    4,
                    universal_formula.formula_id,
                    DerivedBeliefKind.PLAY_CONNECTION,
                ),
                DerivedBelief(
                    "alternative-meaning",
                    "card",
                    5,
                    ambiguous_formula.formula_id,
                ),
            ),
            classifications=(
                ClassificationSpec(
                    "action-7",
                    false_formula.formula_id,
                    universal_formula.formula_id,
                ),
                ClassificationSpec(
                    "action-8",
                    false_formula.formula_id,
                    ambiguous_formula.formula_id,
                ),
            ),
            semantic_values=(
                SemanticValueSpec(
                    "mistaken-obligation",
                    universal_formula.formula_id,
                ),
            ),
            mistaken_action_candidates=(
                MistakenActionCandidate(0, universal_formula.formula_id),
                MistakenActionCandidate(1, ambiguous_formula.formula_id),
            ),
        ),
        evidence_boundary=2,
        surviving_worlds=frozenset({1, 2}),
    )

    assert set(compilation.mistaken_actions) == {0}
    assert all(
        isinstance(action, MistakenAction)
        for action in compilation.mistaken_actions.values()
    )
    assert all(
        isinstance(candidate, MistakenActionCandidate)
        for candidate in compilation.program.mistaken_action_candidates
    )
    assert compilation.applications[universal_violation].state is ApplicationState.FALSE
    assert (
        compilation.applications[ambiguous_violation].state
        is ApplicationState.UNRESOLVED
    )
    assert "mistaken-connection" not in compilation.active_beliefs
    assert "alternative-meaning" in compilation.active_beliefs
    assert all(
        not diagnosis.classifications["action-7"].follow
        and not diagnosis.classifications["action-7"].violation
        and not diagnosis.semantic_values["mistaken-obligation"]
        for diagnosis in compilation.diagnoses
    )
    assert compilation.literal_facts == {literal.fact_id: literal}
    assert compilation.grounded_facts == {grounded.fact_id: grounded}
    assert compilation.program.literal_facts == (literal,)
    assert compilation.program.grounded_facts == (grounded,)


def test_mistaken_actions_cascade_through_authorized_exception_dependencies() -> None:
    """One universal mistake can expose another without collapsing alternatives."""

    first_violation = ConventionApplicationCoordinate(
        source_transition=0,
        historical_actor=0,
        outer_observer=2,
        rule="Good Touch",
        meaning="Violation",
        subject_kind="action",
        subject_id=7,
        guard=SymbolicGuard("first-violation", frozenset({1, 2})),
    )
    authorized_exception = ConventionApplicationCoordinate(
        source_transition=0,
        historical_actor=0,
        outer_observer=2,
        rule="Save Principle",
        meaning="Authorized Exception",
        subject_kind="action",
        subject_id=8,
        guard=SymbolicGuard("authorized-exception", frozenset({1, 2})),
    )
    second_violation = ConventionApplicationCoordinate(
        source_transition=1,
        historical_actor=1,
        outer_observer=2,
        rule="Good Touch",
        meaning="Violation",
        subject_kind="action",
        subject_id=8,
        guard=SymbolicGuard("second-violation", frozenset({1, 2})),
    )
    alternative_follow = ConventionApplicationCoordinate(
        source_transition=2,
        historical_actor=2,
        outer_observer=2,
        rule="Focused Clue",
        meaning="Play",
        subject_kind="action",
        subject_id=9,
        guard=SymbolicGuard("alternative-follow", frozenset({1})),
    )
    alternative_violation = ConventionApplicationCoordinate(
        source_transition=2,
        historical_actor=2,
        outer_observer=2,
        rule="Good Touch",
        meaning="Violation",
        subject_kind="action",
        subject_id=9,
        guard=SymbolicGuard("alternative-violation", frozenset({2})),
    )
    application_formulas = tuple(
        canonical_formula(FormulaKind.APPLICATION, application=application)
        for application in (
            first_violation,
            authorized_exception,
            second_violation,
            alternative_follow,
            alternative_violation,
        )
    )
    (
        first_violation_formula,
        authorized_exception_formula,
        second_violation_formula,
        alternative_follow_formula,
        alternative_violation_formula,
    ) = application_formulas
    no_exception = MeaningConstraint(
        "no-authorized-exception",
        (authorized_exception,),
        minimum_true=0,
        maximum_true=0,
    )
    no_exception_formula = canonical_formula(
        FormulaKind.MEANING_CONSTRAINT,
        reference=no_exception.constraint_id,
    )
    second_mistake_formula = canonical_formula(
        FormulaKind.ALL,
        children=(second_violation_formula, no_exception_formula),
    )
    alternate_justification = canonical_formula(
        FormulaKind.ANY,
        children=(first_violation_formula, alternative_follow_formula),
    )
    false_formula = canonical_formula(FormulaKind.FALSE)
    literal = LiteralFact("accepted-transition-1", "transition", 1)
    grounded = GroundedFact("public-reveal-5", "card", 5)

    compilation = compile_convention_program(
        ConventionProgram(
            literal_facts=(literal,),
            grounded_facts=(grounded,),
            applications=tuple(
                ConventionApplicationSpec(application)
                for application in (
                    first_violation,
                    authorized_exception,
                    second_violation,
                    alternative_follow,
                    alternative_violation,
                )
            ),
            meaning_constraints=(no_exception,),
            formulas=(
                *application_formulas,
                no_exception_formula,
                second_mistake_formula,
                alternate_justification,
                false_formula,
            ),
            derived_beliefs=(
                DerivedBelief(
                    "alternate-justification-belief",
                    "card",
                    4,
                    alternate_justification.formula_id,
                ),
                DerivedBelief(
                    "second-obligation",
                    "card",
                    5,
                    second_mistake_formula.formula_id,
                    DerivedBeliefKind.CONNECTION_OBLIGATION,
                ),
                DerivedBelief(
                    "genuine-alternative",
                    "card",
                    6,
                    alternative_follow_formula.formula_id,
                ),
            ),
            classifications=(
                ClassificationSpec(
                    "action-7",
                    false_formula.formula_id,
                    first_violation_formula.formula_id,
                ),
                ClassificationSpec(
                    "action-8",
                    authorized_exception_formula.formula_id,
                    second_mistake_formula.formula_id,
                ),
                ClassificationSpec(
                    "action-9",
                    alternative_follow_formula.formula_id,
                    alternative_violation_formula.formula_id,
                ),
            ),
            mistaken_action_candidates=(
                MistakenActionCandidate(0, first_violation_formula.formula_id),
                MistakenActionCandidate(1, second_mistake_formula.formula_id),
            ),
        ),
        evidence_boundary=3,
        surviving_worlds=frozenset({1, 2}),
    )

    assert set(compilation.mistaken_actions) == {0, 1}
    assert "alternate-justification-belief" in compilation.active_beliefs
    assert "second-obligation" not in compilation.active_beliefs
    assert "genuine-alternative" in compilation.active_beliefs
    assert compilation.literal_facts == {literal.fact_id: literal}
    assert compilation.grounded_facts == {grounded.fact_id: grounded}
    assert len(compilation.diagnoses) == 2
    assert all(
        not diagnosis.classifications[action].follow
        and not diagnosis.classifications[action].violation
        for diagnosis in compilation.diagnoses
        for action in ("action-7", "action-8")
    )
    assert not compilation.aggregate_classifications["action-9"].follow
    assert compilation.aggregate_classifications["action-9"].violation
    assert not compilation.consensus.classifications["action-9"].follow
    assert not compilation.consensus.classifications["action-9"].violation
    assert (
        compile_selected_classification(
            compilation.program,
            evidence_boundary=3,
            surviving_worlds=frozenset({1, 2}),
            classification_id="action-8",
        )
        == compilation.aggregate_classifications["action-8"]
    )


def test_mistaken_action_proof_must_be_a_hierarchy_resolved_violation() -> None:
    """Rule-level meaning cannot bypass priority and authorized exceptions."""

    rule_violation = ConventionApplicationCoordinate(
        source_transition=0,
        historical_actor=0,
        outer_observer=1,
        rule="Good Touch",
        meaning="Violation",
        subject_kind="action",
        subject_id=7,
        guard=SymbolicGuard("rule-level-only", frozenset({1})),
    )
    violation_formula = canonical_formula(
        FormulaKind.APPLICATION,
        application=rule_violation,
    )
    false_formula = canonical_formula(FormulaKind.FALSE)
    program = ConventionProgram(
        applications=(ConventionApplicationSpec(rule_violation),),
        formulas=(violation_formula, false_formula),
        classifications=(
            ClassificationSpec(
                "good-touch-action-7",
                false_formula.formula_id,
                violation_formula.formula_id,
                ClassificationKind.RULE_LEVEL,
            ),
        ),
        mistaken_action_candidates=(
            MistakenActionCandidate(0, violation_formula.formula_id),
        ),
    )

    with pytest.raises(ValueError, match="hierarchy-resolved violation"):
        compile_convention_program(
            program,
            evidence_boundary=1,
            surviving_worlds=frozenset({1}),
        )


def test_mistaken_action_proof_must_belong_to_the_candidate_transition() -> None:
    """One action cannot borrow another action's universal violation proof."""

    foreign_violation = ConventionApplicationCoordinate(
        source_transition=1,
        historical_actor=1,
        outer_observer=0,
        rule="Good Touch",
        meaning="Violation",
        subject_kind="action",
        subject_id=8,
        guard=SymbolicGuard("foreign-violation", frozenset({1})),
    )
    violation_formula = canonical_formula(
        FormulaKind.APPLICATION,
        application=foreign_violation,
    )
    false_formula = canonical_formula(FormulaKind.FALSE)
    program = ConventionProgram(
        applications=(ConventionApplicationSpec(foreign_violation),),
        formulas=(violation_formula, false_formula),
        classifications=(
            ClassificationSpec(
                "action-8",
                false_formula.formula_id,
                violation_formula.formula_id,
            ),
        ),
        mistaken_action_candidates=(
            MistakenActionCandidate(0, violation_formula.formula_id),
        ),
    )

    with pytest.raises(ValueError, match="candidate transition"):
        compile_convention_program(
            program,
            evidence_boundary=2,
            surviving_worlds=frozenset({1}),
        )


def test_compilation_rejects_a_proven_record_as_an_unresolved_candidate() -> None:
    """Only candidate declarations may enter universal proof evaluation."""

    violation = ConventionApplicationCoordinate(
        source_transition=0,
        historical_actor=0,
        outer_observer=1,
        rule="Good Touch",
        meaning="Violation",
        subject_kind="action",
        subject_id=7,
        guard=SymbolicGuard("violation", frozenset({1})),
    )
    violation_formula = canonical_formula(
        FormulaKind.APPLICATION,
        application=violation,
    )
    false_formula = canonical_formula(FormulaKind.FALSE)
    program = ConventionProgram(
        applications=(ConventionApplicationSpec(violation),),
        formulas=(violation_formula, false_formula),
        classifications=(
            ClassificationSpec(
                "action-7",
                false_formula.formula_id,
                violation_formula.formula_id,
            ),
        ),
        mistaken_action_candidates=(
            MistakenAction(0, violation_formula.formula_id),
        ),
    )

    with pytest.raises(ValueError, match="candidate declaration"):
        compile_convention_program(
            program,
            evidence_boundary=1,
            surviving_worlds=frozenset({1}),
        )


def test_selected_classification_slices_to_its_witness_formulas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selected mode does not evaluate unrelated diagnostic formula roots."""

    selected_application = ConventionApplicationCoordinate(
        source_transition=0,
        historical_actor=0,
        outer_observer=1,
        rule="Focused Clue",
        meaning="Play",
        subject_kind="action",
        subject_id=7,
        guard=SymbolicGuard("selected-follow", frozenset({1})),
    )
    unrelated_application = ConventionApplicationCoordinate(
        source_transition=0,
        historical_actor=0,
        outer_observer=1,
        rule="Good Touch",
        meaning="Future Play",
        subject_kind="card",
        subject_id=4,
        guard=SymbolicGuard("unrelated-diagnostic", frozenset({1})),
    )
    selected_formula = canonical_formula(
        FormulaKind.APPLICATION,
        application=selected_application,
    )
    unrelated_formula = canonical_formula(
        FormulaKind.APPLICATION,
        application=unrelated_application,
    )
    false_formula = canonical_formula(FormulaKind.FALSE)
    program = ConventionProgram(
        applications=(
            ConventionApplicationSpec(selected_application),
            ConventionApplicationSpec(unrelated_application),
        ),
        formulas=(selected_formula, unrelated_formula, false_formula),
        derived_beliefs=(
            DerivedBelief(
                "unrelated-belief",
                "card",
                4,
                unrelated_formula.formula_id,
            ),
        ),
        classifications=(
            ClassificationSpec(
                "selected-action",
                selected_formula.formula_id,
                false_formula.formula_id,
            ),
        ),
    )
    original = semantic_compiler._formula_true_worlds

    def reject_unrelated_formula(formula_id: str, *args, **kwargs):
        if formula_id == unrelated_formula.formula_id:
            raise AssertionError("selected mode evaluated an unrelated formula")
        return original(formula_id, *args, **kwargs)

    monkeypatch.setattr(
        semantic_compiler,
        "_formula_true_worlds",
        reject_unrelated_formula,
    )

    selected = compile_selected_classification(
        program,
        evidence_boundary=1,
        surviving_worlds=frozenset({1}),
        classification_id="selected-action",
    )

    assert selected.follow
    assert not selected.violation


def test_later_evidence_resolves_a_correlated_composite_without_leaf_resolution() -> (
    None
):
    """A formula changes when evidence removes its only unsupported world."""

    applications = tuple(
        ConventionApplicationCoordinate(
            source_transition=0,
            historical_actor=0,
            outer_observer=1,
            rule="Focused Clue",
            meaning=meaning,
            subject_kind="card",
            subject_id=4,
            guard=SymbolicGuard(f"{meaning}-guard", frozenset({world})),
        )
        for meaning, world in (("Play", 1), ("Save", 2))
    )
    leaves = tuple(
        canonical_formula(FormulaKind.APPLICATION, application=application)
        for application in applications
    )
    formula = canonical_formula(FormulaKind.ANY, children=leaves)
    historical = compile_convention_program(
        ConventionProgram(
            applications=tuple(
                ConventionApplicationSpec(application) for application in applications
            ),
            formulas=(*leaves, formula),
            derived_beliefs=(
                DerivedBelief("supported", "card", 4, formula.formula_id),
            ),
        ),
        evidence_boundary=1,
        surviving_worlds=frozenset({1, 2, 3}),
    )

    hindsight = historical.with_evidence(
        evidence_boundary=2,
        surviving_worlds=frozenset({1, 2}),
    )

    assert all(
        application.state is ApplicationState.UNRESOLVED
        for application in hindsight.applications.values()
    )
    assert historical.formula_states[formula.formula_id] is ApplicationState.UNRESOLVED
    assert hindsight.formula_states[formula.formula_id] is ApplicationState.TRUE
    assert hindsight.reevaluated_formula_ids == {formula.formula_id}


def test_canonical_formulas_flatten_deduplicate_and_fold_safely() -> None:
    """Equivalent formulas share one safely reduced canonical node."""

    facts = tuple(
        canonical_formula(FormulaKind.LITERAL_FACT, reference=f"fact-{index}")
        for index in range(3)
    )
    nested = canonical_formula(FormulaKind.ANY, children=(facts[0], facts[1]))
    flattened = canonical_formula(
        FormulaKind.ANY,
        children=(nested, facts[1], facts[2]),
    )
    direct = canonical_formula(FormulaKind.ANY, children=facts)
    true_node = canonical_formula(FormulaKind.TRUE)
    false_node = canonical_formula(FormulaKind.FALSE)

    assert flattened == direct
    assert (
        canonical_formula(FormulaKind.ALL, children=(true_node, facts[0])) == facts[0]
    )
    assert canonical_formula(FormulaKind.ALL, children=(false_node, facts[0])) == (
        false_node
    )
    assert (
        canonical_formula(FormulaKind.ANY, children=(false_node, facts[0])) == facts[0]
    )
    assert (
        canonical_formula(FormulaKind.ANY, children=(true_node, facts[0])) == true_node
    )


def test_compilation_rejects_meaning_constraints_over_nonpeer_applications() -> None:
    """Meaning Constraints can relate only meanings at one semantic coordinate."""

    applications = tuple(
        ConventionApplicationCoordinate(
            source_transition=0,
            historical_actor=0,
            outer_observer=1,
            rule=rule,
            meaning="Play",
            subject_kind="card",
            subject_id=4,
            guard=SymbolicGuard(f"{rule}-guard", frozenset({1})),
        )
        for rule in ("Focused Clue", "Good Touch")
    )
    program = ConventionProgram(
        applications=tuple(
            ConventionApplicationSpec(application) for application in applications
        ),
        meaning_constraints=(MeaningConstraint("not-peers", applications, 0, 1),),
    )

    with pytest.raises(ValueError, match="peer"):
        compile_convention_program(
            program,
            evidence_boundary=1,
            surviving_worlds=frozenset({1}),
        )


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
