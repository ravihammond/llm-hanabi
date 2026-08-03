"""Public outcome-mode behavior for HSM evaluation."""

from __future__ import annotations

from dataclasses import fields

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group.contract import (
    MAX_ACTIONS,
    MAX_DIAGNOSES,
    MAX_DIAGNOSIS_GUARD_CLAUSES,
    MAX_HAND_SIZE,
    MAX_TRANSITIONS,
    HSMEvaluationPhase,
    HSMEvaluationFailureCategory,
    HSMInvariantDefect,
    HSMSemanticCoordinateKind,
    empty_hsm_result,
)
from obl.obl_train.conventions.h_group.outcomes import (
    empty_full_diagnostic_computation,
    full_diagnostic_outcome,
    require_full_diagnostic_success,
    selected_action_outcome,
)


def _standard_deck_order() -> list[tuple[int, int]]:
    deck: list[tuple[int, int]] = []
    for color in range(5):
        for rank, copies in enumerate((3, 2, 2, 2, 1)):
            deck.extend([(color, rank)] * copies)
    return deck


def _zero_diagnosis_computation(result):
    """Build an explicit no-diagnosis candidate for failure-policy tests."""

    return empty_full_diagnostic_computation(result)


def _single_diagnosis_computation(result):
    """Build an explicit coherent one-diagnosis bounded test adapter."""

    computation = empty_full_diagnostic_computation(result)
    return computation.replace(
        diagnoses=computation.diagnoses.replace(
            count=jnp.asarray(1, dtype=jnp.int32),
            valid=computation.diagnoses.valid.at[0].set(True),
            physical_guard=computation.diagnoses.physical_guard.replace(
                count=computation.diagnoses.physical_guard.count.at[0].set(1),
                valid=computation.diagnoses.physical_guard.valid.at[0, 0].set(True),
                physical_feasibility_proven=(
                    computation.diagnoses.physical_guard.physical_feasibility_proven.at[
                        0, 0
                    ].set(True)
                ),
            ),
        )
    )


def test_boundary_zero_exposes_complete_full_and_selected_action_outcomes() -> None:
    """Both static modes publish complete, disjoint outcomes with exact parity."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(159, dtype=jnp.uint32),
        boundary_zero_game=h_group.boundary_zero_from_deck_order(
            _standard_deck_order(),
            num_players=2,
        ),
    )
    common = {
        "target_boundary": jnp.asarray(0, dtype=jnp.int16),
        "evidence_boundary": jnp.asarray(0, dtype=jnp.int16),
        "perspective_player": jnp.asarray(0, dtype=jnp.int8),
        "action_count": jnp.asarray(21, dtype=jnp.int8),
        "noop_action_id": jnp.asarray(20, dtype=jnp.int8),
        "legal_action_mask": jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        "semantic_profile": h_group.semantic_profile_from_config({}),
    }

    full = h_group.evaluate_hsm(
        implementation,
        archive,
        output_mode=h_group.FullDiagnosticMode(),
        **common,
    )
    selected = h_group.evaluate_hsm(
        implementation,
        archive,
        output_mode=h_group.SelectedActionMode(),
        selected_action_id=jnp.asarray(0, dtype=jnp.int8),
        **common,
    )

    assert isinstance(full, h_group.HSMFullDiagnosticOutcome)
    assert bool(full.success_valid) is True
    assert bool(full.failure_valid) is False
    assert int(full.success.diagnoses.count) >= 1
    assert bool(full.success.diagnoses.valid[0])
    diagnoses = full.success.diagnoses
    assert diagnoses.card_notes.valid.shape == (MAX_DIAGNOSES, MAX_HAND_SIZE)
    assert diagnoses.action_classification.rule_follow_mask.shape == (
        MAX_DIAGNOSES,
        9,
        MAX_ACTIONS,
    )
    assert diagnoses.convention_applications.valid.shape == (
        MAX_DIAGNOSES,
        MAX_TRANSITIONS,
    )
    assert diagnoses.physical_guard.valid.shape == (
        MAX_DIAGNOSES,
        MAX_DIAGNOSIS_GUARD_CLAUSES,
    )
    assert diagnoses.physical_guard.application_valid.shape == (
        MAX_DIAGNOSES,
        MAX_DIAGNOSIS_GUARD_CLAUSES,
        MAX_TRANSITIONS,
    )
    assert int(diagnoses.physical_guard.count[0]) >= 1
    assert bool(diagnoses.physical_guard.valid[0, 0])
    assert bool(diagnoses.physical_guard.physical_feasibility_proven[0, 0])
    assert not hasattr(diagnoses, "guard_decision_domain")
    assert not hasattr(diagnoses, "guard_identity_domain")

    assert isinstance(selected, h_group.HSMSelectedActionOutcome)
    assert bool(selected.success_valid) is True
    assert bool(selected.failure_valid) is False
    assert {field.name for field in fields(type(selected.success))}.isdisjoint(
        {
            "diagnoses",
            "signature",
            "guard",
            "consensus",
            "card_notes",
            "play_connections",
            "obligations",
            "solver_diagnostics",
            "capacity_diagnostics",
        }
    )
    classification = full.success.result.action_classification
    assert bool(selected.success.final_follow) == bool(
        classification.final_follow_mask[0]
    )
    assert bool(selected.success.final_violation) == bool(
        classification.final_violation_mask[0]
    )
    assert (
        bool(
            jnp.any(
                selected.success.rule_follow_mask & selected.success.rule_violation_mask
            )
        )
        is False
    )


def test_overlapping_classification_rows_publish_a_typed_failure() -> None:
    """A malformed Follow/Violation row cannot escape as partial success."""

    class _MalformedImplementation:
        def evaluate_hsm(
            self,
            archive,
            request,
            *,
            output_mode,
            selected_action_id,
        ):
            del output_mode, selected_action_id
            result = empty_hsm_result(
                generation_id=archive["generation_id"],
                request=request,
            )
            classification = result.action_classification.replace(
                available=jnp.asarray(True, dtype=jnp.bool_),
                rule_follow_mask=result.action_classification.rule_follow_mask.at[
                    0, 0
                ].set(True),
                rule_violation_mask=(
                    result.action_classification.rule_violation_mask.at[0, 0].set(True)
                ),
            )
            return full_diagnostic_outcome(
                _zero_diagnosis_computation(
                    result.replace(action_classification=classification)
                ),
                request,
            )

    outcome = h_group.evaluate_hsm(
        _MalformedImplementation(),
        {"generation_id": jnp.asarray(159, dtype=jnp.uint32)},
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
        output_mode=h_group.FullDiagnosticMode(),
    )

    assert bool(outcome.success_valid) is False
    assert bool(outcome.failure_valid) is True
    assert int(outcome.success.diagnoses.count) == 0
    assert (
        bool(
            jnp.any(
                outcome.success.diagnoses.action_classification.rule_follow_mask
                | outcome.success.diagnoses.action_classification.rule_violation_mask
            )
        )
        is False
    )
    assert (
        bool(
            jnp.any(
                outcome.success.consensus.action_classification.rule_follow_mask
                | outcome.success.consensus.action_classification.rule_violation_mask
            )
        )
        is False
    )
    assert int(outcome.failure.category) == int(
        HSMEvaluationFailureCategory.STRUCTURAL_INVARIANT_FAILURE
    )
    assert int(outcome.failure.invariant_failure.primary_defect) == int(
        HSMInvariantDefect.RULE_CLASSIFICATION_OVERLAP
    )
    assert int(outcome.failure.invariant_failure.count) == 1
    assert bool(outcome.failure.invariant_failure.valid[0])
    assert int(outcome.failure.invariant_failure.rule_index[0]) == 0
    assert int(outcome.failure.invariant_failure.subject_index[0]) == 0
    assert int(outcome.failure.generation_id) == 159
    assert int(outcome.failure.target_boundary) == 0
    assert int(outcome.failure.evidence_boundary) == 0
    assert int(outcome.failure.perspective_player) == 0
    assert int(outcome.failure.topology_id) == 2
    assert outcome.failure.capacity_manifest_id.shape == (32,)
    assert bool(jnp.any(outcome.failure.capacity_manifest_id))
    assert int(outcome.failure.semantic_program_id) == int(
        h_group.semantic_profile_from_config({}).profile_id
    )

    compiled_outcome = jax.jit(
        lambda target_boundary: h_group.evaluate_hsm(
            _MalformedImplementation(),
            {"generation_id": jnp.asarray(159, dtype=jnp.uint32)},
            target_boundary=target_boundary,
            evidence_boundary=target_boundary,
            perspective_player=jnp.asarray(0, dtype=jnp.int8),
            action_count=jnp.asarray(21, dtype=jnp.int8),
            noop_action_id=jnp.asarray(20, dtype=jnp.int8),
            legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
            semantic_profile=h_group.semantic_profile_from_config({}),
            output_mode=h_group.FullDiagnosticMode(),
        )
    )(jnp.asarray(0, dtype=jnp.int16))

    assert bool(compiled_outcome.success_valid) is False
    assert bool(compiled_outcome.failure_valid) is True
    assert int(compiled_outcome.failure.category) == int(
        HSMEvaluationFailureCategory.STRUCTURAL_INVARIANT_FAILURE
    )


def test_zero_diagnoses_publish_an_unsatisfiable_failure() -> None:
    """Reduction identities cannot be published as an empty HSM success."""

    class _UnsatisfiableImplementation:
        def evaluate_hsm(
            self,
            archive,
            request,
            *,
            output_mode,
            selected_action_id,
        ):
            del output_mode, selected_action_id
            result = empty_hsm_result(
                generation_id=archive["generation_id"],
                request=request,
            )
            result = result.replace(
                solver_diagnostics=result.solver_diagnostics.replace(
                    retained_interpretation_count=jnp.asarray(0, dtype=jnp.int32)
                )
            )
            return full_diagnostic_outcome(
                _zero_diagnosis_computation(result),
                request,
            )

    outcome = h_group.evaluate_hsm(
        _UnsatisfiableImplementation(),
        {"generation_id": jnp.asarray(159, dtype=jnp.uint32)},
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
        output_mode=h_group.FullDiagnosticMode(),
    )

    assert bool(outcome.success_valid) is False
    assert bool(outcome.failure_valid) is True
    assert int(outcome.success.diagnoses.count) == 0
    assert int(outcome.failure.category) == int(
        HSMEvaluationFailureCategory.SEMANTIC_PROGRAM_UNSATISFIABLE
    )
    assert int(outcome.failure.phase) == int(HSMEvaluationPhase.EXACT_SOLVING)
    assert int(outcome.failure.unsatisfiable_core.count) == 1
    assert bool(outcome.failure.unsatisfiable_core.subset_minimal)
    assert int(outcome.failure.unsatisfiable_core.coordinate_kind[0]) == int(
        HSMSemanticCoordinateKind.EVALUATION
    )
    assert int(outcome.failure.unsatisfiable_core.transition_index[0]) == -1


def test_missing_diagnosis_rows_for_a_retained_interpretation_is_typed() -> None:
    """A reducer/publication mismatch is structural, not an untyped failure."""

    request = h_group.HSMEvaluationRequest(
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    result = empty_hsm_result(
        generation_id=jnp.asarray(159, dtype=jnp.uint32),
        request=request,
    ).replace(
        solver_diagnostics=empty_hsm_result(
            generation_id=jnp.asarray(159, dtype=jnp.uint32),
            request=request,
        ).solver_diagnostics.replace(
            retained_interpretation_count=jnp.asarray(1, dtype=jnp.int32)
        )
    )

    outcome = full_diagnostic_outcome(
        _zero_diagnosis_computation(result),
        request,
    )

    assert not bool(outcome.success_valid)
    assert bool(outcome.failure_valid)
    assert int(outcome.failure.category) == int(
        HSMEvaluationFailureCategory.STRUCTURAL_INVARIANT_FAILURE
    )
    assert int(outcome.failure.invariant_failure.primary_defect) == int(
        HSMInvariantDefect.DIAGNOSIS_SET_EMPTY
    )
    assert int(outcome.failure.invariant_failure.count) == 1
    assert bool(outcome.failure.invariant_failure.valid[0])


def test_diagnosis_capacity_overflow_is_typed_and_publishes_no_partial_rows() -> None:
    """Exact overflow is a capacity failure, never a truncated success."""

    request = h_group.HSMEvaluationRequest(
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    result = empty_hsm_result(
        generation_id=jnp.asarray(159, dtype=jnp.uint32),
        request=request,
    )
    computation = empty_full_diagnostic_computation(result)
    diagnoses = computation.diagnoses.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=computation.diagnoses.valid.at[0].set(True),
        action_classification=(
            computation.diagnoses.action_classification.replace(
                rule_follow_mask=(
                    computation.diagnoses.action_classification.rule_follow_mask.at[
                        0, 0, 0
                    ].set(True)
                )
            )
        ),
    )

    outcome = full_diagnostic_outcome(
        computation.replace(
            diagnoses=diagnoses,
            capacity_exceeded=jnp.asarray(True),
        ),
        request,
    )

    assert not bool(outcome.success_valid)
    assert bool(outcome.failure_valid)
    assert int(outcome.failure.category) == int(
        HSMEvaluationFailureCategory.STRUCTURAL_INVARIANT_FAILURE
    )
    assert int(outcome.failure.invariant_failure.primary_defect) == int(
        HSMInvariantDefect.CAPACITY_EXCEEDED
    )
    assert int(outcome.success.diagnoses.count) == 0
    assert not bool(jnp.any(outcome.success.diagnoses.valid))
    assert not bool(
        jnp.any(outcome.success.diagnoses.action_classification.rule_follow_mask)
    )
    with pytest.raises(
        ValueError,
        match=r"HSM category 3; primary invariant defect 1",
    ):
        require_full_diagnostic_success(outcome, consumer="outcome test")


def test_structural_report_retains_every_overlapping_rule_coordinate() -> None:
    """A complete invariant report cannot collapse repeated defects by kind."""

    request = h_group.HSMEvaluationRequest(
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    result = empty_hsm_result(
        generation_id=jnp.asarray(159, dtype=jnp.uint32),
        request=request,
    )
    classification = result.action_classification.replace(
        available=jnp.asarray(True, dtype=jnp.bool_),
        rule_follow_mask=(
            result.action_classification.rule_follow_mask.at[0, 2]
            .set(True)
            .at[3, 7]
            .set(True)
        ),
        rule_violation_mask=(
            result.action_classification.rule_violation_mask.at[0, 2]
            .set(True)
            .at[3, 7]
            .set(True)
        ),
    )

    report = full_diagnostic_outcome(
        _zero_diagnosis_computation(
            result.replace(action_classification=classification)
        ),
        request,
    ).failure.invariant_failure

    assert int(report.count) == 2
    assert report.defect[:2].tolist() == [
        int(HSMInvariantDefect.RULE_CLASSIFICATION_OVERLAP),
        int(HSMInvariantDefect.RULE_CLASSIFICATION_OVERLAP),
    ]
    assert report.rule_index[:2].tolist() == [0, 3]
    assert report.subject_index[:2].tolist() == [2, 7]


def test_failure_preserves_legal_projection_and_never_invents_manifest_identity() -> (
    None
):
    """Malformed topology coordinates use inactive manifest padding."""

    legal = (
        jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[jnp.asarray([0, 3, 5])].set(True)
    )
    request = h_group.HSMEvaluationRequest(
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(22, dtype=jnp.int8),
        noop_action_id=jnp.asarray(21, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    result = empty_hsm_result(
        generation_id=jnp.asarray(159, dtype=jnp.uint32),
        request=request,
    ).replace(
        solver_diagnostics=empty_hsm_result(
            generation_id=jnp.asarray(159, dtype=jnp.uint32),
            request=request,
        ).solver_diagnostics.replace(
            retained_interpretation_count=jnp.asarray(0, dtype=jnp.int32)
        )
    )

    failure = full_diagnostic_outcome(
        _zero_diagnosis_computation(result),
        request,
    ).failure

    assert int(failure.topology_id) == 0
    assert not bool(jnp.any(failure.capacity_manifest_id))
    assert jnp.array_equal(failure.legal_action_mask, legal)


def test_impossible_observer_card_domain_publishes_a_privacy_safe_core() -> None:
    """Observer evidence contradiction names an opaque card, not its identity."""

    request = h_group.HSMEvaluationRequest(
        target_boundary=jnp.asarray(2, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(3, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    result = empty_hsm_result(
        generation_id=jnp.asarray(159, dtype=jnp.uint32),
        request=request,
    )
    result = result.replace(
        card_notes=result.card_notes.replace(
            valid=result.card_notes.valid.at[0].set(True),
            stable_card_id=result.card_notes.stable_card_id.at[0].set(17),
        ),
        solver_diagnostics=result.solver_diagnostics.replace(
            retained_interpretation_count=jnp.asarray(1, dtype=jnp.int32)
        ),
    )

    outcome = full_diagnostic_outcome(
        _zero_diagnosis_computation(result),
        request,
    )

    assert not bool(outcome.success_valid)
    assert int(outcome.failure.category) == int(
        HSMEvaluationFailureCategory.OBSERVER_EVIDENCE_UNSATISFIABLE
    )
    assert int(outcome.failure.phase) == int(HSMEvaluationPhase.ARCHIVE_PROJECTION)
    assert int(outcome.failure.unsatisfiable_core.count) == 1
    assert int(outcome.failure.unsatisfiable_core.coordinate_kind[0]) == int(
        HSMSemanticCoordinateKind.STABLE_CARD
    )
    assert int(outcome.failure.unsatisfiable_core.subject_index[0]) == 17
    assert int(outcome.failure.unsatisfiable_core.evidence_boundary[0]) == 3
    assert not hasattr(outcome.failure.unsatisfiable_core, "identity")
    assert not hasattr(outcome.failure.unsatisfiable_core, "identity_mask")


def test_observer_core_uses_lexicographically_first_stable_card_coordinate() -> None:
    """Result row order cannot choose among independently contradictory facts."""

    request = h_group.HSMEvaluationRequest(
        target_boundary=jnp.asarray(2, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(3, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    result = empty_hsm_result(
        generation_id=jnp.asarray(159, dtype=jnp.uint32),
        request=request,
    )
    result = result.replace(
        card_notes=result.card_notes.replace(
            valid=result.card_notes.valid.at[:2].set(True),
            stable_card_id=result.card_notes.stable_card_id.at[:2].set(
                jnp.asarray([17, 4], dtype=jnp.int8)
            ),
        )
    )

    core = full_diagnostic_outcome(
        _zero_diagnosis_computation(result),
        request,
    ).failure.unsatisfiable_core

    assert int(core.count) == 1
    assert int(core.subject_index[0]) == 4


def test_failure_payload_agrees_across_jit_vmap_scan_and_batch_positions() -> None:
    """Compilation and batching cannot change category, core, or coordinates."""

    request = h_group.HSMEvaluationRequest(
        target_boundary=jnp.asarray(2, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(3, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    def fail(generation_id, card_id):
        result = empty_hsm_result(
            generation_id=generation_id,
            request=request,
        )
        result = result.replace(
            card_notes=result.card_notes.replace(
                valid=result.card_notes.valid.at[0].set(True),
                stable_card_id=result.card_notes.stable_card_id.at[0].set(card_id),
            ),
            solver_diagnostics=result.solver_diagnostics.replace(
                retained_interpretation_count=jnp.asarray(1, dtype=jnp.int32)
            ),
        )
        return full_diagnostic_outcome(
            _zero_diagnosis_computation(result),
            request,
        ).failure

    eager = fail(jnp.asarray(5, dtype=jnp.uint32), jnp.asarray(9, dtype=jnp.int8))
    compiled = jax.jit(fail)(
        jnp.asarray(5, dtype=jnp.uint32), jnp.asarray(9, dtype=jnp.int8)
    )
    generation_ids = jnp.asarray([5, 8], dtype=jnp.uint32)
    card_ids = jnp.asarray([9, 4], dtype=jnp.int8)
    batched = jax.vmap(fail)(generation_ids, card_ids)
    _, scanned = jax.lax.scan(
        lambda carry, values: (carry, fail(values[0], values[1])),
        None,
        (generation_ids, card_ids),
    )

    assert jax.tree_util.tree_all(jax.tree.map(jnp.array_equal, eager, compiled))
    assert batched.category.tolist() == scanned.category.tolist()
    assert (
        batched.unsatisfiable_core.subject_index[:, 0].tolist()
        == scanned.unsatisfiable_core.subject_index[:, 0].tolist()
        == [9, 4]
    )
    assert jnp.array_equal(
        batched.capacity_manifest_id,
        scanned.capacity_manifest_id,
    )


def test_universal_violation_remains_a_satisfiable_success() -> None:
    """A universal Mistaken Action is meaning, not logical unsatisfiability."""

    request = h_group.HSMEvaluationRequest(
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    result = empty_hsm_result(
        generation_id=jnp.asarray(159, dtype=jnp.uint32),
        request=request,
    )
    result = result.replace(
        action_classification=result.action_classification.replace(
            available=jnp.asarray(True, dtype=jnp.bool_),
            final_violation_mask=(
                result.action_classification.final_violation_mask.at[0].set(True)
            ),
        )
    )

    outcome = full_diagnostic_outcome(
        _single_diagnosis_computation(result),
        request,
    )

    assert bool(outcome.success_valid)
    assert not bool(outcome.failure_valid)
    assert bool(outcome.success.result.action_classification.final_violation_mask[0])
    assert int(outcome.success.diagnoses.count) == 1


def test_selected_action_failure_publishes_no_partial_classification() -> None:
    """A failed selected-action outcome contains only padded classification."""

    class _MalformedSelectedImplementation:
        def evaluate_hsm(
            self,
            archive,
            request,
            *,
            output_mode,
            selected_action_id,
        ):
            assert isinstance(output_mode, h_group.SelectedActionMode)
            assert selected_action_id is not None
            result = empty_hsm_result(
                generation_id=archive["generation_id"],
                request=request,
            )
            classification = result.action_classification.replace(
                available=jnp.asarray(True, dtype=jnp.bool_),
                rule_follow_mask=result.action_classification.rule_follow_mask.at[
                    0, 0
                ].set(True),
                rule_violation_mask=(
                    result.action_classification.rule_violation_mask.at[0, 0].set(True)
                ),
            )
            return selected_action_outcome(
                result.replace(action_classification=classification),
                request,
                selected_action_id,
            )

    outcome = h_group.evaluate_hsm(
        _MalformedSelectedImplementation(),
        {"generation_id": jnp.asarray(159, dtype=jnp.uint32)},
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
        output_mode=h_group.SelectedActionMode(),
        selected_action_id=jnp.asarray(0, dtype=jnp.int8),
    )

    assert bool(outcome.success_valid) is False
    assert bool(outcome.failure_valid) is True
    assert bool(outcome.success.final_follow) is False
    assert bool(outcome.success.final_violation) is False
    assert (
        bool(
            jnp.any(
                outcome.success.rule_follow_mask | outcome.success.rule_violation_mask
            )
        )
        is False
    )
    assert int(outcome.failure.category) == int(
        HSMEvaluationFailureCategory.STRUCTURAL_INVARIANT_FAILURE
    )
