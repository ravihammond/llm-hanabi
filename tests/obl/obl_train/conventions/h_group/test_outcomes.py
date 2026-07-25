"""Public outcome-mode behavior for HSM evaluation."""

from __future__ import annotations

from dataclasses import fields

import jax
import jax.numpy as jnp

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group.contract import (
    MAX_ACTIONS,
    ExactStatus,
    HSMEvaluationFailureCategory,
    empty_hsm_result,
)
from obl.obl_train.conventions.h_group.outcomes import (
    full_diagnostic_outcome,
    selected_action_outcome,
)


def _standard_deck_order() -> list[tuple[int, int]]:
    deck: list[tuple[int, int]] = []
    for color in range(5):
        for rank, copies in enumerate((3, 2, 2, 2, 1)):
            deck.extend([(color, rank)] * copies)
    return deck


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
                exact_status=ExactStatus.EXACT_TRUSTED,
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
                result.replace(action_classification=classification),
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
                exact_status=ExactStatus.EXACT_TRUSTED,
            )
            result = result.replace(
                solver_diagnostics=result.solver_diagnostics.replace(
                    retained_interpretation_count=jnp.asarray(0, dtype=jnp.int32)
                )
            )
            return full_diagnostic_outcome(result, request)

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
                exact_status=ExactStatus.EXACT_TRUSTED,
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
