"""Public-operation tests for the authority-neutral HSM boundary."""

from __future__ import annotations

import inspect
from typing import get_overloads

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group import api
from obl.obl_train.conventions.h_group.config import semantic_profile_from_config
from obl.obl_train.conventions.h_group.contract import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    ActionKind,
    BoundaryZeroGame,
    CanonicalTransition,
    ExactStatus,
    GroundedRepair,
    empty_hsm_result,
)
from obl.obl_train.conventions.h_group.outcomes import full_diagnostic_outcome


def _boundary_zero_game() -> BoundaryZeroGame:
    return BoundaryZeroGame(
        num_players=jnp.asarray(2, dtype=jnp.int8),
        hand_size=jnp.asarray(5, dtype=jnp.int8),
        first_player=jnp.asarray(0, dtype=jnp.int8),
        initial_hand_valid=jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.bool_),
        initial_hand_identity=jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.uint8),
        draw_pile_valid=jnp.zeros((MAX_CARDS,), dtype=jnp.bool_),
        draw_pile_identity=jnp.zeros((MAX_CARDS,), dtype=jnp.uint8),
    )


class _RecordingImplementation:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def initialize_archive(self, generation_id, boundary_zero_game):
        self.calls.append(("initialize", boundary_zero_game))
        return {"generation_id": generation_id}

    def record_transition(self, archive, transition):
        self.calls.append(("record", transition))
        return archive

    def admit_grounded_repair(self, archive, repair):
        self.calls.append(("repair", repair))
        return archive

    def evaluate_hsm(
        self,
        archive,
        request,
        *,
        output_mode,
        selected_action_id,
    ):
        self.calls.append(("evaluate", (request, output_mode, selected_action_id)))
        result = empty_hsm_result(
            generation_id=archive["generation_id"],
            request=request,
            exact_status=ExactStatus.EXACT_TRUSTED,
        )
        return full_diagnostic_outcome(result, request)


def test_public_surface_exposes_one_explicit_semantic_evaluation_operation() -> None:
    """The unified operation names every coordinate in the canonical contract."""

    parameters = inspect.signature(api.evaluate_hsm).parameters

    assert {
        "archive",
        "target_boundary",
        "evidence_boundary",
        "perspective_player",
        "legal_action_mask",
        "semantic_profile",
        "output_mode",
        "selected_action_id",
    }.issubset(parameters)
    assert parameters["output_mode"].default is inspect.Parameter.empty
    assert len(get_overloads(api.evaluate_hsm)) == 2
    assert [name for name in dir(api) if name.startswith("evaluate_")] == [
        "evaluate_hsm"
    ]


def test_public_operations_dispatch_through_one_authority_neutral_contract() -> None:
    """A backend can serve all operations without workflow-specific result types."""

    implementation = _RecordingImplementation()
    archive = api.initialize_archive(
        implementation,
        generation_id=jnp.asarray(9, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    transition = CanonicalTransition(
        action_kind=jnp.asarray(ActionKind.PLAY, dtype=jnp.uint8),
        card_id=jnp.asarray(0, dtype=jnp.int8),
        target_player=jnp.asarray(-1, dtype=jnp.int8),
        clue_value=jnp.asarray(-1, dtype=jnp.int8),
        clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
    )
    archive = api.record_transition(implementation, archive, transition)
    repair = GroundedRepair(
        generation_id=jnp.asarray(9, dtype=jnp.uint32),
        available_from_boundary=jnp.asarray(1, dtype=jnp.int16),
        card_id=jnp.asarray(0, dtype=jnp.int8),
        allowed_identity_mask=jnp.asarray(1, dtype=jnp.uint32),
        excluded_identity_mask=jnp.asarray(0, dtype=jnp.uint32),
    )
    archive = api.admit_grounded_repair(implementation, archive, repair)
    outcome = api.evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(1, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=semantic_profile_from_config({}),
        output_mode=api.FullDiagnosticMode(),
    )
    result = outcome.success.result
    _, output_mode, selected_action_id = implementation.calls[-1][1]

    assert isinstance(result, api.HSMResult)
    assert [call[0] for call in implementation.calls] == [
        "initialize",
        "record",
        "repair",
        "evaluate",
    ]
    assert isinstance(output_mode, api.FullDiagnosticMode)
    assert selected_action_id is None
    assert int(result.generation_id) == 9
    assert int(result.target_boundary) == 1


def test_action_time_record_is_a_detached_projection_of_one_current_result() -> None:
    """Selected action-time meaning is captured without semantic reevaluation."""

    implementation = _RecordingImplementation()
    archive = api.initialize_archive(
        implementation,
        generation_id=jnp.asarray(9, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    outcome = api.evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=semantic_profile_from_config({}),
        output_mode=api.FullDiagnosticMode(),
    )
    result = outcome.success.result
    classification = result.action_classification.replace(
        available=jnp.asarray(True, dtype=jnp.bool_),
        final_follow_mask=result.action_classification.final_follow_mask.at[3].set(
            True
        ),
        rule_follow_mask=result.action_classification.rule_follow_mask.at[2, 3].set(
            True
        ),
        semantic_evidence_mask=result.action_classification.semantic_evidence_mask.at[
            3, 1
        ].set(True),
    )
    result = result.replace(action_classification=classification)

    record = api.capture_action_time_classification(
        result,
        selected_action_id=jnp.asarray(3, dtype=jnp.int8),
    )
    changed = result.replace(
        action_classification=classification.replace(
            final_follow_mask=classification.final_follow_mask.at[3].set(False)
        )
    )

    assert [call[0] for call in implementation.calls] == ["initialize", "evaluate"]
    assert bool(record.final_follow)
    assert bool(record.rule_follow_mask[2])
    assert bool(record.semantic_evidence_mask[1])
    assert not bool(changed.action_classification.final_follow_mask[3])
    assert bool(record.final_follow)
    assert all(
        getattr(leaf, "dtype", None) is not None
        for leaf in jax.tree_util.tree_leaves(record)
    )


def test_action_time_record_rejects_hindsight_and_non_actor_results() -> None:
    """Only an actor's equal-boundary result can become action-time meaning."""

    implementation = _RecordingImplementation()
    archive = api.initialize_archive(
        implementation,
        generation_id=jnp.asarray(9, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    outcome = api.evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=semantic_profile_from_config({}),
        output_mode=api.FullDiagnosticMode(),
    )
    hindsight = outcome.success.result

    with pytest.raises(ValueError, match="equal target and evidence"):
        api.capture_action_time_classification(
            hindsight.replace(
                action_classification=hindsight.action_classification.replace(
                    available=jnp.asarray(True, dtype=jnp.bool_)
                )
            ),
            selected_action_id=jnp.asarray(3, dtype=jnp.int8),
        )
    with pytest.raises(ValueError, match="acting-player"):
        api.capture_action_time_classification(
            hindsight.replace(evidence_boundary=hindsight.target_boundary),
            selected_action_id=jnp.asarray(3, dtype=jnp.int8),
        )


def test_action_time_record_rejects_noop() -> None:
    """Acting-player NOOP never becomes an action-time classification."""

    implementation = _RecordingImplementation()
    archive = api.initialize_archive(
        implementation,
        generation_id=jnp.asarray(9, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    outcome = api.evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=semantic_profile_from_config({}),
        output_mode=api.FullDiagnosticMode(),
    )
    result = outcome.success.result
    result = result.replace(
        action_classification=result.action_classification.replace(
            available=jnp.asarray(True, dtype=jnp.bool_)
        )
    )

    with pytest.raises(ValueError, match="NOOP"):
        api.capture_action_time_classification(
            result,
            selected_action_id=jnp.asarray(20, dtype=jnp.int8),
        )
