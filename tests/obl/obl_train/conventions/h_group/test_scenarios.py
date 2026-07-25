"""Chronological public-API scenario harness tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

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
    HSMEvaluationRequest,
    empty_hsm_result,
)
from obl.obl_train.conventions.h_group.scenarios import (
    ChronologicalScenario,
    make_transition_sequence,
    run_scenario,
)
from obl.obl_train.conventions.h_group.outcomes import full_diagnostic_outcome


def _boundary_zero_game() -> BoundaryZeroGame:
    return BoundaryZeroGame(
        num_players=jnp.asarray(3, dtype=jnp.int8),
        hand_size=jnp.asarray(5, dtype=jnp.int8),
        first_player=jnp.asarray(0, dtype=jnp.int8),
        initial_hand_valid=jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.bool_),
        initial_hand_identity=jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.uint8),
        draw_pile_valid=jnp.zeros((MAX_CARDS,), dtype=jnp.bool_),
        draw_pile_identity=jnp.zeros((MAX_CARDS,), dtype=jnp.uint8),
    )


def _transition(kind: ActionKind, card_id: int = -1) -> CanonicalTransition:
    return CanonicalTransition(
        action_kind=jnp.asarray(kind, dtype=jnp.uint8),
        card_id=jnp.asarray(card_id, dtype=jnp.int8),
        target_player=jnp.asarray(-1, dtype=jnp.int8),
        clue_value=jnp.asarray(-1, dtype=jnp.int8),
        clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
    )


def _request() -> HSMEvaluationRequest:
    legal_action_mask = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[:31].set(True)
    return HSMEvaluationRequest(
        target_boundary=jnp.asarray(1, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(2, dtype=jnp.int16),
        perspective_player=jnp.asarray(2, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=legal_action_mask,
        semantic_profile=semantic_profile_from_config({"HSM_ENABLE_MCVP": True}),
    )


class _ScenarioImplementation:
    def initialize_archive(self, generation_id, boundary_zero_game):
        return {
            "generation_id": generation_id,
            "boundary_zero_game": boundary_zero_game,
            "transitions": [],
        }

    def record_transition(self, archive, transition):
        return {**archive, "transitions": [*archive["transitions"], transition]}

    def admit_grounded_repair(self, archive, repair):
        raise AssertionError("scenario contains no repairs")

    def evaluate_hsm(
        self,
        archive,
        request,
        *,
        output_mode,
        selected_action_id,
    ):
        del output_mode, selected_action_id
        assert len(archive["transitions"]) == 2
        result = empty_hsm_result(
            generation_id=archive["generation_id"],
            request=request,
            exact_status=ExactStatus.EXACT_TRUSTED,
        )
        return full_diagnostic_outcome(result, request)


def _scenario() -> ChronologicalScenario:
    request = _request()
    return ChronologicalScenario(
        generation_id=jnp.asarray(41, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
        transitions=make_transition_sequence(
            (_transition(ActionKind.PLAY, 0), _transition(ActionKind.DISCARD, 6))
        ),
        request=request,
        expected_result=empty_hsm_result(
            generation_id=jnp.asarray(41, dtype=jnp.uint32),
            request=request,
            exact_status=ExactStatus.EXACT_TRUSTED,
        ),
    )


def test_chronological_scenario_runs_from_boundary_zero_through_public_api() -> None:
    """Scenarios append ordered actions and evaluate declared replay coordinates."""

    scenario = _scenario()
    result = run_scenario(_ScenarioImplementation(), scenario)

    assert int(result.target_boundary) == 1
    assert int(result.evidence_boundary) == 2
    assert int(result.perspective_player) == 2
    assert all(hasattr(leaf, "dtype") for leaf in jax.tree_util.tree_leaves(scenario))


def test_scenario_comparison_checks_every_hsm_result_leaf() -> None:
    """A difference in structural diagnostics must fail like semantic output."""

    scenario = _scenario()
    diagnostics = scenario.expected_result.capacity_diagnostics.replace(
        transition_count=jnp.asarray(99, dtype=jnp.int16)
    )
    expected = scenario.expected_result.replace(capacity_diagnostics=diagnostics)

    with pytest.raises(AssertionError, match="capacity_diagnostics"):
        run_scenario(
            _ScenarioImplementation(),
            scenario.replace(expected_result=expected),
        )


def test_scenario_comparison_rejects_a_result_leaf_with_the_wrong_dtype() -> None:
    """Fixed result schemas include each public leaf's numeric dtype."""

    scenario = _scenario()
    expected = scenario.expected_result.replace(
        exact_status=jnp.asarray(ExactStatus.EXACT_TRUSTED, dtype=jnp.int16)
    )

    with pytest.raises(AssertionError, match="dtype"):
        run_scenario(
            _ScenarioImplementation(),
            scenario.replace(expected_result=expected),
        )
