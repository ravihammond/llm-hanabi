"""Public-operation tests for the authority-neutral HSM boundary."""

from __future__ import annotations

import inspect

import jax.numpy as jnp

from obl.obl_train.hsm import api
from obl.obl_train.hsm.config import semantic_profile_from_config
from obl.obl_train.hsm.contract import (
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

    def evaluate_hsm(self, archive, request):
        self.calls.append(("evaluate", request))
        return empty_hsm_result(
            generation_id=archive["generation_id"],
            request=request,
            exact_status=ExactStatus.EXACT_TRUSTED,
        )


def test_public_surface_exposes_one_explicit_semantic_evaluation_operation() -> None:
    """The unified operation names every coordinate in the production contract."""

    parameters = inspect.signature(api.evaluate_hsm).parameters

    assert {
        "archive",
        "target_boundary",
        "evidence_boundary",
        "perspective_player",
        "legal_action_mask",
        "semantic_profile",
    }.issubset(parameters)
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
    result = api.evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(1, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=semantic_profile_from_config({}),
    )

    assert [call[0] for call in implementation.calls] == [
        "initialize",
        "record",
        "repair",
        "evaluate",
    ]
    assert int(result.generation_id) == 9
    assert int(result.target_boundary) == 1
