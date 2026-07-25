"""Chronological public-API scenario format and comparison harness."""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
from flax import struct

from .api import (
    HSMImplementation,
    evaluate_hsm,
    initialize_archive,
    record_transition,
)
from .contract import (
    MAX_TRANSITIONS,
    NULL_CARD_ID,
    NULL_CLUE_VALUE,
    NULL_PLAYER_ID,
    BoundaryZeroGame,
    CanonicalTransition,
    FullDiagnosticMode,
    HSMEvaluationRequest,
    HSMResult,
)


@struct.dataclass
class CanonicalTransitionSequence:
    """Canonically padded chronological Canonical Transition tape.

    Attributes:
        count: Number of accepted transitions in the valid prefix.
        valid: Validity mask over the fixed transition axis.
        action_kind: Numeric action kind for each transition.
        card_id: Guarded Stable Card ID payload for each transition.
        target_player: Guarded clue-recipient payload for each transition.
        clue_value: Guarded zero-based clue value for each transition.
        clue_is_color: Whether each guarded clue payload names a color.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    action_kind: jnp.ndarray
    card_id: jnp.ndarray
    target_player: jnp.ndarray
    clue_value: jnp.ndarray
    clue_is_color: jnp.ndarray

    def transition_at(self, index: int) -> CanonicalTransition:
        """Return one scalar transition from the valid prefix.

        Args:
            index: Zero-based position in the valid transition prefix.

        Returns:
            The Canonical Transition stored at the selected position.
        """

        return CanonicalTransition(
            action_kind=self.action_kind[index],
            card_id=self.card_id[index],
            target_player=self.target_player[index],
            clue_value=self.clue_value[index],
            clue_is_color=self.clue_is_color[index],
        )


@struct.dataclass
class ChronologicalScenario:
    """One Boundary-0 history, evaluation coordinate, and complete result.

    Attributes:
        generation_id: Nonzero Archive Generation ID for the scenario.
        boundary_zero_game: Authority-neutral Boundary-0 physical game.
        transitions: Accepted actions ordered chronologically.
        request: Declared evaluation boundary and perspective coordinates.
        expected_result: Complete independently specified HSM Result.
    """

    generation_id: jnp.ndarray
    boundary_zero_game: BoundaryZeroGame
    transitions: CanonicalTransitionSequence
    request: HSMEvaluationRequest
    expected_result: HSMResult


def make_transition_sequence(
    transitions: Sequence[CanonicalTransition],
) -> CanonicalTransitionSequence:
    """Pack chronological transitions into the fixed public scenario shape.

    Args:
        transitions: Accepted actions ordered from Boundary 0 onward.

    Returns:
        A numeric fixed-shape transition sequence with canonical padding.

    Raises:
        ValueError: If more than 108 accepted transitions are supplied.
    """

    if len(transitions) > MAX_TRANSITIONS:
        raise ValueError(
            f"a scenario supports at most {MAX_TRANSITIONS} Canonical Transitions"
        )

    valid = jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_)
    action_kind = jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.uint8)
    card_id = jnp.full((MAX_TRANSITIONS,), NULL_CARD_ID, dtype=jnp.int8)
    target_player = jnp.full((MAX_TRANSITIONS,), NULL_PLAYER_ID, dtype=jnp.int8)
    clue_value = jnp.full((MAX_TRANSITIONS,), NULL_CLUE_VALUE, dtype=jnp.int8)
    clue_is_color = jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_)

    for index, transition in enumerate(transitions):
        valid = valid.at[index].set(True)
        action_kind = action_kind.at[index].set(transition.action_kind)
        card_id = card_id.at[index].set(transition.card_id)
        target_player = target_player.at[index].set(transition.target_player)
        clue_value = clue_value.at[index].set(transition.clue_value)
        clue_is_color = clue_is_color.at[index].set(transition.clue_is_color)

    return CanonicalTransitionSequence(
        count=jnp.asarray(len(transitions), dtype=jnp.int16),
        valid=valid,
        action_kind=action_kind,
        card_id=card_id,
        target_player=target_player,
        clue_value=clue_value,
        clue_is_color=clue_is_color,
    )


def assert_hsm_results_equal(actual: HSMResult, expected: HSMResult) -> None:
    """Compare every leaf in two complete HSM Results.

    Args:
        actual: Result returned by the implementation under test.
        expected: Independently specified scenario result.

    Raises:
        AssertionError: If structures or any numeric leaves differ.
    """

    actual_with_paths, actual_tree = jax.tree_util.tree_flatten_with_path(actual)
    expected_with_paths, expected_tree = jax.tree_util.tree_flatten_with_path(expected)
    if actual_tree != expected_tree:
        raise AssertionError(
            f"HSM Result structures differ: {actual_tree} != {expected_tree}"
        )

    for (actual_path, actual_leaf), (expected_path, expected_leaf) in zip(
        actual_with_paths,
        expected_with_paths,
        strict=True,
    ):
        if actual_path != expected_path:
            raise AssertionError(
                "HSM Result paths differ: "
                f"{jax.tree_util.keystr(actual_path)} != "
                f"{jax.tree_util.keystr(expected_path)}"
            )
        path = jax.tree_util.keystr(actual_path)
        if actual_leaf.shape != expected_leaf.shape:
            raise AssertionError(
                f"HSM Result shape differs at {path}: "
                f"{actual_leaf.shape} != {expected_leaf.shape}"
            )
        if actual_leaf.dtype != expected_leaf.dtype:
            raise AssertionError(
                f"HSM Result dtype differs at {path}: "
                f"{actual_leaf.dtype} != {expected_leaf.dtype}"
            )
        if not bool(jnp.array_equal(actual_leaf, expected_leaf)):
            raise AssertionError(
                f"HSM Result differs at {path}: {actual_leaf!r} != {expected_leaf!r}"
            )


def run_scenario(
    implementation: HSMImplementation,
    scenario: ChronologicalScenario,
) -> HSMResult:
    """Run one chronological scenario solely through public HSM operations.

    Args:
        implementation: HSM backend exercised by the scenario.
        scenario: Boundary-0 game, chronological history, and expected result.

    Returns:
        The backend's complete HSM Result after successful comparison.

    Raises:
        AssertionError: If the actual result differs from the expected result.
    """

    archive = initialize_archive(
        implementation,
        generation_id=scenario.generation_id,
        boundary_zero_game=scenario.boundary_zero_game,
    )
    for index in range(int(scenario.transitions.count)):
        archive = record_transition(
            implementation,
            archive,
            scenario.transitions.transition_at(index),
        )

    request = scenario.request
    outcome = evaluate_hsm(
        implementation,
        archive,
        target_boundary=request.target_boundary,
        evidence_boundary=request.evidence_boundary,
        perspective_player=request.perspective_player,
        action_count=request.action_count,
        noop_action_id=request.noop_action_id,
        legal_action_mask=request.legal_action_mask,
        semantic_profile=request.semantic_profile,
        output_mode=FullDiagnosticMode(),
    )
    if not bool(outcome.success_valid):
        raise AssertionError(
            f"HSM scenario failed with category {int(outcome.failure.category)}"
        )
    actual = outcome.success.result
    assert_hsm_results_equal(actual, scenario.expected_result)
    return actual
