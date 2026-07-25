"""Deferred synthetic-contract seam for non-normative Willflame comparisons."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp

from . import api
from .api import HSMImplementation
from .config import semantic_profile_from_config
from .contract import MAX_ACTIONS, BoundaryZeroGame, HSMEvaluationRequest, HSMResult
from .scenarios import CanonicalTransitionSequence, make_transition_sequence
from .workflow_adapters import (
    JAXMARLHSMAdapter,
    boundary_zero_from_deck_order,
    canonical_action_count,
    canonical_transition_from_action_id,
)


@dataclass(frozen=True)
class WillflameComparisonScenario:
    """Repository-owned chronological input for one deferred comparison.

    Attributes:
        scenario_id: Stable synthetic fixture identifier.
        generation_id: Opaque archive generation identifier.
        boundary_zero_game: Normalized initial physical game.
        transitions: Chronological canonical transition sequence.
        request: Complete HSM evaluation coordinate and options.
    """

    scenario_id: str
    generation_id: jnp.ndarray
    boundary_zero_game: BoundaryZeroGame
    transitions: CanonicalTransitionSequence
    request: HSMEvaluationRequest


@dataclass(frozen=True)
class WillflameComparisonRecord:
    """HSM output and separately retained synthetic partner classifications.

    Attributes:
        hsm_result: Normative repository HSM result.
        partner_follow_mask: Synthetic partner follow classifications.
        partner_violation_mask: Synthetic partner violation classifications.
        follow_disagreement_mask: Actions whose follow classification differs.
        violation_disagreement_mask: Actions whose violation classification differs.
    """

    hsm_result: HSMResult
    partner_follow_mask: jnp.ndarray
    partner_violation_mask: jnp.ndarray
    follow_disagreement_mask: jnp.ndarray
    violation_disagreement_mask: jnp.ndarray


def translate_willflame_comparison_scenario(
    fixture: Mapping[str, Any],
) -> WillflameComparisonScenario:
    """Translate a versioned synthetic fixture into the chronological contract.

    The fixture uses repository Canonical Action IDs and JAXMARL-colored Deck
    Order. It is deliberately not a parser for a real Willflame installation or
    replay format.

    Args:
        fixture: Versioned synthetic comparison fixture.

    Returns:
        Validated chronological scenario using repository-owned contracts.

    Raises:
        ValueError: If the fixture schema, history, or coordinates are invalid.
    """

    if fixture.get("schema_version") != 1:
        raise ValueError("comparison fixture schema_version must be 1")
    scenario_id = fixture.get("scenario_id")
    if not isinstance(scenario_id, str) or not scenario_id:
        raise ValueError("comparison fixture requires a scenario_id")
    try:
        generation_id = int(fixture["generation_id"])
        num_players = int(fixture["num_players"])
        target_boundary = int(fixture["target_boundary"])
        evidence_boundary = int(fixture["evidence_boundary"])
        perspective_player = int(fixture["perspective_player"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("comparison fixture has invalid scalar coordinates") from exc
    if generation_id <= 0:
        raise ValueError("comparison fixture generation_id must be nonzero")

    raw_deck = fixture.get("deck_order")
    if not isinstance(raw_deck, list):
        raise ValueError("comparison fixture requires a Deck Order list")
    boundary_zero = boundary_zero_from_deck_order(
        raw_deck,
        num_players=num_players,
    )
    adapter = JAXMARLHSMAdapter()
    history = adapter.initialize_history(
        generation_id=generation_id,
        deck_order=raw_deck,
        num_players=num_players,
        source_id=f"synthetic:{scenario_id}",
    )
    raw_action_ids = fixture.get("canonical_action_ids")
    if not isinstance(raw_action_ids, list):
        raise ValueError("comparison fixture requires canonical_action_ids")
    transitions = []
    for raw_action_id in raw_action_ids:
        try:
            action_id = int(raw_action_id)
        except (TypeError, ValueError) as exc:
            raise ValueError("comparison action IDs must be integers") from exc
        transition = canonical_transition_from_action_id(history.archive, action_id)
        transitions.append(transition)
        history = adapter.record_action(history, action_id=action_id)

    transition_count = len(transitions)
    if (
        target_boundary < 0
        or target_boundary > transition_count
        or evidence_boundary < target_boundary
        or evidence_boundary > transition_count
    ):
        raise ValueError("comparison boundaries are outside the chronological prefix")
    if perspective_player < 0 or perspective_player >= num_players:
        raise ValueError("comparison perspective must name a live seat")

    hand_size = int(boundary_zero.hand_size)
    action_count = canonical_action_count(num_players, hand_size)
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
    raw_legal_ids = fixture.get("legal_action_ids")
    if not isinstance(raw_legal_ids, list):
        raise ValueError("comparison fixture requires legal_action_ids")
    for raw_action_id in raw_legal_ids:
        try:
            action_id = int(raw_action_id)
        except (TypeError, ValueError) as exc:
            raise ValueError("comparison legal action IDs must be integers") from exc
        if action_id < 0 or action_id >= action_count - 1:
            raise ValueError("comparison legal action ID is outside acting geometry")
        legal = legal.at[action_id].set(True)

    request = HSMEvaluationRequest(
        target_boundary=jnp.asarray(target_boundary, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(evidence_boundary, dtype=jnp.int16),
        perspective_player=jnp.asarray(perspective_player, dtype=jnp.int8),
        action_count=jnp.asarray(action_count, dtype=jnp.int8),
        noop_action_id=jnp.asarray(action_count - 1, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=semantic_profile_from_config(
            {"HSM_ENABLE_MCVP": bool(fixture.get("enable_mcvp", False))}
        ),
    )
    return WillflameComparisonScenario(
        scenario_id=scenario_id,
        generation_id=jnp.asarray(generation_id, dtype=jnp.uint32),
        boundary_zero_game=boundary_zero,
        transitions=make_transition_sequence(transitions),
        request=request,
    )


def run_willflame_comparison(
    implementation: HSMImplementation,
    scenario: WillflameComparisonScenario,
    synthetic_partner: Callable[[dict[str, Any]], Mapping[str, Any]],
) -> WillflameComparisonRecord:
    """Run HSM first, then retain a stubbed partner response as comparison data.

    Partner output cannot alter the scenario, HSM request, HSM result, or any
    normative expectation. This function has no Willflame runtime dependency.

    Args:
        implementation: HSM implementation used for normative evaluation.
        scenario: Validated chronological synthetic scenario.
        synthetic_partner: Stub invoked with the translated partner request.

    Returns:
        Normative result, partner masks, and disagreement masks.

    Raises:
        ValueError: If the synthetic partner response violates its contract.
    """

    archive = api.initialize_archive(
        implementation,
        generation_id=scenario.generation_id,
        boundary_zero_game=scenario.boundary_zero_game,
    )
    transition_payload = []
    for index in range(int(scenario.transitions.count)):
        transition = scenario.transitions.transition_at(index)
        archive = api.record_transition(implementation, archive, transition)
        transition_payload.append(
            {
                "action_kind": int(transition.action_kind),
                "card_id": int(transition.card_id),
                "target_player": int(transition.target_player),
                "clue_value": int(transition.clue_value),
                "clue_is_color": bool(transition.clue_is_color),
            }
        )

    request = scenario.request
    outcome = api.evaluate_hsm(
        implementation,
        archive,
        target_boundary=request.target_boundary,
        evidence_boundary=request.evidence_boundary,
        perspective_player=request.perspective_player,
        action_count=request.action_count,
        noop_action_id=request.noop_action_id,
        legal_action_mask=request.legal_action_mask,
        semantic_profile=request.semantic_profile,
        output_mode=api.FullDiagnosticMode(),
    )
    if not bool(outcome.success_valid):
        raise ValueError(
            f"HSM evaluation failed with category {int(outcome.failure.category)}"
        )
    hsm_result = outcome.success.result
    partner_request = {
        "schema_version": 1,
        "scenario_id": scenario.scenario_id,
        "num_players": int(scenario.boundary_zero_game.num_players),
        "hand_size": int(scenario.boundary_zero_game.hand_size),
        "target_boundary": int(request.target_boundary),
        "evidence_boundary": int(request.evidence_boundary),
        "perspective_player": int(request.perspective_player),
        "transitions": transition_payload,
        "legal_action_ids": jnp.flatnonzero(request.legal_action_mask).tolist(),
    }
    response = synthetic_partner(partner_request)
    follow, violation = _partner_masks(
        response,
        scenario_id=scenario.scenario_id,
        action_count=int(request.action_count),
    )
    classification = hsm_result.action_classification
    return WillflameComparisonRecord(
        hsm_result=hsm_result,
        partner_follow_mask=follow,
        partner_violation_mask=violation,
        follow_disagreement_mask=jnp.logical_xor(
            follow, classification.final_follow_mask
        ),
        violation_disagreement_mask=jnp.logical_xor(
            violation, classification.final_violation_mask
        ),
    )


def _partner_masks(
    response: Mapping[str, Any],
    *,
    scenario_id: str,
    action_count: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    if response.get("schema_version") != 1:
        raise ValueError("synthetic partner response schema_version must be 1")
    if response.get("scenario_id") != scenario_id:
        raise ValueError("synthetic partner response scenario_id mismatches request")

    masks = []
    for field in ("follow_action_ids", "violation_action_ids"):
        raw_ids = response.get(field)
        if not isinstance(raw_ids, list):
            raise ValueError(f"synthetic partner response requires {field}")
        mask = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
        for raw_action_id in raw_ids:
            try:
                action_id = int(raw_action_id)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "synthetic partner action IDs must be integers"
                ) from exc
            if action_id < 0 or action_id >= action_count - 1:
                raise ValueError(
                    "synthetic partner action ID is outside acting geometry"
                )
            mask = mask.at[action_id].set(True)
        masks.append(mask)
    if bool(jnp.any(jnp.logical_and(masks[0], masks[1]))):
        raise ValueError("synthetic partner follow and violation masks overlap")
    return masks[0], masks[1]
