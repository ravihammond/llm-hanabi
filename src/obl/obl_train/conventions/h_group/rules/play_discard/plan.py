"""Emit action-local Play/Discard behavior into the canonical executable plan."""

from __future__ import annotations

import jax.numpy as jnp

from ...replay.limits import MAX_ACTIONS, MAX_HAND_SIZE
from ...replay.preparation import PreparedReplayBoundary
from ...replay.projection import HSMEvaluationRequest
from ...solver.action_licenses import append_classification_licenses
from ...solver.plan import ActionLocalPlan
from ...solver.vocabulary import LicenseKind
from ..clues.availability import direct_qualifying_clue_remains
from ..meaning import Classifier, FocusedMeaning
from ..relationships.responses import (
    classify_current_relationships,
)
from ..relationships.schema import RelationshipState
from .classification import classify_play_discard_action


def _append_source_save_response_licenses(
    plan: ActionLocalPlan,
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    *,
    action_id: jnp.ndarray,
) -> tuple[ActionLocalPlan, jnp.ndarray]:
    """Project canonical historical Save relationships into Play violations."""

    interpretations = plan.focused_interpretations
    outputs = plan.output_contributions
    hand = boundary.hand_card_ids
    hand_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    focus_matches = hand[:, None] == interpretations.focus_card_id[None, :]
    focus_slot = jnp.min(
        jnp.where(focus_matches, hand_axis[:, None], MAX_HAND_SIZE),
        axis=0,
    )
    play_action = boundary.hand_size.astype(jnp.int32) + focus_slot
    safe_action = jnp.clip(play_action, 0, MAX_ACTIONS - 1)
    save_meaning = (
        (interpretations.meaning == int(FocusedMeaning.FIVE_SAVE))
        | (interpretations.meaning == int(FocusedMeaning.TWO_SAVE))
        | (interpretations.meaning == int(FocusedMeaning.CRITICAL_SAVE))
    )
    valid = (
        interpretations.valid
        & (interpretations.source_id >= 0)
        & save_meaning
        & (focus_slot < boundary.hand_size)
        & request.legal_action_mask[safe_action]
        & (play_action == action_id)
    )
    opportunity_capacity = valid.size
    count = jnp.sum(valid, dtype=jnp.int32)
    start = plan.action_licenses.count.astype(jnp.int32)
    within_capacity = start + count <= plan.action_licenses.valid.size
    packed = jnp.nonzero(valid, size=opportunity_capacity, fill_value=0)[0]
    axis = jnp.arange(opportunity_capacity, dtype=jnp.int32)
    write = within_capacity & (axis < count)
    target = jnp.where(
        write,
        start + axis,
        plan.action_licenses.valid.size,
    )
    output_id = interpretations.output_start[packed]
    safe_output = jnp.clip(output_id, 0, outputs.valid.size - 1)
    output_exists = (output_id >= 0) & outputs.valid[safe_output]
    physical_count = jnp.where(
        output_exists & (outputs.identity_mask[safe_output] != 0),
        1,
        0,
    )
    physical_cards = (
        jnp.full((opportunity_capacity, MAX_HAND_SIZE), -1, dtype=jnp.int32)
        .at[:, 0]
        .set(interpretations.focus_card_id[packed])
    )
    physical_masks = (
        jnp.zeros((opportunity_capacity, MAX_HAND_SIZE), dtype=jnp.uint32)
        .at[:, 0]
        .set(jnp.where(output_exists, outputs.identity_mask[safe_output], 0))
    )
    licenses = plan.action_licenses.replace(
        count=jnp.where(within_capacity, start + count, start),
        valid=plan.action_licenses.valid.at[target].set(write, mode="drop"),
        positive=plan.action_licenses.positive.at[target].set(write, mode="drop"),
        root_boundary=plan.action_licenses.root_boundary.at[target].set(
            jnp.where(write, request.target_boundary, -1).astype(jnp.int16),
            mode="drop",
        ),
        action_id=plan.action_licenses.action_id.at[target].set(
            jnp.where(write, play_action[packed], -1).astype(jnp.int8), mode="drop"
        ),
        classifier_id=plan.action_licenses.classifier_id.at[target].set(
            jnp.where(write, int(Classifier.PLAY_RESPONSE), -1).astype(jnp.int8),
            mode="drop",
        ),
        decision_id=plan.action_licenses.decision_id.at[target].set(-1, mode="drop"),
        guard_id=plan.action_licenses.guard_id.at[target].set(
            jnp.where(write, interpretations.guard_id[packed], -1), mode="drop"
        ),
        source_id=plan.action_licenses.source_id.at[target].set(
            jnp.where(write, interpretations.source_id[packed], -1), mode="drop"
        ),
        required_source_count=plan.action_licenses.required_source_count.at[target].set(
            0, mode="drop"
        ),
        required_source_ids=plan.action_licenses.required_source_ids.at[target].set(
            -1, mode="drop"
        ),
        physical_predicate_count=(
            plan.action_licenses.physical_predicate_count.at[target].set(
                jnp.where(write, physical_count, 0), mode="drop"
            )
        ),
        physical_card_ids=plan.action_licenses.physical_card_ids.at[target].set(
            jnp.where(write[:, None], physical_cards, -1), mode="drop"
        ),
        physical_identity_masks=(
            plan.action_licenses.physical_identity_masks.at[target].set(
                jnp.where(write[:, None], physical_masks, jnp.uint32(0)),
                mode="drop",
            )
        ),
        physical_predicate_set_count=(
            plan.action_licenses.physical_predicate_set_count.at[target].set(
                jnp.where(
                    write & output_exists,
                    outputs.physical_predicate_set_count[safe_output],
                    0,
                ),
                mode="drop",
            )
        ),
        physical_predicate_set_ids=(
            plan.action_licenses.physical_predicate_set_ids.at[target].set(
                jnp.where(
                    write[:, None] & output_exists[:, None],
                    outputs.physical_predicate_set_ids[safe_output],
                    -1,
                ),
                mode="drop",
            )
        ),
        physical_predicate_set_expected=(
            plan.action_licenses.physical_predicate_set_expected.at[target].set(
                jnp.where(
                    write[:, None] & output_exists[:, None],
                    outputs.physical_predicate_set_expected[safe_output],
                    True,
                ),
                mode="drop",
            )
        ),
        formula_id=plan.action_licenses.formula_id.at[target].set(
            jnp.where(
                write & output_exists,
                outputs.formula_id[safe_output],
                -1,
            ),
            mode="drop",
        ),
        formula_expected=plan.action_licenses.formula_expected.at[target].set(
            jnp.where(
                write & output_exists,
                outputs.formula_expected[safe_output],
                True,
            ),
            mode="drop",
        ),
        kind=plan.action_licenses.kind.at[target].set(
            jnp.where(write, int(LicenseKind.VIOLATION), 0).astype(jnp.uint8),
            mode="drop",
        ),
    )
    return plan.replace(action_licenses=licenses), within_capacity


def append_play_discard_action_plan(
    plan: ActionLocalPlan,
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    source_relationships: RelationshipState,
    candidate_identity_masks: jnp.ndarray,
    early_game: jnp.ndarray,
    *,
    action_id: jnp.ndarray,
) -> tuple[ActionLocalPlan, jnp.ndarray]:
    """Append one action-local Play/Discard and response plan directly.

    Historical clue interpretation has already emitted its canonical Sources
    and relationships. This consumer projects only response readiness and
    current public geometry from those relationships; it never rebuilds clue
    focus, touch geometry, or clue meaning.

    Args:
        plan: Canonical executable plan receiving current Action Licenses.
        boundary: Prepared current replay boundary.
        request: Authority legality and evaluation coordinate.
        source_relationships: Accepted chronological relationship projection.
        candidate_identity_masks: Exact current-actor hand domains.
        early_game: Whether public history remains in Early Game.
        action_id: Width-one Canonical Action ID being compiled.

    Returns:
        Updated plan and a scalar capacity proof.
    """

    action = action_id.astype(jnp.int32)
    hand_size = boundary.hand_size.astype(jnp.int32)
    play_slot = action - hand_size
    is_play = (play_slot >= 0) & (play_slot < hand_size)
    is_discard = (action >= 0) & (action < hand_size)
    slot = jnp.clip(jnp.where(is_play, play_slot, action), 0, MAX_HAND_SIZE - 1)
    safe_action = jnp.clip(action, 0, request.legal_action_mask.size - 1)
    active = (
        boundary.active
        & boundary.fixed_evidence_feasible
        & request.legal_action_mask[safe_action]
        & (is_play | is_discard)
        & boundary.cell_valid[slot]
    )
    relationships = classify_current_relationships(
        boundary,
        source_relationships.play_connections,
        source_relationships.obligations,
        slot=slot,
        active=active,
        is_play=is_play,
    )
    clue_remains = direct_qualifying_clue_remains(
        boundary,
        request,
        source_relationships.obligations,
    )
    classification = classify_play_discard_action(
        boundary,
        request,
        action_id,
        relationships,
        candidate_identity_masks,
        clue_remains,
        early_game,
    )
    classifier_ids = jnp.asarray(
        (
            int(Classifier.PLAY_RESPONSE),
            int(Classifier.PROMPT_RESPONSE),
            int(Classifier.FINESSE_RESPONSE),
            int(Classifier.EARLY_GAME),
            int(Classifier.TRASH_BEFORE_CHOP),
        ),
        dtype=jnp.int32,
    )
    licenses, within_capacity = append_classification_licenses(
        plan.action_licenses,
        root_boundary=request.target_boundary,
        action_id=action_id,
        classifier_ids=classifier_ids,
        rule_follow=jnp.stack(
            (
                classification.play_follow,
                relationships.prompt_follow,
                relationships.finesse_follow,
                classification.early_follow,
                classification.trash_follow,
            )
        ),
        rule_violation=jnp.stack(
            (
                classification.play_violation,
                jnp.asarray(False),
                jnp.asarray(False),
                classification.early_violation,
                classification.trash_violation,
            )
        ),
    )
    plan = plan.replace(action_licenses=licenses)
    plan, save_responses_fit = _append_source_save_response_licenses(
        plan,
        boundary,
        request,
        action_id=action_id,
    )
    return plan, within_capacity & save_responses_fit
