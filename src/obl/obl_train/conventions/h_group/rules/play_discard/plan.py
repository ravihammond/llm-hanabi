"""Emit current Play/Discard behavior into the canonical executable plan."""

from __future__ import annotations

import jax.numpy as jnp

from ...replay.limits import MAX_ACTIONS, MAX_HAND_SIZE
from ...replay.preparation import PreparedReplayBoundary
from ...replay.projection import HSMEvaluationRequest
from ...solver.action_licenses import append_classification_licenses
from ...solver.executable import GuardedTemporalConstraintProgram
from ...solver.vocabulary import LicenseKind
from ..clues.availability import qualifying_clue_remains
from ..evidence import ActionClassification
from ..meaning import Classifier, FocusedMeaning
from ..relationships.current import (
    compile_current_relationship_catalogue,
    install_current_relationship_rows,
)
from ..relationships.projection import HistoricalSemanticReplay
from .classification import compile_current_play_discard_classification


def _append_historical_save_response_licenses(
    program: GuardedTemporalConstraintProgram,
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    *,
    retained_action_id: jnp.ndarray | None,
) -> tuple[GuardedTemporalConstraintProgram, jnp.ndarray]:
    """Project canonical historical Save relationships into Play violations."""

    interpretations = program.focused_interpretations
    outputs = program.output_contributions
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
    retained = (
        jnp.ones_like(interpretations.valid)
        if retained_action_id is None
        else play_action == retained_action_id
    )
    valid = (
        interpretations.valid
        & (interpretations.source_id >= 0)
        & save_meaning
        & (focus_slot < boundary.hand_size)
        & request.legal_action_mask[safe_action]
        & retained
    )
    opportunity_capacity = valid.size
    count = jnp.sum(valid, dtype=jnp.int32)
    start = program.action_licenses.count.astype(jnp.int32)
    within_capacity = start + count <= program.action_licenses.valid.size
    packed = jnp.nonzero(valid, size=opportunity_capacity, fill_value=0)[0]
    axis = jnp.arange(opportunity_capacity, dtype=jnp.int32)
    write = within_capacity & (axis < count)
    target = jnp.where(
        write,
        start + axis,
        program.action_licenses.valid.size,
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
    licenses = program.action_licenses.replace(
        count=jnp.where(within_capacity, start + count, start),
        valid=program.action_licenses.valid.at[target].set(write, mode="drop"),
        positive=program.action_licenses.positive.at[target].set(
            write, mode="drop"
        ),
        root_boundary=program.action_licenses.root_boundary.at[target].set(
            jnp.where(write, request.target_boundary, -1).astype(jnp.int16),
            mode="drop",
        ),
        action_id=program.action_licenses.action_id.at[target].set(
            jnp.where(write, play_action[packed], -1).astype(jnp.int8), mode="drop"
        ),
        classifier_id=program.action_licenses.classifier_id.at[target].set(
            jnp.where(write, int(Classifier.PLAY_RESPONSE), -1).astype(jnp.int8),
            mode="drop",
        ),
        decision_id=program.action_licenses.decision_id.at[target].set(
            -1, mode="drop"
        ),
        guard_id=program.action_licenses.guard_id.at[target].set(
            jnp.where(write, interpretations.guard_id[packed], -1), mode="drop"
        ),
        source_id=program.action_licenses.source_id.at[target].set(
            jnp.where(write, interpretations.source_id[packed], -1), mode="drop"
        ),
        required_source_count=program.action_licenses.required_source_count.at[
            target
        ].set(0, mode="drop"),
        required_source_ids=program.action_licenses.required_source_ids.at[target].set(
            -1, mode="drop"
        ),
        physical_predicate_count=(
            program.action_licenses.physical_predicate_count.at[target].set(
                jnp.where(write, physical_count, 0), mode="drop"
            )
        ),
        physical_card_ids=program.action_licenses.physical_card_ids.at[target].set(
            jnp.where(write[:, None], physical_cards, -1), mode="drop"
        ),
        physical_identity_masks=(
            program.action_licenses.physical_identity_masks.at[target].set(
                jnp.where(write[:, None], physical_masks, jnp.uint32(0)),
                mode="drop",
            )
        ),
        physical_predicate_set_count=(
            program.action_licenses.physical_predicate_set_count.at[target].set(
                jnp.where(
                    write & output_exists,
                    outputs.physical_predicate_set_count[safe_output],
                    0,
                ),
                mode="drop",
            )
        ),
        physical_predicate_set_ids=(
            program.action_licenses.physical_predicate_set_ids.at[target].set(
                jnp.where(
                    write[:, None] & output_exists[:, None],
                    outputs.physical_predicate_set_ids[safe_output],
                    -1,
                ),
                mode="drop",
            )
        ),
        physical_predicate_set_expected=(
            program.action_licenses.physical_predicate_set_expected.at[target].set(
                jnp.where(
                    write[:, None] & output_exists[:, None],
                    outputs.physical_predicate_set_expected[safe_output],
                    True,
                ),
                mode="drop",
            )
        ),
        formula_id=program.action_licenses.formula_id.at[target].set(
            jnp.where(
                write & output_exists,
                outputs.formula_id[safe_output],
                -1,
            ),
            mode="drop",
        ),
        formula_expected=program.action_licenses.formula_expected.at[target].set(
            jnp.where(
                write & output_exists,
                outputs.formula_expected[safe_output],
                True,
            ),
            mode="drop",
        ),
        kind=program.action_licenses.kind.at[target].set(
            jnp.where(write, int(LicenseKind.VIOLATION), 0).astype(jnp.uint8),
            mode="drop",
        ),
    )
    return program.replace(action_licenses=licenses), within_capacity


def append_current_play_discard_plan(
    program: GuardedTemporalConstraintProgram,
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    historical_replay: HistoricalSemanticReplay,
    candidate_identity_masks: jnp.ndarray,
    early_game: jnp.ndarray,
    *,
    retained_action_id: jnp.ndarray | None = None,
) -> tuple[GuardedTemporalConstraintProgram, jnp.ndarray]:
    """Append current Play/Discard and response licenses directly.

    Historical clue interpretation has already emitted its canonical Sources
    and relationships. This consumer projects only response readiness and
    current public geometry from those relationships; it never rebuilds clue
    focus, touch geometry, or clue meaning.

    Args:
        program: Canonical executable plan receiving current Action Licenses.
        boundary: Prepared current replay boundary.
        request: Authority legality and evaluation coordinate.
        historical_replay: Accepted historical relationship projection.
        candidate_identity_masks: Exact current-actor hand domains.
        early_game: Whether public history remains in Early Game.
        retained_action_id: Optional width-one current action selection.

    Returns:
        Updated plan and a scalar capacity proof.
    """

    classification: ActionClassification = (
        historical_replay.result.action_classification
    )
    relationships = compile_current_relationship_catalogue(
        boundary,
        request,
        historical_replay.result.play_connections,
        historical_replay.result.obligations,
    )
    classification = install_current_relationship_rows(classification, relationships)
    clue_remains = qualifying_clue_remains(
        boundary,
        request,
        classification,
        historical_replay.result.obligations,
    )
    classification = compile_current_play_discard_classification(
        boundary,
        request,
        classification,
        relationships,
        candidate_identity_masks,
        clue_remains,
        early_game,
    )
    if retained_action_id is not None:
        selected = jnp.arange(MAX_ACTIONS, dtype=jnp.int32) == retained_action_id
        classification = classification.replace(
            rule_follow_mask=classification.rule_follow_mask & selected[None, :],
            rule_violation_mask=(
                classification.rule_violation_mask & selected[None, :]
            ),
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
        program.action_licenses,
        root_boundary=request.target_boundary,
        classifier_ids=classifier_ids,
        rule_follow=classification.rule_follow_mask[classifier_ids],
        rule_violation=classification.rule_violation_mask[classifier_ids],
    )
    program = program.replace(action_licenses=licenses)
    program, save_responses_fit = _append_historical_save_response_licenses(
        program,
        boundary,
        request,
        retained_action_id=retained_action_id,
    )
    return program, within_capacity & save_responses_fit
