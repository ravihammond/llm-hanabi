"""Own clue semantic outputs and their canonical provenance."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import lax

from ...replay.limits import MAX_ACTIONS, MAX_CARDS, MAX_HAND_SIZE, MAX_TRANSITIONS
from ...replay.projection import HSMEvaluationRequest
from ...solver.executable import GuardedTemporalConstraintProgram
from ...solver.vocabulary import OutputKind, OutputSubjectKind
from ..evidence import ActionClassification
from ..meaning import (
    EvidenceFlag,
    FocusedMeaning,
    HSMApplicationMeaning,
    HSMApplicationRule,
)
from .context import ActionLocalClueContext
from .direct_play import DirectPlayMeaning
from .physical import (
    PHYSICAL_SEMANTIC_VARIANT_COUNT,
    TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT,
)


class _ClueOutputRows(NamedTuple):
    """Action-local arrays written immediately to canonical output relations."""

    valid: jnp.ndarray
    kind: jnp.ndarray
    target_index: jnp.ndarray
    auxiliary_index: jnp.ndarray
    identity_mask: jnp.ndarray
    physical_card_id: jnp.ndarray
    predicate_set_id: jnp.ndarray
    application_rule_id: jnp.ndarray
    application_meaning_id: jnp.ndarray
    subject_kind: jnp.ndarray
    subject_id: jnp.ndarray


def _prepare_card_note_coordinates(
    *,
    clue: ActionLocalClueContext,
    retained_action_id: jnp.ndarray | None,
    focused_meaning_identity_mask: jnp.ndarray,
    direct_play: DirectPlayMeaning,
    identity_bits: jnp.ndarray,
    hand_good_touch_masks: jnp.ndarray,
):
    """Project clue-owned meanings onto their source-clue Card Note slots."""

    focus_domain = clue.outer_focus_post_clue_identity_domain
    ready_domain = focus_domain & jnp.bitwise_or.reduce(
        jnp.where(direct_play.ready, identity_bits, jnp.uint32(0))
    )
    waiting_domain = focus_domain & jnp.bitwise_or.reduce(
        jnp.where(direct_play.waiting, identity_bits, jnp.uint32(0))
    )
    focused_row = (
        jnp.asarray(0, dtype=jnp.int32)
        if retained_action_id is not None
        else jnp.clip(clue.action_id, 0, MAX_ACTIONS - 1)
    )
    focus_meaning_masks = focused_meaning_identity_mask[focused_row]
    focus_note_masks = jnp.stack(
        (
            focus_meaning_masks[int(FocusedMeaning.PLAY)],
            ready_domain,
            waiting_domain,
            focus_meaning_masks[int(FocusedMeaning.FIVE_SAVE)],
            focus_meaning_masks[int(FocusedMeaning.TWO_SAVE)],
            focus_meaning_masks[int(FocusedMeaning.CRITICAL_SAVE)],
            jnp.uint32(0),
            jnp.uint32(0),
            hand_good_touch_masks[jnp.clip(clue.focus_slot, 0, MAX_HAND_SIZE - 1)],
        )
    ).astype(jnp.uint32)
    hand_slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    focus_note_valid = (
        clue.valid
        & (clue.focus_slot >= 0)
        & (clue.focus_slot < MAX_HAND_SIZE)
        & (focus_note_masks != 0)
    )
    side_note_valid = (
        clue.valid
        & clue.hand_valid
        & clue.newly_touched
        & (hand_good_touch_masks != 0)
    )
    valid = jnp.concatenate((focus_note_valid, side_note_valid))
    target = jnp.concatenate(
        (
            jnp.full(focus_note_masks.shape, clue.focus_slot, dtype=jnp.int32),
            hand_slot_axis,
        )
    )
    auxiliary = jnp.concatenate(
        (
            jnp.arange(9, dtype=jnp.int32),
            jnp.full((MAX_HAND_SIZE,), 8, dtype=jnp.int32),
        )
    )
    masks = jnp.concatenate((focus_note_masks, hand_good_touch_masks))
    cards = jnp.concatenate(
        (
            jnp.full(focus_note_masks.shape, clue.focus_card_id, dtype=jnp.int32),
            clue.hand_card_ids,
        )
    )
    return valid, target, auxiliary, masks, cards


def _prepare_clue_output_rows(
    *,
    request: HSMEvaluationRequest,
    clue: ActionLocalClueContext,
    classification: ActionClassification,
    retained_action_id: jnp.ndarray | None,
    safe_retained_action: jnp.ndarray,
    focused_meaning_valid: jnp.ndarray,
    focused_meaning_physical_card_id: jnp.ndarray,
    focused_meaning_identity_mask: jnp.ndarray,
    direct_play: DirectPlayMeaning,
    identity_bits: jnp.ndarray,
    hand_good_touch_masks: jnp.ndarray,
    physical_predicate_set_ids: jnp.ndarray,
    physical_focus_identity_masks: jnp.ndarray,
    physical_focus_card_id: jnp.ndarray,
    finesse_valid: jnp.ndarray,
    guarded_two_save_valid: jnp.ndarray,
    guarded_save_principle_by_lane: jnp.ndarray,
) -> _ClueOutputRows:
    """Prepare all direct focused, evidence, and Card Note output coordinates."""

    action_ids = (
        jnp.arange(MAX_ACTIONS, dtype=jnp.int16)
        if retained_action_id is None
        else jnp.reshape(safe_retained_action.astype(jnp.int16), (1,))
    )
    evidence_valid = (
        classification.semantic_evidence_mask
        if retained_action_id is None
        else lax.dynamic_index_in_dim(
            classification.semantic_evidence_mask,
            safe_retained_action,
            axis=0,
            keepdims=True,
        )
    )
    focused_action_ids = jnp.broadcast_to(action_ids[:, None], focused_meaning_valid.shape)
    focused_fields = jnp.broadcast_to(
        jnp.arange(focused_meaning_valid.shape[1], dtype=jnp.int32)[None, :],
        focused_meaning_valid.shape,
    )
    evidence_action_ids = jnp.broadcast_to(action_ids[:, None], evidence_valid.shape)
    evidence_fields = jnp.broadcast_to(
        jnp.arange(evidence_valid.shape[1], dtype=jnp.int32)[None, :],
        evidence_valid.shape,
    )
    focus_action_id = jnp.reshape(
        jnp.where(
            retained_action_id is None,
            clue.action_id.astype(jnp.int16),
            safe_retained_action.astype(jnp.int16),
        ),
        (1,),
    )
    focus_valid = jnp.reshape(clue.valid, (1,))

    set_valid = physical_predicate_set_ids.reshape(-1) >= 0
    guarded_finesse = jnp.concatenate(
        (finesse_valid, jnp.zeros((finesse_valid.shape[0], 1), dtype=jnp.bool_)),
        axis=1,
    ).reshape(-1)
    guarded_variant = (
        jnp.arange(physical_predicate_set_ids.size, dtype=jnp.int32)
        % PHYSICAL_SEMANTIC_VARIANT_COUNT
    )
    guarded_two_save = (
        guarded_variant == TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT
    ) & jnp.repeat(guarded_two_save_valid, PHYSICAL_SEMANTIC_VARIANT_COUNT)
    guarded_save = jnp.repeat(
        guarded_save_principle_by_lane, PHYSICAL_SEMANTIC_VARIANT_COUNT
    )
    guarded_output_valid = set_valid[:, None] & jnp.stack(
        (
            guarded_finesse | guarded_two_save,
            guarded_finesse,
            guarded_finesse,
            guarded_save,
        ),
        axis=1,
    )
    guarded_slot = jnp.arange(4, dtype=jnp.int32)
    guarded_is_meaning = guarded_slot[None, :] == 0
    guarded_auxiliary = jnp.where(
        guarded_is_meaning,
        jnp.where(
            guarded_finesse[:, None],
            int(FocusedMeaning.PLAY),
            int(FocusedMeaning.TWO_SAVE),
        ),
        jnp.where(
            guarded_slot[None, :] == 1,
            int(EvidenceFlag.PLAY_WAITING),
            jnp.where(
                guarded_slot[None, :] == 2,
                int(EvidenceFlag.PLAY_FINESSE),
                int(EvidenceFlag.SAVE_PRINCIPLE_APPLIED),
            ),
        ),
    ).astype(jnp.int32)
    guarded_lane = (
        jnp.arange(physical_predicate_set_ids.size, dtype=jnp.int32)
        // PHYSICAL_SEMANTIC_VARIANT_COUNT
    )
    guarded_identity_mask = jnp.where(
        guarded_is_meaning,
        physical_focus_identity_masks[guarded_lane, None],
        jnp.uint32(0),
    )
    guarded_action_ids = jnp.full(
        guarded_output_valid.shape, clue.action_id, dtype=jnp.int16
    )
    guarded_physical_cards = jnp.broadcast_to(
        jnp.where(guarded_is_meaning, physical_focus_card_id, -1),
        guarded_output_valid.shape,
    )
    guarded_predicate_sets = jnp.broadcast_to(
        physical_predicate_set_ids.reshape(-1)[:, None], guarded_output_valid.shape
    )

    (
        card_note_valid,
        card_note_target,
        card_note_auxiliary,
        card_note_masks,
        card_note_cards,
    ) = _prepare_card_note_coordinates(
        clue=clue,
        retained_action_id=retained_action_id,
        focused_meaning_identity_mask=focused_meaning_identity_mask,
        direct_play=direct_play,
        identity_bits=identity_bits,
        hand_good_touch_masks=hand_good_touch_masks,
    )

    focused_size = focused_meaning_valid.size
    valid = jnp.concatenate(
        (
            focus_valid,
            focused_meaning_valid.reshape(-1),
            evidence_valid.reshape(-1),
            guarded_output_valid.reshape(-1),
            card_note_valid,
        )
    )
    guarded_kind = jnp.broadcast_to(
        jnp.where(
            guarded_is_meaning,
            int(OutputKind.FOCUSED_MEANING),
            int(OutputKind.SEMANTIC_EVIDENCE),
        ),
        guarded_output_valid.shape,
    )
    kind = jnp.concatenate(
        (
            jnp.full((1,), int(OutputKind.CLUE_FOCUS), dtype=jnp.uint8),
            jnp.full(focused_size, int(OutputKind.FOCUSED_MEANING), dtype=jnp.uint8),
            jnp.full(evidence_valid.size, int(OutputKind.SEMANTIC_EVIDENCE), dtype=jnp.uint8),
            guarded_kind.astype(jnp.uint8).reshape(-1),
            jnp.full(card_note_valid.size, int(OutputKind.CARD_NOTE), dtype=jnp.uint8),
        )
    )
    target = jnp.concatenate(
        (
            focus_action_id,
            focused_action_ids.reshape(-1),
            evidence_action_ids.reshape(-1),
            guarded_action_ids.reshape(-1),
            card_note_target,
        )
    )
    auxiliary = jnp.concatenate(
        (
            jnp.reshape(clue.focus_slot.astype(jnp.int32), (1,)),
            focused_fields.reshape(-1),
            evidence_fields.reshape(-1),
            guarded_auxiliary.reshape(-1),
            card_note_auxiliary,
        )
    )
    identity_mask = jnp.concatenate(
        (
            jnp.zeros((1,), dtype=jnp.uint32),
            focused_meaning_identity_mask.reshape(-1),
            jnp.zeros(evidence_valid.size, dtype=jnp.uint32),
            guarded_identity_mask.reshape(-1),
            card_note_masks,
        )
    )
    physical_card = jnp.concatenate(
        (
            # Focus geometry is an action output, not an identity assertion.
            # Keeping it free of a physical-card gate makes it available for
            # every legal clue, including clues with no accepted meaning.
            jnp.full((1,), -1, dtype=jnp.int32),
            focused_meaning_physical_card_id.reshape(-1),
            jnp.full(evidence_valid.size, -1, dtype=jnp.int32),
            guarded_physical_cards.reshape(-1),
            card_note_cards,
        )
    )
    predicate_set_id = jnp.concatenate(
        (
            jnp.full(1 + focused_size + evidence_valid.size, -1, dtype=jnp.int32),
            guarded_predicate_sets.reshape(-1),
            jnp.full(card_note_valid.size, -1, dtype=jnp.int32),
        )
    )
    application_rule = jnp.concatenate(
        (
            jnp.full((1,), -1, dtype=jnp.int16),
            jnp.full(focused_size, int(HSMApplicationRule.FOCUSED_ACTION_MEANING), dtype=jnp.int16),
            jnp.full(evidence_valid.size, int(HSMApplicationRule.ACTION_SEMANTIC_EVIDENCE), dtype=jnp.int16),
            jnp.broadcast_to(
                jnp.where(
                    guarded_is_meaning,
                    int(HSMApplicationRule.FOCUSED_ACTION_MEANING),
                    int(HSMApplicationRule.ACTION_SEMANTIC_EVIDENCE),
                ),
                guarded_output_valid.shape,
            ).astype(jnp.int16).reshape(-1),
            jnp.full(card_note_valid.size, int(HSMApplicationRule.CARD_NOTE), dtype=jnp.int16),
        )
    )
    card_note_meanings = jnp.concatenate(
        (
            jnp.arange(9, dtype=jnp.int16) + int(HSMApplicationMeaning.PLAY_NOTE),
            jnp.full((MAX_HAND_SIZE,), int(HSMApplicationMeaning.GOOD_TOUCH_NOTE), dtype=jnp.int16),
        )
    )
    application_meaning = jnp.concatenate(
        (
            jnp.full((1,), -1, dtype=jnp.int16),
            (focused_fields.reshape(-1) + int(HSMApplicationMeaning.FOCUSED_PLAY)).astype(jnp.int16),
            (evidence_fields.reshape(-1) + int(HSMApplicationMeaning.EVIDENCE_TEMPO)).astype(jnp.int16),
            jnp.broadcast_to(
                jnp.where(
                    guarded_is_meaning,
                    guarded_auxiliary + int(HSMApplicationMeaning.FOCUSED_PLAY),
                    guarded_auxiliary + int(HSMApplicationMeaning.EVIDENCE_TEMPO),
                ),
                guarded_output_valid.shape,
            ).astype(jnp.int16).reshape(-1),
            card_note_meanings,
        )
    )
    action_subject_size = (
        1 + focused_size + evidence_valid.size + guarded_output_valid.size
    )
    subject_kind = jnp.concatenate(
        (
            jnp.full(action_subject_size, int(OutputSubjectKind.CANONICAL_ACTION), dtype=jnp.uint8),
            jnp.full(card_note_valid.size, int(OutputSubjectKind.STABLE_CARD), dtype=jnp.uint8),
        )
    )
    subject_id = jnp.concatenate(
        (target[:action_subject_size], card_note_cards)
    )
    return _ClueOutputRows(
        valid=valid,
        kind=kind,
        target_index=target,
        auxiliary_index=auxiliary,
        identity_mask=identity_mask,
        physical_card_id=physical_card,
        predicate_set_id=predicate_set_id,
        application_rule_id=application_rule,
        application_meaning_id=application_meaning,
        subject_kind=subject_kind,
        subject_id=subject_id,
    )


def _append_output_contributions(
    program: GuardedTemporalConstraintProgram,
    *,
    request: HSMEvaluationRequest,
    acting_player: jnp.ndarray,
    outer_observer: jnp.ndarray,
    source_by_transition: jnp.ndarray,
    rows: _ClueOutputRows,
):
    """Append clue Output Contributions and one provenance row per output."""

    outputs = program.output_contributions
    local_count = rows.valid.size
    emitted_count = jnp.sum(rows.valid, dtype=jnp.int32)
    start = outputs.count.astype(jnp.int32)
    provenance_start = program.provenance.count.astype(jnp.int32)
    within_capacity = (start + emitted_count <= outputs.valid.size) & (
        provenance_start + emitted_count <= program.provenance.valid.size
    )
    packed = jnp.nonzero(rows.valid, size=local_count, fill_value=0)[0]
    local_axis = jnp.arange(local_count, dtype=jnp.int32)
    write = within_capacity & (local_axis < emitted_count)
    destination = start + local_axis
    target = jnp.where(write, destination, outputs.valid.size)
    safe_transition = jnp.clip(request.target_boundary, 0, MAX_TRANSITIONS - 1)
    source_id = source_by_transition[safe_transition]
    historical_source = (
        (request.target_boundary < request.evidence_boundary) & (source_id >= 0)
    )
    selected_set = rows.predicate_set_id[packed]
    has_set = selected_set >= 0
    set_ids = (
        jnp.full((local_count, MAX_HAND_SIZE), -1, dtype=jnp.int32)
        .at[:, 0]
        .set(jnp.where(has_set, selected_set, -1))
    )
    provenance_ids = provenance_start + local_axis
    selected_physical_card = rows.physical_card_id[packed]
    table = outputs.replace(
        count=jnp.where(within_capacity, start + emitted_count, start),
        valid=outputs.valid.at[target].set(write, mode="drop"),
        positive=outputs.positive.at[target].set(write, mode="drop"),
        kind=outputs.kind.at[target].set(jnp.where(write, rows.kind[packed], 0), mode="drop"),
        target_index=outputs.target_index.at[target].set(jnp.where(write, rows.target_index[packed], -1), mode="drop"),
        # A Stable Card ID is not a solver Identity Decision. Hindsight rows
        # stay symbolic through identity masks and physical predicate gates.
        identity_decision_id=outputs.identity_decision_id.at[target].set(-1, mode="drop"),
        physical_card_id=outputs.physical_card_id.at[target].set(jnp.where(write, selected_physical_card, -1), mode="drop"),
        connection_id=outputs.connection_id.at[target].set(-1, mode="drop"),
        physical_predicate_set_count=outputs.physical_predicate_set_count.at[target].set(jnp.where(write & has_set, 1, 0), mode="drop"),
        physical_predicate_set_ids=outputs.physical_predicate_set_ids.at[target].set(jnp.where(write[:, None], set_ids, -1), mode="drop"),
        physical_predicate_set_expected=outputs.physical_predicate_set_expected.at[target].set(True, mode="drop"),
        formula_id=outputs.formula_id.at[target].set(-1, mode="drop"),
        formula_expected=outputs.formula_expected.at[target].set(True, mode="drop"),
        guard_id=outputs.guard_id.at[target].set(
            -1, mode="drop"
        ),
        provenance_id=outputs.provenance_id.at[target].set(jnp.where(write, provenance_ids, -1), mode="drop"),
        source_id=outputs.source_id.at[target].set(jnp.where(write & historical_source, source_id, -1), mode="drop"),
        auxiliary_index=outputs.auxiliary_index.at[target].set(jnp.where(write, rows.auxiliary_index[packed], -1), mode="drop"),
        identity_mask=outputs.identity_mask.at[target].set(jnp.where(write, rows.identity_mask[packed], jnp.uint32(0)), mode="drop"),
        source_transition_index=outputs.source_transition_index.at[target].set(jnp.where(write, request.target_boundary, -1).astype(jnp.int16), mode="drop"),
        historical_actor=outputs.historical_actor.at[target].set(jnp.where(write, acting_player, -1).astype(jnp.int8), mode="drop"),
        outer_observer=outputs.outer_observer.at[target].set(jnp.where(write, outer_observer, -1).astype(jnp.int8), mode="drop"),
        application_rule_id=outputs.application_rule_id.at[target].set(jnp.where(write, rows.application_rule_id[packed], -1), mode="drop"),
        application_meaning_id=outputs.application_meaning_id.at[target].set(jnp.where(write, rows.application_meaning_id[packed], -1), mode="drop"),
        application_subject_kind=outputs.application_subject_kind.at[target].set(jnp.where(write, rows.subject_kind[packed], 0).astype(jnp.uint8), mode="drop"),
        application_subject_id=outputs.application_subject_id.at[target].set(
            jnp.where(write, rows.subject_id[packed], -1).astype(jnp.int16),
            mode="drop",
        ),
        application_provenance_id=outputs.application_provenance_id.at[target].set(
            jnp.where(write, request.target_boundary.astype(jnp.int32) * MAX_ACTIONS + rows.target_index[packed], -1),
            mode="drop",
        ),
    )
    provenance_target = jnp.where(
        write, provenance_start + local_axis, program.provenance.valid.size
    )
    provenance = program.provenance.replace(
        count=jnp.where(within_capacity, provenance_start + emitted_count, provenance_start),
        valid=program.provenance.valid.at[provenance_target].set(write, mode="drop"),
        source_id=program.provenance.source_id.at[provenance_target].set(jnp.where(write & historical_source, source_id, -1), mode="drop"),
        guard_id=program.provenance.guard_id.at[provenance_target].set(
            -1, mode="drop"
        ),
        parent_count=program.provenance.parent_count.at[provenance_target].set(0, mode="drop"),
        output_row_id=program.provenance.output_row_id.at[provenance_target].set(jnp.where(write, destination, -1), mode="drop"),
        inherited_decision_id=program.provenance.inherited_decision_id.at[provenance_target].set(-1, mode="drop"),
        evidence_id=program.provenance.evidence_id.at[provenance_target].set(-1, mode="drop"),
        boundary=program.provenance.boundary.at[provenance_target].set(jnp.where(write, request.target_boundary, -1), mode="drop"),
        parent_ids=program.provenance.parent_ids.at[provenance_target].set(-1, mode="drop"),
    )
    output_row_ids = jnp.where(
        rows.valid & within_capacity,
        start + jnp.cumsum(rows.valid.astype(jnp.int32)) - 1,
        -1,
    )
    output_provenance_ids = jnp.where(
        rows.valid & within_capacity,
        provenance_start + jnp.cumsum(rows.valid.astype(jnp.int32)) - 1,
        -1,
    )
    return (
        program.replace(output_contributions=table, provenance=provenance),
        output_row_ids,
        output_provenance_ids,
        within_capacity,
    )


def _append_focused_interpretations(
    program: GuardedTemporalConstraintProgram,
    *,
    request: HSMEvaluationRequest,
    clue: ActionLocalClueContext,
    source_by_transition: jnp.ndarray,
    rows: _ClueOutputRows,
    output_row_ids: jnp.ndarray,
    output_provenance_ids: jnp.ndarray,
):
    """Append canonical focused-meaning relationship rows beside their outputs."""

    focused_valid = rows.valid & (rows.kind == int(OutputKind.FOCUSED_MEANING))
    focused_target = rows.target_index
    focused_meaning = rows.auxiliary_index
    focused_output = output_row_ids
    focused_provenance = output_provenance_ids
    count = jnp.sum(focused_valid, dtype=jnp.int32)
    start = program.focused_interpretations.count.astype(jnp.int32)
    capacity = program.focused_interpretations.valid.size
    within_capacity = start + count <= capacity
    packed = jnp.nonzero(
        focused_valid, size=rows.valid.size, fill_value=0
    )[0]
    axis = jnp.arange(rows.valid.size, dtype=jnp.int32)
    write = within_capacity & (axis < count)
    target = jnp.where(write, start + axis, capacity)
    safe_transition = jnp.clip(request.target_boundary, 0, MAX_TRANSITIONS - 1)
    source_id = source_by_transition[safe_transition]
    historical_source = (
        (request.target_boundary < request.evidence_boundary) & (source_id >= 0)
    )
    table = program.focused_interpretations.replace(
        count=jnp.where(within_capacity, start + count, start),
        valid=program.focused_interpretations.valid.at[target].set(write, mode="drop"),
        source_id=program.focused_interpretations.source_id.at[target].set(jnp.where(write & historical_source, source_id, -1), mode="drop"),
        action_id=program.focused_interpretations.action_id.at[target].set(jnp.where(write, focused_target[packed], -1), mode="drop"),
        focus_card_id=program.focused_interpretations.focus_card_id.at[target].set(jnp.where(write, clue.focus_card_id, -1), mode="drop"),
        meaning_decision_id=program.focused_interpretations.meaning_decision_id.at[target].set(-1, mode="drop"),
        guard_id=program.focused_interpretations.guard_id.at[target].set(
            -1, mode="drop"
        ),
        provenance_id=program.focused_interpretations.provenance_id.at[target].set(jnp.where(write, focused_provenance[packed], -1), mode="drop"),
        output_start=program.focused_interpretations.output_start.at[target].set(jnp.where(write, focused_output[packed], -1), mode="drop"),
        meaning=program.focused_interpretations.meaning.at[target].set(jnp.where(write, focused_meaning[packed], 0).astype(jnp.uint8), mode="drop"),
    )
    return program.replace(focused_interpretations=table), within_capacity


def append_clue_outputs(
    program: GuardedTemporalConstraintProgram,
    *,
    request: HSMEvaluationRequest,
    clue: ActionLocalClueContext,
    acting_player: jnp.ndarray,
    outer_observer: jnp.ndarray,
    source_by_transition: jnp.ndarray,
    classification: ActionClassification,
    retained_action_id: jnp.ndarray | None,
    safe_retained_action: jnp.ndarray,
    focused_meaning_valid: jnp.ndarray,
    focused_meaning_physical_card_id: jnp.ndarray,
    focused_meaning_identity_mask: jnp.ndarray,
    direct_play: DirectPlayMeaning,
    identity_bits: jnp.ndarray,
    hand_good_touch_masks: jnp.ndarray,
    physical_predicate_set_ids: jnp.ndarray,
    physical_focus_identity_masks: jnp.ndarray,
    physical_focus_card_id: jnp.ndarray,
    finesse_valid: jnp.ndarray,
    guarded_two_save_valid: jnp.ndarray,
    guarded_save_principle_by_lane: jnp.ndarray,
) -> tuple[GuardedTemporalConstraintProgram, jnp.ndarray]:
    """Append direct clue outputs, provenance, and focused relationships."""

    rows = _prepare_clue_output_rows(
        request=request,
        clue=clue,
        classification=classification,
        retained_action_id=retained_action_id,
        safe_retained_action=safe_retained_action,
        focused_meaning_valid=focused_meaning_valid,
        focused_meaning_physical_card_id=focused_meaning_physical_card_id,
        focused_meaning_identity_mask=focused_meaning_identity_mask,
        direct_play=direct_play,
        identity_bits=identity_bits,
        hand_good_touch_masks=hand_good_touch_masks,
        physical_predicate_set_ids=physical_predicate_set_ids,
        physical_focus_identity_masks=physical_focus_identity_masks,
        physical_focus_card_id=physical_focus_card_id,
        finesse_valid=finesse_valid,
        guarded_two_save_valid=guarded_two_save_valid,
        guarded_save_principle_by_lane=guarded_save_principle_by_lane,
    )
    program, output_ids, provenance_ids, outputs_fit = _append_output_contributions(
        program,
        request=request,
        acting_player=acting_player,
        outer_observer=outer_observer,
        source_by_transition=source_by_transition,
        rows=rows,
    )
    program, focused_fit = _append_focused_interpretations(
        program,
        request=request,
        clue=clue,
        source_by_transition=source_by_transition,
        rows=rows,
        output_row_ids=output_ids,
        output_provenance_ids=provenance_ids,
    )
    return program, outputs_fit & focused_fit
