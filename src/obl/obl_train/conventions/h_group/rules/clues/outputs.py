"""Own clue semantic outputs and their canonical provenance."""

from __future__ import annotations

import jax.numpy as jnp

from ...replay.limits import MAX_HAND_SIZE, MAX_TRANSITIONS
from ...replay.projection import HSMEvaluationRequest
from ...solver.executable import GuardedTemporalConstraintProgram
from ...solver.vocabulary import OutputKind, OutputSubjectKind
from ..meaning import (
    EvidenceFlag,
    FocusedMeaning,
    HSMApplicationMeaning,
    HSMApplicationRule,
    NUM_EVIDENCE_FLAGS,
)
from ..relationships.projection import CanonicalPlayConnectionProjection
from .context import ActionLocalClueContext
from .direct_play import DirectPlayMeaning
from .physical import (
    PHYSICAL_SEMANTIC_VARIANT_COUNT,
    TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT,
)
from .output_storage import append_rule_outputs


def _focused_output_columns(
    clue: ActionLocalClueContext,
    direct_play: DirectPlayMeaning,
    ordinary_two_save: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return canonical focused-meaning output columns for one clue."""

    identity_bits = clue.identity_bits
    domain = clue.outer_focus_post_clue_identity_domain
    focused_domains = jnp.stack(
        (
            domain
            & jnp.bitwise_or.reduce(
                jnp.where(direct_play.play, identity_bits, jnp.uint32(0))
            ),
            domain
            & jnp.bitwise_or.reduce(
                jnp.where(clue.identity_five_save, identity_bits, jnp.uint32(0))
            ),
            domain
            & jnp.bitwise_or.reduce(
                jnp.where(ordinary_two_save, identity_bits, jnp.uint32(0))
            ),
            domain
            & jnp.bitwise_or.reduce(
                jnp.where(clue.identity_critical_save, identity_bits, jnp.uint32(0))
            ),
        )
    )
    valid = (clue.valid & (focused_domains != 0))[None, :]
    physical_card_id = jnp.where(valid, clue.focus_card_id, -1).astype(jnp.int32)
    identity_mask = jnp.where(valid, focused_domains[None, :], jnp.uint32(0))
    return valid, physical_card_id, identity_mask


def _semantic_evidence_column(
    clue: ActionLocalClueContext,
    direct_play: DirectPlayMeaning,
    focus_identity: jnp.ndarray,
    focus_connection: CanonicalPlayConnectionProjection,
) -> jnp.ndarray:
    """Format direct Play and connection facts as canonical evidence."""

    evidence = jnp.zeros((1, NUM_EVIDENCE_FLAGS), dtype=jnp.bool_)
    evidence = evidence.at[0, int(EvidenceFlag.PLAY_READY)].set(
        clue.valid & direct_play.ready[focus_identity]
    )
    evidence = evidence.at[0, int(EvidenceFlag.PLAY_WAITING)].set(
        clue.valid & direct_play.waiting[focus_identity]
    )
    evidence = evidence.at[0, int(EvidenceFlag.PLAY_PROMPT)].set(
        clue.valid & focus_connection.prompt_connection
    )
    evidence = evidence.at[0, int(EvidenceFlag.PLAY_FINESSE)].set(
        clue.valid & focus_connection.finesse_connection
    )
    return evidence


def _prepare_card_note_coordinates(
    *,
    clue: ActionLocalClueContext,
    focused_meaning_identity_mask: jnp.ndarray,
    direct_play: DirectPlayMeaning,
    identity_bits: jnp.ndarray,
):
    """Project direct and focused meanings onto their source-clue Card Note."""

    focus_domain = clue.outer_focus_post_clue_identity_domain
    ready_domain = focus_domain & jnp.bitwise_or.reduce(
        jnp.where(direct_play.ready, identity_bits, jnp.uint32(0))
    )
    waiting_domain = focus_domain & jnp.bitwise_or.reduce(
        jnp.where(direct_play.waiting, identity_bits, jnp.uint32(0))
    )
    focus_meaning_masks = focused_meaning_identity_mask[0]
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
        )
    ).astype(jnp.uint32)
    focus_note_valid = (
        clue.valid
        & (clue.focus_slot >= 0)
        & (clue.focus_slot < MAX_HAND_SIZE)
        & (focus_note_masks != 0)
    )
    return (
        focus_note_valid,
        jnp.full(focus_note_masks.shape, clue.focus_slot, dtype=jnp.int32),
        jnp.arange(8, dtype=jnp.int32),
        focus_note_masks,
        jnp.full(focus_note_masks.shape, clue.focus_card_id, dtype=jnp.int32),
    )


def _append_clue_output_rows(
    program: GuardedTemporalConstraintProgram,
    *,
    request: HSMEvaluationRequest,
    clue: ActionLocalClueContext,
    source_by_transition: jnp.ndarray,
    direct_play: DirectPlayMeaning,
    ordinary_two_save: jnp.ndarray,
    focus_identity: jnp.ndarray,
    focus_connection: CanonicalPlayConnectionProjection,
    physical_predicate_set_ids: jnp.ndarray,
    physical_focus_identity_masks: jnp.ndarray,
    finesse_valid: jnp.ndarray,
    guarded_two_save_valid: jnp.ndarray,
) -> tuple[GuardedTemporalConstraintProgram, jnp.ndarray]:
    """Derive and append direct, guarded, evidence, and Card Note outputs."""

    (
        focused_meaning_valid,
        focused_meaning_physical_card_id,
        focused_meaning_identity_mask,
    ) = _focused_output_columns(clue, direct_play, ordinary_two_save)
    evidence_valid = _semantic_evidence_column(
        clue,
        direct_play,
        focus_identity,
        focus_connection,
    )
    action_ids = jnp.reshape(clue.action_id.astype(jnp.int16), (1,))
    focused_action_ids = jnp.broadcast_to(
        action_ids[:, None], focused_meaning_valid.shape
    )
    focused_fields = jnp.broadcast_to(
        jnp.arange(focused_meaning_valid.shape[1], dtype=jnp.int32)[None, :],
        focused_meaning_valid.shape,
    )
    evidence_action_ids = jnp.broadcast_to(action_ids[:, None], evidence_valid.shape)
    evidence_fields = jnp.broadcast_to(
        jnp.arange(evidence_valid.shape[1], dtype=jnp.int32)[None, :],
        evidence_valid.shape,
    )
    focus_action_id = action_ids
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
    guarded_output_valid = set_valid[:, None] & jnp.stack(
        (
            guarded_finesse | guarded_two_save,
            guarded_finesse,
            guarded_finesse,
        ),
        axis=1,
    )
    guarded_slot = jnp.arange(3, dtype=jnp.int32)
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
            int(EvidenceFlag.PLAY_FINESSE),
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
        jnp.where(guarded_is_meaning, clue.focus_card_id, -1),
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
        focused_meaning_identity_mask=focused_meaning_identity_mask,
        direct_play=direct_play,
        identity_bits=clue.identity_bits,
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
            jnp.full(
                evidence_valid.size, int(OutputKind.SEMANTIC_EVIDENCE), dtype=jnp.uint8
            ),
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
            jnp.full(
                focused_size,
                int(HSMApplicationRule.FOCUSED_ACTION_MEANING),
                dtype=jnp.int16,
            ),
            jnp.full(
                evidence_valid.size,
                int(HSMApplicationRule.ACTION_SEMANTIC_EVIDENCE),
                dtype=jnp.int16,
            ),
            jnp.broadcast_to(
                jnp.where(
                    guarded_is_meaning,
                    int(HSMApplicationRule.FOCUSED_ACTION_MEANING),
                    int(HSMApplicationRule.ACTION_SEMANTIC_EVIDENCE),
                ),
                guarded_output_valid.shape,
            )
            .astype(jnp.int16)
            .reshape(-1),
            jnp.full(
                card_note_valid.size, int(HSMApplicationRule.CARD_NOTE), dtype=jnp.int16
            ),
        )
    )
    card_note_meanings = jnp.arange(8, dtype=jnp.int16) + int(
        HSMApplicationMeaning.PLAY_NOTE
    )
    application_meaning = jnp.concatenate(
        (
            jnp.full((1,), -1, dtype=jnp.int16),
            (
                focused_fields.reshape(-1) + int(HSMApplicationMeaning.FOCUSED_PLAY)
            ).astype(jnp.int16),
            (
                evidence_fields.reshape(-1) + int(HSMApplicationMeaning.EVIDENCE_TEMPO)
            ).astype(jnp.int16),
            jnp.broadcast_to(
                jnp.where(
                    guarded_is_meaning,
                    guarded_auxiliary + int(HSMApplicationMeaning.FOCUSED_PLAY),
                    guarded_auxiliary + int(HSMApplicationMeaning.EVIDENCE_TEMPO),
                ),
                guarded_output_valid.shape,
            )
            .astype(jnp.int16)
            .reshape(-1),
            card_note_meanings,
        )
    )
    action_subject_size = (
        1 + focused_size + evidence_valid.size + guarded_output_valid.size
    )
    subject_kind = jnp.concatenate(
        (
            jnp.full(
                action_subject_size,
                int(OutputSubjectKind.CANONICAL_ACTION),
                dtype=jnp.uint8,
            ),
            jnp.full(
                card_note_valid.size,
                int(OutputSubjectKind.STABLE_CARD),
                dtype=jnp.uint8,
            ),
        )
    )
    subject_id = jnp.concatenate((target[:action_subject_size], card_note_cards))
    program, output_ids, provenance_ids, outputs_fit = append_rule_outputs(
        program,
        request=request,
        acting_player=clue.giver,
        outer_observer=request.perspective_player,
        source_by_transition=source_by_transition,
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
    program, focused_fit = _append_focused_interpretations(
        program,
        request=request,
        clue=clue,
        source_by_transition=source_by_transition,
        valid=valid,
        kind=kind,
        target_index=target,
        auxiliary_index=auxiliary,
        output_row_ids=output_ids,
        output_provenance_ids=provenance_ids,
    )
    return program, outputs_fit & focused_fit


def _append_focused_interpretations(
    program: GuardedTemporalConstraintProgram,
    *,
    request: HSMEvaluationRequest,
    clue: ActionLocalClueContext,
    source_by_transition: jnp.ndarray,
    valid: jnp.ndarray,
    kind: jnp.ndarray,
    target_index: jnp.ndarray,
    auxiliary_index: jnp.ndarray,
    output_row_ids: jnp.ndarray,
    output_provenance_ids: jnp.ndarray,
):
    """Append canonical focused-meaning relationship rows beside their outputs."""

    focused_valid = valid & (kind == int(OutputKind.FOCUSED_MEANING))
    focused_target = target_index
    focused_meaning = auxiliary_index
    focused_output = output_row_ids
    focused_provenance = output_provenance_ids
    count = jnp.sum(focused_valid, dtype=jnp.int32)
    start = program.focused_interpretations.count.astype(jnp.int32)
    capacity = program.focused_interpretations.valid.size
    within_capacity = start + count <= capacity
    packed = jnp.nonzero(focused_valid, size=valid.size, fill_value=0)[0]
    axis = jnp.arange(valid.size, dtype=jnp.int32)
    write = within_capacity & (axis < count)
    target = jnp.where(write, start + axis, capacity)
    safe_transition = jnp.clip(request.target_boundary, 0, MAX_TRANSITIONS - 1)
    source_id = source_by_transition[safe_transition]
    historical_source = (request.target_boundary < request.evidence_boundary) & (
        source_id >= 0
    )
    table = program.focused_interpretations.replace(
        count=jnp.where(within_capacity, start + count, start),
        valid=program.focused_interpretations.valid.at[target].set(write, mode="drop"),
        source_id=program.focused_interpretations.source_id.at[target].set(
            jnp.where(write & historical_source, source_id, -1), mode="drop"
        ),
        action_id=program.focused_interpretations.action_id.at[target].set(
            jnp.where(write, focused_target[packed], -1), mode="drop"
        ),
        focus_card_id=program.focused_interpretations.focus_card_id.at[target].set(
            jnp.where(write, clue.focus_card_id, -1), mode="drop"
        ),
        meaning_decision_id=program.focused_interpretations.meaning_decision_id.at[
            target
        ].set(-1, mode="drop"),
        guard_id=program.focused_interpretations.guard_id.at[target].set(
            -1, mode="drop"
        ),
        provenance_id=program.focused_interpretations.provenance_id.at[target].set(
            jnp.where(write, focused_provenance[packed], -1), mode="drop"
        ),
        output_start=program.focused_interpretations.output_start.at[target].set(
            jnp.where(write, focused_output[packed], -1), mode="drop"
        ),
        meaning=program.focused_interpretations.meaning.at[target].set(
            jnp.where(write, focused_meaning[packed], 0).astype(jnp.uint8), mode="drop"
        ),
    )
    return program.replace(focused_interpretations=table), within_capacity


def append_direct_clue_outputs(
    program: GuardedTemporalConstraintProgram,
    *,
    request: HSMEvaluationRequest,
    clue: ActionLocalClueContext,
    source_by_transition: jnp.ndarray,
    direct_play: DirectPlayMeaning,
    ordinary_two_save: jnp.ndarray,
    focus_identity: jnp.ndarray,
    focus_connection: CanonicalPlayConnectionProjection,
    physical_predicate_set_ids: jnp.ndarray,
    physical_focus_identity_masks: jnp.ndarray,
    finesse_valid: jnp.ndarray,
    guarded_two_save_valid: jnp.ndarray,
) -> tuple[GuardedTemporalConstraintProgram, jnp.ndarray]:
    """Append direct clue outputs, provenance, and focused relationships."""

    return _append_clue_output_rows(
        program,
        request=request,
        clue=clue,
        source_by_transition=source_by_transition,
        direct_play=direct_play,
        ordinary_two_save=ordinary_two_save,
        focus_identity=focus_identity,
        focus_connection=focus_connection,
        physical_predicate_set_ids=physical_predicate_set_ids,
        physical_focus_identity_masks=physical_focus_identity_masks,
        finesse_valid=finesse_valid,
        guarded_two_save_valid=guarded_two_save_valid,
    )
