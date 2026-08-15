"""Project chronological Program declarations onto current Card Notes."""

from __future__ import annotations

import jax.numpy as jnp
from jax import lax

from ..replay.limits import MAX_HAND_SIZE
from ..rules.evidence import CardNotes
from ..rules.meaning import NUM_FOCUSED_MEANINGS
from ..solver.executable import GuardedTemporalConstraintProgram
from ..solver.vocabulary import OutputKind


def project_declared_card_notes(
    program: GuardedTemporalConstraintProgram,
    template_notes: CardNotes,
    *,
    target_boundary: jnp.ndarray,
    disabled_sources: jnp.ndarray,
) -> CardNotes:
    """Project prior declared outputs onto candidate-bounded current slots."""

    outputs = program.output_contributions
    sources = program.sources
    if disabled_sources.shape != sources.valid.shape:
        raise ValueError("disabled Source mask must match the canonical Source axis")
    source_id = outputs.source_id.astype(jnp.int32)
    source_in_range = (source_id >= 0) & (source_id < sources.valid.size)
    safe_source = jnp.clip(source_id, 0, sources.valid.size - 1)
    transition = sources.source_transition_index[safe_source].astype(jnp.int32)
    declared = (
        outputs.valid
        & outputs.positive
        & source_in_range
        & sources.valid[safe_source]
        & (transition >= 0)
        & (transition < target_boundary)
        & ~disabled_sources[safe_source]
    )
    masks = jnp.stack(
        (
            template_notes.play_identity_mask,
            template_notes.ready_play_identity_mask,
            template_notes.waiting_play_identity_mask,
            template_notes.five_save_identity_mask,
            template_notes.two_save_identity_mask,
            template_notes.critical_save_identity_mask,
            template_notes.prompt_identity_mask,
            template_notes.finesse_identity_mask,
            template_notes.good_touch_identity_mask,
        )
    )
    physical_match = template_notes.valid[None, :] & (
        outputs.physical_card_id[:, None] == template_notes.stable_card_id[None, :]
    )
    physical_slot = jnp.argmax(physical_match, axis=1).astype(jnp.int32)
    meaning_field = jnp.asarray((0, 3, 4, 5), dtype=jnp.int32)

    def add_row(row: jnp.ndarray, note_masks: jnp.ndarray) -> jnp.ndarray:
        """Reduce one declared Card Note or focused meaning."""

        is_note = outputs.kind[row] == int(OutputKind.CARD_NOTE)
        is_meaning = outputs.kind[row] == int(OutputKind.FOCUSED_MEANING)
        auxiliary = outputs.auxiliary_index[row].astype(jnp.int32)
        target = outputs.target_index[row].astype(jnp.int32)
        has_physical_slot = jnp.any(physical_match[row])
        slot = jnp.where(has_physical_slot, physical_slot[row], target)
        field = jnp.where(
            is_note,
            auxiliary,
            meaning_field[jnp.clip(auxiliary, 0, NUM_FOCUSED_MEANINGS - 1)],
        )
        valid = (
            declared[row]
            & (is_note | is_meaning)
            & (field >= 0)
            & (field < masks.shape[0])
            & (slot >= 0)
            & (slot < MAX_HAND_SIZE)
            & template_notes.valid[jnp.clip(slot, 0, MAX_HAND_SIZE - 1)]
            & (~is_meaning | has_physical_slot)
        )
        safe_field = jnp.clip(field, 0, masks.shape[0] - 1)
        safe_slot = jnp.clip(slot, 0, MAX_HAND_SIZE - 1)
        identity_mask = outputs.identity_mask[row] & (
            template_notes.candidate_identity_mask[safe_slot]
        )
        updated = note_masks[safe_field, safe_slot] | identity_mask
        return note_masks.at[safe_field, safe_slot].set(
            jnp.where(valid, updated, note_masks[safe_field, safe_slot])
        )

    masks = lax.fori_loop(0, outputs.valid.size, add_row, masks)
    return template_notes.replace(
        play_identity_mask=masks[0],
        ready_play_identity_mask=masks[1],
        waiting_play_identity_mask=masks[2],
        five_save_identity_mask=masks[3],
        two_save_identity_mask=masks[4],
        critical_save_identity_mask=masks[5],
        prompt_identity_mask=masks[6],
        finesse_identity_mask=masks[7],
        good_touch_identity_mask=masks[8],
    )
