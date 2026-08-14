"""Own Tempo Clue applicability and semantic evidence."""

from __future__ import annotations

import jax.numpy as jnp

from ...replay.projection import HSMEvaluationRequest
from ...solver.executable import GuardedTemporalConstraintProgram
from ...solver.vocabulary import OutputKind, OutputSubjectKind
from ..meaning import (
    EvidenceFlag,
    HSMApplicationMeaning,
    HSMApplicationRule,
)
from .context import ActionLocalClueContext
from .output_storage import append_rule_outputs


def append_tempo(
    program: GuardedTemporalConstraintProgram,
    *,
    request: HSMEvaluationRequest,
    clue: ActionLocalClueContext,
    source_by_transition: jnp.ndarray,
    selected_play: jnp.ndarray,
    selected_connection: jnp.ndarray,
) -> tuple[GuardedTemporalConstraintProgram, jnp.ndarray, jnp.ndarray]:
    """Emit Tempo evidence and return its exact action-local truth."""

    tempo = selected_play & ~jnp.any(clue.newly_touched) & ~selected_connection
    valid = jnp.reshape(clue.valid & tempo, (1,))
    program, _, _, within_capacity = append_rule_outputs(
        program,
        request=request,
        acting_player=clue.giver,
        outer_observer=request.perspective_player,
        source_by_transition=source_by_transition,
        valid=valid,
        kind=jnp.full(valid.shape, int(OutputKind.SEMANTIC_EVIDENCE), dtype=jnp.uint8),
        target_index=jnp.full(valid.shape, clue.action_id, dtype=jnp.int16),
        auxiliary_index=jnp.full(valid.shape, int(EvidenceFlag.TEMPO), dtype=jnp.int32),
        identity_mask=jnp.zeros(valid.shape, dtype=jnp.uint32),
        physical_card_id=jnp.full(valid.shape, -1, dtype=jnp.int32),
        predicate_set_id=jnp.full(valid.shape, -1, dtype=jnp.int32),
        application_rule_id=jnp.full(
            valid.shape,
            int(HSMApplicationRule.ACTION_SEMANTIC_EVIDENCE),
            dtype=jnp.int16,
        ),
        application_meaning_id=jnp.full(
            valid.shape,
            int(HSMApplicationMeaning.EVIDENCE_TEMPO),
            dtype=jnp.int16,
        ),
        subject_kind=jnp.full(
            valid.shape, int(OutputSubjectKind.CANONICAL_ACTION), dtype=jnp.uint8
        ),
        subject_id=jnp.full(valid.shape, clue.action_id, dtype=jnp.int16),
    )
    return program, tempo, within_capacity
