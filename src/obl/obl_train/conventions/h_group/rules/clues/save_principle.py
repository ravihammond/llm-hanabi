"""Own Save Principle applicability, licenses, and semantic evidence."""

from __future__ import annotations

import jax.numpy as jnp

from ...replay.limits import MAX_HAND_SIZE
from ...replay.projection import HSMEvaluationRequest
from ...solver.executable import GuardedTemporalConstraintProgram
from ...solver.vocabulary import LicenseKind, OutputKind, OutputSubjectKind
from ..meaning import (
    Classifier,
    EvidenceFlag,
    HSMApplicationMeaning,
    HSMApplicationRule,
)
from .context import ActionLocalClueContext
from .license_storage import append_rule_licenses
from .output_storage import append_rule_outputs
from .physical import (
    MAX_HISTORICAL_FOCUS_LANES,
    PHYSICAL_SEMANTIC_VARIANT_COUNT,
)


def save_principle_license_capacity(num_players: int) -> int:
    """Return ordinary and guarded Save Principle license capacity."""

    return 1 + MAX_HISTORICAL_FOCUS_LANES * (num_players + 1)


def _save_principle_meaning(
    *,
    clue_valid: jnp.ndarray,
    focus_on_chop: jnp.ndarray,
    focus_newly_gotten: jnp.ndarray,
    focus_bad_touch: jnp.ndarray,
    focus_already_gotten: jnp.ndarray,
    focus_known_trash: jnp.ndarray,
    recipient_has_known_trash: jnp.ndarray,
    protective_meaning: jnp.ndarray,
) -> jnp.ndarray:
    """Apply every authorized Save Principle condition."""

    return (
        clue_valid
        & focus_on_chop
        & focus_newly_gotten
        & ~focus_bad_touch
        & ~focus_already_gotten
        & ~focus_known_trash
        & ~recipient_has_known_trash
        & protective_meaning
    )


def append_save_principle(
    program: GuardedTemporalConstraintProgram,
    *,
    request: HSMEvaluationRequest,
    clue: ActionLocalClueContext,
    source_by_transition: jnp.ndarray,
    peer_meaning_by_identity: jnp.ndarray,
    focus_bad_touch_domain: jnp.ndarray,
    known_trash: jnp.ndarray,
    physical_predicate_set_ids: jnp.ndarray,
    physical_focus_identity_masks: jnp.ndarray,
    focus_identity: jnp.ndarray,
) -> tuple[GuardedTemporalConstraintProgram, jnp.ndarray]:
    """Construct and emit ordinary and guarded urgent-protection rows."""

    identity_bits = clue.identity_bits
    focus_selector = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32) == clue.focus_slot
    focus_new = jnp.any(clue.newly_touched & focus_selector)
    focus_already = clue.already_gotten_by_card[clue.safe_focus_card_id]
    focus_known_trash = known_trash[jnp.clip(clue.focus_slot, 0, MAX_HAND_SIZE - 1)]
    focus_bad_by_identity = (focus_bad_touch_domain & identity_bits) != 0
    guarded_save = _save_principle_meaning(
        clue_valid=clue.valid,
        focus_on_chop=clue.focus_on_chop,
        focus_newly_gotten=focus_new,
        focus_bad_touch=focus_bad_by_identity,
        focus_already_gotten=focus_already,
        focus_known_trash=focus_known_trash,
        recipient_has_known_trash=jnp.any(known_trash),
        protective_meaning=jnp.ones_like(peer_meaning_by_identity, dtype=jnp.bool_),
    )
    save_by_identity = guarded_save & peer_meaning_by_identity
    guarded_save_by_lane = jnp.any(
        ((physical_focus_identity_masks[:, None] & identity_bits[None, :]) != 0)
        & guarded_save[None, :],
        axis=1,
    )
    save_domain = clue.outer_focus_post_clue_identity_domain & jnp.bitwise_or.reduce(
        jnp.where(save_by_identity, identity_bits, jnp.uint32(0))
    )
    ordinary_valid = jnp.reshape(clue.valid & (save_domain != 0), (1,))
    ordinary_cards = (
        jnp.full((1, MAX_HAND_SIZE), -1, dtype=jnp.int32)
        .at[0, 0]
        .set(clue.focus_card_id)
    )
    ordinary_masks = (
        jnp.zeros((1, MAX_HAND_SIZE), dtype=jnp.uint32).at[0, 0].set(save_domain)
    )
    set_ids = physical_predicate_set_ids.reshape(-1)
    set_valid = set_ids >= 0
    lane = jnp.arange(set_ids.size, dtype=jnp.int32) // PHYSICAL_SEMANTIC_VARIANT_COUNT
    guarded_valid = set_valid & guarded_save_by_lane[lane]
    valid = jnp.concatenate((ordinary_valid, guarded_valid))
    empty_guarded_cards = jnp.full(
        (guarded_valid.size, MAX_HAND_SIZE), -1, dtype=jnp.int32
    )
    empty_guarded_masks = jnp.zeros(
        (guarded_valid.size, MAX_HAND_SIZE), dtype=jnp.uint32
    )
    program, licenses_fit = append_rule_licenses(
        program,
        root_boundary=request.target_boundary,
        valid=valid,
        positive=jnp.ones(valid.shape, dtype=jnp.bool_),
        action_id=jnp.full(valid.shape, clue.action_id, dtype=jnp.int16),
        classifier_id=jnp.full(
            valid.shape, int(Classifier.SAVE_PRINCIPLE), dtype=jnp.int8
        ),
        kind=jnp.full(valid.shape, int(LicenseKind.FOLLOW), dtype=jnp.uint8),
        physical_card_ids=jnp.concatenate((ordinary_cards, empty_guarded_cards)),
        physical_identity_masks=jnp.concatenate((ordinary_masks, empty_guarded_masks)),
        physical_predicate_set_ids=jnp.concatenate(
            (jnp.full((1,), -1, dtype=jnp.int32), set_ids)
        ),
    )

    ordinary_evidence = jnp.reshape(clue.valid & save_by_identity[focus_identity], (1,))
    evidence_valid = jnp.concatenate((ordinary_evidence, guarded_valid))
    evidence_sets = jnp.concatenate((jnp.full((1,), -1, dtype=jnp.int32), set_ids))
    program, _, _, outputs_fit = append_rule_outputs(
        program,
        request=request,
        acting_player=clue.giver,
        outer_observer=request.perspective_player,
        source_by_transition=source_by_transition,
        valid=evidence_valid,
        kind=jnp.full(
            evidence_valid.shape, int(OutputKind.SEMANTIC_EVIDENCE), dtype=jnp.uint8
        ),
        target_index=jnp.full(evidence_valid.shape, clue.action_id, dtype=jnp.int16),
        auxiliary_index=jnp.full(
            evidence_valid.shape,
            int(EvidenceFlag.SAVE_PRINCIPLE_APPLIED),
            dtype=jnp.int32,
        ),
        identity_mask=jnp.zeros(evidence_valid.shape, dtype=jnp.uint32),
        physical_card_id=jnp.full(evidence_valid.shape, -1, dtype=jnp.int32),
        predicate_set_id=evidence_sets,
        application_rule_id=jnp.full(
            evidence_valid.shape,
            int(HSMApplicationRule.ACTION_SEMANTIC_EVIDENCE),
            dtype=jnp.int16,
        ),
        application_meaning_id=jnp.full(
            evidence_valid.shape,
            int(HSMApplicationMeaning.EVIDENCE_SAVE_PRINCIPLE_APPLIED),
            dtype=jnp.int16,
        ),
        subject_kind=jnp.full(
            evidence_valid.shape,
            int(OutputSubjectKind.CANONICAL_ACTION),
            dtype=jnp.uint8,
        ),
        subject_id=jnp.full(evidence_valid.shape, clue.action_id, dtype=jnp.int16),
    )
    return program, licenses_fit & outputs_fit
