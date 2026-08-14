"""Compose one prepared clue action into canonical plan relations."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import lax

from ..canonical import (
    canonical_gtp_duplicate_projection,
    canonical_gtp_payload,
    canonical_save_principle,
)
from ...replay.limits import MAX_ACTIONS, MAX_HAND_SIZE
from ...replay.preparation import PreparedReplayBoundary
from ...replay.projection import HSMEvaluationRequest
from ...replay.state import CardZone
from ...solver.executable import GuardedTemporalConstraintProgram
from ...solver.vocabulary import LicenseKind
from ..evidence import ActionClassification
from ..meaning import Classifier, FocusedMeaning, NUM_CLASSIFIERS
from ..relationships.projection import (
    CanonicalPlayConnectionProjection,
    HistoricalSemanticReplay,
)
from .branch import append_clue_branch
from .context import ActionLocalClueContext
from .direct_play import DirectPlayMeaning, direct_play_meaning
from .focused_saves import clue_identity_bits
from .license_rows import (
    CORRELATED_DUPLICATE_PREDICATE_COUNT,
    append_action_license_rows,
    attach_waiting_fallback_rows,
    compile_physical_license_rows,
    known_trash_slots,
    ordinary_license_coordinates,
    response_dependency_rows,
)
from .outputs import append_clue_outputs
from .physical import compile_clue_physical_semantics, guarded_clue_license_rows
from .relationships import append_clue_relationship_rows


class _PreparedLicenseSemantics(NamedTuple):
    """Private, immediately consumed arrays aligned with canonical relations."""

    physical_predicate_sets: object
    physical_predicate_set_ids: jnp.ndarray
    physical_focus_identity_masks: jnp.ndarray
    physical_focus_card_id: jnp.ndarray
    finesse_valid: jnp.ndarray
    guarded_two_save_valid: jnp.ndarray
    guarded_save_principle_by_lane: jnp.ndarray
    direct_play: DirectPlayMeaning
    hand_good_touch_masks: jnp.ndarray
    focused_meaning_valid: jnp.ndarray
    focused_meaning_physical_card_id: jnp.ndarray
    focused_meaning_identity_mask: jnp.ndarray
    ordinary_valid: jnp.ndarray
    physical_predicate_count: jnp.ndarray
    physical_card_ids: jnp.ndarray
    physical_identity_masks: jnp.ndarray
    ordinary_follow_valid: jnp.ndarray
    duplicate_valid: jnp.ndarray
    duplicate_new_card_id: jnp.ndarray
    duplicate_gotten_card_id: jnp.ndarray
    duplicate_identity_mask: jnp.ndarray
    guarded_license_rows: tuple[jnp.ndarray, ...]
    safe_retained_action: jnp.ndarray
    response_action_ids: jnp.ndarray | None
    action_ids: jnp.ndarray
    physical_within_capacity: jnp.ndarray


def _prepare_license_semantics(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    program: GuardedTemporalConstraintProgram,
    clue: ActionLocalClueContext,
    classification: ActionClassification,
    acting_player: jnp.ndarray,
    connection_projection: CanonicalPlayConnectionProjection,
    blocked_finesse_owner: jnp.ndarray,
    retained_action_id: jnp.ndarray | None,
) -> _PreparedLicenseSemantics:
    """Derive physical and focused facts once on their canonical axes."""

    archive = boundary.replay
    transition = request.target_boundary.astype(jnp.int32)
    identity_bits = clue.identity_bits
    trash_identity_mask = jnp.bitwise_or.reduce(
        jnp.where(
            boundary.actors.trash_identity_membership[transition],
            identity_bits,
            jnp.uint32(0),
        )
    )
    direct_play = direct_play_meaning(
        ready=clue.identity_ready,
        waiting=connection_projection.waiting_play,
    )
    known_trash = known_trash_slots(
        clue.hand_card_ids,
        archive.literal_identity_mask_before[transition, clue.recipient],
        trash_identity_mask,
    )
    side_new = clue.newly_touched & (clue.hand_card_ids != clue.focus_card_id)
    card_in_hand = archive.card_zone[transition] == int(CardZone.HAND)
    outer_observer = request.perspective_player.astype(jnp.int32)
    post_clue_gotten = clue.already_gotten_by_card | clue.touched_by_card
    clue_identity_lanes = clue_identity_bits(clue.clue_value, clue.clue_is_color)
    duplicate_projection = canonical_gtp_duplicate_projection(
        source_identity_domains=clue.source_post_clue_identity_domains,
        outer_identity_domains=clue.outer_post_clue_identity_domains,
        card_in_hand=card_in_hand,
        card_owner=archive.card_owner_seat[transition],
        already_gotten_after_clue=post_clue_gotten,
        newly_touched_by_card=clue.touched_by_card & ~clue.already_gotten_by_card,
        candidate_card_ids=clue.hand_card_ids,
        outer_hand_card_ids=boundary.actors.hand_card_ids_by_player[
            transition, outer_observer
        ],
        clue_identity_bits=clue_identity_lanes,
        giver=acting_player,
        outer_observer=outer_observer,
    )
    hand_domains = clue.source_post_clue_identity_domains[clue.safe_hand_card_ids]
    _, _, hand_good_touch_masks, hand_bad_touch_masks = canonical_gtp_payload(
        candidate_identity_mask=hand_domains,
        newly_touched=clue.newly_touched,
        duplicate_or_already_gotten_identity_mask=duplicate_projection.unary_identity_mask,
        trash_identity_mask=trash_identity_mask,
    )
    safe_focus_slot = jnp.clip(clue.focus_slot, 0, MAX_HAND_SIZE - 1)
    focus_good_touch_domain = hand_good_touch_masks[safe_focus_slot]
    focus_bad_touch_domain = hand_bad_touch_masks[safe_focus_slot]
    duplicate_valid = duplicate_projection.correlated_valid.reshape(
        (CORRELATED_DUPLICATE_PREDICATE_COUNT,)
    )
    duplicate_new_card_id = duplicate_projection.correlated_new_card_id.reshape(
        (CORRELATED_DUPLICATE_PREDICATE_COUNT,)
    )
    duplicate_gotten_card_id = duplicate_projection.correlated_gotten_card_id.reshape(
        (CORRELATED_DUPLICATE_PREDICATE_COUNT,)
    )
    duplicate_identity_mask = duplicate_projection.correlated_identity_mask.reshape(
        (CORRELATED_DUPLICATE_PREDICATE_COUNT,)
    )
    (
        physical_predicate_sets,
        physical_predicate_set_ids,
        physical_focus_identity_masks,
        physical_focus_card_id,
        finesse_valid,
        _finesse_owner,
        _finesse_card_id,
        _finesse_prerequisite_count,
        _finesse_prerequisite_card_ids,
        _finesse_prerequisite_identity_masks,
        guarded_two_save_valid,
        physical_within_capacity,
    ) = compile_clue_physical_semantics(
        table=program.physical_predicate_sets,
        active=clue.valid,
        focus_card_id=clue.focus_card_id,
        focus_identity_domain=clue.outer_focus_post_clue_identity_domain,
        clue_identity_bits=clue_identity_lanes,
        giver=acting_player,
        recipient=clue.recipient,
        num_players=archive.num_players,
        connection_projection=connection_projection,
        blocked_finesse_owner=blocked_finesse_owner,
        outer_identity_domains=clue.outer_post_clue_identity_domains,
        giver_visible_card_ids=clue.giver_visible_card_ids,
        giver_visible_is_chop=clue.giver_visible_is_chop,
        two_save_structural=clue.identity_two_save_structural,
    )
    guarded_two_save_mask = jnp.bitwise_or.reduce(
        jnp.where(guarded_two_save_valid, physical_focus_identity_masks, jnp.uint32(0))
    )
    conditional_two_save = guarded_two_save_mask & identity_bits != 0
    ordinary_two_save = clue.identity_two_save & ~conditional_two_save
    peer_meaning = (
        direct_play.play
        | clue.identity_five_save
        | ordinary_two_save
        | clue.identity_critical_save
    )
    domain = clue.outer_focus_post_clue_identity_domain
    follow_domain = domain & jnp.bitwise_or.reduce(
        jnp.where(peer_meaning, identity_bits, jnp.uint32(0))
    )
    violation_domain = domain & ~follow_domain
    safe_action = jnp.clip(clue.action_id, 0, MAX_ACTIONS - 1)
    safe_retained_action = jnp.asarray(0, dtype=jnp.int32)
    if retained_action_id is None:
        rule_follow = classification.rule_follow_mask
        rule_violation = classification.rule_violation_mask
        focused_valid = classification.focused_meaning_mask
        opportunity_action_id = safe_action
        override_active = clue.valid
        response_action_ids = None
        action_ids = jnp.arange(MAX_ACTIONS, dtype=jnp.int16)
    else:
        safe_retained_action = jnp.clip(retained_action_id, 0, MAX_ACTIONS - 1)
        rule_follow = lax.dynamic_index_in_dim(
            classification.rule_follow_mask, safe_retained_action, axis=1, keepdims=True
        )
        rule_violation = lax.dynamic_index_in_dim(
            classification.rule_violation_mask, safe_retained_action, axis=1, keepdims=True
        )
        focused_valid = lax.dynamic_index_in_dim(
            classification.focused_meaning_mask, safe_retained_action, axis=0, keepdims=True
        )
        opportunity_action_id = jnp.asarray(0, dtype=jnp.int32)
        override_active = clue.valid & (safe_retained_action == safe_action)
        response_action_ids = jnp.reshape(safe_retained_action, (1,))
        action_ids = jnp.reshape(safe_retained_action.astype(jnp.int16), (1,))
    focused_domains = jnp.stack(
        (
            domain & jnp.bitwise_or.reduce(jnp.where(direct_play.play, identity_bits, jnp.uint32(0))),
            domain & jnp.bitwise_or.reduce(jnp.where(clue.identity_five_save, identity_bits, jnp.uint32(0))),
            domain & jnp.bitwise_or.reduce(jnp.where(ordinary_two_save, identity_bits, jnp.uint32(0))),
            domain & jnp.bitwise_or.reduce(jnp.where(clue.identity_critical_save, identity_bits, jnp.uint32(0))),
        )
    )
    focused_card = jnp.full(focused_valid.shape, -1, dtype=jnp.int32)
    focused_mask = jnp.zeros(focused_valid.shape, dtype=jnp.uint32)
    focused_valid = focused_valid.at[opportunity_action_id].set(
        jnp.where(override_active, focused_domains != 0, focused_valid[opportunity_action_id])
    )
    focused_card = focused_card.at[opportunity_action_id].set(
        jnp.where(override_active & (focused_domains != 0), clue.focus_card_id, -1)
    )
    focused_mask = focused_mask.at[opportunity_action_id].set(
        jnp.where(override_active, focused_domains, jnp.uint32(0))
    )
    focus_new = jnp.any(clue.newly_touched & (clue.hand_card_ids == clue.focus_card_id))
    focus_already = clue.already_gotten_by_card[clue.safe_focus_card_id]
    focus_known_trash = known_trash[safe_focus_slot]
    focus_bad_by_identity = focus_bad_touch_domain & identity_bits != 0
    save_principle = canonical_save_principle(
        clue_valid=clue.valid,
        focus_on_chop=clue.focus_on_chop,
        focus_newly_gotten=focus_new,
        focus_bad_touch=focus_bad_by_identity,
        focus_already_gotten=focus_already,
        focus_known_trash=focus_known_trash,
        recipient_has_known_trash=jnp.any(known_trash),
        protective_meaning=peer_meaning,
    )
    guarded_save = canonical_save_principle(
        clue_valid=clue.valid,
        focus_on_chop=clue.focus_on_chop,
        focus_newly_gotten=focus_new,
        focus_bad_touch=focus_bad_by_identity,
        focus_already_gotten=focus_already,
        focus_known_trash=focus_known_trash,
        recipient_has_known_trash=jnp.any(known_trash),
        protective_meaning=jnp.ones_like(peer_meaning, dtype=jnp.bool_),
    )
    guarded_save_by_lane = jnp.any(
        ((physical_focus_identity_masks[:, None] & identity_bits[None, :]) != 0)
        & guarded_save[None, :],
        axis=1,
    )
    guarded_rows = guarded_clue_license_rows(
        predicate_set_ids=physical_predicate_set_ids,
        action_id=clue.action_id,
        save_principle_by_lane=guarded_save_by_lane,
    )
    ordinary = compile_physical_license_rows(
        domain,
        save_principle,
        identity_bits,
        rule_follow,
        override_active,
        opportunity_action_id,
        follow_domain,
        violation_domain,
        rule_violation,
        clue.focus_card_id,
        side_new,
        clue.hand_card_ids,
        hand_good_touch_masks,
        focus_good_touch_domain,
        hand_bad_touch_masks,
        jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32),
        clue.valid,
        focus_bad_touch_domain,
        duplicate_valid,
        duplicate_new_card_id,
        duplicate_gotten_card_id,
        duplicate_identity_mask,
    )
    return _PreparedLicenseSemantics(
        physical_predicate_sets,
        physical_predicate_set_ids,
        physical_focus_identity_masks,
        physical_focus_card_id,
        finesse_valid,
        guarded_two_save_valid,
        guarded_save_by_lane,
        direct_play,
        hand_good_touch_masks,
        focused_valid,
        focused_card,
        focused_mask,
        *ordinary,
        guarded_rows,
        safe_retained_action,
        response_action_ids,
        action_ids,
        physical_within_capacity,
    )


def _append_prepared_license_rows(
    program: GuardedTemporalConstraintProgram,
    *,
    archive,
    request: HSMEvaluationRequest,
    prepared: _PreparedLicenseSemantics,
    acting_player: jnp.ndarray,
    historical_replay: HistoricalSemanticReplay,
    source_by_transition: jnp.ndarray,
):
    """Attach response dependencies and write all Action License row families."""

    (
        response_source_transition,
        action_dependency_count,
        action_dependencies,
        dependent_waiting,
    ) = response_dependency_rows(
        archive,
        request,
        historical_replay.result.play_connections,
        historical_replay.result.obligations,
        acting_player,
        prepared.response_action_ids,
    )
    valid = prepared.ordinary_valid
    source_transition = jnp.broadcast_to(
        response_source_transition[None, :, :], valid.shape
    )
    source_transition = source_transition.at[0, int(Classifier.FOCUSED_CLUE)].set(
        jnp.where(
            dependent_waiting,
            jnp.int16(-1),
            source_transition[0, int(Classifier.FOCUSED_CLUE)],
        )
    )
    required_count = jnp.zeros(valid.shape, dtype=jnp.int32)
    for contribution in (0, 3):
        required_count = required_count.at[
            contribution, int(Classifier.FOCUSED_CLUE)
        ].set(jnp.where(dependent_waiting, action_dependency_count, 0))
    required_transitions = jnp.full(
        valid.shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int16
    )
    dependencies = jnp.where(
        dependent_waiting[:, None], action_dependencies, jnp.int16(-1)
    )
    for contribution in (0, 3):
        required_transitions = required_transitions.at[
            contribution, int(Classifier.FOCUSED_CLUE)
        ].set(dependencies)
    valid, positive, physical_count, physical_cards, physical_masks = (
        attach_waiting_fallback_rows(
            valid,
            prepared.ordinary_follow_valid,
            prepared.physical_predicate_count,
            prepared.physical_card_ids,
            prepared.physical_identity_masks,
            dependent_waiting,
        )
    )
    source_transition = source_transition.at[2:4, int(Classifier.FOCUSED_CLUE)].set(
        jnp.int16(-1)
    )
    ordinary_action, ordinary_classifier, ordinary_kind = ordinary_license_coordinates(
        valid, prepared.action_ids
    )
    duplicate_shape = prepared.duplicate_valid.shape
    duplicate_action = jnp.broadcast_to(prepared.action_ids[None, :], duplicate_shape)
    duplicate_cards = (
        jnp.full(duplicate_shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int32)
        .at[..., 0]
        .set(prepared.duplicate_new_card_id)
        .at[..., 1]
        .set(prepared.duplicate_gotten_card_id)
    )
    duplicate_masks = (
        jnp.zeros(duplicate_shape + (MAX_HAND_SIZE,), dtype=jnp.uint32)
        .at[..., 0]
        .set(prepared.duplicate_identity_mask)
        .at[..., 1]
        .set(prepared.duplicate_identity_mask)
    )
    (
        guarded_valid,
        guarded_positive,
        guarded_kind,
        guarded_action,
        guarded_classifier,
        guarded_set_count,
        guarded_set_ids,
        guarded_set_expected,
    ) = prepared.guarded_license_rows

    def combine(ordinary, duplicates, guarded):
        """Flatten direct row families in canonical semantic order."""

        return jnp.concatenate(
            (
                ordinary.reshape(-1, *ordinary.shape[3:]),
                duplicates.reshape(-1, *duplicates.shape[2:]),
                guarded.reshape(-1, *guarded.shape[1:]),
            ),
            axis=0,
        )

    ordinary_set_count = jnp.zeros(valid.shape, dtype=jnp.int32)
    ordinary_set_ids = jnp.full(valid.shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int32)
    ordinary_set_expected = jnp.ones(
        valid.shape + (MAX_HAND_SIZE,), dtype=jnp.bool_
    )
    duplicate_refs = jnp.full(duplicate_shape, -1, dtype=jnp.int16)
    duplicate_required = jnp.full(
        duplicate_shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int16
    )
    guarded_refs = jnp.full(guarded_valid.shape, -1, dtype=jnp.int16)
    guarded_required = jnp.full(
        guarded_valid.shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int16
    )
    empty_duplicate_sets = jnp.zeros(duplicate_shape, dtype=jnp.int32)
    empty_duplicate_set_ids = jnp.full(
        duplicate_shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int32
    )
    empty_duplicate_set_expected = jnp.ones(
        duplicate_shape + (MAX_HAND_SIZE,), dtype=jnp.bool_
    )
    empty_guarded_cards = jnp.full(
        guarded_valid.shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int32
    )
    empty_guarded_masks = jnp.zeros(
        guarded_valid.shape + (MAX_HAND_SIZE,), dtype=jnp.uint32
    )
    return append_action_license_rows(
        program.replace(physical_predicate_sets=prepared.physical_predicate_sets),
        root_boundary=request.target_boundary,
        guard_id=jnp.asarray(-1, dtype=jnp.int32),
        source_by_transition=source_by_transition,
        valid=combine(valid, prepared.duplicate_valid, guarded_valid),
        positive=combine(positive, prepared.duplicate_valid, guarded_positive),
        action_id=combine(ordinary_action, duplicate_action, guarded_action),
        classifier_id=combine(
            ordinary_classifier,
            jnp.full(duplicate_shape, int(Classifier.GOOD_TOUCH), dtype=jnp.int8),
            guarded_classifier,
        ),
        kind=combine(
            ordinary_kind,
            jnp.full(duplicate_shape, int(LicenseKind.VIOLATION), dtype=jnp.uint8),
            guarded_kind,
        ),
        source_transition=combine(source_transition, duplicate_refs, guarded_refs),
        required_source_count=combine(
            required_count,
            jnp.zeros(duplicate_shape, dtype=jnp.int32),
            jnp.zeros(guarded_valid.shape, dtype=jnp.int32),
        ),
        required_source_transitions=combine(
            required_transitions, duplicate_required, guarded_required
        ),
        physical_predicate_count=combine(
            physical_count,
            jnp.where(prepared.duplicate_valid, 2, 0).astype(jnp.int32),
            jnp.zeros(guarded_valid.shape, dtype=jnp.int32),
        ),
        physical_card_ids=combine(physical_cards, duplicate_cards, empty_guarded_cards),
        physical_identity_masks=combine(
            physical_masks, duplicate_masks, empty_guarded_masks
        ),
        physical_predicate_set_count=combine(
            ordinary_set_count, empty_duplicate_sets, guarded_set_count
        ),
        physical_predicate_set_ids=combine(
            ordinary_set_ids, empty_duplicate_set_ids, guarded_set_ids
        ),
        physical_predicate_set_expected=combine(
            ordinary_set_expected, empty_duplicate_set_expected, guarded_set_expected
        ),
    )


def append_clue_action_plan_relations(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    program: GuardedTemporalConstraintProgram,
    clue: ActionLocalClueContext,
    classification: ActionClassification,
    acting_player: jnp.ndarray,
    historical_replay: HistoricalSemanticReplay,
    connection_projection: CanonicalPlayConnectionProjection,
    blocked_finesse_owner: jnp.ndarray,
    source_by_transition: jnp.ndarray,
    *,
    retained_action_id: jnp.ndarray | None = None,
):
    """Emit one prepared clue action into every canonical executable relation."""

    archive = boundary.replay
    program, guard_id, branch_fit = append_clue_branch(
        program,
        request=request,
        num_players=archive.num_players,
        clue=clue,
        source_by_transition=source_by_transition,
    )
    prepared = _prepare_license_semantics(
        boundary,
        request,
        program,
        clue,
        classification,
        acting_player,
        connection_projection,
        blocked_finesse_owner,
        retained_action_id,
    )
    program, root_start, root_count, licenses_fit = _append_prepared_license_rows(
        program,
        archive=archive,
        request=request,
        prepared=prepared,
        acting_player=acting_player,
        historical_replay=historical_replay,
        source_by_transition=source_by_transition,
    )
    program, relationships_fit = append_clue_relationship_rows(
        program,
        request=request,
        acting_player=acting_player,
        outer_observer=archive.perspective_player,
        guard_id=guard_id,
        clue=clue,
        classification=classification,
        connection_projection=connection_projection,
        source_by_transition=source_by_transition,
    )
    program, outputs_fit = append_clue_outputs(
        program,
        request=request,
        clue=clue,
        acting_player=acting_player,
        outer_observer=archive.perspective_player,
        source_by_transition=source_by_transition,
        classification=classification,
        retained_action_id=retained_action_id,
        safe_retained_action=prepared.safe_retained_action,
        focused_meaning_valid=prepared.focused_meaning_valid,
        focused_meaning_physical_card_id=prepared.focused_meaning_physical_card_id,
        focused_meaning_identity_mask=prepared.focused_meaning_identity_mask,
        direct_play=prepared.direct_play,
        identity_bits=clue.identity_bits,
        hand_good_touch_masks=prepared.hand_good_touch_masks,
        physical_predicate_set_ids=prepared.physical_predicate_set_ids,
        physical_focus_identity_masks=prepared.physical_focus_identity_masks,
        physical_focus_card_id=prepared.physical_focus_card_id,
        finesse_valid=prepared.finesse_valid,
        guarded_two_save_valid=prepared.guarded_two_save_valid,
        guarded_save_principle_by_lane=prepared.guarded_save_principle_by_lane,
    )
    return (
        program,
        root_start,
        root_count,
        branch_fit
        & prepared.physical_within_capacity
        & licenses_fit
        & relationships_fit
        & outputs_fit,
    )
