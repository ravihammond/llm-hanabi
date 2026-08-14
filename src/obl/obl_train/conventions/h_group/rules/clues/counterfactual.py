"""Interpret observer-relative counterfactual clue candidates."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import jit

from ..canonical import (
    canonical_gtp,
    canonical_gtp_payload,
    canonical_gtp_unary_duplicate_identity_masks,
    canonical_save_principle,
)
from ...replay.limits import (
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    NUM_IDENTITIES,
)
from ...replay.preparation import PreparedReplayBoundary
from ...replay.projection import HSMEvaluationRequest
from ...replay.state import CardZone
from ..meaning import Classifier, EvidenceFlag, FocusedMeaning
from ..relationships.state import ObligationKind
from ..relationships.projection import (
    HistoricalSemanticReplay,
    canonical_play_connection_projection,
    pack_public_play_prerequisites,
)
from .context import prepare_clue_context
from .direct_play import direct_play_meaning


def _emit_clue_interpretation(
    request,
    result,
    clue_valid,
    focused_follow,
    focused_violation,
    good_touch_follow,
    good_touch_violation,
    play,
    five_save,
    two_save,
    critical_save,
    ready_play,
    waiting_play,
    prompt_connection,
    finesse_connection,
    save_principle,
    tempo,
    mcvp_follow,
    connection_projection,
    prerequisite_count,
    prerequisite_card_ids,
    prerequisite_identity,
    focus_card_id,
    focus_identity,
    focus_slot,
    prompt_owner,
    finesse_owner,
):
    """Pack direct-clue meanings, relationships, obligations, and capacity."""

    save_follow = save_principle
    mcvp_enabled = request.mcvp_enabled
    mcvp_follow = clue_valid & mcvp_enabled & mcvp_follow
    mcvp_violation = clue_valid & mcvp_enabled & ~mcvp_follow
    rule_follow = result.action_classification.rule_follow_mask
    rule_violation = result.action_classification.rule_violation_mask
    rule_follow = rule_follow.at[int(Classifier.FOCUSED_CLUE)].set(focused_follow)
    rule_violation = rule_violation.at[int(Classifier.FOCUSED_CLUE)].set(
        focused_violation
    )
    rule_follow = rule_follow.at[int(Classifier.GOOD_TOUCH)].set(good_touch_follow)
    rule_violation = rule_violation.at[int(Classifier.GOOD_TOUCH)].set(
        good_touch_violation
    )
    rule_follow = rule_follow.at[int(Classifier.SAVE_PRINCIPLE)].set(save_follow)
    rule_follow = rule_follow.at[int(Classifier.MCVP)].set(mcvp_follow)
    rule_violation = rule_violation.at[int(Classifier.MCVP)].set(mcvp_violation)
    focused_meanings = result.action_classification.focused_meaning_mask
    focused_meanings = focused_meanings.at[:, int(FocusedMeaning.PLAY)].set(
        clue_valid & play
    )
    focused_meanings = focused_meanings.at[:, int(FocusedMeaning.FIVE_SAVE)].set(
        clue_valid & five_save
    )
    focused_meanings = focused_meanings.at[:, int(FocusedMeaning.TWO_SAVE)].set(
        clue_valid & two_save
    )
    focused_meanings = focused_meanings.at[:, int(FocusedMeaning.CRITICAL_SAVE)].set(
        clue_valid & critical_save
    )
    evidence = result.action_classification.semantic_evidence_mask
    evidence = evidence.at[:, int(EvidenceFlag.PLAY_READY)].set(clue_valid & ready_play)
    evidence = evidence.at[:, int(EvidenceFlag.PLAY_WAITING)].set(
        clue_valid & waiting_play
    )
    evidence = evidence.at[:, int(EvidenceFlag.PLAY_PROMPT)].set(
        clue_valid & prompt_connection
    )
    evidence = evidence.at[:, int(EvidenceFlag.PLAY_FINESSE)].set(
        clue_valid & finesse_connection
    )
    evidence = evidence.at[:, int(EvidenceFlag.TEMPO)].set(clue_valid & tempo)
    evidence = evidence.at[:, int(EvidenceFlag.SAVE_PRINCIPLE_APPLIED)].set(save_follow)
    classification = result.action_classification.replace(
        rule_follow_mask=rule_follow,
        rule_violation_mask=rule_violation,
        focused_meaning_mask=focused_meanings,
        semantic_evidence_mask=evidence,
        clue_focus_slot=jnp.where(clue_valid, focus_slot, -1).astype(jnp.int8),
    )
    connection_actions = jnp.nonzero(
        clue_valid & play, size=result.play_connections.valid.shape[0], fill_value=0
    )[0]
    connection_count = jnp.sum(clue_valid & play, dtype=jnp.int32)
    connection_axis = jnp.arange(result.play_connections.valid.shape[0])
    connection_valid = connection_axis < connection_count
    selected_prerequisite_count = prerequisite_count[connection_actions]
    selected_prerequisites_internal = prerequisite_card_ids[connection_actions]
    selected_prerequisite_identity_internal = prerequisite_identity[connection_actions]
    selected_prerequisites, selected_prerequisite_identity_masks = (
        pack_public_play_prerequisites(
            selected_prerequisites_internal,
            selected_prerequisite_identity_internal,
            selected_prerequisite_count,
        )
    )
    connections = result.play_connections.replace(
        valid=connection_valid,
        source_transition_index=jnp.where(
            connection_valid, request.target_boundary, -1
        ).astype(jnp.int16),
        available_from_boundary=jnp.where(
            connection_valid, request.target_boundary + 1, -1
        ).astype(jnp.int16),
        provenance_id=jnp.where(connection_valid, connection_axis, -1).astype(
            jnp.int16
        ),
        focus_card_id=jnp.where(
            connection_valid, focus_card_id[connection_actions], -1
        ).astype(jnp.int8),
        focus_identity_mask=jnp.where(
            connection_valid,
            jnp.left_shift(
                jnp.uint32(1), focus_identity[connection_actions].astype(jnp.uint32)
            ),
            jnp.uint32(0),
        ).astype(jnp.uint32),
        prerequisite_count=jnp.where(
            connection_valid, selected_prerequisite_count, 0
        ).astype(jnp.int8),
        prerequisite_card_ids=jnp.where(
            connection_valid[:, None], selected_prerequisites, -1
        ).astype(jnp.int8),
        prerequisite_identity_masks=jnp.where(
            connection_valid[:, None],
            selected_prerequisite_identity_masks,
            jnp.uint32(0),
        ).astype(jnp.uint32),
    )
    selected_prompt = prompt_connection[connection_actions] & connection_valid
    selected_finesse = finesse_connection[connection_actions] & connection_valid
    selected_obligation = selected_prompt | selected_finesse
    selected_obligation_owner = jnp.where(
        selected_prompt,
        prompt_owner[connection_actions],
        finesse_owner[connection_actions],
    )
    ordered_candidate_ids = connection_projection.candidate_card_ids[
        connection_actions, 0
    ]
    candidate_count = connection_projection.candidate_counts[connection_actions, 0]
    candidate_valid = (
        jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8)[None, :] < candidate_count[:, None]
    )
    obligations = result.obligations.replace(
        valid=selected_obligation,
        source_transition_index=jnp.where(
            selected_obligation, request.target_boundary, -1
        ).astype(jnp.int16),
        available_from_boundary=jnp.where(
            selected_obligation, request.target_boundary + 1, -1
        ).astype(jnp.int16),
        provenance_id=jnp.where(selected_obligation, connection_axis, -1).astype(
            jnp.int16
        ),
        kind=jnp.where(
            selected_prompt,
            int(ObligationKind.PROMPT),
            jnp.where(selected_finesse, int(ObligationKind.FINESSE), 0),
        ).astype(jnp.uint8),
        owner_player=jnp.where(
            selected_obligation, selected_obligation_owner, -1
        ).astype(jnp.int8),
        focus_card_id=jnp.where(
            selected_obligation, focus_card_id[connection_actions], -1
        ).astype(jnp.int8),
        focus_identity_mask=jnp.where(
            selected_obligation,
            jnp.left_shift(
                jnp.uint32(1), focus_identity[connection_actions].astype(jnp.uint32)
            ),
            jnp.uint32(0),
        ).astype(jnp.uint32),
        candidate_count=jnp.where(selected_obligation, candidate_count, 0).astype(
            jnp.int8
        ),
        current_candidate_index=jnp.where(selected_obligation, 0, -1).astype(jnp.int8),
        candidate_card_ids=jnp.where(
            selected_obligation[:, None] & candidate_valid, ordered_candidate_ids, -1
        ).astype(jnp.int8),
        candidate_identity_masks=jnp.where(
            selected_obligation[:, None] & candidate_valid,
            selected_prerequisite_identity_masks[:, :1],
            jnp.uint32(0),
        ).astype(jnp.uint32),
    )
    capacity = result.capacity_diagnostics.replace(
        connection_count=connection_count.astype(jnp.int8),
        obligation_count=jnp.sum(selected_obligation, dtype=jnp.int8),
    )
    return result.replace(
        action_classification=classification,
        play_connections=connections,
        obligations=obligations,
        capacity_diagnostics=capacity,
    )


def _historical_clue_context(request, historical_replay):
    """Read the ordinary semantic history, including its empty prefix."""

    return (
        historical_replay.timeline.already_gotten_before[request.target_boundary],
        historical_replay.timeline.effective_identity_mask_before[
            request.target_boundary
        ],
        historical_replay.result.obligations,
    )


@jit
def compile_counterfactual_clue_interpretation(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    result: Any,
    historical_replay: HistoricalSemanticReplay,
) -> Any:
    """Compile counterfactual clue facts from one prepared replay boundary."""

    archive = boundary.replay
    (
        already_gotten_by_card,
        effective_identity_by_card,
        historical_obligations,
    ) = _historical_clue_context(request, historical_replay)
    action_axis = jnp.arange(request.legal_action_mask.shape[0], dtype=jnp.int32)
    acting_player = archive.current_player[request.target_boundary]
    hand_size = archive.hand_size.astype(jnp.int32)
    clue_start = 2 * hand_size
    clue_valid = (
        request.legal_action_mask
        & (action_axis >= clue_start)
        & (action_axis < request.noop_action_id)
        & ~archive.terminal[request.target_boundary]
    )
    contexts = jax.vmap(
        lambda action_id, active: prepare_clue_context(
            boundary,
            target_boundary=request.target_boundary,
            noop_action_id=request.noop_action_id,
            source_boundary=request.target_boundary,
            action_id=action_id,
            giver=acting_player,
            active=active,
            already_gotten_by_card=already_gotten_by_card,
            effective_identity_domains=effective_identity_by_card,
        )
    )(action_axis, clue_valid)
    clue_valid = contexts.valid
    is_color = contexts.clue_is_color
    clue_value = contexts.clue_value
    recipient = contexts.recipient
    cards = contexts.hand_card_ids
    card_valid = contexts.hand_valid
    safe_cards = contexts.safe_hand_card_ids
    touched = contexts.touched
    newly_touched = contexts.newly_touched
    slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    focus_slot = contexts.focus_slot
    focus_card_id = contexts.focus_card_id
    focus_identity = jnp.argmax(
        (
            contexts.outer_focus_post_clue_identity_domain[:, None]
            & contexts.identity_bits
        )
        != 0,
        axis=1,
    )
    focus_on_chop = contexts.focus_on_chop
    fireworks = archive.fireworks[request.target_boundary]
    ready_play = jnp.take_along_axis(
        contexts.identity_ready,
        focus_identity[:, None],
        axis=1,
    )[:, 0]
    card_in_hand = archive.card_zone[request.target_boundary] == int(CardZone.HAND)
    card_owner = archive.card_owner_seat[request.target_boundary]
    prepared_actors = boundary.actors
    prompt_identity_domains = prepared_actors.literal_owner_identity_domains[
        request.target_boundary
    ]
    source_domains = contexts.source_identity_domains[0]
    owner_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
    owner_has_unresolved_finesse = jnp.any(
        historical_obligations.valid[:, None]
        & (historical_obligations.kind[:, None] == int(ObligationKind.FINESSE))
        & (historical_obligations.owner_player[:, None] == owner_axis[None, :]),
        axis=0,
    )
    connection_projection = canonical_play_connection_projection(
        focus_identity=focus_identity,
        focus_card_id=focus_card_id,
        giver=acting_player,
        recipient=recipient,
        num_players=archive.num_players,
        fireworks=fireworks,
        hand_card_ids=archive.hand_card_ids[request.target_boundary],
        card_in_hand=card_in_hand,
        card_owner=card_owner,
        card_slot=archive.card_slot[request.target_boundary],
        already_gotten_by_card=already_gotten_by_card,
        prompt_candidate_gotten_by_card=archive.literal_gotten_before[
            request.target_boundary
        ],
        prompt_identity_domains=prompt_identity_domains,
        finesse_identity_domains=source_domains,
        blocked_finesse_owner=owner_has_unresolved_finesse,
    )
    prerequisite_count = connection_projection.prerequisite_count
    prerequisite_identity = connection_projection.prerequisite_identities
    prerequisite_card_ids = connection_projection.prerequisite_card_ids
    finesse_owner = connection_projection.finesse_owner
    waiting_play = connection_projection.waiting_play
    trash_identity_mask = jnp.bitwise_or.reduce(
        jnp.where(
            prepared_actors.trash_identity_membership[request.target_boundary],
            jnp.left_shift(jnp.uint32(1), jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)),
            jnp.uint32(0),
        )
    )
    five_save = jnp.take_along_axis(
        contexts.identity_five_save, focus_identity[:, None], axis=1
    )[:, 0]
    two_save = jnp.take_along_axis(
        contexts.identity_two_save, focus_identity[:, None], axis=1
    )[:, 0]
    critical_save = jnp.take_along_axis(
        contexts.identity_critical_save, focus_identity[:, None], axis=1
    )[:, 0]
    prompt_owner_count = connection_projection.prompt_owner_count[:, 0]
    prompt_owner = connection_projection.prompt_owner[:, 0]
    prompt_connection = connection_projection.prompt_connection
    finesse_connection = connection_projection.finesse_connection
    connection_package = prompt_connection | finesse_connection
    direct_play = direct_play_meaning(
        ready=ready_play,
        waiting=waiting_play,
        connection_supported=connection_package,
    )
    waiting_play = direct_play.waiting
    play = direct_play.play
    peer_meaning = play | five_save | two_save | critical_save
    focus_selector = slot_axis[None, :] == focus_slot[:, None]
    side_new = newly_touched & ~focus_selector
    identity_bits = contexts.identity_bits[0]
    pre_clue_literal_mask = prompt_identity_domains[safe_cards]
    source_post_clue_identity_mask = contexts.source_post_clue_identity_domains[
        jnp.arange(action_axis.size)[:, None], safe_cards
    ]
    source_post_clue_domains_by_card = contexts.source_post_clue_identity_domains
    newly_gotten_by_card = contexts.touched_by_card & ~already_gotten_by_card[None, :]
    post_clue_gotten_by_card = already_gotten_by_card[None, :] | newly_gotten_by_card
    duplicate_identity_masks = canonical_gtp_unary_duplicate_identity_masks(
        source_identity_domains=source_post_clue_domains_by_card,
        outer_identity_domains=source_post_clue_domains_by_card,
        card_in_hand=jnp.broadcast_to(
            archive.card_zone[request.target_boundary] == int(CardZone.HAND),
            source_post_clue_domains_by_card.shape,
        ),
        card_owner=archive.card_owner_seat[request.target_boundary],
        already_gotten_after_clue=post_clue_gotten_by_card,
        candidate_card_ids=cards,
        giver=acting_player,
    )
    (
        actual_bad_touch,
        counterfactual_bad_touch_by_slot,
        good_touch_identity_domains,
        bad_touch_identity_domains,
    ) = canonical_gtp_payload(
        candidate_identity_mask=source_post_clue_identity_mask,
        newly_touched=newly_touched,
        duplicate_or_already_gotten_identity_mask=duplicate_identity_masks,
        trash_identity_mask=trash_identity_mask,
    )
    side_future_play = (good_touch_identity_domains != 0) & (
        bad_touch_identity_domains == 0
    )
    focus_bad_touch = jnp.any(focus_selector & counterfactual_bad_touch_by_slot, axis=1)
    literal_recipient_mask = pre_clue_literal_mask
    known_trash = (
        card_valid
        & (literal_recipient_mask != 0)
        & (literal_recipient_mask & ~trash_identity_mask == 0)
    )
    recipient_has_known_trash = jnp.any(known_trash, axis=1)
    focus_newly_touched = jnp.any(focus_selector & newly_touched, axis=1)
    focus_known_trash = jnp.any(focus_selector & known_trash, axis=1)
    focus_already_gotten = already_gotten_by_card[
        jnp.clip(focus_card_id, 0, MAX_CARDS - 1)
    ]
    protective_meaning = (
        ready_play
        | prompt_connection
        | finesse_connection
        | five_save
        | two_save
        | critical_save
    )
    save_principle = canonical_save_principle(
        clue_valid=clue_valid,
        focus_on_chop=focus_on_chop,
        focus_newly_gotten=focus_newly_touched,
        focus_bad_touch=focus_bad_touch,
        focus_already_gotten=focus_already_gotten,
        focus_known_trash=focus_known_trash,
        recipient_has_known_trash=recipient_has_known_trash,
        protective_meaning=protective_meaning,
    )
    tempo = play & ~jnp.any(newly_touched, axis=1) & ~connection_package
    valuable_new = jnp.any(
        newly_touched
        & ~known_trash
        & (focus_selector & peer_meaning[:, None] | side_future_play),
        axis=1,
    )
    mcvp_follow = (valuable_new | connection_package) & ~tempo
    focused_follow = clue_valid & peer_meaning
    focused_violation = clue_valid & ~peer_meaning
    good_touch_follow, good_touch_violation = canonical_gtp(
        clue_valid, actual_bad_touch
    )
    return _emit_clue_interpretation(
        request,
        result,
        clue_valid,
        focused_follow,
        focused_violation,
        good_touch_follow,
        good_touch_violation,
        play,
        five_save,
        two_save,
        critical_save,
        ready_play,
        waiting_play,
        prompt_connection,
        finesse_connection,
        save_principle,
        tempo,
        mcvp_follow,
        connection_projection,
        prerequisite_count,
        prerequisite_card_ids,
        prerequisite_identity,
        focus_card_id,
        focus_identity,
        focus_slot,
        prompt_owner,
        finesse_owner,
    )
