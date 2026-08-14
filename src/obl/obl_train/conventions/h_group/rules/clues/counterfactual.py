"""Interpret observer-relative counterfactual clue candidates."""

from __future__ import annotations

import jax
import jax.numpy as jnp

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
)
from .context import ActionLocalClueContext
from .direct_play import direct_play_meaning


def _classify_clue_contexts(
    request: HSMEvaluationRequest,
    classification,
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
    focus_slot,
):
    """Project clue-owned classification facts without relationship carriers."""

    save_follow = save_principle
    mcvp_enabled = request.mcvp_enabled
    mcvp_follow = clue_valid & mcvp_enabled & mcvp_follow
    mcvp_violation = clue_valid & mcvp_enabled & ~mcvp_follow
    rule_follow = classification.rule_follow_mask
    rule_violation = classification.rule_violation_mask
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
    focused_meanings = classification.focused_meaning_mask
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
    evidence = classification.semantic_evidence_mask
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
    return classification.replace(
        rule_follow_mask=rule_follow,
        rule_violation_mask=rule_violation,
        focused_meaning_mask=focused_meanings,
        semantic_evidence_mask=evidence,
        clue_focus_slot=jnp.where(clue_valid, focus_slot, -1).astype(jnp.int8),
    )


@jax.jit
def interpret_clue_contexts(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    classification,
    historical_replay: HistoricalSemanticReplay,
    contexts: ActionLocalClueContext,
):
    """Derive classification and canonical identity-lane connection facts."""

    archive = boundary.replay
    historical_obligations = historical_replay.result.obligations
    action_axis = jnp.arange(request.legal_action_mask.shape[0], dtype=jnp.int32)
    acting_player = contexts.giver[0]
    already_gotten_by_card = contexts.already_gotten_by_card[0]
    clue_valid = contexts.valid
    recipient = contexts.recipient
    cards = contexts.hand_card_ids
    card_valid = contexts.hand_valid
    safe_cards = contexts.safe_hand_card_ids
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
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)

    def project_action_connections(action_focus_card, action_recipient):
        """Project every focus identity once for one prepared clue action."""

        return canonical_play_connection_projection(
            focus_identity=identity_axis,
            focus_card_id=jnp.broadcast_to(action_focus_card, identity_axis.shape),
            giver=acting_player,
            recipient=jnp.broadcast_to(action_recipient, identity_axis.shape),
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

    identity_connection_projections = jax.vmap(project_action_connections)(
        focus_card_id,
        recipient,
    )
    connection_projection = jax.tree.map(
        lambda value: value[action_axis, focus_identity],
        identity_connection_projections,
    )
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
    classification = _classify_clue_contexts(
        request,
        classification,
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
        focus_slot,
    )
    return (
        classification,
        identity_connection_projections,
        owner_has_unresolved_finesse,
    )
